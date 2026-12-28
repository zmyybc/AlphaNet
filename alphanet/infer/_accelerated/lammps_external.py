"""Single-rank LAMMPS fix external bridge, independent of ML-IAP.

Use atom_style atomic, units metal, run_style verlet and periodic orthogonal
boundaries. The GPU builds its own full graph and cannot honor exclusions.
Use no pair or kspace style. The fix is compatible with ordinary NVE, NVT
and orthogonal NPT integration and does not require Newton pair or atom IDs.
Call potential.install() before the first run and potential.check() immediately
after each run. The engine owns neighbor construction and must consume the
borrowed arrays synchronously, in local atom order. Only the global virial
is supplied, so a per-atom stress compute would omit this contribution.
"""

import ctypes
import time
import traceback
from contextlib import suppress

import numpy as np


class ExternalPotential:
    """Bind a callable engine(w, atomic_numbers, positions, box_lengths)."""

    fix_id = "alphanet8"

    def __init__(self, lmp, w, engine, species=(14,), retain_last=False):
        self.lmp, self.model, self.engine = lmp, w, engine
        self.types = np.asarray((0, *species), dtype=np.int64)
        if (
            self.types.ndim != 1
            or len(self.types) < 2
            or self.types[1:].min() < 1
            or self.types[1:].max() > 94
        ):
            raise ValueError("Supply one AlphaNet atomic number per LAMMPS type")
        self.calls = 0
        self.callback_s = 0.0
        self.shape_last = [0, 0, 0]
        self._z = None
        self._error = None
        self.retain_last = retain_last
        self.retained = None

    def _box(self):
        lo, hi, xy, yz, xz, periodic, _ = self.lmp.extract_box()
        lengths = np.subtract(hi, lo, dtype=np.float64)
        if (
            self.lmp.extract_setting("triclinic")
            or xy
            or yz
            or xz
            or not all(periodic)
            or not np.isfinite(lengths).all()
            or lengths.min() <= 0
        ):
            raise ValueError("Expected a periodic orthogonal box with positive side lengths")
        return lo, lengths

    def install(self):
        lmp = self.lmp
        if lmp.extract_setting("world_size") != 1 or lmp.get_natoms() <= 0:
            raise ValueError("Install after creating atoms on a single MPI rank")
        if lmp.extract_global("units") != "metal" or lmp.extract_setting("dimension") != 3:
            raise ValueError("ExternalPotential requires units metal and dimension 3")
        if lmp.extract_global("atom_style") != "atomic":
            raise ValueError("Use atom_style atomic without a bonded topology")
        if lmp.extract_global("kspace_style") not in ("none", None):
            raise ValueError("Remove the kspace style to avoid adding another potential")
        if lmp.extract_global("respa_levels") or (
            hasattr(lmp, "eval") and not lmp.eval("is_active(run_style,verlet)")
        ):
            raise ValueError("Use run_style verlet with fix external")
        if lmp.extract_global("pair_style") not in ("none", None):
            raise ValueError("Remove the pair style to avoid adding a second potential")
        if lmp.extract_setting("ntypes") != len(self.types) - 1:
            raise ValueError("The species tuple must cover all LAMMPS atom types in order")
        if lmp.has_id("fix", self.fix_id):
            raise ValueError(f"Fix ID {self.fix_id} is already in use")
        self._box()
        # Apply PBC every step. No pair style or CPU neighbor list is needed.
        lmp.command("neigh_modify delay 0 every 1 check no")
        lmp.command(f"fix {self.fix_id} all external pf/callback 1 1")
        lmp.command(f"fix_modify {self.fix_id} energy yes virial yes")
        lmp.set_fix_external_callback(self.fix_id, self._callback, self)
        return self

    def _species(self, n):
        if self._z is None or len(self._z) != n:
            self._z = np.full(n, self.types[1], dtype=np.int64)
        if len(self.types) > 2:
            # Atom sorting can change the type order between callbacks.
            types = self.lmp.numpy.extract_atom("type", nelem=n)
            for start in range(0, n, 1 << 18):
                b = slice(start, start + (1 << 18))
                self._z[b] = self.types[types[b]]
        return self._z

    def _evaluate(self, n, x, f):
        lmp = self.lmp
        if n <= 0 or n != lmp.get_natoms():
            raise RuntimeError("The callback must own every atom")
        self.retained = None
        lo, box = self._box()
        if any(lo):
            x = x - lo
        site, force, v = self.engine(self.model, self._species(n), x, box)
        shape = [int(k) for k in self.engine.dimensions]
        if (
            len(shape) != 3
            or shape[:2] != [n, n]
            or shape[2] < 0
            or site.shape != (n,)
            or force.shape != (n, 3)
            or v.shape != (3, 3)
        ):
            raise ValueError("Invalid engine dimensions, site energy, force or virial shape")
        if any(a.dtype != np.float64 for a in (site, force, v)):
            raise TypeError("The engine must return float64 NumPy arrays")
        site = np.require(site, requirements=["C", "A"])
        energy = float(site.sum(dtype=np.float64))
        if not (
            np.isfinite(energy)
            and np.isfinite(v).all()
            and np.isfinite(np.einsum("ij,ij->", force, force))
        ):
            raise FloatingPointError("Non-finite energy, virial or force")
        lmp.fix_external_set_energy_global(self.fix_id, energy)
        # The Python list setter expands every element as a Python argument,
        # and the NumPy wrapper uses astype even for float64. The C function
        # consumes exactly nlocal consecutive doubles during this callback.
        lmp.lib.lammps_fix_external_set_energy_peratom(
            lmp.lmp, self.fix_id.encode(), site.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        )
        # Total virial in eV, -r.T @ dE/dr. ComputePressure applies the
        # metal conversion of 1.6021765e6 / volume to return bar.
        lmp.fix_external_set_virial_global(
            self.fix_id, [v[0, 0], v[1, 1], v[2, 2], v[0, 1], v[0, 2], v[1, 2]]
        )
        # FixExternal adds this buffer to atom->f. Overwrite stale values.
        np.copyto(f, force)
        self.shape_last = shape
        if self.retain_last:
            # Own a geometry snapshot. LAMMPS may later reorder or remap its
            # arrays. The engine owns the NumPy predictions until the next call.
            self.retained = dict(
                x=np.remainder(x, box),
                lo=np.asarray(lo),
                box=box,
                z=self._z.copy(),
                ids=None,
                site=site,
                force=force,
                virial=v.copy(),
            )

    def _callback(self, caller, timestep, nlocal, tags, x, f):
        start = time.perf_counter()
        try:
            if self._error is None:
                self._evaluate(nlocal, x, f)
                if self.retain_last:
                    self.retained["step"] = int(timestep)
                    if tags is not None and np.size(tags) == nlocal:
                        flat = np.asarray(tags).reshape(-1)
                        if flat.min() > 0:
                            self.retained["ids"] = flat.copy()
                self.calls += 1
        except BaseException as exc:
            # ctypes cannot propagate exceptions across the C callback.
            self._error = (timestep, exc)
            traceback.clear_frames(exc.__traceback__)
        finally:
            if self._error is not None:
                # Each run can reset the timeout. Never serve stale forces
                # after a failed call, even if the driver invokes us again.
                f.fill(0.0)
                with suppress(BaseException):
                    self.lmp.force_timeout()
            self.callback_s = time.perf_counter() - start

    @property
    def failed(self):
        return self._error is not None

    def check(self):
        """Raise a deferred callback error before accepting any simulation output."""
        if self._error is not None:
            step, cause = self._error
            raise RuntimeError(f"AlphaNet external force evaluation failed at step {step}") from cause
        if not self.calls:
            raise RuntimeError("LAMMPS has not called the external potential")
