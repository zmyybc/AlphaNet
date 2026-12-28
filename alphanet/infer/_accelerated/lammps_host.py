"""Single-rank CPU ML-IAP bridge for a tiled AlphaNet force evaluator.

Use with pair_style mliap unified EXISTS 0, atom IDs enabled, and newton on.
The evaluator must consume the borrowed displacement array synchronously.
For large jobs check that the LAMMPS build does not allocate lmp_firstneigh
as a dense [natomneigh, npairs] matrix.
"""

import numpy as np
from ase.data import chemical_symbols
from lammps.mliap.mliap_unified_abc import MLIAPUnified

from alphanet.infer._checks import finite_results


def _owners(tags, n):
    """Convert ghost indices to local indices, even after LAMMPS reorders atoms."""
    local, ghost = tags[:n], tags[n:]
    owners = np.arange(tags.size, dtype=np.int32)
    if tags.min() < 1:
        raise ValueError("AlphaNet requires positive atom IDs, including ghosts")
    if tags.max() == n:
        # Compact IDs, typically the case even for spatially sorted systems.
        inverse = np.full(n + 1, -1, dtype=np.int32)
        inverse[local] = owners[:n]
        if inverse[1:].min() < 0:
            raise ValueError("Duplicate local atom IDs")
        owners[n:] = inverse[ghost]
    else:
        # Never allocate an array proportional to the largest sparse ID.
        order = np.argsort(local)
        ids = local[order]
        if np.any(ids[1:] == ids[:-1]):
            raise ValueError("Duplicate local atom IDs")
        k = np.searchsorted(ids, ghost)
        if np.any(k == n) or not np.array_equal(ids[k], ghost):
            raise ValueError("Ghost has no owner on this rank")
        owners[n:] = order[k]
    return owners


class HostPotential(MLIAPUnified):
    """The evaluator returns atomic energies and dE/d(x_j - x_i) in edge order."""

    def __init__(self, w, lmp, evaluator):
        super().__init__()
        self.model = w
        self.lmp = lmp
        self.evaluator = evaluator
        self.element_types = chemical_symbols[1:95]
        self.num_species = len(self.element_types)
        self.rcutfac = 0.5 * float(w.cutoff)
        # LAMMPS allocates descriptors and betas for every atom even though
        # the unified model computes the forces directly.
        self.ndescriptors = self.nparams = 1
        self.step = 0
        self.dimensions = [0, 0, 0]

    def compute_descriptors(self, data):
        pass

    def compute_gradients(self, data):
        pass

    def compute_forces(self, data):
        n, nt, m = data.nlocal, data.ntotal, data.npairs
        if n <= 0 or n != self.lmp.get_natoms():
            raise ValueError("HostPotential requires one rank and a nonempty system")
        if data.nlistatoms != n or data.natomneigh != n:
            raise ValueError("Use all atoms and pair_style mliap unified EXISTS 0")
        if m < 0 or m > np.iinfo(np.int32).max // 3:
            raise OverflowError("CPU ML-IAP uses a signed int for 3*edge in update_pair_forces")
        self.dimensions = [n, nt, m]
        z = np.add(data.elems[:n], 1, dtype=np.int64)
        if z.min() < 1 or z.max() > self.num_species:
            raise ValueError("All atom types must be mapped to AlphaNet elements")
        edges = np.empty((2, m), dtype=np.int32)
        if m:
            edges[1] = data.pair_i
            j = data.pair_j
            if nt == n:
                edges[0] = j
            else:
                tags = self.lmp.numpy.extract_atom("id", nelem=nt)
                owners = _owners(tags, n)
                # Bound the temporary gather. Only the graph uses owner IDs.
                # Original image offsets and ML-IAP i,j indices stay intact.
                for start in range(0, m, 1 << 20):
                    block = slice(start, start + (1 << 20))
                    edges[0, block] = owners[j[block]]
                del owners
            vectors = data.rij
        else:
            vectors = np.empty((0, 3), dtype=np.float64)

        per_atom, grad = self.evaluator(self.model, z, edges, vectors)
        del edges
        per_atom = np.asarray(per_atom, dtype=np.float64).reshape(-1)
        grad = np.asarray(grad)
        if per_atom.shape != (n,) or grad.shape != (m, 3):
            raise ValueError("Expected one energy per atom and one 3-vector per directed edge")
        finite_results(energies=per_atom, forces=grad)
        if data.eflag:
            total = float(per_atom.sum(dtype=np.float64))
            finite_results(energy=total)
            data.energy = total
            # PairMLIAP::e_tally uses eatom[iatoms[ii]] += eatoms[ii].
            data.eatoms = per_atom[data.iatoms[:n]]
        if m:
            # CPU helper applies +grad to i and -grad to the original j,
            # including ghosts. LAMMPS tallies virials and reverse-communicates.
            data.update_pair_forces(np.require(grad, dtype=np.float64, requirements=["C", "W"]))
        self.step += 1
