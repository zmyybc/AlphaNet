"""Single-GPU domain decomposition on fully periodic orthorhombic cells.

Each site energy has one owner. The full receptive field is evaluated before
accumulating derivatives on all participating atoms, including halo atoms.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress

from alphanet.checkpoints import load_model

# Keep implementation-specific schedules out of end-user launch commands.
FP32 = "phase+gate+jac+seg+joint+trans"
BALANCED = "fp3+gate+rank+jac+lut+tune+seg+pack+joint+trans+cuda4+gemm_peaks+emb0"
FAST = BALANCED + "+front1+back180+narrow_tile-short_tile+local212+chain240"
MODES = {"fp32": FP32, "balanced": BALANCED, "fast": FAST, "refined": FAST + "+guard30"}


def refinement_options():
    """Check raw atan2 branch decisions with native FP64 neighborhoods."""
    return dict(method="branch", angle=1.0e-5, batch=16, edge_budget=200000)


@dataclass(frozen=True)
class DomainSettings:
    """Settings for one GPU. The block targets a number of core sites.

    vram_gib is a soft limit for live PyTorch allocations. It excludes
    third-party allocations and driver memory. A window restricts the part
    of the full neighbor graph resident on device at once.

    The refined preset checks near-cut angles at each message layer using
    the same weights on a local FP64 graph. It cannot guarantee smoothness
    or a global error bound. It requires a fixed schedule without graph replay.
    """

    preset: str = "fp32"
    block: int = 8192
    grid: tuple[int, int, int] | None = None
    lattice: str = "cube"
    shift: float | tuple[float, float, float] = 0.0
    window: int | None = None
    replay: bool = False
    vram_gib: float | None = None

    def __post_init__(self):
        if self.preset not in MODES:
            raise ValueError(f"Choose a preset from {tuple(MODES)}")
        if not isinstance(self.block, Integral) or self.block < 1:
            raise ValueError("block must be positive")
        if self.lattice not in {"cube", "bcc"}:
            raise ValueError("lattice must be cube or bcc")
        if self.grid is not None and (
            len(self.grid) != 3 or any(not isinstance(x, Integral) or x < 1 for x in self.grid)
        ):
            raise ValueError("grid must contain three positive integers")
        shift = np.asarray(self.shift, dtype=np.float64)
        if shift.shape not in ((), (3,)) or not np.isfinite(shift).all():
            raise ValueError("shift must be finite with one or three values")
        if self.window is not None and (not isinstance(self.window, Integral) or self.window < 1):
            raise ValueError("window must be positive")
        if self.preset == "refined" and (self.replay or self.vram_gib is not None):
            raise ValueError("refined needs replay=False and no vram_gib budget")
        if self.vram_gib is not None:
            if not np.isfinite(self.vram_gib) or self.vram_gib <= 0 or self.replay:
                raise ValueError("vram_gib needs a positive budget and replay=False")

    def engine_options(self):
        return dict(
            block=self.block,
            grid=self.grid,
            lattice=self.lattice,
            shift=self.shift,
            window=self.window,
            replay=self.replay,
            refine=refinement_options() if self.preset == "refined" else None,
            vram_GiB=self.vram_gib,
        )


def _validate_config(cfg, settings):
    if (cfg.hidden_channels, cfg.num_radial, cfg.num_layers, cfg.num_targets) != (176, 8, 4, 1):
        raise ValueError(
            "Domain inference supports the four-layer AlphaNet release architecture (176 channels, 8 radial)"
        )
    if cfg.use_sigmoid or cfg.readout != "sum" or cfg.reduce_mode != "sum" or not cfg.use_pbc:
        raise ValueError("Domain inference requires periodic, additive site energies and sum reduction")
    if getattr(cfg, "apply_zbl", False):
        raise ValueError("Use AlphaNetCalculator for an explicit ZBL correction")
    if settings.preset == "refined" and cfg.phase_width:
        raise ValueError("refined checks raw atan2. Use fp32, balanced or fast with phase_width.")
    if settings.preset != "fp32" and cfg.smooth_angle:
        raise ValueError("Use preset='fp32' when smooth_angle is enabled.")


class DomainPotential:
    """Frozen CUDA inference callable shared by ASE and LAMMPS fix external."""

    def __init__(self, checkpoint, config=None, *, device="cuda", settings=None, phase_width=None):
        self.settings = settings or DomainSettings()
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(
                "Domain inference needs CUDA and Triton. Use AlphaNetCalculator for CPU."
            )
        if torch.is_inference_mode_enabled():
            raise RuntimeError("Disable torch.inference_mode to compute energy derivatives")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            from alphanet.infer._accelerated.domains import DeviceEngine
            from alphanet.infer.fast_mliap import configure
            from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper

            model, self.config = load_model(
                checkpoint, config, precision="32", device=self.device, phase_width=phase_width
            )
            _validate_config(self.config, self.settings)
            wrapper = AlphaNetEdgeForcesWrapper(model.model).to(self.device).eval()
            self.model = configure(wrapper, MODES[self.settings.preset])
            self.engine = DeviceEngine(**self.settings.engine_options())

    def __call__(self, numbers, positions, box):
        """Return site energies, forces and the global virial in eV, eV/Å and eV."""
        with torch.cuda.device(self.device):
            return self.engine(self.model, np.asarray(numbers), np.asarray(positions), np.asarray(box))

    def install_lammps(self, lmp, species):
        """Install after create_atoms/read_data. Call handle.check() after each run."""
        from alphanet.infer._accelerated.lammps_external import ExternalPotential

        if torch.cuda.current_device() != self.device.index:
            raise ValueError("Select the potential's CUDA device before running LAMMPS")
        handle = ExternalPotential(lmp, self.model, self.engine, species=species)
        handle.install()
        return handle


class DomainCalculator(Calculator):
    """ASE adapter for DomainPotential, including the symmetric global stress."""

    implemented_properties = ["energy", "free_energy", "energies", "forces", "stress"]

    def __init__(
        self, checkpoint, config=None, *, device="cuda", settings=None, phase_width=None, **kwargs
    ):
        super().__init__(**kwargs)
        self.potential = DomainPotential(
            checkpoint, config, device=device, settings=settings, phase_width=phase_width
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        cell = a.cell.array
        if not a.pbc.all() or not np.array_equal(cell, np.diag(cell.diagonal())):
            raise ValueError("Use a fully periodic orthorhombic cell with axes aligned to x, y, z")
        site, forces, virial = self.potential(a.numbers, a.positions, cell.diagonal().copy())
        if not all(np.isfinite(x).all() for x in (site, forces, virial)):
            raise FloatingPointError("Non-finite energy, force or virial")
        energy = float(np.sum(site, dtype=np.float64))
        self.results = dict(
            energy=energy,
            free_energy=energy,
            energies=site,
            forces=forces,
            stress=full_3x3_to_voigt_6_stress(-virial / a.get_volume()),
        )
