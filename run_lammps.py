"""Run a single-rank AlphaNet LAMMPS simulation from a user input file.

The default Kokkos ML-IAP path uses pair_style mliap/kk unified EXISTS 0.
For --external, insert a standalone '# ALPHANET' after system creation and
before the integration commands. See examples/*.in and mliap_lammps.md.
"""

import argparse
from pathlib import Path

import torch
from ase.data import atomic_numbers


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--input", type=Path, required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("-m", "--checkpoint", type=Path, help="AlphaNet weights")
    source.add_argument("--trusted-pickle", type=Path, help="Local object from alpha-lammps")
    p.add_argument("-c", "--config", type=Path, help="Model JSON for a plain state dict")
    p.add_argument("--precision", choices=["32", "64"])
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--external", action="store_true", help="Use fix external on one CUDA device")
    p.add_argument("--elements", nargs="+", help="Species in LAMMPS atom type order (--external)")
    p.add_argument("--preset", choices=["fp32", "balanced", "fast", "refined"])
    p.add_argument("--block", type=int)
    p.add_argument("--window", type=int)
    p.add_argument("--vram-gib", type=float)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--log", default="none", help="LAMMPS log path")
    a = p.parse_args()
    if a.external:
        if not a.elements or a.trusted_pickle or a.precision == "64":
            p.error("--external requires --checkpoint, --elements and FP32")
        if any(not 1 <= atomic_numbers.get(key, 0) <= 94 for key in a.elements):
            p.error("Use chemical symbols for elements H through Pu")
    elif any(v is not None for v in (a.preset, a.elements, a.block, a.window, a.vram_gib)) or a.replay:
        p.error("The domain and element options require --external")
    elif a.trusted_pickle and (a.config or a.precision or a.phase_width is not None):
        p.error("A trusted ML-IAP pickle already contains its precision and architecture")
    return a


def external(lmp, a):
    from alphanet.infer.domains import DomainPotential, DomainSettings

    lines = a.input.read_text(encoding="utf-8").splitlines()
    marks = [i for i, line in enumerate(lines) if line.strip() == "# ALPHANET"]
    if len(marks) != 1:
        raise ValueError("Provide one '# ALPHANET' line after defining the simulation cell and atoms")
    settings = DomainSettings(
        preset=a.preset or "fp32",
        block=8192 if a.block is None else a.block,
        window=a.window,
        vram_gib=a.vram_gib,
        replay=a.replay,
    )
    potential = DomainPotential(a.checkpoint, a.config, settings=settings, phase_width=a.phase_width)
    lmp.commands_list(lines[: marks[0]])
    handle = potential.install_lammps(lmp, [atomic_numbers[s] for s in a.elements])
    try:
        lmp.commands_list(lines[marks[0] + 1 :])
    finally:
        handle.check()


def kokkos(lmp, a):
    import lammps.mliap as api

    from alphanet.checkpoints import load_model
    from alphanet.infer.lammps_mliap_alphanet import LAMMPS_MLIAP_ALPHANET

    api.activate_mliappy_kokkos(lmp)
    if a.trusted_pickle:
        bridge = torch.load(a.trusted_pickle, map_location="cpu", weights_only=False)
        if not isinstance(bridge, LAMMPS_MLIAP_ALPHANET):
            raise TypeError("Expected a local object exported by alpha-lammps")
    else:
        model, _ = load_model(
            a.checkpoint, a.config, precision=a.precision or "32", phase_width=a.phase_width
        )
        bridge = LAMMPS_MLIAP_ALPHANET(model)
    api.load_unified_kokkos(bridge)
    lmp.file(str(a.input))
    if not bridge.initialized:
        raise RuntimeError("No AlphaNet forces were evaluated. Use unified EXISTS 0 and a run command.")


def main():
    a = arguments()
    import lammps
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1 or not torch.cuda.is_available():
        raise SystemExit("This example runner expects one MPI rank with a CUDA device")
    torch.cuda.set_device(0)
    args = ["-log", a.log]
    if not a.external:
        args.extend(
            [
                "-k",
                "on",
                "g",
                "1",
                "-sf",
                "kk",
                "-pk",
                "kokkos",
                "neigh",
                "half",
                "newton",
                "on",
                "gpu/aware",
                "off",
            ]
        )
    lmp = lammps.lammps(cmdargs=args, comm=MPI.COMM_WORLD)
    try:
        (external if a.external else kokkos)(lmp, a)
    finally:
        lmp.close()
        if not a.external:
            # The standalone runner owns the Kokkos instance. Keep MPI
            # shutdown with mpi4py and avoid finalizing the Python runtime.
            lmp.lib.lammps_kokkos_finalize()


if __name__ == "__main__":
    main()
