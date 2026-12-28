"""Evaluate copper from the training example or silicon with a compatible checkpoint."""

import argparse
from pathlib import Path

import numpy as np
from ase.build import bulk

from alphanet.infer.calc import AlphaNetCalculator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--system",
        choices=["cu", "si"],
        help="Default is Cu for the demo and Si for a supplied checkpoint.",
    )
    args = parser.parse_args()
    system = args.system or ("cu" if args.checkpoint is None else "si")
    if args.checkpoint is None:
        args.checkpoint = Path("runs/cu.safetensors")
    if not args.checkpoint.is_file():
        parser.error("Train the Cu example and export runs/cu.safetensors, or pass --checkpoint PATH.")
    atoms = (
        bulk("Cu", "fcc", a=3.61, cubic=True)
        if system == "cu"
        else bulk("Si", "diamond", a=5.435, cubic=True)
    )
    atoms.rattle(0.02, seed=4)
    atoms.calc = AlphaNetCalculator(
        args.checkpoint, args.config, device=args.device, phase_width=args.phase_width
    )
    forces = atoms.get_forces()
    print(f"Total energy {atoms.get_potential_energy():.7f} eV")
    print(f"Maximum force norm {np.linalg.norm(forces, axis=1).max():.7f} eV/Å")
    if atoms.calc.config.compute_stress:
        print("Stress (ASE Voigt order, eV/Å³)", atoms.get_stress())


if __name__ == "__main__":
    main()
