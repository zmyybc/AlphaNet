"""Compute a model's harmonic frequencies at fractional reciprocal coordinates.

Use a fully periodic, relaxed unit cell with
appropriate masses. No force-constant interpolation or dipole term is used.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from ase.io import read, write

from alphanet._files import same_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="First periodic frame in an ASE file")
    parser.add_argument(
        "--q",
        action="append",
        type=float,
        nargs=3,
        required=True,
        metavar=("H", "K", "L"),
        help="Fractional wave vector. Repeat for more points.",
    )
    parser.add_argument(
        "--backend", choices=["torch", "jax"], default="torch", help="JAX needs JAX_ENABLE_X64=1"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Independent wave vectors per PyTorch graph"
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, help="Write a JSON report with signed frequencies")
    parser.add_argument("--mode-output", type=Path, help="New .extxyz file for one q point")
    parser.add_argument("--band", type=int, help="Zero-based branch for --mode-output, default 0")
    parser.add_argument("--max-cells", type=int, default=256, help="Unit cell limit for the mode file")
    args = parser.parse_args()
    if args.mode_output:
        if len(args.q) != 1 or args.mode_output.suffix.lower() != ".extxyz":
            parser.error("Mode export needs one --q and a new .extxyz file")
        if args.mode_output.exists() or (
            args.output and args.mode_output.resolve() == args.output.resolve()
        ):
            parser.error("Choose a new mode file different from the JSON output")
    elif args.band is not None:
        parser.error("--band requires --mode-output")
    if same_input(args.output, args.model, args.input):
        parser.error("Choose an output file different from every input")
    from alphanet.infer.phonons import BlochPhonons, TorchBlochPhonons

    cell = read(args.input, index=0)
    if args.backend == "jax":
        if args.batch_size != 1:
            parser.error("--batch-size only applies to PyTorch")
        calculator = BlochPhonons(args.model, device=args.device)
    else:
        calculator = TorchBlochPhonons(args.model, device=args.device, batch_size=args.batch_size)
    matrices = calculator.dynamical_matrices(cell, args.q)
    eigenvalues = np.linalg.eigvalsh(matrices)
    frequencies = np.sign(eigenvalues) * np.sqrt(abs(eigenvalues))
    report = dict(
        backend=args.backend,
        device=args.device,
        batch_size=args.batch_size,
        checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        formula=cell.get_chemical_formula(),
        masses_amu=cell.get_masses().tolist(),
        q_fractional=args.q,
        frequencies_THz=frequencies.tolist(),
        eigenvalues_THz2=eigenvalues.tolist(),
        dipole_correction=False,
    )
    if args.mode_output:
        from alphanet.infer.modes import commensurate_mode

        band = args.band if args.band is not None else 0
        if not 0 <= band < 3 * len(cell):
            parser.error("Band index must be between 0 and 3N-1")
        _, vectors = np.linalg.eigh(matrices[0])
        large = commensurate_mode(cell, args.q[0], vectors[:, band], max_cells=args.max_cells)
        large.info["band"] = band
        args.mode_output.parent.mkdir(parents=True, exist_ok=True)
        with args.mode_output.open("x", encoding="utf-8") as handle:
            write(
                handle,
                large,
                format="extxyz",
                columns=["symbols", "positions", "masses", "mode"],
                write_results=False,
            )
        report["mode"] = dict(
            band=band,
            frequency_THz=float(frequencies[0, band]),
            atoms=len(large),
            supercell_matrix=large.info["supercell_matrix"],
        )
    value = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(value + "\n", encoding="utf-8")
    else:
        print(value)


if __name__ == "__main__":
    main()
