"""Inspect raw forces and hidden features on user-supplied coordination environments."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import molecule
from ase.io import iread
from ase.neighborlist import neighbor_list

from alphanet._files import atomic_output, same_input
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.pretrained import _digest


def frames(args):
    for name in args.molecules:
        yield name, molecule(name)
    if args.pair:
        for d in args.distances:
            atoms = Atoms(args.pair, positions=[[0, 0, 0], [d, 0, 0]])
            yield f"{atoms.get_chemical_formula()}@{d:g}", atoms
    if args.input:
        for index, atoms in enumerate(iread(args.input, index=":")):
            yield f"{args.input.name}[{index}]", atoms


def inspect_frame(calc, name, atoms, limit):
    """Measure the unconstrained force on every site, even for fixed substrate atoms."""
    if not len(atoms) or not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell).all():
        raise ValueError(f"{name}: expected a nonempty frame with finite coordinates and cell")
    if atoms.pbc.any() and np.linalg.matrix_rank(atoms.cell[atoms.pbc]) < atoms.pbc.sum():
        raise ValueError(f"{name}: invalid periodic lattice")
    centers, distances = neighbor_list("id", atoms, calc.config.cutoff)
    if distances.size and distances.min() <= 1e-10:
        raise ValueError(f"{name}: overlapping atoms or periodic images")
    degree = np.bincount(centers, minlength=len(atoms))
    layers = []

    def track(module, inputs, outputs):
        x, v = (t.detach() for t in inputs)
        dx, dv = (t.detach() for t in outputs)
        layers.append(
            {
                "scalar_before": float(x.abs().max()),
                "scalar_after": float((x + dx).abs().max()),
                "vector_before": float(v.norm(dim=1).max()),
                "vector_after": float((v + dv).norm(dim=1).max()),
            }
        )

    row = dict(
        name=name,
        formula=atoms.get_chemical_formula(),
        atoms=len(atoms),
        pbc=atoms.pbc.tolist(),
        min_neighbors=int(degree.min()),
        max_neighbors=int(degree.max()),
        nearest_A=float(distances.min()) if distances.size else None,
        layers=layers,
    )
    hooks = [layer.register_forward_hook(track) for layer in calc.model.model.FTEs]
    try:
        calc.calculate(atoms, properties=["energy", "forces"])
        norms = np.hypot.reduce(calc.results["forces"], axis=1)
        i = int(norms.argmax())
        row.update(
            energy_eV_per_atom=calc.results["energy"] / len(atoms),
            max_force_eV_per_A=float(norms[i]),
            force_site=i,
            element=atoms[i].symbol,
            force_site_neighbors=int(degree[i]),
        )
    except FloatingPointError as exc:
        row["error"] = str(exc)
    finally:
        for hook in hooks:
            hook.remove()

    invalid = False
    for values in [row, *layers]:
        for field, value in values.items():
            if isinstance(value, float) and not math.isfinite(value):
                values[field] = None
                invalid = True
    if invalid:
        row.setdefault("error", "Non-finite feature or prediction")
    row["finite"] = "error" not in row
    row["passed"] = row["finite"] and (limit is None or row["max_force_eV_per_A"] <= limit)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Local model with embedded settings")
    parser.add_argument("--molecules", nargs="+", default=[], help="ASE molecule names")
    parser.add_argument("--pair", nargs=2, metavar=("X", "Y"), help="Element symbols for a dimer")
    parser.add_argument("--distances", type=float, nargs="+", help="Positive dimer separations in Å")
    parser.add_argument("--input", type=Path, help="All frames of an ASE-readable file")
    parser.add_argument("--max-force", type=float, help="Optional force norm limit in eV/Å")
    parser.add_argument("--output", type=Path, help="New JSON report, defaults to stdout")
    args = parser.parse_args(argv)
    if not (args.input or args.pair or args.molecules):
        parser.error("supply --molecules, --pair with --distances, or --input")
    if bool(args.pair) != bool(args.distances) or any(
        not math.isfinite(d) or d <= 0 for d in (args.distances or [])
    ):
        parser.error("--pair requires positive finite --distances and vice versa")
    if args.max_force is not None and (not math.isfinite(args.max_force) or args.max_force < 0):
        parser.error("--max-force must be finite and nonnegative")
    if args.output and (
        args.output.suffix.lower() != ".json"
        or same_input(args.output, args.model, args.input)
        or args.output.exists()
        or args.output.is_symlink()
    ):
        parser.error("--output must be a new .json file distinct from the inputs")

    digest = _digest(args.model)
    calc = AlphaNetCalculator(
        args.model,
        precision="64",
        device="cpu",
        reuse_neighbors=False,
        use_cuda_graph=False,
        use_fused_ops=False,
    )
    if digest != _digest(args.model):
        raise RuntimeError("The model changed during loading. Use a fixed snapshot.")
    calc.model.requires_grad_(False)
    settings = calc.config.model_dump(
        include={
            "cutoff",
            "normalized_fte",
            "smooth_angle",
            "smooth_cutoff",
            "phase_width",
            "cinf",
            "apply_zbl",
            "moment_strength",
            "moment_l3",
            "moment_l4",
        }
    )
    rows = [inspect_frame(calc, name, atoms, args.max_force) for name, atoms in frames(args)]
    if not rows:
        parser.error("no frames found")
    passed = all(row["passed"] for row in rows)
    report = dict(
        sha256=digest,
        settings=settings,
        max_force_limit_eV_per_A=args.max_force,
        frames=rows,
        passed=passed,
    )
    body = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        with atomic_output(args.output) as tmp:
            tmp.write_text(body, encoding="utf-8")
    else:
        print(body, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
