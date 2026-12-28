"""Compare harmonic frequencies at the supplied Alexandria PBE structures.

Use the small, fixed material lists in docs/pbe-samples.csv. See docs/phonons.md
for the selection method and the difference from a relaxed transport test.
"""

import argparse
import csv
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import numpy as np
import phonopy
import torch
from ase import Atoms

from alphanet.infer.calc import AlphaNetCalculator

MANIFEST = Path(__file__).resolve().parents[1] / "docs" / "pbe-samples.csv"
BASE_URL = "https://alexandria.icams.rub.de/data/phonon_benchmark/pbe/"


def input_path(directory, row, download=False):
    name = row["material_id"]
    size = int(row["bytes"])
    if not re.fullmatch(r"mp-[0-9]+", name) or not 0 < size < 100000:
        raise ValueError("Invalid material ID or size")
    path = directory / f"{name}.yaml.bz2"
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urllib.request.urlopen(BASE_URL + path.name, timeout=90) as response:
            data = response.read(size + 1)
    else:
        raise FileNotFoundError(f"Missing {path}. Supply the file or use --download")
    if len(data) != size or hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError(f"Size or SHA-256 mismatch for {name}")
    if not path.exists():
        directory.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as stream:
            stream.write(data)
    return path


def forces(calc, cell):
    atoms = Atoms(numbers=cell.numbers, positions=cell.positions, cell=cell.cell, pbc=True)
    atoms.calc = calc
    f = atoms.get_forces()
    if not np.isfinite(f).all():
        raise ArithmeticError("Nonfinite force")
    return f


def mesh(p, f):
    # Treat both sets of force changes identically. Fit the force constants
    # again even when the source file also contains a precomputed matrix.
    p.forces = np.array(f - f.mean(axis=1, keepdims=True), dtype=np.float64, order="C")
    p.produce_force_constants()
    p.symmetrize_force_constants()
    p.run_mesh([5, 5, 5], is_gamma_center=True)
    if p.mesh.weights.sum() != 125 or np.linalg.norm(p.mesh.qpoints[0]) > 1e-10:
        raise ValueError("Unexpected reciprocal mesh")
    return p.mesh.qpoints.copy(), p.mesh.weights.copy(), p.mesh.frequencies.copy()


def lowest(freq):
    if not np.isfinite(freq).all():
        raise ArithmeticError("Nonfinite frequency")
    x = freq.copy()
    x[0, np.argsort(np.abs(x[0]))[:3]] = np.inf
    return float(x.min())


def evaluate(path, calc):
    p = phonopy.load(str(path), produce_fc=False)
    cells = p.supercells_with_displacements
    reference = np.array(p.forces, dtype=float, copy=True)
    if not cells or len(reference) != len(cells) or not np.isfinite(reference).all():
        raise ValueError(f"Incomplete displacements in {path}")
    q_ref, w_ref, truth = mesh(p, reference)
    # Geometry is held fixed. A model can have a nonzero residual force
    # at this structure. Remove it before fitting the linear response.
    f0 = forces(calc, p.supercell)
    delta = np.stack([forces(calc, x) for x in cells]) - f0
    q, w, pred = mesh(p, delta)
    if not (np.array_equal(w, w_ref) and np.allclose(q, q_ref) and pred.shape == truth.shape):
        raise ValueError("Reference and model grids differ")
    return dict(
        formula=p.primitive.formula,
        n_displacements=len(cells),
        max_residual_force_eV_A=float(np.linalg.norm(f0, axis=1).max()),
        reference_min_THz=lowest(truth),
        predicted_min_THz=lowest(pred),
        mae_THz=float(np.average(np.abs(pred - truth).mean(axis=1), weights=w)),
    )


def summarize(records):
    a = np.asarray([d["mae_THz"] for d in records])
    real = np.asarray([d["reference_min_THz"] for d in records]) < -0.1
    predicted = np.asarray([d["predicted_min_THz"] for d in records]) < -0.1
    return dict(
        n_materials=len(records),
        n_displacements=sum(d["n_displacements"] for d in records),
        mean_mae_THz=float(np.mean(a)),
        median_mae_THz=float(np.median(a)),
        threshold_THz=-0.1,
        reference_stable=int((~real).sum()),
        reference_unstable=int(real.sum()),
        predicted_unstable_on_stable=int((predicted & ~real).sum()),
        predicted_stable_on_unstable=int((~predicted & real).sum()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--structures", required=True, type=Path, help="Directory for YAML files")
    p.add_argument("--cohort", choices=["A", "B"], required=True)
    p.add_argument("--id", action="append", help="One material ID, repeat for a subset")
    p.add_argument("--download", action="store_true", help="Download missing Alexandria files")
    p.add_argument("--output", required=True, type=Path, help="New JSON file")
    args = p.parse_args()
    if args.output.exists() or args.output.suffix != ".json":
        p.error("Use a new .json output file")
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["cohort"] == args.cohort]
    if len(rows) != 64 or len({r["material_id"] for r in rows}) != len(rows):
        p.error("Unexpected sample manifest")
    if args.id:
        rows = [r for r in rows if r["material_id"] in args.id]
        if not rows or len(rows) != len(args.id):
            p.error("Use unique material IDs from the chosen cohort")
    torch.set_num_threads(1)
    calc = AlphaNetCalculator(
        args.model,
        device="cpu",
        precision="64",
        use_fused_ops=False,
        use_cuda_graph=False,
        reuse_neighbors=False,
        sticky_stress=False,
    )
    if not calc.config.cinf:
        p.error("Supply a C∞ model file")
    calc.model.requires_grad_(False)
    records = []
    for row in rows:
        path = input_path(args.structures, row, args.download)
        entry = evaluate(path, calc)
        entry["material_id"] = row["material_id"]
        records.append(entry)
        print(entry["material_id"], entry["formula"], entry["mae_THz"], flush=True)
    out = dict(
        cohort=args.cohort,
        complete=len(records) == 64,
        checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        summary=summarize(records),
        records=records,
    )
    value = json.dumps(out, indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(value + "\n")
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
