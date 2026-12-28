"""Create a tiny copper dataset using ASE EMT labels for the CLI tutorial."""

import argparse
from pathlib import Path

import joblib
from ase.build import bulk
from ase.calculators.emt import EMT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    path = args.root / "cu_demo" / "raw" / "copper.pkl"
    if path.exists():
        raise SystemExit(f"{path} already exists")
    data = {k: [] for k in ("E", "F", "R", "z", "cell", "natoms", "stress")}
    for i in range(12):
        atoms = bulk("Cu", "fcc", a=3.58 + 0.01 * (i % 7), cubic=True)
        atoms.rattle(0.025, seed=70 + i)
        atoms.calc = EMT()
        data["E"].append(atoms.get_potential_energy())
        data["F"].append(atoms.get_forces())
        data["R"].append(atoms.positions)
        data["z"].append(atoms.numbers)
        data["cell"].append(atoms.cell.array)
        data["natoms"].append(len(atoms))
        data["stress"].append(atoms.get_stress())
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(data, path)
    print(path)


if __name__ == "__main__":
    main()
