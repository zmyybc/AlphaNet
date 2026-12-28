"""Stream labeled atomistic data into AlphaNet's local columnar records."""

from __future__ import annotations

from itertools import islice
from pathlib import Path

import numpy as np
from ase.data import atomic_numbers
from ase.io import iread


def from_xyz(filename, *, energy_only=False, stress=False):
    """Read ASE extended XYZ frames in eV, Å and eV/Å³."""
    for index, atoms in enumerate(iread(str(filename), index=":", format="extxyz")):
        if not len(atoms):
            raise ValueError(f"Empty frame {index}")
        if atoms.pbc.any() and not atoms.pbc.all():
            raise ValueError("The training format needs full PBC or an isolated molecule with vacuum")
        # A SinglePointCalculator invalidates its labels after a cell change.
        energy = atoms.get_potential_energy()
        forces = None if energy_only else atoms.get_forces()
        if not atoms.pbc.any():
            if stress:
                raise ValueError("Cannot infer a physical stress volume for a molecule")
            # Give molecules a vacuum gap large enough for the default 5 Å model.
            atoms.center(vacuum=10.0)
        row = dict(
            E=energy,
            z=atoms.numbers.copy(),
            cell=atoms.cell.array.copy(),
            R=atoms.positions.copy(),
            natoms=len(atoms),
        )
        if not energy_only:
            row["F"] = forces
        if stress:
            row["stress"] = atoms.get_stress(voigt=True)
        yield row


def from_deepmd(directory, *, energy_only=False, stress=False):
    """Read standard, fixed-composition DeepMD npy sets with type_map.raw."""
    root = Path(directory)
    systems = (
        [root]
        if (root / "type.raw").is_file()
        else sorted(p for p in root.iterdir() if (p / "type.raw").is_file())
    )
    if not systems:
        raise ValueError(f"No DeepMD systems in {root}")
    for source in systems:
        if (source / "nopbc").exists():
            raise ValueError(f"Provide a periodic box for {source}")
        names = (source / "type_map.raw").read_text(encoding="utf-8").split()
        types = np.loadtxt(source / "type.raw", dtype=int, ndmin=1).reshape(-1)
        if not len(types) or np.any(types < 0) or np.any(types >= len(names)):
            raise ValueError(f"Invalid atom types in {source}")
        z = np.asarray([atomic_numbers[names[t]] for t in types], dtype=np.int64)
        sets = sorted(p for p in source.glob("set.*") if p.is_dir())
        if not sets:
            raise ValueError(f"No set.* directories in {source}")
        for folder in sets:
            if (folder / "real_atom_types.npy").exists():
                raise ValueError("Mixed-type DeepMD sets require an explicit per-frame species mapping")

            def column(name, *, folder=folder):
                return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)

            energy = column("energy").reshape(-1)
            n = len(energy)
            xyz = column("coord").reshape(n, len(z), 3)
            box = column("box").reshape(n, 3, 3)
            if not energy_only:
                forces = column("force").reshape(n, len(z), 3)
            if stress:
                virials = column("virial").reshape(n, 3, 3)
            for k in range(n):
                row = dict(E=energy[k], R=xyz[k], z=z, cell=box[k], natoms=len(z))
                if not energy_only:
                    row["F"] = forces[k]
                if stress:
                    volume = abs(np.linalg.det(box[k]))
                    if not np.isfinite(volume) or volume <= 0:
                        raise ValueError(f"Invalid volume in {folder}, frame {k}")
                    row["stress"] = -virials[k] / volume
                yield row


def write_dataset(rows, destination, chunk_size=10000):
    """Write trusted-local pickle chunks. Do not mix runs or cached splits."""
    import joblib

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    dst = Path(destination)
    raw = dst / "raw"
    if (dst / "processed").exists() or (raw.exists() and any(raw.iterdir())):
        raise FileExistsError(f"Choose a fresh dataset directory instead of {dst}")
    rows = iter(rows)
    count = 0
    paths = []
    try:
        while chunk := list(islice(rows, chunk_size)):
            records = {k: [r[k] for r in chunk] for k in chunk[0]}
            raw.mkdir(parents=True, exist_ok=True)
            path = raw / f"frames-{len(paths):06d}.pkl"
            with path.open("xb") as stream:
                paths.append(path)
                joblib.dump(records, stream)
            count += len(chunk)
        if not count:
            raise ValueError("No labeled frames found")
    except Exception:
        for path in paths:
            path.unlink(missing_ok=True)
        raise
    return count


def main(kind):
    import argparse

    p = argparse.ArgumentParser(description=f"Convert labeled {kind} data to AlphaNet records")
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path, help="New dataset directory, e.g. dataset/my_data")
    p.add_argument("--chunk-size", type=int, default=10000)
    p.add_argument("--stress", action="store_true", help="Include ASE stress in eV/Å³")
    p.add_argument("--energy-only", action="store_true", help="Omit force labels")
    a = p.parse_args()
    reader = from_xyz if kind == "extxyz" else from_deepmd
    count = write_dataset(
        reader(a.source, energy_only=a.energy_only, stress=a.stress), a.destination, a.chunk_size
    )
    print(f"Wrote {count} structures under {a.destination / 'raw'}")
