"""Initial pressure reference from the native FP64 CPU edge wrapper.

Use check_kokkos.py's Si cells, zero initial velocities, and pre-existing
LAMMPS output logs. No GPU is used. Do not compare across unrelated cells.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk
from matscipy.neighbours import neighbour_list

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_ops import check_report, make_model

from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def evaluate(w, lattice, repeat):
    atoms = bulk("Si", "diamond", lattice, cubic=True).repeat(repeat)
    atoms.rattle(0.02, seed=4)
    atoms.wrap()
    i, j, r = neighbour_list("ijD", atoms, 5.0)
    inp = dict(
        positions=torch.from_numpy(atoms.positions),
        node_attrs=torch.tensor(atoms.numbers),
        edge_index=torch.tensor(np.stack((j, i)), dtype=torch.long),
        vectors=torch.from_numpy(r).contiguous(),
        natoms=(len(atoms), len(atoms)),
    )
    e, _, g = w(inp)
    assert g.dtype == torch.float64
    dp = -r.T @ g.detach().numpy() * (1.6021765e6 / atoms.get_volume())
    return float(e) / len(atoms), len(i), dp[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--logs", type=Path, help="root containing nve.log and varying.log from dynamics")
    p.add_argument(
        "--include-main",
        action="store_true",
        help="Also check joint.log for 4096 Si. Reserve at least 80 GiB host RAM.",
    )
    args = p.parse_args()
    check_report(p, args.output)
    m, _ = make_model(dtype="64", device="cpu")
    w = AlphaNetEdgeForcesWrapper(m.model).eval().double().requires_grad_(False)
    w.complex_type = torch.complex128
    rows = []
    cases = [("nve", 5.435, 3), ("varying", 5.0, 3)]
    if args.include_main:
        cases.append(("joint", 5.435, 8))
    for key, lattice, repeat in cases:
        e, edges, p64 = evaluate(w, lattice, repeat)
        result = dict(
            lattice=lattice,
            atoms=8 * repeat**3,
            edges=edges,
            ref64_e_per_atom=e,
            ref64_bar=p64.tolist(),
        )
        if args.logs:
            log = (args.logs / (key + ".log")).read_text()
            found = re.search(r"^initial .*? P \[([^\]]+)\] ref \[([^\]]+)\]", log, re.M)
            measured, ref32 = (np.fromstring(piece, sep=" ") for piece in found.groups())
            meta = json.loads((args.logs / "results" / (key + ".json")).read_text())
            assert meta["lattice"] == lattice and meta["atoms"] == result["atoms"]
            assert meta["dimensions"][0][2] == edges
            assert abs(meta["initial"]["dP_bar"] - max(abs(measured - ref32))) < 2.0e-6
            result.update(
                v4_bar=measured.tolist(),
                ref32_bar=ref32.tolist(),
                v4_vs_fp64_max=float(max(abs(measured - p64))),
                fp32_vs_fp64_max=float(max(abs(ref32 - p64))),
            )
        print(result)
        rows.append(result)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
