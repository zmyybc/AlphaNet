"""Diagnostic only. Move an actual Si neighbor through 5 A in a periodic cell.

Use the native edge model in double precision, with no fast kernels. Rebuild
the graph after moving the atom. Verify that exactly one pair toggles.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
from ase.build import bulk
from matscipy.neighbours import neighbour_list

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from benchmark_ops import check_report, make_model

from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--output", type=pathlib.Path, required=True)
    a = p.parse_args()
    check_report(p, a.output)
    m, _ = make_model(dtype="64", device="cpu", phase_width=a.phase_width)
    w = AlphaNetEdgeForcesWrapper(m.model).eval().double().requires_grad_(False)
    w.complex_type = torch.complex128
    assert w.smooth_cutoff
    atoms = bulk("Si", "diamond", 5.0, cubic=True).repeat(2)
    atoms.rattle(0.02, seed=4)
    atoms.wrap()
    i, j, d, v = neighbour_list("ijdD", atoms, 5.06)
    k = int(np.argmin(abs(d - 5.0)))
    u = v[k] / d[k]
    ori = atoms.positions.copy()

    def evaluate(shift, frozen=None):
        atoms.positions[:] = ori
        atoms.positions[j[k]] += (5.0 + shift - d[k]) * u
        ii, jj, ss = neighbour_list("ijS", atoms, 5.0) if frozen is None else frozen
        dr = atoms.positions[jj] - atoms.positions[ii] + ss @ np.asarray(atoms.cell)
        data = dict(
            positions=torch.from_numpy(atoms.positions),
            node_attrs=torch.tensor(atoms.numbers),
            vectors=torch.from_numpy(dr).contiguous(),
            edge_index=torch.tensor(np.array([jj, ii]), dtype=torch.long),
            natoms=(len(atoms), len(atoms)),
        )
        e, _, g = w(data)
        f = torch.zeros(len(atoms), 3, dtype=torch.float64)
        f.index_add_(0, data["edge_index"][1], g)
        f.index_add_(0, data["edge_index"][0], -g)
        return float(e), f, (ii, jj, ss)

    rows = []
    for eps in (1.0e-4, 1.0e-6, 1.0e-8):
        left, fl, ids = evaluate(-eps)
        right, fr, other = evaluate(eps)
        same, fs, _ = evaluate(eps, ids)

        def keys(graph):
            return set(map(tuple, np.c_[graph[0], graph[1], graph[2]]))

        diff = keys(ids) - keys(other)
        assert not keys(other) - keys(ids) and len(diff) == 2
        assert all({q[0], q[1]} == {i[k], j[k]} for q in diff)
        rows.append(
            dict(
                eps=eps,
                edges=[len(ids[0]), len(other[0])],
                delta_E=right - left,
                max_dF=float((fr - fl).abs().max()),
                frozen_graph_delta_E=same - left,
                frozen_graph_max_dF=float((fs - fl).abs().max()),
            )
        )
    result = dict(
        dtype="CPU float64",
        smooth_cutoff=w.smooth_cutoff,
        atoms=len(atoms),
        pair=[int(i[k]), int(j[k])],
        rows=rows,
    )
    if not abs(rows[-1]["delta_E"]) < 1e-5 or not rows[-1]["max_dF"] < 1e-4:
        raise RuntimeError(f"Discontinuity near the tested cutoff: {rows[-1]}")
    print(result)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
