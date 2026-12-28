"""Symmetry and continuity checks for an AlphaNet model (float64, CPU).

    python scripts/check_continuity.py
    python scripts/check_continuity.py --refine 16 --output continuity.json

Reports
  * rigid rotation and rigid translation (+ wrap) of Si64 and water64: |dE| and max |dF| (should be ~1e-10 meV);
  * one atom crossing the cell boundary vs the same displacement inside the cell (the two dE should agree);
  * a 300-step scan moving one O atom of water64 by 0.002 A: per-step residual |dE + F dx| (trapezoid rule).
    Residuals above 0.1 meV flag candidate energy jumps (a smooth model gives ~1e-4 meV at this step; re-scan a
    flagged interval with a smaller step to rule out curvature). The scan records changes to the neighbor set.
    A phase change above pi on corresponding edges is evidence of an angular branch crossing.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.build import bulk, molecule
from ase.neighborlist import neighbor_list


def random_rotation(seed):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_systems():
    si = bulk("Si", "diamond", 5.435, cubic=True).repeat(2)
    si.rattle(0.1, seed=1)
    grid = np.stack(np.meshgrid(*[np.arange(4)] * 3), -1).reshape(-1, 3) * 3.105 + 0.5
    mols = []
    for k, p in enumerate(grid):  # 64 randomly oriented H2O in a 12.42 A box (1 g/cm^3)
        m = molecule("H2O")
        m.positions = m.positions @ random_rotation(k).T + p
        mols.append(m)
    water = sum(mols[1:], mols[0])
    water.cell, water.pbc = [12.42] * 3, True
    water.rattle(0.05, seed=2)
    si.wrap()
    water.wrap()
    return {"Si64": si, "water64": water}


def bisect_interval(evaluate, left, right, levels):
    """Track the half with larger trapezoidal error without imposing a physical cause."""
    history = []

    def magnitude(lo, hi):
        x1, e1, f1 = lo
        x2, e2, f2 = hi
        return abs(e2 - e1 + (f1 + f2) * 0.5 * (x2 - x1)) * 1e3

    for level in range(levels + 1):
        history.append(
            dict(
                width_A=right[0] - left[0],
                delta_energy_meV=(right[1] - left[1]) * 1e3,
                delta_force_eV_A=right[2] - left[2],
                residual_meV=magnitude(left, right),
            )
        )
        if level == levels:
            break
        mid = evaluate((left[0] + right[0]) * 0.5)
        if magnitude(left, mid) >= magnitude(mid, right):
            right = mid
        else:
            left = mid
    return left, right, history


def phase_check(model, evaluate, left_x, right_x):
    """Count changes larger than pi for matching edges in the native atan2 path."""
    graphs, outputs, handles = [], [], []

    def save_graph(module, args):
        graph = args[0]
        graphs.append((graph.edge_index.detach(), graph.cell_offsets.detach()))

    def save_projection(module, args, output):
        outputs.append(output.detach())

    handles.append(model.model.register_forward_pre_hook(save_graph))
    for module in model.modules():
        if hasattr(module, "fc_mps"):
            handles.append(module.fc_mps.register_forward_hook(save_projection))
    try:
        evaluate(left_x)
        first = outputs.copy()
        outputs.clear()
        evaluate(right_x)
    finally:
        for handle in handles:
            handle.remove()

    same = all(torch.equal(a, b) for a, b in zip(*graphs))
    if not same:
        return {"identical_edge_order": False}
    if len(first) != len(outputs) or not outputs or len(outputs) % 2:
        raise RuntimeError("Unexpected phase projection count")
    counts = []
    for i in range(0, len(first), 2):
        a = torch.atan2(first[i + 1], first[i])
        b = torch.atan2(outputs[i + 1], outputs[i])
        counts.append(int(((a - b).abs() > np.pi).sum()))
    return dict(identical_edge_order=True, phase_changes_over_pi_by_layer=counts)


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--ckpt", help="AlphaNet safetensors file, defaults to the local OMat24 file")
    p.add_argument(
        "--refine", type=int, default=0, help="Bisect the worst interval in each edge-change group"
    )
    p.add_argument(
        "--output", type=Path, help="Write all residuals and optional bisection results as JSON"
    )
    args = p.parse_args()
    if not 0 <= args.refine <= 30:
        p.error("Use 0 to 30 refinement levels")
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    from hashlib import sha256

    from benchmark_ops import checkpoint_path

    from alphanet._files import same_input
    from alphanet.checkpoints import load_model

    path = Path(args.ckpt or checkpoint_path())
    if same_input(args.output, path):
        p.error("Use an output file different from the input checkpoint")
    model, cfg = load_model(path, device="cpu", precision="64", phase_width=args.phase_width)

    def energy_forces(atoms):
        pos = torch.tensor(atoms.get_positions(wrap=True), requires_grad=True)
        e, f, _ = model(
            pos,
            torch.tensor(atoms.numbers),
            torch.zeros(len(atoms), dtype=torch.long),
            torch.tensor([len(atoms)]),
            torch.tensor(np.array(atoms.cell[:])),
            "infer",
            compute_forces=True,
            compute_stress=False,
        )
        return e.item(), f.detach().numpy()

    rot = random_rotation(7)
    systems = test_systems()
    for name, atoms in systems.items():
        e0, f0 = energy_forces(atoms)
        rotated = atoms.copy()
        rotated.set_cell(atoms.cell[:] @ rot.T, scale_atoms=True)  # rigid rotation of cell + atoms
        er, fr = energy_forces(rotated)
        shifted = atoms.copy()
        shifted.translate([1.7, 2.3, 0.9])  # wrapped back into the cell by energy_forces
        et, ft = energy_forces(shifted)
        k = int(np.argmin(atoms.get_scaled_positions()[:, 0]))
        # move atom k by -2e-5 A in x twice: from 3e-5 to 1e-5 (inside the cell), then to -1e-5 (across x = 0)
        e_x = []
        for x in (3e-5, 1e-5, -1e-5):
            a = atoms.copy()
            a.positions[k, 0] = x
            e_x.append(energy_forces(a)[0])
        d_inside, d_cross = e_x[1] - e_x[0], e_x[2] - e_x[1]
        print(
            f"{name:8s} rotation |dE| {abs(er - e0) * 1e3:.1e} meV, max|R F - F'| {abs(f0 @ rot.T - fr).max() * 1e3:.1e} meV/A; "
            f"translation |dE| {abs(et - e0) * 1e3:.1e} meV, max|dF| {abs(ft - f0).max() * 1e3:.1e} meV/A; "
            f"boundary crossing dE {d_cross * 1e3:+.2e} meV vs same step inside {d_inside * 1e3:+.2e} meV"
        )

    water, step = systems["water64"], 0.002
    energies, forces, cutoff_step, prev_edges = [], [], [], None
    for n in range(301):
        a = water.copy()
        a.positions[30, 0] += step * n
        e, f = energy_forces(a)
        energies.append(e)
        forces.append(f[30, 0])
        i, j, shift = neighbor_list("ijS", a, cfg.cutoff)
        edges = set(zip(i.tolist(), j.tolist(), map(tuple, shift.tolist())))
        if prev_edges is not None:
            cutoff_step.append(edges != prev_edges)  # a neighbour entered or left the cutoff sphere
        prev_edges = edges
    energies, forces = np.array(energies), np.array(forces)
    residual = np.abs(np.diff(energies) + 0.5 * (forces[1:] + forces[:-1]) * step) * 1e3
    jump = residual > 0.1
    cutoff_step = np.array(cutoff_step)
    print(
        f"scan: {jump.sum()} of 300 steps have a residual > 0.1 meV; {np.sum(jump & cutoff_step)} of the "
        f"{cutoff_step.sum()} steps with a cutoff crossing, {np.sum(jump & ~cutoff_step)} elsewhere; "
        f"median residual {np.median(residual):.1e} meV, max {residual.max():.1e} meV"
    )

    def evaluate(dx):
        a = water.copy()
        a.positions[30, 0] += dx
        e, f = energy_forces(a)
        return dx, e, float(f[30, 0])

    report = dict(
        checkpoint=path.name,
        checkpoint_sha256=sha256(path.read_bytes()).hexdigest(),
        cinf=cfg.cinf,
        phase_width=cfg.phase_width,
        smooth_angle=cfg.smooth_angle,
        smooth_cutoff=cfg.smooth_cutoff,
        step_A=step,
        residuals_meV=residual.tolist(),
        edge_set_changed=cutoff_step.tolist(),
        brackets=[],
    )
    if args.refine:
        for changed in [False, True]:
            eligible = np.flatnonzero(cutoff_step == changed)
            if not len(eligible):
                continue
            k = int(eligible[np.argmax(residual[eligible])])
            bracket = [(j * step, energies[j], forces[j]) for j in (k, k + 1)]
            left, right, history = bisect_interval(evaluate, *bracket, args.refine)
            item = dict(
                interval=k,
                coarse_edge_change=changed,
                left_A=left[0],
                right_A=right[0],
                history=history,
            )
            if not cfg.smooth_angle and not cfg.phase_width:
                item.update(phase_check(model, evaluate, left[0], right[0]))
            report["brackets"].append(item)
            print(
                f"Interval {k}, coarse edge change {changed}, width {history[-1]['width_A']:.3e} Å, "
                f"residual {history[-1]['residual_meV']:.3e} meV, "
                f"phase changes {item.get('phase_changes_over_pi_by_layer', 'unavailable')}",
                flush=True,
            )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
