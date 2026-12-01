"""Symmetry and continuity checks for an AlphaNet model (float64, CPU).

    python scripts/check_continuity.py --config pretrained/OMA/oma.json --ckpt pretrained/OMA/alex_1212.ckpt
    python scripts/check_continuity.py --config pretrained/OMA/oma.json --smooth-angle --smooth-cutoff  # random init

Reports
  * rigid rotation and rigid translation (+ wrap) of Si64 and water64: |dE| and max |dF| (should be ~1e-10 meV);
  * one atom crossing the cell boundary vs the same displacement inside the cell (the two dE should agree);
  * a 300-step scan moving one O atom of water64 by 0.002 A: per-step residual |dE + F dx| (trapezoid rule).
    Residuals above 0.1 meV flag candidate energy jumps (a smooth model gives ~1e-4 meV at this step; re-scan a
    flagged interval with a smaller step to rule out curvature). Steps where the edge set (i, j, periodic shift)
    changes, i.e. a neighbour enters or leaves the cutoff sphere, are counted separately; jumps elsewhere come
    e.g. from the atan2 branch cut.
"""
import argparse
import json

import numpy as np
import torch
from ase.build import bulk, molecule
from ase.neighborlist import neighbor_list

from alphanet.config import AlphaConfig
from alphanet.models.model import AlphaNetWrapper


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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="json file with a 'model' section")
    p.add_argument("--ckpt", help="state_dict; random initialisation (seed 0) if omitted")
    p.add_argument("--smooth-angle", action="store_true")
    p.add_argument("--smooth-cutoff", action="store_true")
    args = p.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    model_cfg = json.load(open(args.config))["model"]
    model_cfg.update({k: True for k in ("smooth_angle", "smooth_cutoff") if getattr(args, k)})
    model_cfg["dtype"] = "64"
    cfg = AlphaConfig(**model_cfg)
    model = AlphaNetWrapper(cfg)
    if args.ckpt:
        res = model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
        # the ZBL constants are buffers built from the config and may be absent from older checkpoints
        if res.unexpected_keys or any(not k.startswith("model.fzbl_") for k in res.missing_keys):
            raise RuntimeError(f"checkpoint does not match the config: {res}")
    model.cpu().double().eval()  # the constructor puts some parameters on CUDA when available

    def energy_forces(atoms):
        pos = torch.tensor(atoms.get_positions(wrap=True), requires_grad=True)
        e, f, _ = model(pos, torch.tensor(atoms.numbers), torch.zeros(len(atoms), dtype=torch.long),
                        torch.tensor([len(atoms)]), torch.tensor(np.array(atoms.cell[:])), "infer",
                        compute_forces=True, compute_stress=False)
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
        print(f"{name:8s} rotation |dE| {abs(er - e0) * 1e3:.1e} meV, max|R F - F'| {abs(f0 @ rot.T - fr).max() * 1e3:.1e} meV/A; "
              f"translation |dE| {abs(et - e0) * 1e3:.1e} meV, max|dF| {abs(ft - f0).max() * 1e3:.1e} meV/A; "
              f"boundary crossing dE {d_cross * 1e3:+.2e} meV vs same step inside {d_inside * 1e3:+.2e} meV")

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
    print(f"scan: {jump.sum()} of 300 steps have a residual > 0.1 meV; {np.sum(jump & cutoff_step)} of the "
          f"{cutoff_step.sum()} steps with a cutoff crossing, {np.sum(jump & ~cutoff_step)} elsewhere; "
          f"median residual {np.median(residual):.1e} meV, max {residual.max():.1e} meV")


if __name__ == "__main__":
    main()
