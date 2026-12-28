"""Local NVE checks for four scalar-phase model configurations.

Run from a checkout with compatible local inference files. Each run starts from the
same coordinates and momenta. The input cells are short diagnostics. They
do not establish long-time stability, catalyst activity or DFT accuracy.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from ase.build import add_adsorbate, bulk, fcc111, molecule
from ase.units import fs, kB

from alphanet._files import same_input
from alphanet.checkpoints import load_model
from alphanet.pretrained import _digest, local_model


def fixture(name):
    if name == "si":
        atoms = bulk("Si", "diamond", a=5.435, cubic=True).repeat(2)
        atoms.rattle(0.02, seed=29)
        return atoms, "omat24", (1.0, 0.5)
    if name == "nacl":
        atoms = bulk("NaCl", "rocksalt", a=5.63, cubic=True).repeat(2)
        atoms.rattle(0.02, seed=29)
        return atoms, "mptrj-salex", (1.0, 0.5)
    if name == "benzene":
        # A periodic array for an integration check, without a polymorph assignment.
        atoms = molecule("C6H6")
        atoms.set_cell([7.5, 7.5, 4.0])
        atoms.center()
        atoms.pbc = True
        atoms = atoms.repeat((1, 1, 2))
        atoms.rattle(0.009, seed=31)
        return atoms, "omc25", (0.25, 0.125)
    if name != "co-pt":
        raise ValueError(f"Unknown case {name!r}")
    atoms = fcc111("Pt", size=(3, 4, 3), a=3.92, vacuum=12, orthogonal=True)
    add_adsorbate(atoms, molecule("CO"), 1.9, "ontop", mol_index=1)
    atoms.pbc = True
    atoms.rattle(0.014, seed=32)
    return atoms, "aqcat25", (0.5, 0.25)


def evaluate(model, atoms):
    pos = torch.tensor(atoms.get_positions(wrap=True), dtype=torch.float64, requires_grad=True)
    e, f, _ = model(
        pos,
        torch.tensor(atoms.numbers),
        torch.zeros(len(atoms), dtype=torch.long),
        torch.tensor([len(atoms)]),
        torch.tensor(np.array(atoms.cell[:]), dtype=torch.float64),
        "infer",
        compute_forces=True,
        compute_stress=False,
    )
    return e.item(), f.detach().numpy()


def integrate(model, base, dt, duration):
    """Unconstrained velocity Verlet in ASE units with zero initial net momentum."""
    atoms = base.copy()
    steps = round(duration / dt)
    if steps < 1 or not math.isclose(steps * dt, duration):
        raise ValueError("Duration must be an integer multiple of each timestep")
    u = dt * fs
    masses = atoms.get_masses()[:, None]
    rng = np.random.default_rng(277)
    vel = rng.normal(size=(len(atoms), 3)) / np.sqrt(masses)
    vel -= (masses * vel).sum(0) / masses.sum()
    vel *= np.sqrt((3 * len(atoms) - 3) * kB * 300 / (vel**2 * masses).sum())
    energies = []
    largest_force = 0.0
    max_momentum = 0.0
    initial_momentum = (masses * vel).sum(0)
    e, f = evaluate(model, atoms)
    for step in range(steps + 1):
        if step:
            vel += 0.5 * u * f / masses
            atoms.positions += u * vel
            e, f = evaluate(model, atoms)
            vel += 0.5 * u * f / masses
        ke = float((vel * vel * masses).sum() * 0.5)
        if not np.isfinite(ke + e) or not np.isfinite(f).all():
            raise FloatingPointError(f"Non-finite values at step {step}")
        max_momentum = max(max_momentum, float(abs((masses * vel).sum(0) - initial_momentum).max()))
        energies.append(e + ke)
        largest_force = max(largest_force, float(abs(f).max()))
    drift = (np.asarray(energies) - energies[0]) * 1000 / len(atoms)
    return dict(
        steps=steps,
        dt_fs=dt,
        initial_total_eV=energies[0],
        max_force_component_eV_A=largest_force,
        max_momentum_change_u_A_per_fs=max_momentum * fs,
        peak_to_peak_meV_atom=float(np.ptp(drift)),
        rms_meV_atom=float(np.sqrt(np.mean(drift**2))),
        max_abs_meV_atom=float(abs(drift).max()),
        delta_total_meV_atom=drift.tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--case", required=True, choices=("si", "co-pt", "nacl", "benzene"))
    parser.add_argument("--duration-fs", type=float, default=100.0)
    parser.add_argument("--phase-width", type=float, help="Override the positive half-width in radians")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(2)
    atoms, name, timesteps = fixture(args.case)
    if name == "aqcat25":
        print("AQCat25 is for noncommercial use under CC BY-NC-SA 4.0.")
    checkpoint = local_model(name, args.directory)
    if same_input(args.output, checkpoint):
        parser.error("Use an output file different from the input checkpoint")
    model, cfg = load_model(checkpoint, phase_width=args.phase_width, device="cpu", precision="64")
    model.requires_grad_(False)
    report = dict(
        case=args.case,
        checkpoint_sha256=_digest(checkpoint),
        atoms=len(atoms),
        formula=atoms.get_chemical_formula(),
        cinf=cfg.cinf,
        phase_width=cfg.phase_width,
        smooth_cutoff=cfg.smooth_cutoff,
        duration_fs=args.duration_fs,
        temperature_K=300,
        velocity_seed=277,
        precision="CPU float64",
        runs=[],
    )
    for dt in timesteps:
        result = integrate(model, atoms, dt, args.duration_fs)
        print(f"{dt:g} fs, energy range {result['peak_to_peak_meV_atom']:.6g} meV/atom", flush=True)
        report["runs"].append(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
