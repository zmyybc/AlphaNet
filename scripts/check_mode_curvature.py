"""Compare directional curvature from autodiff with energy and force differences.

Supply one periodic supercell and a real Cartesian mode on its atoms. The
direction is fixed across all runs, including any changes to the phase map.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read

from alphanet.checkpoints import load_model

# Convert sqrt(eV / (Å² amu)) to cycles per picosecond.
THZ = math.sqrt(units._e / units._amu) / (200 * math.pi)


def normalize_mode(atoms, mode):
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError("Coordinates and lattice must be finite")
    if not np.all(atoms.pbc) or np.linalg.matrix_rank(atoms.cell.array) != 3:
        raise ValueError("Supply a fully periodic supercell with a nonsingular cell")
    if np.iscomplexobj(mode):
        raise ValueError("Use a real displacement pattern in a commensurate supercell")
    x = np.asarray(mode, dtype=np.float64)
    if not len(atoms) or x.shape != (len(atoms), 3) or not np.isfinite(x).all():
        raise ValueError("Expected a finite (n_atoms, 3) array with the input atom order")
    scale = np.linalg.norm(x, axis=1).max()
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The mode must have a finite, positive amplitude")
    x = x / scale
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError("Every atom needs a positive, finite mass")
    return x, float(np.sum(x**2 * masses[:, None]))


def scan(energy, effective_mass, amplitudes, device="cpu"):
    """Use E(x) in eV, with the maximum displacement |x| in Å."""
    if len(amplitudes) == 0 or any(not math.isfinite(h) or h <= 0 for h in amplitudes):
        raise ValueError("Provide positive finite displacements")
    if not math.isfinite(effective_mass) or effective_mass <= 0:
        raise ValueError("Expected a positive, finite effective mass")

    def sample(value, center=False):
        x = torch.tensor(value, device=device, dtype=torch.float64, requires_grad=True)
        e = energy(x)
        (de,) = torch.autograd.grad(e, x, create_graph=center)
        curvature = None
        if center:
            curvature = torch.autograd.grad(de, x)[0].item() if de.requires_grad else 0.0
        return e.item(), de.item(), curvature

    def result(k):
        freq = math.copysign(THZ * math.sqrt(abs(k) / effective_mass), k)
        return {"curvature_eV_A2": k, "signed_frequency_THz": freq}

    e0, g0, k0 = sample(0.0, center=True)
    rows = []
    for h in amplitudes:
        ep, gp, _ = sample(h)
        em, gm, _ = sample(-h)
        rows.append(
            dict(
                displacement_A=h,
                energy_change_eV=[em - e0, ep - e0],
                projected_force_eV_A=[-gm, -gp],
                from_energy=result(((ep - e0) + (em - e0)) / (h * h)),
                from_force=result((gp - gm) / (2 * h)),
                trapezoid_error_meV=abs((ep - em) - h * (gp + gm)) * 1.0e3,
            )
        )
    data = dict(
        effective_mass_amu=effective_mass,
        energy_eV=e0,
        projected_force_eV_A=-g0,
        autodiff=result(k0),
        differences=rows,
    )
    json.dumps(data, allow_nan=False)
    return data


def evaluate(path, atoms, mode, amplitudes, *, device="cpu", phase_width=None, smooth_cutoff=None):
    direction, mass = normalize_mode(atoms, mode)
    model, cfg = load_model(
        path, device=device, precision="64", phase_width=phase_width, smooth_cutoff=smooth_cutoff
    )
    if not cfg.use_pbc:
        raise ValueError("A periodic model is required for this check")
    model.requires_grad_(False)
    pos = torch.tensor(atoms.positions, device=device, dtype=torch.float64)
    v = torch.tensor(direction, device=device, dtype=torch.float64)
    z = torch.tensor(atoms.numbers, device=device, dtype=torch.long)
    batch = torch.zeros_like(z)
    cell = torch.tensor(atoms.cell.array, device=device, dtype=torch.float64)[None]
    counts = torch.tensor([len(atoms)], device=device)

    def energy(x):
        value, _, _ = model(
            pos + x * v,
            z,
            batch,
            counts,
            cell,
            prefix="train",
            compute_forces=False,
            compute_stress=False,
        )
        return value

    data = scan(energy, mass, amplitudes, device)
    data.update(
        cinf=cfg.cinf,
        phase_width=cfg.phase_width,
        smooth_angle=cfg.smooth_angle,
        smooth_cutoff=cfg.smooth_cutoff,
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="First structure in an ASE file")
    parser.add_argument("--mode", type=Path, help="Optional .npy file replacing the ASE 'mode' array")
    parser.add_argument("--amplitudes", type=float, nargs="+", default=[0.03, 0.003, 0.0003])
    parser.add_argument("--phase-width", type=float, action="append", help="Repeat to compare widths")
    parser.add_argument("--smooth-cutoff", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and any(
        f and f.resolve() == args.output.resolve() for f in (args.input, args.model, args.mode)
    ):
        parser.error("Choose a different output file from every input")
    atoms = read(args.input, index=0)
    if args.mode is None and "mode" not in atoms.arrays:
        parser.error("Provide --mode or a per-atom Cartesian 'mode' array")
    mode = np.load(args.mode, allow_pickle=False) if args.mode else atoms.arrays["mode"]
    data = dict(
        checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        mode_sha256=hashlib.sha256(args.mode.read_bytes()).hexdigest() if args.mode else None,
        atoms=len(atoms),
        runs=[
            evaluate(
                args.model,
                atoms,
                mode,
                args.amplitudes,
                device=args.device,
                phase_width=width,
                smooth_cutoff=args.smooth_cutoff,
            )
            for width in args.phase_width or [None]
        ],
    )
    payload = json.dumps(data, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
