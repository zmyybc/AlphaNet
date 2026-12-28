"""Verify local model files and compare independent inference paths.

Supply local inference files under --directory. See docs/MODEL_CARDS.md.
Use --download only for entries listed as available by alpha-download --list.
Reported errors compare implementations on the same geometry, without
implying accuracy on chemical observables.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ase.build import add_adsorbate, bulk, fcc111, molecule

from alphanet._files import same_input
from alphanet.checkpoints import load_model
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.pretrained import MODELS, RELEASE, _digest, download_model, local_model


def structure(name):
    if name == "aqcat25":
        a = fcc111("Pt", size=(3, 3, 3), vacuum=9)
        add_adsorbate(a, molecule("CO"), 1.9, "ontop", mol_index=1)
    elif name == "omc25":
        a = molecule("C6H6")
        a.set_cell([7.5, 7.5, 4.0])
        a.center()
        a.pbc = True
    elif name == "mptrj-salex":
        a = bulk("NaCl", "rocksalt", a=5.63, cubic=True)
    else:
        a = bulk("Si", "diamond", a=5.435, cubic=True)
    a.rattle(0.013, seed=77)
    return a


def evaluate(atoms, calc):
    a = atoms.copy()
    a.calc = calc
    stress = a.get_stress()
    energy = a.get_potential_energy()
    force = a.get_forces()
    if not (np.isfinite(energy) and np.isfinite(force).all() and np.isfinite(stress).all()):
        raise FloatingPointError("Non-finite prediction")
    return energy, force, stress


def compare(a, ref, test, tolerance):
    diff = np.asarray(
        [abs(ref[0] - test[0]) / len(a), np.max(abs(ref[1] - test[1])), np.max(abs(ref[2] - test[2]))],
        dtype=float,
    )
    if np.any(diff > tolerance):
        raise RuntimeError(f"Backend disagreement {diff.tolist()} exceeds {tolerance}")
    return dict(
        zip(("energy_eV_per_atom", "max_force_eV_per_A", "max_stress_eV_per_A3"), diff.tolist())
    )


def validate_mechanics(atoms, calc, ref):
    """Check invariances, force consistency and all six stress components on CPU."""
    from ase.stress import full_3x3_to_voigt_6_stress, voigt_6_to_full_3x3_stress

    energy, forces, stress = ref
    rng = np.random.default_rng(711)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q[:, 0] *= np.sign(np.linalg.det(q))
    order = rng.permutation(len(atoms))
    moved = atoms[order]
    # Change the periodic representative of one site before rotating the cell.
    moved.positions[0] += moved.cell[np.flatnonzero(moved.pbc)[0]]
    moved.set_cell(moved.cell.array @ q, scale_atoms=True)
    moved.translate([0.77, -1.1, 0.61])
    sigma = voigt_6_to_full_3x3_stress(stress)
    expected = (energy, forces[order] @ q, full_3x3_to_voigt_6_stress(q.T @ sigma @ q))
    tol = [1e-8, 1e-7, 1e-8]
    symmetry = compare(moved, expected, evaluate(moved, calc), tol)

    doubled = atoms.repeat((2, 1, 1))
    expected = (2 * energy, np.tile(forces, (2, 1)), stress)
    replication = compare(doubled, expected, evaluate(doubled, calc), tol)

    def derivative(direction=None, strain=None):
        def at(t):
            b = atoms.copy()
            if direction is not None:
                b.positions += t * direction
            else:
                b.set_cell(atoms.cell.array @ (np.eye(3) + t * strain), scale_atoms=True)
            b.calc = calc
            return b.get_potential_energy()

        h = 2e-5
        return (8 * (at(h) - at(-h)) - (at(2 * h) - at(-2 * h))) / (12 * h)

    force_errors = []
    for _ in range(3):
        direction = rng.normal(size=forces.shape)
        direction /= np.linalg.norm(direction)
        force_errors.append(abs(derivative(direction=direction) + np.sum(forces * direction)))
    stress_errors = []
    for i, j in ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)):
        strain = np.zeros((3, 3))
        strain[i, j] += 0.5
        strain[j, i] += 0.5
        response = derivative(strain=strain) / atoms.get_volume()
        stress_errors.append(abs(response - sigma[i, j]))
    residual = np.abs(forces.sum(axis=0)).max()
    errors = np.asarray([np.max(force_errors), np.max(stress_errors), residual])
    if not np.isfinite(errors).all() or np.any(errors > [1e-6, 1e-7, 1e-8]):
        raise ArithmeticError(f"Force, stress or total-force check failed: {errors}")
    return dict(
        symmetry=symmetry,
        replication=replication,
        directional_force_error_eV_per_A=errors[0],
        stress_error_eV_per_A3=errors[1],
        net_force_max_eV_per_A=errors[2],
    )


def domain_structure(name):
    """Use fully periodic, orthorhombic fixtures to test the CUDA domain path."""
    if name == "aqcat25":
        atoms = fcc111("Pt", size=(5, 6, 3), a=3.92, vacuum=12, orthogonal=True)
        add_adsorbate(atoms, molecule("CO"), 1.9, "ontop", mol_index=1)
        # The vacuum gap exceeds the cutoff, including after rattling.
        atoms.pbc = True
    elif name == "omc25":
        atoms = molecule("C6H6")
        atoms.set_cell([7.5, 7.5, 4.0])
        atoms.center()
        atoms.pbc = True
        atoms = atoms.repeat([2, 2, 3])
    elif name == "mptrj-salex":
        atoms = bulk("NaCl", "rocksalt", a=5.63, cubic=True).repeat(3)
    else:
        atoms = bulk("Si", "diamond", a=5.435, cubic=True).repeat(3)
    atoms.rattle(0.012, seed=77)
    return atoms


def validate_domains(name, path, phase_width):
    from alphanet.infer.domains import DomainCalculator, DomainSettings

    atoms = domain_structure(name)
    ref = evaluate(
        atoms,
        AlphaNetCalculator(
            path,
            device="cuda",
            phase_width=phase_width,
            precision="32",
            reuse_neighbors=False,
            use_cuda_graph=False,
            use_fused_ops=False,
        ),
    )
    cases = [
        dict(preset="fp32", block=64),
        dict(preset="fast", block=64, lattice="bcc"),
        dict(preset="balanced", block=128),
        dict(preset="refined", block=64, lattice="bcc"),
        dict(preset="fp32", block=128, vram_gib=3.0),
        dict(preset="fp32", block=64, window=2, replay=True, lattice="bcc", grid=(2, 2, 2)),
    ]
    checks = []
    for options in cases:
        if phase_width and options["preset"] == "refined":
            continue
        calc = DomainCalculator(path, settings=DomainSettings(**options), phase_width=phase_width)
        errors = compare(atoms, ref, evaluate(atoms, calc), [1e-5, 1e-4, 1e-5])
        checks.append(dict(settings=options, **errors))
        del calc
    return dict(formula=atoms.get_chemical_formula(), comparison_to_native_fp32=checks)


def validate(name, args):
    path = download_model(name, args.directory) if args.download else local_model(name, args.directory)
    model, cfg = load_model(path, phase_width=args.phase_width)
    if not cfg.cinf or not cfg.smooth_cutoff or cfg.smooth_angle or cfg.apply_zbl:
        raise ValueError(f"Unexpected cutoff, phase or short-range settings in {path}")
    for key in ("moment_strength", "moment_l3", "moment_l4"):
        if getattr(cfg, key) != 0.02 or getattr(model.model, key) != 0.02:
            raise ValueError(f"Unexpected {key} setting in {path}")
    if len(model.state_dict()) != 176 or sum(p.numel() for p in model.parameters()) != 4836615:
        raise ValueError(f"Unexpected model size in {path}")
    del model
    a = structure(name)
    cpu = AlphaNetCalculator(
        path,
        precision="64",
        phase_width=cfg.phase_width,
        reuse_neighbors=False,
        use_cuda_graph=False,
        use_fused_ops=False,
        sticky_stress=False,
    )
    ref = evaluate(a, cpu)
    out = dict(
        sha256=_digest(path),
        published=MODELS[name]["sha256"] is not None,
        moments=[cfg.moment_strength, cfg.moment_l3, cfg.moment_l4],
        cinf=cfg.cinf,
        normalized_fte=cfg.normalized_fte,
        phase_width=cfg.phase_width,
        formula=a.get_chemical_formula(),
        energy_eV=ref[0],
        max_force_eV_per_A=float(np.abs(ref[1]).max()),
    )
    out["torch_fp32_vs_fp64"] = compare(
        a,
        ref,
        evaluate(
            a, AlphaNetCalculator(path, device=args.device, precision="32", phase_width=cfg.phase_width)
        ),
        [2e-5, 2e-4, 2e-5],
    )
    if args.mechanics:
        out["mechanics"] = validate_mechanics(a, cpu, ref)
    if args.jax:
        from alphanet.infer.jax_calc import AlphaNetCalculator as JaxCalculator

        out["jax_vs_torch_fp64"] = compare(
            a,
            ref,
            evaluate(a, JaxCalculator(path, device="cpu", precision="64", phase_width=cfg.phase_width)),
            [1e-8, 1e-7, 1e-8],
        )
    if args.domains:
        out["domains"] = validate_domains(name, path, cfg.phase_width)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("weights"))
    p.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    p.add_argument(
        "--download",
        action="store_true",
        help="Fetch published files only. AQCat25 is CC BY-NC-SA 4.0.",
    )
    p.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--mechanics",
        action="store_true",
        help="Check symmetries, supercell replication, forces and stress by finite differences",
    )
    p.add_argument("--jax", action="store_true", help="Also compare JAX, set JAX_ENABLE_X64=1")
    p.add_argument(
        "--domains",
        action="store_true",
        help="Compare CUDA domain settings on periodic cells. Requires --device cuda",
    )
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if same_input(args.output, *(args.directory / info["filename"] for info in MODELS.values())):
        p.error("Use a report path different from the local checkpoints")
    if args.domains and args.device != "cuda":
        p.error("--domains requires --device cuda")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA is unavailable")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if "aqcat25" in args.models:
        print("AQCat25 is licensed for noncommercial use under CC BY-NC-SA 4.0.")
    rows = {}
    for name in args.models:
        rows[name] = validate(name, args)
        print(name, rows[name], flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                dict(
                    release=RELEASE if all(row["published"] for row in rows.values()) else None,
                    device=args.device,
                    models=rows,
                ),
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
