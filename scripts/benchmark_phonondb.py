"""Local PhononDB-PBE 103 evaluation at 300 K. See docs/phonons.md.

Read the official structures and no-NAC targets from disk. Each material
runs independently. A partial run is labeled as such. The force workflow
uses native FP64 and the cell and displacement conventions of this release.
"""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.io import read
from ase.optimize import FIRE
from moyopy import Cell, MoyoDataset
from phono3py import Phono3py
from phono3py.phonon.grid import get_ir_grid_points, get_qpoints_from_bz_grid_points
from phonopy.structure.atoms import PhonopyAtoms

from alphanet.infer.calc import AlphaNetCalculator
from alphanet.infer.phonons import THZ, TorchBlochPhonons

STRUCTURES = "8a7340c66233430211c51de23bffcbc490f21de47414f8ce06613553134fcc3a"
TARGETS = "d11d53243fd1586ce5d8bd68f073f94b04d719edb10c3d3f67591f919f86aa2f"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_record(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def group(a):
    cell = Cell(a.cell.array.tolist(), a.get_scaled_positions().tolist(), a.numbers.tolist())
    return int(MoyoDataset(cell, symprec=1.0e-5).number)


def relax(a, calc):
    a.calc = calc
    calc.reset()
    start = group(a)
    a.set_constraint(FixSymmetry(a, symprec=0.01))
    cell = FrechetCellFilter(a, mask=[1, 1, 1, 0, 0, 0])
    opt = FIRE(cell, logfile=None)
    if not opt.run(fmax=1.0e-4, steps=300):
        raise RuntimeError(f"Relaxation failed for {a.info['material_id']}")
    final = group(a)
    a.set_constraint()
    return dict(
        initial_spg=start,
        final_spg=final,
        relaxation_steps=int(opt.nsteps),
        volume_A3=a.get_volume(),
        cell=a.cell.array.tolist(),
        positions=a.positions.tolist(),
    )


def phonons(a, distance):
    cell = PhonopyAtoms(symbols=a.get_chemical_symbols(), cell=a.cell.array, positions=a.positions)
    p = Phono3py(
        cell,
        supercell_matrix=a.info["fc3_supercell"],
        phonon_supercell_matrix=a.info["fc2_supercell"],
        primitive_matrix="auto",
        symprec=1.0e-5,
    )
    p.mesh_numbers = np.asarray(a.info["q_point_mesh"], dtype=int)
    p.generate_displacements(distance=distance, is_plusminus="auto")
    return p


def atoms(cell):
    return Atoms(
        numbers=cell.numbers, positions=cell.positions, cell=cell.cell, pbc=True, masses=cell.masses
    )


def forces(calc, displaced, size):
    out = np.zeros((len(displaced), size, 3))
    calc.reset_neighbor_cache()
    calc.reset()
    for k, sc in enumerate(displaced):
        if sc is not None:
            a = atoms(sc)
            a.calc = calc
            out[k] = a.get_forces()
    if not np.isfinite(out).all():
        raise ArithmeticError("Nonfinite force in displacement set")
    return out


def imaginary(freq):
    # All non-translational modes use a strict test. At Gamma only
    # the three modes closest to zero have the 0.01 THz tolerance.
    if not np.isfinite(freq).all():
        raise ArithmeticError("Nonfinite frequency")
    g = freq[0, np.argsort(np.abs(freq[0]))]
    return bool((g[:3] < -0.01).any() or (g[3:] < 0).any() or (freq[1:] < 0).any())


def harmonic(p, calc, direct):
    cells = p.phonon_supercells_with_displacements
    p.phonon_forces = forces(calc, cells, len(p.phonon_supercell))
    p.produce_fc2(symmetrize_fc2=True)
    p.init_phph_interaction(symmetrize_fc3q=False)
    p.run_phonon_solver()
    freq = p.get_phonon_data()[0]
    out = dict(
        n_fc2=len(cells),
        imaginary=imaginary(freq),
        gamma_min_THz=float(freq[0].min()),
        non_gamma_min_THz=float(freq[1:].min()),
    )
    if direct is not None:
        ir, _, _ = get_ir_grid_points(p.grid)
        q = get_qpoints_from_bz_grid_points(p.grid.grg2bzg[ir], p.grid)
        unit = atoms(p.phonon_primitive)
        exact = direct.frequencies(unit, q) * (p.unit_conversion_factor / THZ)
        if len(q) < 2 or np.linalg.norm(q[0]) > 1e-10:
            raise ValueError("Expected Gamma first and at least one non-Gamma q point")
        k, band = np.unravel_index(np.argmin(exact[1:]), exact[1:].shape)
        out.update(
            primitive=dict(
                numbers=unit.numbers.tolist(),
                masses=unit.get_masses().tolist(),
                cell=unit.cell.array.tolist(),
                positions=unit.positions.tolist(),
                pbc=True,
            ),
            q_at_non_gamma_min=q[k + 1].tolist(),
            band_at_non_gamma_min=int(band),
            direct_imaginary=imaginary(exact),
            direct_gamma_min_THz=float(exact[0].min()),
            direct_non_gamma_min_THz=float(exact[1:].min()),
            n_ir_q=len(q),
        )
    return out


def score(kappa, modes, weights, q, target):
    # MS-SMM19 modes already contain the grid multiplicities.
    ref = np.asarray(target["mode_kappa_tot_avg"])
    if not np.array_equal(weights, np.asarray(target["weights"])) or ref.shape != modes.shape:
        raise ValueError("Incompatible mode weights or shapes")
    delta = q - np.asarray(target["q_points"])
    if not np.isfinite(delta).all() or np.max(np.abs(delta - np.rint(delta))) > 1.0e-8:
        raise ValueError("Reciprocal grids differ")
    total = int(np.sum(weights))
    label = float(target["kappa_tot_avg"][0])
    if not np.isfinite(modes).all() or not np.isfinite(kappa) or kappa < 0:
        raise ArithmeticError("Invalid conductivity")
    if not np.isclose(kappa, modes.sum() / total, rtol=1.0e-3) or not np.isclose(
        label, ref.sum() / total, rtol=1.0e-3
    ):
        raise ArithmeticError("Incorrect mode sum")
    error = np.abs(modes - ref).sum() / total
    return min(2.0, 2.0 * float(error) / (kappa + label)) if kappa + label else 0.0


def transport(p, calc, target):
    cells = p.supercells_with_displacements
    p.forces = forces(calc, cells, len(p.supercell))
    p.produce_fc3(symmetrize_fc3r=True)
    p.init_phph_interaction(symmetrize_fc3q=False)
    p.run_thermal_conductivity(
        temperatures=[300.0], transport_type="MS-SMM19", boundary_mfp=1.0e6, is_isotope=True
    )
    k = p.thermal_conductivity
    data = k.get_extra_kappa_output()
    kappa = float(np.mean(data["kappa_TOT_RTA"][0][0, :3]))
    part = np.asarray(data["mode_kappa_P_RTA"][0])
    coh = np.asarray(data["mode_kappa_C"][0])
    cv = np.asarray(k.mode_heat_capacities)
    ci, cj = cv[..., :, None, None], cv[..., None, :, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        split = 2.0 * np.sum(coh * ci / (ci + cj), axis=2)
    split[np.isnan(split)] = 0.0
    modes = (part + split)[..., :3].mean(axis=-1)
    srme = score(kappa, modes, np.asarray(k.grid_weights), np.asarray(k.qpoints), target)
    return dict(n_fc3=sum(x is not None for x in cells), kappa_W_mK=kappa, srme=srme)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--structures", required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="Official no-NAC reference for transport")
    parser.add_argument("--output", required=True, type=Path, help="Directory for records and summary")
    parser.add_argument("--id", action="append", help="One material ID, repeat for a subset")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Device for displaced cells"
    )
    parser.add_argument("--harmonic-only", action="store_true")
    parser.add_argument(
        "--direct", action="store_true", help="Also calculate an independent harmonic response"
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, help="Wave vectors per direct harmonic graph"
    )
    parser.add_argument(
        "--distance", type=float, default=0.03, help="Displacement in Å for an FC2 sensitivity check"
    )
    args = parser.parse_args()
    if digest(args.structures) != STRUCTURES:
        parser.error("Use the exact PhononDB-PBE 103 structure file in docs/phonons.md")
    if not (0 < args.distance < 1):
        parser.error("Use a positive displacement below 1 Å")
    if not args.harmonic_only:
        if args.distance != 0.03:
            parser.error("Use --harmonic-only for other displacement amplitudes")
        if not args.reference or digest(args.reference) != TARGETS:
            parser.error("Supply the matching no-NAC reference in docs/phonons.md")
        with gzip.open(args.reference, "rt", encoding="utf-8") as f:
            targets = {d["material_id"]: d for d in json.load(f)}
    materials = {a.info["material_id"]: a for a in read(args.structures, ":")}
    ids = args.id or sorted(materials)
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= materials.keys():
        parser.error("Use unique material IDs from the input file")
    args.output.mkdir(exist_ok=True, parents=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)

    def calculator(device):
        return AlphaNetCalculator(
            args.model,
            precision="64",
            device=device,
            use_fused_ops=False,
            use_cuda_graph=False,
            sticky_stress=False,
            reuse_neighbors=False,
        )

    cpu = calculator("cpu")
    cpu.model.requires_grad_(False)
    if not cpu.config.cinf:
        parser.error("Use a C∞ checkpoint")
    calc = calculator(args.device) if args.device != "cpu" else cpu
    calc.model.requires_grad_(False)
    direct = (
        TorchBlochPhonons(args.model, device=args.device, batch_size=args.batch_size)
        if args.direct
        else None
    )
    recipe = dict(
        checkpoint_sha256=digest(args.model),
        distance_A=args.distance,
        direct=args.direct,
        harmonic_only=args.harmonic_only,
        device=args.device,
    )
    records = []
    for key in ids:
        path = args.output / (key + ".json")
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("recipe") != recipe or record.get("material_id") != key:
                raise ValueError(f"Incompatible record in {path}. Use a new directory.")
        else:
            a = materials[key].copy()
            print(f"Relaxing {key} ({a.info['name']})", flush=True)
            record = dict(material_id=key, name=a.info["name"], recipe=recipe, **relax(a, cpu))
            p = phonons(a, args.distance)
            record.update(harmonic(p, calc, direct))
            broken = record["initial_spg"] != record["final_spg"]
            record.update(broken_symmetry=broken)
            if not args.harmonic_only:
                ref = targets[key]
                if ref["temperatures"] != [300] or ref["init_spg_num"] != record["initial_spg"]:
                    raise ValueError(f"Unexpected reference for {key}")
                record.update(reference_W_mK=ref["kappa_tot_avg"][0])
                if broken or record["imaginary"]:
                    record.update(n_fc3=0, kappa_W_mK=None, srme=2.0)
                else:
                    record.update(transport(p, calc, ref))
            write_record(path, record)
        print(key, record["name"], record["non_gamma_min_THz"], record.get("srme"), flush=True)
        records.append(record)
    summary = dict(
        recipe=recipe,
        n=len(ids),
        complete=len(ids) == len(materials) == 103,
        imaginary=[r["material_id"] for r in records if r["imaginary"]],
        broken_symmetry=[r["material_id"] for r in records if r["broken_symmetry"]],
    )
    if args.direct:
        summary["direct_imaginary"] = [r["material_id"] for r in records if r["direct_imaginary"]]
    if not args.harmonic_only:
        summary["mean_srme"] = float(np.mean([r["srme"] for r in records]))
    print(json.dumps(summary, indent=2))
    write_record(args.output / ("summary.json" if summary["complete"] else "subset.json"), summary)


if __name__ == "__main__":
    main()
