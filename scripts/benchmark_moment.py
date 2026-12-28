"""Measure the incremental cost of the optional shell moments in LAMMPS.

Run in a checkout with the CUDA domain dependencies and local inference weights.
The two NVE trajectories start from the same state. Each uses one fixed
potential for its entire trajectory. This is a timing check. Selecting a
coefficient for a material requires physical validation.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ase.build import bulk, fcc111
from ase.data import atomic_masses
from matscipy.neighbours import neighbour_list

from alphanet._files import same_input
from alphanet.infer.domains import DomainPotential, DomainSettings
from alphanet.models.moment import torch_moment
from alphanet.pretrained import local_model


def structures(case):
    if case == "si":
        a = bulk("Si", "diamond", a=5.435, cubic=True).repeat(10)
        a.rattle(0.02, seed=4)
        a.wrap()
        return a, "omat24", 100.0
    from ase import Atoms

    slab = fcc111("Pt", size=(24, 24, 5), a=3.94, orthogonal=True, vacuum=12.0)
    sites = slab.positions[slab.get_tags() == 1].reshape(24, 24, 3)[::2, ::2].reshape(-1, 3)
    assert len(sites) == 144
    for point in sites:
        slab += Atoms("CO", positions=point + np.array([[0.0, 0.0, 1.90], [0.0, 0.0, 3.05]]))
    slab.pbc = True
    slab.rattle(0.008, seed=4)
    slab.wrap()
    return slab, "aqcat25", 300.0


def reference(atoms, strength, cutoff, orders=(2,)):
    i, j, d = neighbour_list("ijD", atoms=atoms, cutoff=cutoff)
    v = torch.tensor(d, dtype=torch.double, requires_grad=True)
    receivers = torch.tensor(i, dtype=torch.long)
    senders = torch.tensor(j, dtype=torch.long)
    cfg = SimpleNamespace(
        cutoff=cutoff,
        moment_strength=strength if 2 in orders else 0.0,
        moment_l3=strength if 3 in orders else 0.0,
        moment_l4=strength if 4 in orders else 0.0,
    )
    term = torch_moment(cfg, v, v.norm(dim=1), receivers, len(atoms))
    (g,) = torch.autograd.grad(term.sum(), v)
    f = v.new_zeros((len(atoms), 3)).index_add_(0, receivers, g).index_add_(0, senders, -g)
    return float(term.detach().sum()), f.numpy()


def initialize(lmp, potential, a, temp):
    n = len(a)
    species, types = np.unique(a.numbers, return_inverse=True)
    x, y, z = a.cell.lengths()
    lmp.commands_string(f"""
units metal
atom_style atomic
boundary p p p
atom_modify map array sort 100 5.0
region cell block 0 {x} 0 {y} 0 {z} units box
create_box {len(species)} cell
""")
    for i, k in enumerate(species):
        lmp.command(f"mass {i + 1} {atomic_masses[k]}")
    ids = list(range(1, n + 1))
    positions = np.remainder(a.positions, a.cell.lengths())
    lmp.create_atoms(n, ids, (types + 1).tolist(), positions.ravel().tolist())
    if lmp.get_natoms() != n:
        raise RuntimeError("Unexpected atom count")
    handle = potential.install_lammps(lmp, species.tolist())
    lmp.commands_string(f"""
timestep 0.0005
fix integrate all nve
velocity all create {temp} 472613 loop all mom yes rot no dist gaussian
thermo_style custom step pe ke etotal temp pxx pyy pzz
thermo 1
run 0 post no
""")
    handle.check()
    tags = lmp.numpy.extract_atom("id")[:n]
    order = np.argsort(tags)
    force = lmp.numpy.extract_atom("f")[:n][order].copy()
    velocity = lmp.numpy.extract_atom("v")[:n][order].copy()
    return handle, float(lmp.get_thermo("pe")), force, velocity


def integrate(lmp, handle, steps):
    calls = handle.calls
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    lmp.command(f"run {steps} pre no post no")
    handle.check()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - start) / 1.0e6
    if handle.calls - calls != steps:
        raise RuntimeError("Unexpected force callback count")
    return elapsed / steps, torch.cuda.max_memory_allocated() / 2**20


def benchmark(args):
    import lammps
    from mpi4py import MPI

    if MPI.COMM_WORLD.size != 1 or not torch.cuda.is_available():
        raise RuntimeError("Use a single MPI rank on one CUDA GPU")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    atoms, name, temp = structures(args.case)
    path = Path(local_model(name, args.directory))
    if same_input(args.output, path):
        raise ValueError("Choose a separate output file")
    systems = []
    try:
        states = []
        for strength in (0.0, args.strength):
            p = DomainPotential(path, settings=DomainSettings(preset="fast", block=8192))
            if not p.config.cinf or (
                p.config.moment_strength,
                p.config.moment_l3,
                p.config.moment_l4,
            ) != (0.02, 0.02, 0.02):
                raise ValueError("Use the C∞ weights with all three moments enabled")
            # Each independent evaluator sees only one coefficient. No
            # checkpoint is modified. All other weights remain identical.
            p.model.moment_strength = strength if 2 in args.orders else 0.0
            p.model.moment_l3 = strength if 3 in args.orders else 0.0
            p.model.moment_l4 = strength if 4 in args.orders else 0.0
            lmp = lammps.lammps(cmdargs=["-log", "none", "-screen", "none"], comm=MPI.COMM_WORLD)
            systems.append(lmp)
            states.append(initialize(lmp, p, atoms, temp))
        a, b = states
        np.testing.assert_array_equal(a[3], b[3])
        e, f = reference(atoms, args.strength, p.config.cutoff, args.orders)
        residual = abs(b[1] - a[1] - e) / len(atoms)
        error = float(np.max(abs(b[2] - a[2] - f)))
        if not residual < 1.0e-5 or not error < 2.0e-4 or e <= 0:
            raise ArithmeticError((residual, error, e))
        print("Initial energy and force differences verified", residual, error, flush=True)
        for k in (0, 1):
            integrate(systems[k], states[k][0], args.warmup)
        rows = []
        for rep in range(args.rounds):
            order = (0, 1, 1, 0) if rep % 2 == 0 else (1, 0, 0, 1)
            row = []
            for k in order:
                ms, memory = integrate(systems[k], states[k][0], args.steps)
                row.append(dict(enabled=bool(k), ms=ms, peak_MiB=memory))
            rows.append(row)
        expected = args.warmup + 2 * args.rounds * args.steps
        for lmp in systems:
            if int(lmp.get_thermo("step")) != expected or not np.isfinite(lmp.get_thermo("etotal")):
                raise ArithmeticError("Unexpected final state")
        times = np.array(
            [[np.mean([r["ms"] for r in row if r["enabled"] == k]) for k in (0, 1)] for row in rows]
        )
        peak = [max(r["peak_MiB"] for row in rows for r in row if r["enabled"] == k) for k in (0, 1)]
        changes = 100.0 * (times[:, 1] / times[:, 0] - 1.0)
        return dict(
            formula=atoms.get_chemical_formula(),
            atoms=len(atoms),
            temperature_K=temp,
            steps_per_trajectory=expected,
            steps_per_block=args.steps,
            warmup=args.warmup,
            dt_fs=0.5,
            orders=sorted(set(args.orders)),
            strength_eV_A2=args.strength,
            model=name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            initial_max_force_error_eV_A=error,
            initial_energy_error_eV_atom=residual,
            initial_delta_energy_eV=e,
            initial_max_force_change_eV_A=float(abs(f).max()),
            lammps=systems[0].version(),
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            median_step_ms=np.median(times, axis=0).tolist(),
            peak_MiB=peak,
            paired_change_pct=float(np.median(changes)),
            paired_p10_p90_pct=np.quantile(changes, [0.1, 0.9]).tolist(),
            rounds=rows,
        )
    finally:
        for lmp in reversed(systems):
            lmp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["si", "co-pt"], required=True)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--strength", type=float, default=0.02, help="Common test coefficient in eV/Å²")
    parser.add_argument(
        "--orders",
        type=int,
        nargs="+",
        choices=[2, 3, 4],
        default=[2, 3, 4],
        help="One or more shell moments with the same timing coefficient",
    )
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not np.isfinite(args.strength)
        or args.strength <= 0.0
        or min(args.steps, args.warmup, args.rounds) < 1
    ):
        parser.error("Use a positive finite strength and positive step counts")
    report = benchmark(args)
    print({k: v for k, v in report.items() if k != "rounds"})
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
