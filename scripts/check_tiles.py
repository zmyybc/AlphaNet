"""Validate a host engine against the original FP32 AlphaNet edge wrapper.

python scripts/check_tiles.py --engine _accelerated.layer_tiles:LayerEngine --block 21 --output check.json
python scripts/check_tiles.py --engine _accelerated.site_energy:ConeEngine --options '{"verbose":false}'

The candidate drives velocity Verlet. Native gradients on exactly the same
coordinates are compared before integration and after each step. These are
cold-inclusive validation timings, not steady-state MD throughput.
"""

import argparse
import importlib
import json
import pathlib
import time

import numpy as np
import torch
from ase import units
from ase.build import bulk
from bench_mliap_edges import outputs, wrapper
from benchmark_ops import check_report
from matscipy.neighbours import neighbour_list

CASES = {
    "Si": ("Si", "diamond", 5.435, 2),
    "Cu": ("Cu", "fcc", 3.61, 3),
    "NaCl": ("NaCl", "rocksalt", 5.64, 2),
    "cutoff": ("Si", "diamond", 5.0, 3),
}
LIMITS = dict(dE_atom=1.0e-5, dSite_max=1.0e-4, dPair_max=1.0e-4, dF_max=1.0e-4, dP_bar=0.5)


def engine_class(spec):
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("Expected --engine module:Class")
    return getattr(importlib.import_module("alphanet.infer." + module), name)


def initial(name, rng, seed):
    chemical, crystal, lattice, repeats = CASES[name]
    atoms = bulk(chemical, crystal, lattice, cubic=True).repeat(repeats)
    mass = atoms.get_masses()[:, None]
    vel = rng.normal(size=(len(atoms), 3)) * np.sqrt(units.kB * 100.0 / mass)
    tracked = None
    if name == "cutoff":
        # One designated bond crosses 5 A on the first drift. The rattled
        # remaining sites give unequal degrees, including changes elsewhere.
        tracked = int(np.argmin(np.linalg.norm(atoms.positions - [5.0, 0.0, 0.0], axis=1)))
    atoms.rattle(0.02, seed=seed)
    if tracked is not None:
        atoms.positions[tracked] = atoms.positions[0] + [4.999, 0.0, 0.0]
        vel[[0, tracked]] = [[-0.06, 0.0, 0.0], [0.06, 0.0, 0.0]]
    atoms.wrap()
    vel -= (mass * vel).sum(axis=0) / mass.sum()
    return atoms, mass, vel, tracked


def timed(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000.0
    return result, dict(ms=ms, extra_allocated_MiB=(torch.cuda.max_memory_allocated() - before) / 2**20)


def evaluate(atoms, native, model, engine, rng, shuffle, tracked):
    n = len(atoms)
    volume = atoms.get_volume()
    i, j, dr = neighbour_list("ijD", atoms, float(native.cutoff))
    edges = np.stack((j, i)).astype(np.int32)
    degree = np.bincount(i, minlength=n)
    m = len(i)

    # Native uses the original numbering, complete graph, and its own
    # autograd graph. Include H2D and D2H in both force-call measurements.
    def reference():
        data = dict(
            positions=torch.tensor(atoms.positions, device="cuda", dtype=torch.float32),
            node_attrs=torch.tensor(atoms.numbers, device="cuda", dtype=torch.long),
            edge_index=torch.tensor(edges, device="cuda", dtype=torch.long),
            vectors=torch.tensor(dr, device="cuda", dtype=torch.float32),
            natoms=(n, n),
        )
        return outputs(data, volume, native(data))

    ref, ref_time = timed(reference)
    # permutation maps candidate indices to original indices. Edge vectors
    # retain their periodic image, including duplicate (i,j) image pairs.
    order = rng.permutation(n) if shuffle else np.arange(n)
    edge_order = rng.permutation(m) if shuffle else np.arange(m)
    z = np.ascontiguousarray(atoms.numbers[order], dtype=np.int64)
    ij = np.ascontiguousarray(np.argsort(order)[edges[:, edge_order]], dtype=np.int32)
    r = np.ascontiguousarray(dr[edge_order], dtype=np.float64)
    (energy, grad), test_time = timed(lambda: engine(model, z, ij, r))
    energy, grad = np.asarray(energy, dtype=np.float64), np.asarray(grad, dtype=np.float64)
    if energy.shape != (n,) or grad.shape != (m, 3):
        raise ValueError(f"Expected shapes {(n,)} and {(m, 3)}, got {energy.shape} and {grad.shape}")
    site = np.empty_like(energy)
    pair = np.empty_like(grad)
    site[order], pair[edge_order] = energy, grad
    # Independent double-precision accumulation, equivalent to ML-IAP.
    force = np.zeros((n, 3))
    np.add.at(force, i, pair)
    np.add.at(force, j, -pair)
    virial = -dr.T @ pair
    ref_virial = -volume * ref["strain_deriv_per_vol"].numpy()
    df = force - ref["force"].numpy()
    dv = float(np.abs(virial - ref_virial).max())
    err = dict(
        dE_atom=abs(float(site.mean()) - ref["e_per_atom"].item()),
        dSite_max=float(np.abs(site - ref["site_energy"].numpy().reshape(n)).max()),
        dPair_max=float(np.abs(pair - ref["pair"].numpy()).max()),
        dF_max=float(np.abs(df).max()),
        dF_rms=float(np.sqrt(np.mean(df * df))),
        dVirial_eV=dv,
        dP_bar=dv * 1.6021765e6 / volume,
    )
    if not np.isfinite(list(err.values())).all():
        raise FloatingPointError(f"Nonfinite comparison: {err}")
    row = dict(
        atoms=n,
        pairs=m,
        min_degree=int(degree.min()),
        max_degree=int(degree.max()),
        shuffled=shuffle,
        candidate=test_time,
        native=ref_time,
        errors=err,
        failed=[k for k, limit in LIMITS.items() if err[k] > limit],
        energy_eV_atom=float(site.mean()),
        native_energy_eV_atom=ref["e_per_atom"].item(),
        force_rms_eV_A=float(np.sqrt(np.mean(force * force))),
        net_force_eV_A=force.sum(axis=0).tolist(),
        virial_eV=virial.tolist(),
    )
    if tracked is not None:
        row["tracked_inside"] = bool(np.any((i == 0) & (j == tracked)))
        row["tracked_distance_A"] = float(atoms.get_distance(0, tracked, mic=True))
    return row, force


def run_case(name, args, cls, engine, native, model):
    rng = np.random.default_rng(args.seed + list(CASES).index(name))
    atoms, mass, velocity, tracked = initial(name, rng, args.seed)
    dt = 0.5 * units.fs
    rows = []
    block = args.block
    if name == "Si" and (len(atoms) - 1) % block:
        # Exercise a singleton tail even if production block > test size.
        block = max(k for k in range(1, min(block, len(atoms) - 1) + 1) if (len(atoms) - 1) % k == 0)
        engine = cls(block=block, **args.options)
    force = np.zeros_like(velocity)
    for step in range(args.steps + 1):
        if step:
            velocity += 0.5 * dt * force / mass
            atoms.positions += dt * velocity
            atoms.wrap()
        row, force = evaluate(atoms, native, model, engine, rng, name != "Si" or step > 0, tracked)
        if step:
            velocity += 0.5 * dt * force / mass
        kinetic = float(0.5 * np.sum(mass * velocity**2) / len(atoms))
        total = row["energy_eV_atom"] + kinetic
        row.update(
            case=name,
            step=step,
            block=block,
            tail=(len(atoms) - 1) % block + 1,
            kinetic_eV_atom=kinetic,
            total_eV_atom=total,
            drift_eV_atom=total - rows[0]["total_eV_atom"] if step else 0.0,
        )
        if tracked is not None:
            if step == 0 and (not row["tracked_inside"] or row["min_degree"] == row["max_degree"]):
                row["failed"].append("cutoff_initial")
            if step == 1 and row["tracked_inside"]:
                row["failed"].append("cutoff_crossing")
        print(json.dumps(row, allow_nan=False), flush=True)
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", default="_accelerated.layer_tiles:LayerEngine")
    p.add_argument("--block", type=int, default=21)
    p.add_argument("--options", type=json.loads, default={})
    p.add_argument("--mode", default="fp3+gate+rank+jac+lut+tune+seg+pack+joint")
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--output", type=pathlib.Path)
    args = p.parse_args()
    check_report(p, args.output)
    if args.block < 1 or args.steps < 1:
        p.error("Positive block and at least one NVE step required")
    if not isinstance(args.options, dict) or "block" in args.options:
        p.error("Use a JSON object for --options and specify block separately via --block")
    cls = engine_class(args.engine)
    engine = cls(block=args.block, **args.options)
    native = wrapper("native")
    model = wrapper(args.mode)
    if float(model.cutoff) != float(native.cutoff):
        raise ValueError("Candidate and native cutoff differ")
    rows = []
    report = dict(
        engine=args.engine,
        options=args.options,
        mode=args.mode,
        block=args.block,
        steps=args.steps,
        seed=args.seed,
        cases=args.cases,
        dt_fs=0.5,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        limits=LIMITS,
        rows=rows,
        complete=False,
    )
    for name in args.cases:
        rows.extend(run_case(name, args, cls, engine, native, model))
        report["max_errors"] = {k: max(r["errors"][k] for r in rows) for k in rows[0]["errors"]}
        report["total_ms"] = {k: sum(r[k]["ms"] for r in rows) for k in ("native", "candidate")}
        report["complete"] = len(rows) == len(args.cases) * (args.steps + 1)
        report["passed"] = report["complete"] and all(not r["failed"] for r in rows)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp = args.output.with_suffix(args.output.suffix + ".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.output)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, allow_nan=False), flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
