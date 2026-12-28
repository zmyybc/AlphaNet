"""Benchmark the ML-IAP edge wrapper only, on fixed periodic neighbor graphs."""

import argparse
import gc
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch
import triton
from ase.build import bulk

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark_ops import check_report, make_graph, make_model

from alphanet.infer.fast_mliap import configure
from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def build(name, copies, seed):
    a = {"Si": ("diamond", 5.435), "NaCl": ("rocksalt", 5.64), "Cu": ("fcc", 3.61)}
    atoms = bulk(name, *a[name], cubic=True).repeat(copies)
    atoms.rattle(0.02, seed=seed)
    g = make_graph([atoms], compute_stress=False)
    return dict(
        positions=g.pos.detach(),
        node_attrs=g.z,
        edge_index=g.edge_index,
        vectors=g.edge_vec.detach().contiguous().requires_grad_(True),
        natoms=g.natoms.repeat(2),
    ), atoms.get_volume()


def wrapper(mode, phase_width=None, *, device="cuda"):
    model, _ = make_model(
        dtype="64" if mode == "native64" else "32", phase_width=phase_width, device=device
    )
    w = AlphaNetEdgeForcesWrapper(model.model).eval().to(device)
    if mode in ("native", "native64"):
        return w
    if mode == "frozen":
        return w.requires_grad_(False)
    name, _, tile = mode.partition(":")
    return configure(w, name, int(tile or 0))


def outputs(data, volume, result):
    e, atom, pairs = (x.detach().cpu().double() for x in result)
    j, i = data["edge_index"].cpu()
    # For r_ij = r_j - r_i. Sign convention does not affect error norms.
    forces = torch.zeros(len(atom), 3, dtype=torch.float64)
    forces.index_add_(0, i, pairs)
    forces.index_add_(0, j, -pairs)
    strain = data["vectors"].detach().cpu().double().T @ pairs / volume
    return dict(
        e_per_atom=e / len(atom),
        site_energy=atom,
        pair=pairs,
        force=forces,
        strain_deriv_per_vol=strain,
    )


def measure(mode, data, volume, warm, steps, ref):
    # Optional separate precision sensitivity study. This affects only the
    # benchmark process, not the ML-IAP plugin. Fold weights at full precision.
    w = wrapper(mode.removesuffix("+tf32"))
    torch.backends.cuda.matmul.allow_tf32 = mode.endswith("+tf32")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for _ in range(warm):
        w(data)
    torch.cuda.synchronize()
    warm_ms = (time.perf_counter() - t_start) * 1000
    warm_peak = torch.cuda.max_memory_allocated() / 2**20
    torch.cuda.reset_peak_memory_stats()
    samples = []
    for _ in range(steps):
        t0 = time.perf_counter()
        result = w(data)
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - t0))
        if len(samples) != steps:
            del result
    peak = torch.cuda.max_memory_allocated() / 2**20
    vals = outputs(data, volume, result)
    if ref is None:
        ref = vals
    err = {key: (x - ref[key]).abs().max().item() for key, x in vals.items()}
    rmse = (vals["force"] - ref["force"]).square().mean().sqrt().item()
    record = dict(
        mode=mode,
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
        warmup_total_ms=warm_ms,
        warmup_peak_MiB=warm_peak,
        reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        median_ms=float(np.median(samples)),
        samples_ms=samples,
        peak_allocated_MiB=peak,
        max_abs=err,
        force_rmse=rmse,
        E_per_atom=vals["e_per_atom"].item(),
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    return ref, record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cases", nargs="+", default=["Si:6", "Si:8", "NaCl:6"])
    p.add_argument("--modes", nargs="+", default=["native", "frozen", "partial", "fused", "folded"])
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=9)
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--output", type=pathlib.Path, required=True)
    args = p.parse_args()
    check_report(p, args.output)
    if args.warmup < 1 or args.iterations < 1:
        p.error("warmup and iterations must be positive")
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    meta = dict(
        commit=subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        torch=torch.__version__,
        triton=triton.__version__,
        gpu=torch.cuda.get_device_name(),
        dtype="float32",
        seed=args.seed,
        warmup=args.warmup,
        reference=args.modes[0],
        scope="AlphaNetEdgeForcesWrapper only",
        rows=[],
    )
    for case in args.cases:
        name, repeat = case.split(":")
        data, volume = build(name, int(repeat), args.seed)
        ref = None
        for mode in args.modes:
            gc.collect()
            torch.cuda.empty_cache()
            ref, row = measure(mode, data, volume, args.warmup, args.iterations, ref)
            row.update(case=case, atoms=len(data["node_attrs"]), edges=len(data["vectors"]))
            meta["rows"].append(row)
            args.output.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            print(
                case,
                mode,
                row["atoms"],
                row["edges"],
                "ms %.3f MiB %.1f Fmax %.3g Frms %.3g"
                % (
                    row["median_ms"],
                    row["peak_allocated_MiB"],
                    row["max_abs"]["force"],
                    row["force_rmse"],
                ),
                flush=True,
            )
        del data


if __name__ == "__main__":
    main()
