"""Same-dtype AlphaNet benchmarks, including force/stress and optimizer updates."""

import argparse
import gc
import hashlib
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from ase.build import bulk

ROOT = pathlib.Path(
    os.environ.get("ALPHANET_BENCH_ROOT", pathlib.Path(__file__).resolve().parents[1])
).resolve()
sys.path.insert(0, str(ROOT))
from alphanet._files import same_input
from alphanet.config import AlphaConfig
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.models.graph import build_neighbor_topology, graph_from_neighbor_topology
from alphanet.models.model import AlphaNetWrapper


def precision(dtype):
    torch.set_default_dtype(torch.float64 if dtype == "64" else torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)


def _configured_path():
    from alphanet.pretrained import MODELS

    return pathlib.Path(
        os.environ.get("ALPHANET_CHECKPOINT", ROOT / "weights" / MODELS["omat24"]["filename"])
    )


def check_report(parser, output, *inputs):
    if same_input(output, _configured_path(), *inputs):
        parser.error("Choose a report path different from every input file")


def checkpoint_path():
    path = _configured_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Set ALPHANET_CHECKPOINT to a compatible local model."
        )
    return path


def checkpoint_digest():
    return hashlib.sha256(checkpoint_path().read_bytes()).hexdigest()


def make_model(dtype="32", fused=False, device="cuda", angle=None, cutoff=None, phase_width=None):
    from alphanet.checkpoints import load_model

    precision(dtype)
    torch.manual_seed(0)
    if angle is None and cutoff is None:
        model, config = load_model(
            checkpoint_path(), device=device, precision=dtype, phase_width=phase_width
        )
    else:
        # Create a synthetic operator fixture for alternate feature dimensions.
        # Draw device-specific parameters on the target generator for seed reproducibility.
        config = AlphaConfig(
            dtype=dtype,
            hidden_channels=176,
            num_layers=4,
            num_radial=8,
            compute_forces=True,
            compute_stress=True,
            zbl=True,
            has_dropout_flag=False,
            smooth_angle=bool(angle),
            phase_width=0.0 if phase_width is None else phase_width,
            smooth_cutoff=bool(cutoff),
        )
        model = AlphaNetWrapper(config, init_device=device).to(
            device=device, dtype=torch.get_default_dtype()
        )
    model.model.use_fused_ops = fused
    for layer in model.model.message_layers:
        layer.use_fused_ops = fused
    # Import side effects must not change the precision used by either backend.
    precision(dtype)
    return model, config


def make_atoms(repeat=2, batch=1):
    atoms = bulk("Si", "diamond", 5.435, cubic=True).repeat(repeat)
    atoms.rattle(0.02, seed=4)
    return [atoms.copy() for _ in range(batch)]


def make_graph(atoms, dtype="32", device="cuda", topology=None, static=False, compute_stress=True):
    typ = torch.float64 if dtype == "64" else torch.float32
    pos = torch.tensor(
        np.concatenate([a.get_positions(wrap=True) for a in atoms]),
        dtype=typ,
        device=device,
        requires_grad=True,
    )
    z = torch.tensor(np.concatenate([a.numbers for a in atoms]), dtype=torch.long, device=device)
    n = torch.tensor([len(a) for a in atoms], dtype=torch.long, device=device)
    batch = torch.repeat_interleave(torch.arange(len(n), device=device), n)
    cell = torch.tensor(np.stack([np.asarray(a.cell) for a in atoms]), dtype=typ, device=device)
    if topology is None:
        topology = build_neighbor_topology(
            pos, n, cell, 5.0, skin=0.5 if static else 0.0, numbers=z, precision=typ
        )
    return graph_from_neighbor_topology(
        pos,
        z,
        n,
        batch,
        topology,
        cell=cell,
        dtype=typ,
        compute_stress=compute_stress,
        static_shapes=static,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["train", "infer", "ase"], default="train")
    p.add_argument("--backend", choices=["native", "fused"], default="native")
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--dtype", choices=["32", "64"], default="32")
    p.add_argument("--smooth-angle", action="store_true")
    p.add_argument("--smooth-cutoff", action="store_true")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--properties", choices=["e", "ef", "efs"], default="efs")
    p.add_argument(
        "--reuse-topology",
        action="store_true",
        help="Reuse fixed neighbor indices in train/infer; still rebuild differentiable geometry",
    )
    p.add_argument(
        "--topology-rebuild",
        action="store_true",
        help="Force ASE neighbor rebuilds by alternating atom displacements beyond the skin bound",
    )
    p.add_argument("--profile", action="store_true")
    p.add_argument("--output", type=pathlib.Path)
    args = p.parse_args()
    check_report(p, args.output)
    if args.iterations < 1 or args.warmup < 0 or args.repeat < 1 or args.batch < 1:
        p.error("iterations/repeat/batch must be positive; warmup must be nonnegative")
    if args.graph and args.mode != "ase":
        p.error("--graph uses the existing ASE CUDA Graph path")
    if args.graph and args.properties == "e":
        p.error("the existing ASE CUDA Graph path also computes forces; use --properties ef or efs")
    if args.topology_rebuild and args.mode != "ase":
        p.error("--topology-rebuild is an ASE benchmark")
    if args.reuse_topology and args.mode == "ase":
        p.error("ASE already reuses topology unless --topology-rebuild is set")
    if args.output and not args.output.parent.is_dir():
        p.error("output parent directory does not exist")
    compute_forces = args.properties != "e"
    compute_stress = args.properties == "efs"
    precision(args.dtype)
    model, config = make_model(
        args.dtype,
        args.backend == "fused",
        angle=args.smooth_angle or None,
        cutoff=args.smooth_cutoff or None,
    )
    synthetic = args.smooth_angle or args.smooth_cutoff
    metadata = dict(
        synthetic=synthetic,
        checkpoint=None if synthetic else checkpoint_path().name,
        checkpoint_sha256=None if synthetic else checkpoint_digest(),
        smooth_angle=bool(config.smooth_angle),
        smooth_cutoff=bool(config.smooth_cutoff),
    )
    atoms = make_atoms(args.repeat, args.batch if args.mode != "ase" else 1)
    graph = make_graph(atoms, args.dtype, compute_stress=False)
    edge_count = graph.edge_index.shape[1]
    topology = None
    if args.reuse_topology:
        topology = build_neighbor_topology(
            graph.pos,
            graph.natoms,
            graph.cell,
            config.cutoff,
            numbers=graph.z,
            precision=graph.pos.dtype,
        )
    del graph
    phases = []
    if args.mode == "train":
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
        last_loss = None

        def run():
            nonlocal last_loss
            optimizer.zero_grad(set_to_none=True)
            start = torch.cuda.Event(enable_timing=True)
            forward = torch.cuda.Event(enable_timing=True)
            backward = torch.cuda.Event(enable_timing=True)
            update = torch.cuda.Event(enable_timing=True)
            start.record()
            graph = make_graph(atoms, args.dtype, topology=topology, compute_stress=compute_stress)
            e, f, s = model.forward_graph(
                graph, "train", compute_forces=compute_forces, compute_stress=compute_stress
            )
            loss = 4 * e.abs().mean()
            if compute_forces:
                loss = loss + 100 * f.abs().mean()
            if compute_stress:
                loss = loss + 10 * s.abs().mean()
            last_loss = loss.detach()
            forward.record()
            loss.backward()
            backward.record()
            optimizer.step()
            update.record()
            return start, forward, backward, update
    elif args.mode == "infer":
        model.eval()

        def run():
            with torch.set_grad_enabled(compute_forces):
                graph = make_graph(atoms, args.dtype, topology=topology, compute_stress=compute_stress)
                model.forward_graph(
                    graph, "infer", compute_forces=compute_forces, compute_stress=compute_stress
                )
    else:
        if args.smooth_angle or args.smooth_cutoff:
            p.error("ASE uses the checkpoint's recorded flags. Omit synthetic fixture options.")
        calculator = AlphaNetCalculator(
            checkpoint_path(),
            config,
            device="cuda",
            precision=args.dtype,
            reuse_neighbors=True,
            use_fused_ops=args.backend == "fused",
            use_cuda_graph=args.graph,
        )
        precision(args.dtype)
        del model

        properties = (
            ["energy"] + (["forces"] if compute_forces else []) + (["stress"] if compute_stress else [])
        )
        initial_x = atoms[0].positions[0, 0]
        rebuild_side = False

        def run():
            nonlocal rebuild_side
            if args.topology_rebuild:
                rebuild_side = not rebuild_side
                atoms[0].positions[0, 0] = initial_x + (0.35 if rebuild_side else 0.0)
            else:
                atoms[0].positions[0, 0] += 1e-4
            calculator.calculate(atoms[0], properties)

    blobs = {}
    for path in (
        "alphanet/models/alphanet.py",
        "alphanet/config.py",
        "alphanet/ops/scalarization.py",
        "alphanet/ops/message.py",
        "alphanet/ops/__init__.py",
    ):
        code = (ROOT / path).read_bytes()
        blobs[path] = hashlib.sha1(f"blob {len(code)}\0".encode() + code).hexdigest()
    try:
        torch.cuda.reset_peak_memory_stats()
        cold_start = time.perf_counter()
        run()
        torch.cuda.synchronize()
        cold_ms = (time.perf_counter() - cold_start) * 1000
        for _ in range(args.warmup):
            run()
        torch.cuda.synchronize()
        gc.collect()
        cold_peak_allocated = torch.cuda.max_memory_allocated() / 2**20
        cold_peak_reserved = torch.cuda.max_memory_reserved() / 2**20
        resident_allocated = torch.cuda.memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
        wall, gpu = [], []
        for _ in range(args.iterations):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            begin.record()
            events = run()
            end.record()
            torch.cuda.synchronize()
            wall.append((time.perf_counter() - t0) * 1000)
            gpu.append(begin.elapsed_time(end))
            if events is not None:
                phases.append([events[i].elapsed_time(events[i + 1]) for i in range(3)])
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, capture_output=True
        )
        for path, expected in blobs.items():
            code = (ROOT / path).read_bytes()
            actual = hashlib.sha1(f"blob {len(code)}\0".encode() + code).hexdigest()
            if actual != expected:
                raise RuntimeError(f"benchmark source changed during the run: {path}")
        model_blob = blobs["alphanet/models/alphanet.py"]
        result = {
            **vars(args),
            **metadata,
            "output": str(args.output) if args.output else None,
            "source": str(ROOT),
            "commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "model_blob": model_blob,
            "source_blobs": blobs,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "atoms": sum(map(len, atoms)),
            "edges": edge_count,
            "cold_start_ms": cold_ms,
            "cold_peak_allocated_MiB": cold_peak_allocated,
            "cold_peak_reserved_MiB": cold_peak_reserved,
            "resident_allocated_MiB": resident_allocated,
            "median_wall_ms": statistics.median(wall),
            "p10_p90_wall_ms": np.percentile(wall, [10, 90]).tolist(),
            "atoms_per_second": sum(map(len, atoms)) * 1000 / statistics.median(wall),
            "median_gpu_ms": statistics.median(gpu),
            "wall_samples_ms": wall,
            "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
        }
        result["cpu_affinity"] = (
            sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        )
        if phases:
            result["median_forward_backward_update_ms"] = np.median(phases, axis=0).tolist()
            result["last_loss"] = last_loss.item()
            if not np.isfinite(result["last_loss"]):
                raise RuntimeError("training benchmark produced a non-finite loss")
        if args.mode == "ase":
            result["neighbor_cache"] = calculator.neighbor_cache_stats
            result["cuda_graph"] = calculator.cuda_graph_stats
        print(json.dumps(result), flush=True)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.profile:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                profile_memory=True,
                record_shapes=True,
            ) as prof:
                run()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
    except torch.cuda.OutOfMemoryError:
        result = {
            **vars(args),
            **metadata,
            "output": str(args.output) if args.output else None,
            "status": "OOM",
            "source": str(ROOT),
            "source_blobs": blobs,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(),
            "atoms": sum(map(len, atoms)),
            "edges": edge_count,
        }
        print(json.dumps(result), flush=True)
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
