"""Re-evaluate an actual post-integration Si frame in creation ID order.

The saved file contains coordinates, forces and site energies in little-
endian FP64. Relative trajectories are never used as force references.
Use --full-mode for an extra whole-frame evaluation and --samples for
independent unmodified FP64 calculations around the selected sites.
"""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from bench_mliap_edges import wrapper
from benchmark_ops import check_report, make_model
from frame_io import HEADER, STRIDE
from verify_domain import domain, native

from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def load(path):
    with path.open("rb") as f:
        h = json.loads(f.read(HEADER))
        n = h["atoms"]
        if (
            h.get("format") not in ("AlphaNet-Si-frame-v1", "AlphaNet-Si-initial-v1")
            or h.get("columns") != ["x", "y", "z", "fx", "fy", "fz", "site"]
            or n != 8 * h["repeat"] ** 3
            or n < 1
            or path.stat().st_size != HEADER + 56 * n
        ):
            raise ValueError("Invalid silicon frame")
        f.seek(0)
        sha = hashlib.sha256()
        for chunk in iter(lambda: f.read(8 << 20), b""):
            sha.update(chunk)
    data = np.memmap(path, dtype="<f8", mode="r", offset=HEADER, shape=(n, 7))
    for k in range(0, n, STRIDE):
        if not np.isfinite(data[k : k + STRIDE]).all():
            raise FloatingPointError("Damaged frame")
    if abs(float(data[:, 6].mean()) - h["pe_atom_eV"]) > 1.0e-8:
        raise ValueError("Inconsistent site energies")
    return data, h, sha.hexdigest()


def full(data, h, x, box, mode, block, options):
    if mode in ("native", "native64"):
        from alphanet.infer._accelerated.crystal_reference import CrystalCheck as Engine
    else:
        from alphanet.infer._accelerated.domains import DeviceEngine as Engine
    w = wrapper(mode, phase_width=h.get("phase_width", 0.0))
    engine = Engine(block=block, verbose=True, **options)
    z = np.full(len(data), 14, np.int64)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    tic = time.perf_counter()
    site, force, virial = engine(w, z, x, np.full(3, box, np.float64))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - tic
    if engine.dimensions != [len(data), len(data), h["pairs"]]:
        raise ValueError("Changed edge count at the identical coordinates")
    pressure = virial[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]] * (1.6021765e6 / box**3)
    norm = ss = ee = 0.0
    fmax = emax = -1.0
    nf = ne = 0
    for k in range(0, len(data), STRIDE):
        u = slice(k, k + STRIDE)
        df = force[u] - data[u, 3:6]
        de = site[u] - data[u, 6]
        ss += np.square(df).sum()
        norm += np.square(force[u]).sum()
        ee += np.square(de).sum()
        nf += int(np.count_nonzero(np.abs(df) > 1.0e-4))
        ne += int(np.count_nonzero(np.abs(de) > 1.0e-4))
        a, b = int(np.abs(df).argmax()), int(np.abs(de).argmax())
        if abs(df.flat[a]) > fmax:
            fmax, fid, axis = float(abs(df.flat[a])), k + a // 3 + 1, "xyz"[a % 3]
        if abs(de[b]) > emax:
            emax, eid = float(abs(de[b])), k + b + 1
    dp = float(np.abs(pressure - h["pressure_bar"]).max())
    dpe = abs(float(site.mean()) - h["pe_atom_eV"])
    return dict(
        mode=mode,
        engine=Engine.__name__,
        options=options,
        block=block,
        elapsed_s=elapsed,
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        components=3 * len(data),
        dF_max_eV_A=fmax,
        dF_id=fid,
        dF_axis=axis,
        dF_rms_eV_A=float(np.sqrt(ss / force.size)),
        dF_rel_l2=float(np.sqrt(ss / max(norm, 1.0e-60))),
        dSite_max_eV=emax,
        dSite_id=eid,
        dSite_rms_eV=float(np.sqrt(ee / len(data))),
        dP_bar=dp,
        dPE_atom_eV=dpe,
        dF_over_1e_minus4=nf,
        dSite_over_1e_minus4=ne,
        profile=engine.profile,
        passed=bool(fmax <= 1.0e-4 and emax <= 1.0e-4 and dpe <= 1.0e-5 and dp <= 0.5),
    )


def independent(data, h, x, box, count, tags, tile, cpu=False):
    device = "cpu" if cpu else "cuda"
    m = make_model(dtype="64", fused=False, device=device, phase_width=h.get("phase_width", 0.0))[
        0
    ].model
    w = AlphaNetEdgeForcesWrapper(m).eval().to(device).requires_grad_(False)
    # Use an independently rebuilt periodic graph, with both energy and
    # derivative dependency radii. No fast projection or cell list is used.
    hops = len(w.message_layers) + 2
    wrapped = np.remainder(x, box)
    wrapped[wrapped >= box] = 0.0
    if not 0 <= count <= len(x) or min(tags, default=1) < 1 or max(tags, default=1) > len(x):
        raise ValueError("Invalid sample selection")
    ids = list(dict.fromkeys(tags))
    for j in (1, len(x), len(x) // 2):
        if len(ids) < count and j not in ids:
            ids.append(j)
    rng = np.random.default_rng(754139)
    while len(ids) < count:
        t = int(rng.integers(1, len(x) + 1))
        if t not in ids:
            ids.append(t)
    rows = []
    for tag in ids:
        tic = time.perf_counter()
        if not cpu:
            torch.cuda.reset_peak_memory_stats()
        graph = domain(wrapped, tag - 1, box, float(w.cutoff), hops)
        e, f = native(w, graph, tile)
        de = abs(float(data[tag - 1, 6]) - e)
        df = data[tag - 1, 3:6] - f
        item = dict(
            id=tag,
            x_A=x[tag - 1].tolist(),
            native_site_eV=e,
            native_f_eV_A=f.tolist(),
            dSite=de,
            dF_eV_A=df.tolist(),
            dF_max=float(np.abs(df).max()),
            counts_by_hop=graph[-1].tolist(),
            edges=graph[1].shape[1],
            GiB=0.0 if cpu else torch.cuda.max_memory_allocated() / 2**30,
            elapsed_s=time.perf_counter() - tic,
        )
        rows.append(item)
        print(tag, item["dF_max"], de, flush=True)
        del graph
    df, ds = max(v["dF_max"] for v in rows), max(v["dSite"] for v in rows)
    return dict(
        dtype="64", tile=tile, rows=rows, dF_max=df, dSite_max=ds, passed=df <= 1.0e-4 and ds <= 1.0e-4
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cpu", action="store_true", help="Use CPU for standalone spot checks")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--ids", type=int, nargs="+", default=[])
    p.add_argument("--tile", type=int, default=8192)
    p.add_argument("--full-mode")
    p.add_argument("--block", type=int, default=13824)
    p.add_argument("--options", type=json.loads, default={})
    p.add_argument("--expect-step", type=int)
    a = p.parse_args()
    check_report(p, a.output, a.input)
    if not (a.full_mode or a.samples or a.ids) or a.samples < 0 or a.tile <= 0:
        p.error("Choose a whole frame, a sample set or both")
    if a.cpu and a.full_mode:
        p.error("--cpu is only for sampling, omit --full-mode")
    if not a.cpu:
        torch.cuda.set_device(0)
    from benchmark_ops import checkpoint_digest

    data, h, digest = load(a.input)
    if h.get("checkpoint_sha256") != checkpoint_digest():
        raise ValueError("Frame and current checkpoint differ")
    step = h.get("step", 0)
    if a.expect_step is not None and step != a.expect_step:
        raise ValueError("Wrong frame")
    x = np.array(data[:, :3], order="C", copy=True)
    box = h["lattice"] * h["repeat"]
    report = dict(
        input=a.input.name,
        sha256=digest,
        step=step,
        header=h,
        atoms=len(data),
        gpu=None if a.cpu else torch.cuda.get_device_name(),
        passed=True,
    )
    ids = list(a.ids)
    if a.full_mode:
        report["full"] = full(data, h, x, box, a.full_mode, a.block, a.options)
        print(json.dumps(report["full"], allow_nan=False), flush=True)
        report["passed"] &= report["full"]["passed"]
        if a.samples:
            ids.extend([report["full"]["dF_id"], report["full"]["dSite_id"]])
        gc.collect()
        torch.cuda.empty_cache()
    if a.samples or a.ids:
        report["sample"] = independent(data, h, x, box, a.samples, ids, a.tile, a.cpu)
        report["passed"] &= report["sample"]["passed"]
    if a.cpu:
        import resource

        report["host_peak_GiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        report["device"] = "cpu"
    a.output.write_text(json.dumps(report, allow_nan=False, indent=1) + "\n")
    if not report["passed"]:
        raise RuntimeError("Frame error exceeded tolerances")


if __name__ == "__main__":
    main()
