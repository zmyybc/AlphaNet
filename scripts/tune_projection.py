"""Compare FP16x3 projection tile shapes on one GPU.

Only scheduling changes. BK=32 keeps the three products, grouping of small
corrections and order of accumulation intact. Keep variants identical to
the original kernel on every tested row, including the saved preactivation.
"""

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_mliap_edges import wrapper

from alphanet.infer._accelerated.split_gemm import _linear, _row_scales

# BM, BN, BK, warps, stages. Avoid launch configurations above A100 SMEM.
CONFIGS = (
    (128, 64, 32, 4, 3),
    (128, 64, 32, 4, 2),
    (128, 64, 32, 4, 4),
    (64, 128, 32, 4, 3),
    (64, 128, 32, 4, 4),
    (128, 128, 32, 8, 3),
    (128, 128, 32, 8, 4),
    (64, 64, 32, 4, 3),
    (64, 64, 32, 4, 4),
    (64, 64, 32, 2, 4),
    (128, 32, 32, 2, 3),
    (32, 128, 32, 2, 3),
)


def measure(proj, ep, m, args):
    pack_idx = {3: 0, 2: 0, 1: 1, 4: 3, 0: 2}[ep]
    w, r = proj._split_weights[pack_idx]
    n, k = w.shape
    x = torch.randn((m, k), device=w.device)
    x *= torch.logspace(-6, 0, m, device=w.device)[:, None]
    y = x.new_empty((m, n))
    z = torch.randn_like(y) if ep == 4 else torch.empty_like(y)
    b = proj[0 if ep in (2, 3) else 2].bias if ep in (1, 2, 3) else z
    scale = x.new_empty(m)
    _row_scales[(m,)](x, scale, k, triton.next_power_of_2(k))
    assert w.dtype == torch.float16 and m * max(k, n) < 2**31

    def launch(cfg):
        bm, bn, bk, warps, stages = cfg
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _linear[grid](
            x,
            w,
            r,
            b,
            z,
            y,
            scale,
            m,
            k,
            n,
            ep,
            False,
            True,
            False,
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
        )

    launch(CONFIGS[0])
    base = y.clone()
    pre = z.clone() if ep == 3 else None
    assert torch.isfinite(base).all() and (pre is None or torch.isfinite(pre).all())
    # Also measure the FP16x3 approximation relative to a regular FP32 matmul
    # on the last 2048 inputs. This is separate from schedule equivalence.
    a = proj._packed_input
    d = proj[2].weight
    matrix = {2: a, 3: a, 1: d, 4: d.T, 0: a.T}[ep]
    ref = torch.nn.functional.linear(x[-2048:], matrix, b if ep in (1, 2, 3) else None)
    if ep in (2, 3):
        ref = torch.nn.functional.silu(ref)
    if ep == 4:
        u = z[-2048:]
        s = torch.sigmoid(u)
        ref = ref * s * (1.0 + u * (1.0 - s))
    rel = float((base[-2048:] - ref).norm() / ref.norm())
    assert rel < 1.0e-5, (k, n, ep, rel)
    rows = {}
    for cfg in CONFIGS:
        item = rows[cfg] = dict(config=cfg)
        try:
            launch(cfg)
        except triton.runtime.errors.OutOfResources as exc:
            item["skipped"] = str(exc)
            continue
        item["max_diff"] = float((base - y).abs().max())
        if ep == 3:
            item["max_diff_z"] = float((pre - z).abs().max())
        if item["max_diff"] or item.get("max_diff_z", 0.0):
            item["skipped"] = "different output from v3"
            continue
        for _ in range(args.warmup):
            launch(cfg)
        item["samples_ms"] = []

    # Randomized round-robin limits the effect of clock warmup and drift.
    pool = [cfg for cfg, row in rows.items() if "skipped" not in row]
    torch.cuda.synchronize()
    rng = random.Random(2026)
    times = []
    for _ in range(args.repeat):
        rng.shuffle(pool)
        for cfg in pool:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.inner):
                launch(cfg)
            end.record()
            times.append((cfg, start, end))
    torch.cuda.synchronize()
    for cfg, start, end in times:
        rows[cfg]["samples_ms"].append(start.elapsed_time(end) / args.inner)
    for cfg in pool:
        rows[cfg]["median_ms"] = statistics.median(rows[cfg]["samples_ms"])
    best = min(pool, key=lambda c: rows[c]["median_ms"])
    old, new = (rows[c]["median_ms"] for c in (CONFIGS[0], best))
    chosen = best if new < 0.99 * old else CONFIGS[0]
    print(
        f"m={m} ({k},{n},{ep}): {chosen}, v3={old:.4f} best={new:.4f} ms "
        f"ratio={old / new:.3f} FP32 relL2={rel:.3g}",
        flush=True,
    )
    return dict(
        m=m,
        k=k,
        n=n,
        ep=ep,
        baseline_ms=old,
        best_ms=new,
        best=best,
        chosen=chosen,
        fp32_rel_l2=rel,
        candidates=list(rows.values()),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--rows", nargs="+", type=int, default=[114688])
    p.add_argument("--repeat", type=int, default=7)
    p.add_argument("--inner", type=int, default=2)
    p.add_argument("--warmup", type=int, default=2)
    args = p.parse_args()
    if min(args.rows + [args.repeat, args.inner, args.warmup]) <= 0:
        p.error("Positive sizes and repetition counts required")
    model = wrapper("fp3+rank")
    torch.manual_seed(104)
    torch.backends.cuda.matmul.allow_tf32 = False
    proj = model.message_layers[0].dir_proj
    out = dict(
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        triton=triton.__version__,
        warmup=args.warmup,
        repeat=args.repeat,
        inner=args.inner,
        baseline=CONFIGS[0],
        scope="Only _linear, precomputed scales, random inputs and frozen AlphaNet layer-0 weights",
        rows=[],
    )
    for m in args.rows:
        for ep in (3, 1, 4, 0, 2):
            out["rows"].append(measure(proj, ep, m, args))
            args.output.write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
