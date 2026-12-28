"""Screen FP16x3 directional projection schedules on the configured AlphaNet model.

install(model, "tail") selects a fixed schedule without running a benchmark.
install(model, "auto", rows=114688) screens the first projection and records
the measurements in model._gemm14_screen. Only screening synchronizes the host.
Use install(model, "fp3") to restore the configured split_gemm implementation.
"""

import math
from statistics import median
from types import MethodType

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.split_gemm import _forward as _reference
from alphanet.infer._accelerated.split_gemm import _row_scales

# Except for k16, keep the original 32-wide local three-product reduction.
VARIANTS = ("tail", "branch", "wide", "packed", "packed_wide", "peaks", "k16")


@triton.jit
def _scale(peak):
    exponent = tl.minimum(88.0, tl.maximum(-108.0, 10.0 - tl.floor(tl.log2(tl.maximum(peak, 1.0e-30)))))
    return tl.exp2(exponent)


@triton.jit
def _pack_rows(X, P, S, K: tl.constexpr, BLOCK: tl.constexpr):
    # Reuse the row scan for the dynamic power-of-two scaling and FP16 split.
    i = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + i * K + k, k < K, 0.0)
    scale = _scale(tl.max(tl.abs(x), 0))
    scaled = x * scale
    hi = scaled.to(tl.float16)
    lo = (scaled - hi.to(tl.float32)).to(tl.float16)
    tl.store(S + i, scale)
    tl.store(P + i * (2 * K) + k, hi, k < K)
    tl.store(P + i * (2 * K) + K + k, lo, k < K)


@triton.jit
def _rn68(left, right):
    # Avoid contraction of the addition into the Tensor Core accumulator.
    # Operands and the result are FP32, with explicit round-to-nearest.
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[left, right],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _tile(
    X,
    W,
    R,
    B,
    Z,
    Y,
    Scale,
    Peaks,
    Base,
    Grid,
    M,
    row,
    col,
    group,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    PACKED: tl.constexpr,
    PREV: tl.constexpr,
    SAVE: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    ORDER: tl.constexpr,
    Slope,
):
    m = row * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    n = col + tl.arange(0, BN)
    if PREV == 1 and PACKED:
        # pair59. A single exponent for all 528 hidden columns, known
        # directly from the upstream exponent. No partial max traffic.
        parent = tl.load(Scale + m, m < M, 1.0)
        if EP == 1:
            scale = tl.minimum(parent * 0.0625, 8192.0)
        else:
            scale = parent * 0.125
    elif PREV and not PACKED:
        # Consume partial row maxima emitted by the preceding epilogue.
        peak = tl.full((BM,), 0.0, tl.float32)
        for q in tl.static_range(0, PREV):
            peak = tl.maximum(peak, tl.load(Scale + q * M + m, m < M, 0.0))
        scale = _scale(peak)
    elif not PREV:
        scale = tl.load(Scale + m, m < M, 1.0)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    if ORDER >= 3 and ORDER <= 5:
        corr = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(0, tl.cdiv(K, BK)):
        k = start * BK + kk
        ok = (m[:, None] < M) & (k[None, :] < K)
        if PACKED:
            p = m[:, None] * (2 * K) + k[None, :]
            ah = tl.load(X + p, ok, 0.0)
            ar = tl.load(X + p + K, ok, 0.0)
        else:
            a = tl.load(X + m[:, None] * K + k[None, :], ok, 0.0)
            scaled = a * scale[:, None]
            ah = scaled.to(tl.float16)
            ar = (scaled - ah.to(tl.float32)).to(tl.float16)
        # Each launch covers complete output tiles. Only K can have padding.
        pos = n[None, :] * K + k[:, None]
        b = tl.load(W + pos, k[:, None] < K, 0.0)
        br = tl.load(R + pos, k[:, None] < K, 0.0)
        # All choices retain HH, LH and HL. The independent correction
        # chains shorten the dependency through successive K tiles. There
        # is no fitted matrix or frozen activation scale in any schedule.
        if ORDER == 6:
            patch = tl.dot(ar, b)
            patch = tl.dot(ah, br, patch)
            acc = _rn68(acc, _rn68(tl.dot(ah, b), patch))
        elif ORDER >= 3:
            corr = tl.dot(ar, b, corr)
            corr = tl.dot(ah, br, corr)
            if ORDER == 3:
                acc = tl.dot(ah, b, acc)
            elif ORDER == 5:
                acc = _rn68(acc, tl.dot(ah, b))
            else:
                acc += tl.dot(ah, b)
        elif ORDER == 2:
            patch = tl.dot(ar, b)
            patch = tl.dot(ah, br, patch)
            acc = tl.dot(ah, b, acc)
            acc += patch
        else:
            part = tl.dot(ar, b)
            part = tl.dot(ah, br, part)
            if ORDER == 1:
                part = part + tl.dot(ah, b)
            else:
                part = tl.dot(ah, b, part)
            if PREV > 1 and PACKED:
                # The preceding column tile has its own binary exponent.
                slot = (start * BK) // (512 // (PREV - 1))
                inv = tl.load(Scale + slot * M + m, m < M, 0.0)
                acc += part * inv[:, None]
            else:
                acc += part
    if ORDER == 5:
        acc = _rn68(acc, corr)
    elif ORDER == 3 or ORDER == 4:
        acc += corr
    if PREV < 2 or not PACKED:
        acc = acc * ((1.0 / 1024.0) / scale[:, None])
    idx = m[:, None] * N + n[None, :]
    valid = m[:, None] < M
    if EP > 0 and EP < 4:
        acc += tl.load(B + n)[None, :]
    if EP == 2 or EP == 3:
        sig = tl.sigmoid(acc)
        if EP == 3:
            if Z.dtype.element_ty == tl.int16:
                if Slope is not None:
                    # Center the bounded VJP coefficient on a radius-only
                    # prediction. Each tile owns a single scale per row.
                    sid = tl.load(Grid + m, m < M, 0)
                    pred = tl.load(Base + sid[:, None] * N + n[None, :])
                    delta = sig * (1.0 + acc * (1.0 - sig)) - pred
                    mx = tl.maximum(1.0e-30, tl.max(tl.abs(delta), axis=1))
                    q = delta * (32767.0 / mx)[:, None]
                    codes = tl.floor(tl.minimum(32767.0, tl.maximum(-32767.0, q)) + 0.5)
                    tl.store(Z + idx, codes.to(tl.int16), valid)
                    tl.store(Slope + group * M + m, mx * (1.0 / 32767.0), m < M)
                elif Base is not None:
                    # Round a finite preactivation to 16 explicit mantissa
                    # bits. Keep the upper 16 and next 8 bits in two planes.
                    raw = acc.to(tl.uint32, bitcast=True) + 128
                    tl.store(Z + idx, (raw >> 16).to(tl.int16), valid)
                    tl.store(Base + idx, ((raw >> 8) & 255).to(tl.uint8), valid)
                else:
                    # SiLU'(z)-1/2 is odd, bounded by 0.59984 in magnitude.
                    # Saving its integer code avoids a second sigmoid. Only
                    # the VJP is quantized, the forward remains unchanged.
                    slope = sig * (1.0 + acc * (1.0 - sig))
                    code = tl.floor((slope - 0.5) * 54600.0 + 0.5)
                    tl.store(Z + idx, code.to(tl.int16), valid)
            else:
                cached = acc
                if Base is not None:
                    bid = tl.load(Grid + m, m < M, 0)
                    cached = acc - tl.load(Base + bid[:, None] * N + n[None, :])
                tl.store(Z + idx, cached, valid)
        acc = acc * sig
    if EP == 4:
        if Z.dtype.element_ty == tl.int16:
            hi = tl.load(Z + idx, valid, 0)
            if Slope is not None:
                sid = tl.load(Grid + m, m < M, 0)
                pred = tl.load(Base + sid[:, None] * N + n[None, :])
                # The first projection has 8 full 64-column tiles and
                # a 16-column tail. Reverse tiles may span two scales.
                inv = tl.load(Slope + (n[None, :] // 64) * M + m[:, None], valid, 0.0)
                acc *= pred + hi.to(tl.float32) * inv
            elif Base is not None:
                lo = tl.load(Base + idx, valid, 0)
                raw = (hi.to(tl.uint32) << 16) | (lo.to(tl.uint32) << 8)
                z = raw.to(tl.float32, bitcast=True)
                sig = tl.sigmoid(z)
                acc = acc * sig * (1.0 + z * (1.0 - sig))
            else:
                acc *= hi.to(tl.float32) * (1.0 / 54600.0) + 0.5
        else:
            z = tl.load(Z + idx, valid, 0.0).to(tl.float32)
            if Base is not None:
                bid = tl.load(Grid + m, m < M, 0)
                z += tl.load(Base + bid[:, None] * N + n[None, :])
            sig = tl.sigmoid(z)
            acc = acc * sig * (1.0 + z * (1.0 - sig))
    if EP == 5:
        # Z is the gradient of the shorter descriptor prefix. In this
        # epilogue Grid is its (runtime) row count. Never read the halo tail.
        acc += tl.load(Z + idx, m[:, None] < Grid, 0.0)
    if SAVE and Y.dtype.element_ty == tl.float16:
        # Split the hidden row once per producing tile, avoiding the same
        # conversion in every consumer column tile. No extra hidden buffer.
        if SAVE == 2:
            # The row sums and bias bounds are checked once at setup.
            # For normal AlphaNet input, parent scale * max(|x|) <= 2048.
            if EP == 3:
                local_scale = tl.minimum(scale * 0.0625, 8192.0)
            else:
                local_scale = scale * 0.125
        else:
            local_scale = _scale(tl.max(tl.abs(acc), axis=1))
        scaled_y = acc * local_scale[:, None]
        y_hi = scaled_y.to(tl.float16)
        y_lo = (scaled_y - y_hi.to(tl.float32)).to(tl.float16)
        dst = m[:, None] * (2 * N) + n[None, :]
        tl.store(Y + dst, y_hi, valid)
        tl.store(Y + dst + N, y_lo, valid)
        if SAVE != 2:
            tl.store(Peaks + group * M + m, (1.0 / 1024.0) / local_scale, m < M)
    else:
        tl.store(Y + idx, acc, valid)
        if SAVE:
            tl.store(Peaks + group * M + m, tl.max(tl.abs(acc), axis=1), m < M)


@triton.jit(do_not_specialize=["M"])
def _launch(
    X,
    W,
    R,
    B,
    Z,
    Y,
    Scale,
    Peaks,
    Base,
    Grid,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    PACKED: tl.constexpr,
    PREV: tl.constexpr,
    SAVE: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MAIN: tl.constexpr,
    TAIL: tl.constexpr,
    BRANCH: tl.constexpr,
    ORDER: tl.constexpr = 0,
    Slope=None,
):
    pid = tl.program_id(0)
    if TAIL:
        _tile(
            X,
            W,
            R,
            B,
            Z,
            Y,
            Scale,
            Peaks,
            Base,
            Grid,
            M,
            pid,
            512,
            MAIN,
            K,
            N,
            EP,
            PACKED,
            PREV,
            SAVE,
            WIDE,
            BM,
            16,
            BK,
            ORDER,
            Slope,
        )
    elif BRANCH:
        # Schedule the last 16 output columns adjacent to the other blocks
        # of the same rows to favor reuse of X in L2.
        row = pid // (MAIN + 1)
        g = pid % (MAIN + 1)
        if g == MAIN:
            _tile(
                X,
                W,
                R,
                B,
                Z,
                Y,
                Scale,
                Peaks,
                Base,
                Grid,
                M,
                row,
                512,
                g,
                K,
                N,
                EP,
                PACKED,
                PREV,
                SAVE,
                WIDE,
                BM,
                16,
                BK,
                ORDER,
                Slope,
            )
        else:
            _tile(
                X,
                W,
                R,
                B,
                Z,
                Y,
                Scale,
                Peaks,
                Base,
                Grid,
                M,
                row,
                g * BN,
                g,
                K,
                N,
                EP,
                PACKED,
                PREV,
                SAVE,
                WIDE,
                BM,
                BN,
                BK,
                ORDER,
                Slope,
            )
    else:
        row = pid // MAIN
        g = pid % MAIN
        _tile(
            X,
            W,
            R,
            B,
            Z,
            Y,
            Scale,
            Peaks,
            Base,
            Grid,
            M,
            row,
            g * BN,
            g,
            K,
            N,
            EP,
            PACKED,
            PREV,
            SAVE,
            WIDE,
            BM,
            BN,
            BK,
            ORDER,
            Slope,
        )


def _run(
    x,
    weights,
    bias,
    z,
    ep,
    variant,
    previous=None,
    base=None,
    grid_ids=None,
    shared=None,
    schedule=None,
    exchange=False,
    arithmetic=None,
    slopes=None,
    destination=None,
):
    w, residual = weights
    m, k = x.shape
    n = w.size(0)
    inherit = exchange == 2
    prepacked = bool(exchange) and ep in (0, 1, 5)
    emitting = bool(exchange) and ep in (3, 4)
    if prepacked:
        shapes = ((1, m),) if inherit else ((3, m), (5, m), (9, m), (17, m))
        if (
            k != 1056
            or x.dtype != torch.float16
            or not x.is_contiguous()
            or (m and (previous is None or previous.shape not in shapes))
        ):
            raise ValueError("Expected two 528-wide half planes and all tile scales")
        k = 528
    if exchange and (variant != "peaks" or not (prepacked or (emitting and n == 528))):
        raise ValueError("Inter-projection transfer needs an AlphaNet peaks projection pair")
    if (
        (not prepacked and x.dtype != torch.float32)
        or x.device != w.device
        or w.size(1) != k
        or n not in (384, 528)
        or k not in (384, 528)
    ):
        raise ValueError("Expected a configured FP32 input of width 384 or 528")
    if destination is not None:
        # Private, disjoint rows of a freshly allocated output. The caller
        # owns every row, and no input alias is allowed.
        if (
            emitting
            or ep not in (0, 1, 5)
            or torch.is_grad_enabled()
            or destination.shape != (m, n)
            or destination.dtype != torch.float32
            or destination.device != x.device
            or destination.requires_grad
            or not destination.is_contiguous()
        ):
            raise ValueError("Invalid private GEMM output buffer")
        y = destination
    else:
        y = (
            x.new_empty((m, 2 * n), dtype=torch.float16)
            if emitting
            else x.new_empty((m, n), dtype=torch.float32)
        )
    if not m:
        return y, None
    # A packed chain can supply a stride-zero VJP carrier in place of X.
    if shared is None or shared[1] is None:
        x = x.contiguous()
    packed = prepacked or variant in ("packed", "packed_wide")
    prev = 0 if previous is None else previous.size(0)
    if shared is not None:
        scale, split = shared
        if prev or packed or len(scale) < m or (split is not None and len(split) < m):
            raise ValueError("Invalid shared descriptor representation")
        if split is not None:
            x, packed = split, True
    elif prev:
        scale = previous
    else:
        scale = x.new_empty(m)
        if packed:
            p = x.new_empty((m, 2 * k), dtype=torch.float16)
            _pack_rows[(m,)](x, p, scale, k, triton.next_power_of_2(k), num_warps=4)
            x = p
        else:
            _row_scales[(m,)](x, scale, k, triton.next_power_of_2(k))

    wide_tile = variant in ("wide", "packed_wide") and n == 528
    bm, bn, bk = 64, 256 if wide_tile else 128, 32
    warps, stages = (8 if wide_tile else 4), 3
    if variant == "k16":
        bm, bk, warps, stages = 128, 16, 8, 4
    tail = n == 528
    branch = variant == "branch" and tail
    if schedule is not None:
        bm, bn, warps, stages, join = schedule
        if (
            variant != "peaks"
            or bm not in (32, 64, 128, 256)
            or bn not in (32, 64, 128, 256)
            or (n % bn) != (16 if tail else 0)
            or warps not in (2, 4, 8)
            or not 1 <= stages <= 6
        ):
            raise ValueError("Invalid explicit 32-wide reduction schedule")
        branch = bool(join) and tail
    order = 0
    if arithmetic is not None:
        bk, order = arithmetic
        if bk not in (16, 32, 64) or order not in range(7) or (exchange and not inherit):
            raise ValueError("Invalid reduction or incompatible packed exchange")
    if slopes is not None:
        if (
            ep not in (3, 4)
            or z.dtype != torch.int16
            or (ep == 3 and bn != 64)
            or grid_ids is None
            or grid_ids.shape != (m,)
            or grid_ids.dtype != torch.int32
            or slopes.shape != (9, m)
            or slopes.dtype != torch.float32
            or base is None
            or base.shape[1:] != (528,)
            or base.dtype != torch.float32
        ):
            raise ValueError("Expected a matching 64-column slope63 cache")
    main = n // bn
    save = variant == "peaks" and ep in (2, 3, 4)
    if inherit and emitting:
        save = 2
        peaks = scale[:m].view(1, m)
    else:
        peaks = x.new_empty((main + int(tail), m), dtype=torch.float32) if save else None
    wide = m * max(2 * k if packed else k, 2 * n if emitting else n) >= 2**31
    args = (
        x,
        w,
        residual,
        bias,
        z,
        y,
        scale,
        peaks if save else scale,
        base,
        grid_ids,
        m,
        k,
        n,
        ep,
        packed,
        prev,
        save,
        wide,
    )
    grid = (triton.cdiv(m, bm) * (main + int(branch)),)
    _launch[grid](
        *args, bm, bn, bk, main, False, branch, order, slopes, num_warps=warps, num_stages=stages
    )
    if tail and not branch:
        # A 16-column program needs fewer warps than the 128-column main path.
        _launch[(triton.cdiv(m, 64),)](
            *args, 64, 16, bk, main, True, False, order, slopes, num_warps=2, num_stages=3
        )
    return y, peaks


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj, save, variant):
        a, b, at, bt = proj._split_weights
        grid = base = None
        if save and getattr(proj, "_res18", False):
            from alphanet.infer._accelerated.activation_cache import active

            if active.get() is not None:
                grid, base, _ = active.get()
                if len(grid) != len(x):
                    raise ValueError("Invalid first projection grid")
        dtype = torch.float16 if base is not None else x.dtype
        z = x.new_empty((len(x), a[0].size(0)), dtype=dtype) if save else x
        h, peaks = _run(x, a, proj[0].bias, z, 3 if save else 2, variant, base=base, grid_ids=grid)
        y, _ = _run(h, b, proj[2].bias, h, 1, variant, peaks)
        if save:
            ctx.variant = variant
            ctx.save_for_backward(z, *at, *bt, base, grid)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        z, a, ar, b, br, base, grid = ctx.saved_tensors
        h, peaks = _run(grad, (b, br), z, z, 4, ctx.variant, base=base, grid_ids=grid)
        dx, _ = _run(h, (a, ar), z, z, 0, ctx.variant, peaks)
        return dx, None, None, None


def _execute(proj, x, variant):
    if variant == "fp3":
        return _reference(proj, x)
    if proj.training or torch.is_autocast_enabled():
        raise RuntimeError("FP16x3 requires frozen eval without autocast")
    return _Projection.apply(x, proj, torch.is_grad_enabled() and x.requires_grad, variant)


def _forward(self, x):
    return _execute(self, x, self._gemm14)


def _check(model):
    if (
        getattr(model, "_fast_mode", None) != "fp3"
        or model.training
        or any(p.requires_grad for p in model.parameters())
        or hasattr(model, "_edge_graph")
    ):
        raise ValueError("Install on a fresh frozen fp3+rank+tune model before graph capture")
    for layer in model.message_layers:
        proj = layer.dir_proj
        shapes = ((528, 384), (528, 528), (384, 528), (528, 528))
        if (
            not getattr(proj, "_tune", False)
            or len(proj._split_weights) != 4
            or any(
                t.shape != shape or not t.is_contiguous() or t.dtype != torch.float16 or not t.is_cuda
                for pair, shape in zip(proj._split_weights, shapes)
                for t in pair
            )
        ):
            raise ValueError("Use configured AlphaNet FP16x3 with rank reduction and tune")


@torch.no_grad()
def _errors(value, ref):
    diff = value - ref
    rel = torch.linalg.vector_norm(diff) / torch.linalg.vector_norm(ref).clamp_min(1.0e-30)
    exact = torch.equal(value.view(torch.int32), ref.view(torch.int32))
    return dict(max_abs=float(diff.abs().amax()), rel_l2=float(rel), bitwise=exact)


@torch.enable_grad()
def _measure(proj, variant, x, grad, warmup, iterations):
    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        y = _execute(proj, x, variant)
        torch.autograd.grad(y, x, grad)
        del y
    events = [tuple(torch.cuda.Event(enable_timing=True) for _ in range(3)) for _ in range(iterations)]
    for group in events:
        for event in group:
            event.record(stream)
    stream.synchronize()
    for i, (start, mid, end) in enumerate(events):
        start.record(stream)
        y = _execute(proj, x, variant)
        mid.record(stream)
        (dx,) = torch.autograd.grad(y, x, grad)
        end.record(stream)
        if i + 1 < iterations:
            del y, dx
    stream.synchronize()
    total = [a.elapsed_time(c) for a, _, c in events]
    metrics = dict(
        forward_ms=median(a.elapsed_time(b) for a, b, _ in events),
        vjp_ms=median(b.elapsed_time(c) for _, b, c in events),
        total_ms=median(total),
        samples_ms=total,
    )
    return (y.detach(), dx), metrics


@torch.no_grad()
def screen(
    model,
    rows=114688,
    layer=0,
    variants=VARIANTS,
    warmup=2,
    iterations=7,
    seed=42,
    bitwise=False,
    max_rel_l2=2.0e-6,
    max_abs=5.0e-5,
    min_gain=0.01,
):
    """Screen complete forward + VJP calls. Always allow fallback to fp3+tune."""
    _check(model)
    if (
        min(rows, warmup, iterations) < 1
        or not 0 <= layer < len(model.message_layers)
        or any(v not in VARIANTS for v in variants)
        or max_rel_l2 < 0
        or max_abs < 0
        or not 0 <= min_gain < 1
    ):
        raise ValueError("Invalid projection screening parameters")
    proj = model.message_layers[layer].dir_proj
    device = proj[0].weight.device
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(rows, 384, device=device, dtype=torch.float32, generator=rng)
    g = torch.randn(rows, 528, device=device, dtype=torch.float32, generator=rng)
    if rows > 2:
        x[0].zero_()
        g[-1].zero_()
    x.requires_grad_()
    ref, base = _measure(proj, "fp3", x, g, warmup, iterations)
    ref_eval = _execute(proj, x, "fp3")
    best, best_ms = "fp3", base["total_ms"]
    results = {}
    for v in variants:
        try:
            result, info = _measure(proj, v, x, g, warmup, iterations)
        except (triton.runtime.errors.OutOfResources, torch.cuda.OutOfMemoryError) as exc:
            results[v] = dict(accepted=False, unavailable=str(exc))
            continue
        errors = dict(forward=_errors(result[0], ref[0]), vjp=_errors(result[1], ref[1]))
        del result
        errors["eval"] = _errors(_execute(proj, x, v), ref_eval)
        accepted = all(
            e["rel_l2"] <= max_rel_l2 and e["max_abs"] <= max_abs and (not bitwise or e["bitwise"])
            for e in errors.values()
        )
        if not all(math.isfinite(e[k]) for e in errors.values() for k in ("rel_l2", "max_abs")):
            raise FloatingPointError(f"Nonfinite result from {v}")
        t = info["total_ms"]
        info.update(errors=errors, accepted=accepted, speedup=base["total_ms"] / t)
        results[v] = info
        if accepted and t < best_ms and t <= (1.0 - min_gain) * base["total_ms"]:
            best, best_ms = v, t
    return dict(
        rows=rows,
        layer=layer,
        fp3=base,
        variants=results,
        selected=best,
        speedup=base["total_ms"] / best_ms,
    )


@torch.no_grad()
def install(model, variant="tail", **screen_options):
    """Pick an explicit variant or screen once with variant='auto'."""
    _check(model)
    if variant == "auto":
        with torch.cuda.device(model.a.device):
            model._gemm14_screen = screen(model, **screen_options)
        variant = model._gemm14_screen["selected"]
    elif screen_options or variant not in ("fp3", *VARIANTS):
        raise ValueError("Use a named projection schedule or auto with screen options")
    for layer in model.message_layers:
        proj = layer.dir_proj
        proj._gemm14 = variant
        proj.forward = MethodType(_reference if variant == "fp3" else _forward, proj)
    return model
