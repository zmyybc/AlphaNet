"""A fused transpose of AlphaNet edge aggregation and radial gating.

The only large auxiliary array in backward starts as Q^T dphase and ends as
the input derivative of the directional projection. No E by 528 product is
materialized a second time. Three channels use the same radial features.
"""

import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.message_gate import _Joint
from alphanet.infer._accelerated.projection_tiles import linear, transpose


@triton.jit
def _transpose(
    X,
    V,
    R,
    D,
    U,
    I,
    J,
    W,
    B,
    GE,
    GS,
    GV,
    Q,
    DX,
    DV,
    DR,
    DU,
    BASE,
    GRID,
    H: tl.constexpr,
    S3: tl.constexpr,
    SH: tl.constexpr,
    HV: tl.constexpr,
    T: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    i = tl.load(I + e).to(tl.int64)
    j = tl.load(J + e).to(tl.int64)
    h = tl.arange(0, T)
    ok = h < H
    src = j * (3 * H) + h
    dst = i * (3 * H) + h
    off = e * (3 * H) + h
    x1 = tl.load(X + src, ok, 0.0)
    x2 = tl.load(X + src + H, ok, 0.0)
    x3 = tl.load(X + src + 2 * H, ok, 0.0)
    g = tl.load(GE + e * H + h, ok, 0.0) + tl.load(GS + i * H + h, ok, 0.0)
    da = tl.full((T,), 0.0, tl.float32)
    db = tl.full((T,), 0.0, tl.float32)
    for k in tl.static_range(3):
        t = tl.load(GV + dst + k * H, ok, 0.0) * SH
        da += t * tl.load(V + src + k * H, ok, 0.0)
        db += t * tl.load(U + 3 * e + k)
    p1 = tl.load(D + off, ok, 0.0).to(tl.float32)
    p2 = tl.load(D + off + H, ok, 0.0).to(tl.float32)
    p3 = tl.load(D + off + 2 * H, ok, 0.0).to(tl.float32)
    if BASE is not None:
        addr = tl.load(GRID + e) * (3 * H) + h
        p1 += tl.load(BASE + addr, ok, 0.0)
        p2 += tl.load(BASE + addr + H, ok, 0.0)
        p3 += tl.load(BASE + addr + 2 * H, ok, 0.0)
    g1 = g * x1 + tl.load(Q + off, ok, 0.0)
    g2 = (da * x2) * S3 + tl.load(Q + off + H, ok, 0.0)
    g3 = db * x3 + tl.load(Q + off + 2 * H, ok, 0.0)
    dg1 = g1 * p1
    dg2 = g2 * p2
    dg3 = g3 * p3
    u1 = tl.full((T,), 0.0, tl.float32)
    u2 = tl.full((T,), 0.0, tl.float32)
    u3 = tl.full((T,), 0.0, tl.float32)
    for k in tl.static_range(8):
        a = tl.load(R + 8 * e + k)
        w1 = tl.load(W + k * (3 * H) + h, ok, 0.0)
        w2 = tl.load(W + k * (3 * H) + H + h, ok, 0.0)
        w3 = tl.load(W + k * (3 * H) + 2 * H + h, ok, 0.0)
        u1 = tl.fma(a, w1, u1)
        u2 = tl.fma(a, w2, u2)
        u3 = tl.fma(a, w3, u3)
        tl.store(DR + 8 * e + k, tl.sum(dg1 * w1 + dg2 * w2 + dg3 * w3, 0))
    u1 += tl.load(B + h, ok, 0.0)
    u2 += tl.load(B + H + h, ok, 0.0)
    u3 += tl.load(B + 2 * H + h, ok, 0.0)
    # Each program owns a single directed edge, so overwriting Q is local.
    tl.store(Q + off, g1 * u1, ok)
    tl.store(Q + off + H, g2 * u2, ok)
    tl.store(Q + off + 2 * H, g3 * u3, ok)
    b1 = p1 * u1
    b2 = p2 * u2
    b3 = p3 * u3
    tl.atomic_add(DX + src, g * b1, ok, sem="relaxed")
    tl.atomic_add(DX + src + H, (da * b2) * S3, ok, sem="relaxed")
    tl.atomic_add(DX + src + 2 * H, db * b3, ok, sem="relaxed")
    av = (x2 * b2) * S3
    bv = x3 * b3
    for k in tl.static_range(3):
        t = tl.load(GV + dst + k * H, ok, 0.0) * SH
        if HV:
            tl.atomic_add(DV + src + k * H, t * av, ok, sem="relaxed")
        tl.store(DU + 3 * e + k, tl.sum(t * bv, 0))


class Transpose(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, seg):
        if mask is not None:
            raise ValueError("The fused radial transpose requires hard cutoff")
        return _Joint.forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, seg)

    @staticmethod
    @once_differentiable
    def backward(ctx, ge, gs, gv, gpre):
        x, v, r, d, u, i, j, _, w, b, q, *extra = ctx.saved_tensors
        base, bins = extra if extra else (None, None)
        dx = torch.zeros_like(x)
        need_v = ctx.needs_input_grad[1]
        dv = torch.zeros_like(v) if need_v else None
        dr, du = torch.empty_like(r), torch.empty_like(u)
        dd = transpose(gpre.contiguous(), q)
        n, h = len(d), v.size(2)
        if n:
            _transpose[(n,)](
                x,
                v,
                r,
                d,
                u,
                i,
                j,
                w,
                b,
                ge.contiguous(),
                gs.contiguous(),
                gv.contiguous(),
                dd,
                dx,
                dv if need_v else v,
                dr,
                du,
                base,
                bins,
                h,
                1.0 / math.sqrt(3.0),
                1.0 / math.sqrt(h),
                need_v,
                triton.next_power_of_2(h),
                num_warps=4,
            )
        return dx, dv, dr, dd, du, None, None, None, None, None, None, None, None


class FrontTranspose(Transpose):
    @staticmethod
    def forward(ctx, x, v, r, d, u, i, j, mask, w, b, q, bq, variant):
        from alphanet.infer._accelerated.forward_projection import forward

        if mask is not None:
            raise ValueError("Hard cutoff required")
        cache = base = bins = None
        bits = getattr(q, "_save51", 0)
        delta = getattr(q, "_delta60", 0)
        scales = None
        if delta:
            if not hasattr(ctx, "config18") or variant != 1 or ctx.config18 != (64, 1) or bits:
                raise ValueError("Use delta60 with 64-wide direct strips")
            if delta != 18:
                from alphanet.infer._accelerated.activation_cache import active

                predictor = active.get()
                if predictor is None:
                    raise ValueError("Predicted cache needs an active direct cone")
                bins, _, base = predictor
                if len(bins) != len(d):
                    raise ValueError("Expected one radius per projection row")
            cache = torch.empty_like(d, dtype=torch.float16 if delta == 16 else torch.int16)
            scales = d.new_empty((len(d), 9)) if delta != 16 else None
        elif bits:
            if not hasattr(ctx, "config18") or isinstance(variant, tuple):
                raise ValueError("Packed D cache needs a direct back18 kernel")
            cache = torch.empty_like(d, dtype=torch.int16)
            base = d.new_empty((len(d), 528 if bits == 24 else 264), dtype=torch.uint8)
        elif isinstance(variant, tuple):
            variant, bins, base = variant
            if len(bins) != len(d):
                raise ValueError("Invalid second projection grid")
            cache = torch.empty_like(d, dtype=torch.float16)
        if delta:
            ctx.bits60 = delta
            ctx.save_for_backward(x, v, r, cache, u, i, j, mask, w, b, q, scales, base, bins)
        elif cache is None:
            ctx.save_for_backward(x, v, r, d, u, i, j, mask, w, b, q)
        else:
            ctx.save_for_backward(x, v, r, cache, u, i, j, mask, w, b, q, base, bins)
        config = getattr(q, "_gate38", None)
        info = None
        if getattr(q, "_rows67", False):
            from alphanet.infer._accelerated.sorted_receivers import active

            info = active.get()
        if info is not None and info[1][4]:
            from alphanet.infer._accelerated.sorted_receivers import messages

            if cache is not None:
                raise ValueError("Ordered message reduction excludes compressed output caches")
            gate, xe, summed, dv = messages(
                x, v, r, d, u, j, w, b, info, bool(ctx.initial_zero18), config is None
            )
        else:
            gate, xe, summed, dv = forward(
                x,
                v,
                r,
                d,
                u,
                i,
                j,
                w,
                b,
                variant,
                cache,
                base,
                bins,
                write_gate=config is None,
                bits=delta or bits,
                scales=scales,
            )
        if config is not None:
            from alphanet.infer._accelerated.projection_tiles import gated38

            return xe, summed, dv, gated38(d, r, w, b, q, bq, config)
        return xe, summed, dv, linear(gate, q, bq)
