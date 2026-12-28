"""Frozen FP32 8-channel radial gate. Do not expand and save a second [E,528]."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _gate(
    R, D, W, B, Y, GR, GD, E, H: tl.constexpr, BACK: tl.constexpr, M: tl.constexpr, N: tl.constexpr
):
    e = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)
    n = tl.program_id(1) * N + tl.arange(0, N)
    k = e[:, None] * H + n[None, :]
    valid = (e[:, None] < E) & (n[None, :] < H)
    d = tl.load(D + k, valid, 0.0)
    # Evaluate the tiny GEMV in registers. W is pre-transposed, row contiguous.
    acc = tl.full((M, N), 0.0, tl.float32)
    if BACK:
        g = tl.load(Y + k, valid, 0.0)
        gd = g * d
    for t in tl.static_range(8):
        r = tl.load(R + 8 * e + t, e < E, 0.0)
        w = tl.load(W + H * t + n, n < H, 0.0)
        acc = tl.fma(r[:, None], w[None, :], acc)
        if BACK:
            dr = tl.sum(gd * w[None, :], 1)
            tl.store(GR + 8 * e + t, dr, e < E)
    acc += tl.load(B + n, n < H, 0.0)[None, :]
    if BACK:
        tl.store(GD + k, g * acc, valid)
    else:
        tl.store(Y + k, d * acc, valid)


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, d, w, b):
        ctx.save_for_backward(r, d, w, b)
        e, h = d.shape
        y = torch.empty_like(d)
        if e:
            _gate[(triton.cdiv(e, 16), triton.cdiv(h, 128))](
                r, d, w, b, y, r, d, e, h, False, 16, 128, num_warps=4
            )
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        r, d, w, b = ctx.saved_tensors
        dr, dd = torch.empty_like(r), torch.empty_like(d)
        e, h = d.shape
        if e:
            # Each row has one owner, including all eight reductions.
            _gate[(e, 1)](
                r,
                d,
                w,
                b,
                grad.contiguous(),
                dr,
                dd,
                e,
                h,
                True,
                1,
                triton.next_power_of_2(h),
                num_warps=4,
            )
        return dr, dd, None, None


def radial_gate(layer, radial, projected):
    if not hasattr(layer, "_gate_w"):
        return layer.rbf_proj(radial) * projected
    if radial.shape != (projected.size(0), 8) or projected.size(1) != layer._gate_w.size(1):
        raise ValueError("Unexpected radial gate shape")
    return _Gate.apply(radial.contiguous(), projected.contiguous(), layer._gate_w, layer.rbf_proj.bias)
