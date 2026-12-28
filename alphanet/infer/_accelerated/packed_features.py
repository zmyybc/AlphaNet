"""One pass to construct the reduced AlphaNet descriptor, with geometry VJP."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _pack(A, B, W, R, Y, DA, DB, DW, DR, BACK: tl.constexpr):
    e = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 256)
    t = tl.arange(0, 32)
    f = tl.load(W + e)
    ac = e * 176 + c
    yc = e * 384 + c
    if BACK:
        x = tl.load(Y + yc, c < 176, 0.0)
        y = tl.load(Y + yc + 176, c < 176, 0.0)
        a = tl.load(A + ac, c < 176, 0.0)
        b = tl.load(B + ac, c < 176, 0.0)
        tl.store(DA + ac, x * f, c < 176)
        tl.store(DB + ac, y * f, c < 176)
        tl.store(DR + e * 32 + t, tl.load(Y + e * 384 + 352 + t))
        tl.store(DW + e, tl.sum(x * a + y * b, 0))
    else:
        tl.store(Y + yc, tl.load(A + ac, c < 176, 0.0) * f, c < 176)
        tl.store(Y + yc + 176, tl.load(B + ac, c < 176, 0.0) * f, c < 176)
        tl.store(Y + e * 384 + 352 + t, tl.load(R + e * 32 + t))


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, bounds, reduced):
        ctx.save_for_backward(a, b, bounds)
        y = a.new_empty((a.size(0), 384))
        if a.size(0):
            _pack[(a.size(0),)](a, b, bounds, reduced, y, a, b, bounds, reduced, False, num_warps=2)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        a, b, w = ctx.saved_tensors
        da, db, dw = torch.empty_like(a), torch.empty_like(b), torch.empty_like(w)
        dr = a.new_empty((a.size(0), 32))
        if a.size(0):
            _pack[(a.size(0),)](a, b, w, dr, grad.contiguous(), da, db, dw, dr, True, num_warps=2)
        return da, db, dw, dr


def pack_features(a, b, w, r):
    n = a.size(0)
    if a.shape != (n, 176) or b.shape != a.shape or w.shape != (n, 1) or r.shape != (n, 32):
        raise ValueError("Unexpected AlphaNet edge shape")
    return _Pack.apply(a.contiguous(), b.contiguous(), w.contiguous(), r.contiguous())
