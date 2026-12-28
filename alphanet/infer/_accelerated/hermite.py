"""Frozen cubic tables of AlphaNet's distance-only features and their first derivatives.

The 352 environment-dependent features are kept exact. All coefficients are
formed in FP64 *before* rounding, including the small high-order terms.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.radial_rank import samples


@torch.no_grad()
def install_table(model, density=256):
    if not hasattr(model, "_radial_basis") or model.cutoff != 5:
        raise ValueError("Use AlphaNet with a validated rank-32 basis")
    if density not in (64, 128, 256, 512, 1024):
        raise ValueError("Use a power-of-two mesh")
    if getattr(model, "cinf", False):
        # Keep the compact distance interface for stripes and streamed
        # domains, but never interpolate a C∞ model with C¹ cubics.
        model._radial_table = None
        return
    # Include an interval above cutoff for distances rounded up by FP32.
    grid = torch.arange(5 * density + 2, dtype=torch.float64, device="cpu")[:, None] / density
    grid[0] = 1.0e-9
    y, dy = samples(model, grid)
    dy[0].zero_()  # removable origin for this even function
    v = model._radial_basis.detach().cpu().double()
    y = torch.cat((y, y @ v.T), dim=1)
    dy = torch.cat((dy, dy @ v.T), dim=1) / density
    change = y[1:] - y[:-1]
    table = torch.stack(
        (y[:-1], dy[:-1], 3 * change - 2 * dy[:-1] - dy[1:], dy[:-1] + dy[1:] - 2 * change), dim=1
    )
    if table.shape[2] != 216 or not torch.isfinite(table).all():
        raise ValueError("Invalid AlphaNet coefficient table")
    model._radial_table = table.to(model.a).contiguous()
    model._grid_density = density


@triton.jit
def _poly(
    R,
    TABLE,
    OUT,
    DR,
    N,
    START: tl.constexpr,
    WIDTH: tl.constexpr,
    STEP: tl.constexpr,
    BACK: tl.constexpr,
    M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = (tl.program_id(0) * M + tl.arange(0, M)).to(tl.int64)
    i = tl.arange(0, BLOCK)
    x = tl.load(R + e, e < N, 0.0) * STEP
    good = (x >= 0.0) & (x <= 5 * STEP + 1.0)
    idx = tl.minimum(tl.where(good, x, 0.0).to(tl.int32), 5 * STEP)
    t = (x - idx)[:, None]
    offset = (idx * 864 + START)[:, None] + i[None, :]
    mask = (e[:, None] < N) & (i[None, :] < WIDTH)
    a1 = tl.load(TABLE + offset + 216, mask, 0.0)
    a2 = tl.load(TABLE + offset + 432, mask, 0.0)
    a3 = tl.load(TABLE + offset + 648, mask, 0.0)
    dst = e[:, None] * WIDTH + i[None, :]
    if BACK:
        go = tl.load(OUT + dst, mask, 0.0)
        deriv = tl.fma(tl.fma(3.0 * a3, t, 2.0 * a2), t, a1)
        grad = tl.sum(deriv * go, 1) * STEP
        tl.store(DR + e, tl.where(good, grad, float("nan")), e < N)
    else:
        a0 = tl.load(TABLE + offset, mask, 0.0)
        val = tl.fma(tl.fma(tl.fma(a3, t, a2), t, a1), t, a0)
        tl.store(OUT + dst, tl.where(good[:, None], val, float("nan")), mask)


def _run(r, table, out, grad, density, start, width):
    block = triton.next_power_of_2(width)
    rows = 1024 // block
    if r.numel():
        _poly[(triton.cdiv(r.numel(), rows),)](
            r,
            table,
            out,
            r if grad is None else grad,
            r.numel(),
            start,
            width,
            density,
            grad is not None,
            rows,
            block,
            num_warps=4,
        )


class _Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, r, table, density, start, width):
        ctx.save_for_backward(r, table)
        ctx.params = density, start, width
        out = r.new_empty((r.numel(), width))
        _run(r, table, out, None, *ctx.params)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        r, table = ctx.saved_tensors
        dr = torch.empty_like(r)
        _run(r, table, grad.contiguous(), dr, *ctx.params)
        return dr, None, None, None, None


def _analytic(model, distance, start, width):
    """Frozen radial map. Evaluate the MLP and the cutoff at the actual radius."""
    from alphanet.models.phase import envelope

    raw = model.radial_emb(distance)
    if start == 176:
        return raw
    bounds = envelope(distance, model.cutoff, model.phase_width, torch, True)
    hidden = model.radial_lin(raw) * bounds[:, None]
    if width == 176:
        return hidden
    features = torch.cat((hidden, raw), 1)
    reduced = torch.nn.functional.linear(features, model._radial_basis)
    return reduced if start == 184 else torch.cat((features, reduced), 1)


class _Analytic(torch.autograd.Function):
    """Keep only the radii between forward and backward for frozen C∞ models."""

    @staticmethod
    def forward(ctx, model, distance, start, width):
        ctx.model = model
        ctx.params = start, width
        ctx.save_for_backward(distance)
        return _analytic(model, distance, start, width)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (distance,) = ctx.saved_tensors
        with torch.enable_grad():
            r = distance.detach().requires_grad_(True)
            outputs = _analytic(ctx.model, r, *ctx.params)
            (dr,) = torch.autograd.grad(outputs, r, grad)
        return None, dr, None, None


def lookup(model, distances, start, width):
    """Internal only. Expects distances from a graph clipped at the 5 A cutoff."""
    if distances.ndim != 1 or distances.dtype != torch.float32 or not distances.is_cuda:
        raise ValueError("Expected a CUDA FP32 vector of distances")
    if (start, width) not in ((0, 176), (176, 8), (184, 32), (0, 216)):
        raise ValueError("Invalid table slice")
    if getattr(model, "cinf", False):
        return _Analytic.apply(model, distances, start, width)
    return _Lookup.apply(distances.contiguous(), model._radial_table, model._grid_density, start, width)
