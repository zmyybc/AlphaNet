"""Frozen AlphaNet projections with a single descriptor scale pass per domain.

Each projection returns a prefix view to the next layer. Autograd carries the
shorter descriptor adjoint back through this view. The final GEMM epilogue
adds it before the store, avoiding slice-backward zero fill and scatter-add
on the full first-layer edge count. There is no shared mutable gradient:
output and residual pointers always refer to disjoint allocations.
"""

import torch
import triton
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.projection_gemm import _pack_rows, _run
from alphanet.infer._accelerated.split_gemm import _row_scales

# The four numbers name (K tile, summation order) for first, second,
# backward SiLU and descriptor. No truncation of matrix rank.
REDUCTIONS = {
    "sum62a": ((32, 1),) * 4,
    "sum62b": ((32, 4),) * 4,
    "sum62c": ((64, 1),) * 4,
    "sum62d": ((64, 4),) * 4,
    "sum62e": ((16, 1),) * 4,
    "sum62f": ((32, 1), (32, 1), None, None),
    "sum62g": (None, None, (32, 1), (32, 1)),
    "sum68a": ((32, 5),) * 4,
    "sum68b": ((16, 5),) * 4,
    "sum68c": ((32, 6),) * 4,
    "sum68d": ((16, 6),) * 4,
    "sum68e": ((32, 4), (32, 4), None, None),
    "sum68f": (None, None, (32, 4), (32, 4)),
    "sum68g": ((32, 1), (32, 1), (32, 4), (32, 1)),
}


def schedule62(base, arithmetic):
    # At K=64 the extra storage of the four input planes can exceed
    # the SM budget at three stages. Lower the stage count where needed.
    if arithmetic is not None and arithmetic[0] == 64:
        bm, bn, nw, _, join = base or (64, 128, 4, 3, 0)
        return bm, bn, nw, 2, join
    return base


@torch.no_grad()
def prepare(x, variant):
    if (
        not x.is_cuda
        or x.dtype != torch.float32
        or x.shape[1:] != (384,)
        or not x.is_contiguous()
        or variant not in (0, 1)
    ):
        raise ValueError("Expected dense CUDA FP32 AlphaNet directional descriptors")
    m, k = x.shape
    scale = x.new_empty(m)
    split = x.new_empty((m, 2 * k), dtype=torch.float16) if variant else None
    if m:
        block = triton.next_power_of_2(k)
        if split is None:
            _row_scales[(m,)](x, scale, k, block)
        else:
            _pack_rows[(m,)](x, split, scale, k, block, num_warps=4)
    return scale, split


def prepare_gradient(g):
    if g.dtype != torch.float32 or g.shape[1:] != (528,) or not g.is_contiguous():
        raise ValueError("Expected a dense 528-column adjoint")
    scales = g.new_empty(len(g))
    if len(g):
        _row_scales[(len(g),)](g, scales, 528, 1024)
    return scales


class _Chain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj, keep, shared):
        ctx.set_materialize_grads(False)
        a, b, at, bt = proj._split_weights
        ctx.adj71 = getattr(proj, "_adj71", None)
        ctx.panel = getattr(proj, "_panel73", None)
        ctx.ops = ()
        if ctx.panel:
            from alphanet.infer._accelerated.panels import OPTIONS, run

            ctx.ops = OPTIONS[ctx.panel][2]
        ctx.cache50 = shared[2] if len(shared) >= 3 else None
        grid = shared[3] if len(shared) == 4 else None
        shared = shared[:2]
        tape = getattr(proj, "_tape34", "")
        halves = getattr(proj, "_pack35", "")
        fwd = halves in ("pack35a", "pack35c")
        ctx.back35 = halves in ("pack35b", "pack35c")
        if halves in ("pair59a", "pair59c"):
            fwd = 2
        if halves in ("pair59b", "pair59c"):
            ctx.back35 = 2
        predictor = getattr(proj, "_slope63", None)
        if predictor is not None and (grid is None or shared[1] is None or tape):
            raise ValueError("Use slope63 with a prepared split and radius indices")
        slopes = x.new_empty((9, len(x))) if predictor is not None else None
        z = x.new_empty(
            (len(x), 528), dtype=torch.int16 if tape or slopes is not None else torch.float32
        )
        low = torch.empty_like(z, dtype=torch.uint8) if tape == "tape34b" else None
        if hasattr(proj, "_center66"):
            from alphanet.infer._accelerated.radial_anchors import evaluate

            if slopes is not None or low is not None or halves or grid is None or shared[1] is None:
                raise ValueError("Use centered increments with the private chain241 interface")
            ctx.r3 = ctx.r4 = None
            y = evaluate(proj, shared, grid, (a, b), z)
            ctx.save_for_backward(z, *at, *bt, None, None, None)
            return y, x[:keep]
        first = second = None
        if getattr(proj, "_sched45", False):
            # Screened on 65,539, 387,072 and 1,114,057 rows. Preserve
            # 32-term reduction order and validate all partial maxima.
            if shared[1] is not None:
                first = (128, 64, 4, 3, 1)
            second = (64, 128, 4, 3, 1)
        if slopes is not None:
            low = predictor
        r1, r2, ctx.r3, ctx.r4 = getattr(proj, "_sum62", (None,) * 4)
        if 3 in ctx.ops:
            h = run(shared[1][: len(x)], a, proj[0].bias, z, 3, shared[0], ctx.panel)
            peaks = shared[0][: len(x)].reshape(1, -1)
        else:
            h, peaks = _run(
                x,
                a,
                proj[0].bias,
                z,
                3,
                "peaks",
                shared=shared,
                base=low,
                exchange=fwd,
                schedule=schedule62(first, r1),
                arithmetic=r1,
                slopes=slopes,
                grid_ids=grid,
            )
        if 1 in ctx.ops:
            y = run(h, b, proj[2].bias, h, 1, peaks, ctx.panel)
        else:
            y, _ = _run(
                h,
                b,
                proj[2].bias,
                h,
                1,
                "peaks",
                peaks,
                exchange=fwd,
                schedule=schedule62(second, r2),
                arithmetic=r2,
            )
        ctx.save_for_backward(z, *at, *bt, low, slopes, grid)
        return y, x[:keep]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, carry):
        z, a, ar, b, br, low, slopes, grid = ctx.saved_tensors
        if grad is None:
            # May arise when only a later layer's projection is requested.
            if carry is None:
                return None, None, None, None
            dx = carry.new_zeros((len(z), carry.size(1)))
            dx[: len(carry)].copy_(carry)
            return dx, None, None, None
        shared = None
        if ctx.cache50:
            # The only consumer in a direct cone is Transpose18. Reuse its
            # row scale only for the exact, unchanged tensor produced there.
            saved, version, scales = ctx.cache50.pop()
            if (
                grad.is_contiguous()
                and grad.data_ptr() == saved.data_ptr()
                and grad._version == version
                and grad.shape == saved.shape
            ):
                shared = (scales, None)
            del saved
        if 4 in ctx.ops:
            from alphanet.infer._accelerated.panels import run

            grad = grad.contiguous()
            scales = shared[0] if shared is not None else prepare_gradient(grad)
            h = run(grad, (b, br), z, z, 4, scales, ctx.panel)
            peaks = scales.reshape(1, -1)
        else:
            h, peaks = _run(
                grad,
                (b, br),
                z,
                z,
                4,
                "peaks",
                base=low,
                exchange=ctx.back35,
                shared=shared,
                schedule=schedule62(None, ctx.r3),
                arithmetic=ctx.r3,
                slopes=slopes,
                grid_ids=grid,
            )
        if 5 in ctx.ops:
            have = carry is not None and len(carry)
            dx = run(
                h, (a, ar), z, carry.contiguous() if have else z, 5 if have else 0, peaks, ctx.panel
            )
        elif ctx.adj71 is not None:
            from alphanet.infer._accelerated.angular_vjp import vjp

            dx = vjp(h, a, ar, peaks, carry, ctx.adj71)
        elif carry is not None and len(carry):
            dx, _ = _run(
                h,
                (a, ar),
                z,
                carry.contiguous(),
                5,
                "peaks",
                peaks,
                grid_ids=len(carry),
                exchange=ctx.back35,
                schedule=schedule62(None, ctx.r4),
                arithmetic=ctx.r4,
            )
        else:
            dx, _ = _run(
                h,
                (a, ar),
                z,
                z,
                0,
                "peaks",
                peaks,
                exchange=ctx.back35,
                schedule=schedule62(None, ctx.r4),
                arithmetic=ctx.r4,
            )
        return dx, None, None, None


def project(x, proj, keep, shared):
    if (
        keep < 0
        or keep > len(x)
        or proj.training
        or torch.is_autocast_enabled()
        or getattr(proj, "_gemm14", None) != "peaks"
    ):
        raise ValueError("Expected an ordered prefix of a frozen gemm_peaks projection")
    if hasattr(proj, "_split43"):
        from alphanet.infer._accelerated.split_projection import Project

        return Project.apply(x, proj, keep)
    return _Chain.apply(x, proj, keep, shared)
