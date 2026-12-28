"""AlphaNet embedding reductions with a direct Hermite distance and direction VJP.

Only for the frozen 176-channel model with the existing FP32 cubic table.
Each reduction saves its node inputs and narrow geometry. Neither keeps an
edge-by-channel array for backward. An optional transient prefix shares the
forward table values between the scalar and vector stages.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _radial(T, x, h, mask, STEP: tl.constexpr, VALUE: tl.constexpr, DERIV: tl.constexpr):
    # Identical interval, endpoint guard, FMA order and units to hermite4._poly.
    good = (x >= 0.0) & (x <= 5 * STEP + 1.0)
    idx = tl.minimum(tl.where(good, x, 0.0).to(tl.int32), 5 * STEP)
    t = x - idx
    off = idx * 864 + h
    a1 = tl.load(T + off + 216, mask, 0.0)
    a2 = tl.load(T + off + 432, mask, 0.0)
    a3 = tl.load(T + off + 648, mask, 0.0)
    val = a1
    deriv = a1
    if VALUE:
        a0 = tl.load(T + off, mask, 0.0)
        val = tl.fma(tl.fma(tl.fma(a3, t, a2), t, a1), t, a0)
        val = tl.where(good, val, float("nan"))
    if DERIV:
        deriv = tl.fma(tl.fma(3.0 * a3, t, 2.0 * a2), t, a1)
        deriv = tl.where(good, deriv, float("nan"))
    return val, deriv


@triton.jit(do_not_specialize=["E", "KEEP"])
def _forward(
    X,
    R,
    U,
    I,
    J,
    T,
    CACHE,
    Y,
    E,
    KEEP,
    STEP: tl.constexpr,
    D: tl.constexpr,
    SHARE: tl.constexpr,
    BH: tl.constexpr,
):
    start = tl.program_id(0) * 4
    e = (start + tl.arange(0, 4)).to(tl.int64)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    ok = e < E
    mask = ok[:, None] & (h[None, :] < 176)
    first = tl.load(I + start).to(tl.int64)
    i = tl.load(I + e, ok, 0).to(tl.int64)
    j = tl.load(J + e, ok, 0).to(tl.int64)
    mixed = tl.max((ok & (i != first)).to(tl.int32), 0)
    ptr = e[:, None] * 176 + h[None, :]
    if SHARE and D == 3:
        value = tl.load(CACHE + ptr, mask, 0.0)
    else:
        x = tl.load(R + e, ok, 0.0) * STEP
        value, _ = _radial(T, x[:, None], h[None, :], mask, STEP, True, False)
        if SHARE:
            tl.store(CACHE + ptr, value, mask & (e[:, None] < KEEP))
    source = tl.load(X + j[:, None] * 176 + h[None, :], mask, 0.0)
    # Four adjacent bonds usually share a receiver. Arbitrary order and
    # partial groups are legal, including a final group of just one bond.
    for k in tl.static_range(D):
        if D == 3:
            u = tl.load(U + 3 * e + k, ok, 0.0)
            message = (value * u[:, None]) * source
        else:
            message = value * source
        if mixed == 0:
            out = first * (D * 176) + k * 176 + h
            tl.atomic_add(Y + out, tl.sum(message, 0), h < 176, sem="relaxed")
        else:
            out_all = i[:, None] * (D * 176) + k * 176 + h[None, :]
            tl.atomic_add(Y + out_all, message, mask, sem="relaxed")


@triton.jit
def _backward(
    X, R, U, I, J, T, G, DX, DR, DU, STEP: tl.constexpr, D: tl.constexpr, NEED_X: tl.constexpr
):
    # A program owns all channels of one edge. Only the node VJP scatters.
    e = tl.program_id(0).to(tl.int64)
    i = tl.load(I + e).to(tl.int64)
    j = tl.load(J + e).to(tl.int64)
    h = tl.arange(0, 256)
    mask = h < 176
    x = tl.load(X + j * 176 + h, mask, 0.0)
    val, deriv = _radial(T, tl.load(R + e) * STEP, h, mask, STEP, D == 3, True)
    if D == 3:
        dx = tl.full((256,), 0.0, tl.float32)
        db = tl.full((256,), 0.0, tl.float32)
        for k in tl.static_range(3):
            g = tl.load(G + i * 528 + k * 176 + h, mask, 0.0)
            u = tl.load(U + 3 * e + k)
            gx = g * x
            db += gx * u
            if NEED_X:
                dx += (g * val) * u
            tl.store(DU + 3 * e + k, tl.sum(gx * val, 0))
        if NEED_X:
            tl.atomic_add(DX + j * 176 + h, dx, mask, sem="relaxed")
    else:
        # Neighbor species embeddings are constants. There is no direction
        # input or derivative here, and the Hermite constant term is unused.
        db = tl.load(G + i * 176 + h, mask, 0.0) * x
    tl.store(DR + e, tl.sum(db * deriv, 0) * STEP)


class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dist, direction, i, j, table, step, count, keep, cache, bh):
        dim = 1 if direction is None else 3
        out = x.new_zeros((count, dim, 176))
        # This temporary is a separate non-differentiable output. The second
        # call differentiates its own dist input directly and never saves it.
        temporary = x.new_empty((keep, 176)) if keep else None
        ctx.set_materialize_grads(False)
        if keep:
            ctx.mark_non_differentiable(temporary)
            cache = temporary
        ctx.save_for_backward(x, dist, direction, i, j, table)
        ctx.step = step
        e = len(dist)
        if isinstance(bh, tuple):
            from alphanet.infer._accelerated.sorted_receivers import embed

            if cache is not None or keep:
                raise ValueError("Ordered embedding does not accept a shared edge cache")
            embed(x, dist, direction, j, bh, table, out, step, dim)
        elif e:
            _forward[(triton.cdiv(e, 4), triton.cdiv(176, bh))](
                x,
                dist,
                dist if direction is None else direction,
                i,
                j,
                table,
                dist if cache is None else cache,
                out,
                e,
                keep,
                step,
                dim,
                cache is not None,
                bh,
                num_warps=1,
            )
        return out, temporary

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, unused):
        if grad is None:
            return (None,) * 11
        x, dist, direction, i, j, table = ctx.saved_tensors
        vector = direction is not None
        dx = torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        dr = torch.empty_like(dist)
        du = torch.empty_like(direction) if vector else None
        if len(dist):
            _backward[(len(dist),)](
                x,
                dist,
                direction if vector else dist,
                i,
                j,
                table,
                grad.contiguous(),
                dx if dx is not None else x,
                dr,
                du if vector else dr,
                ctx.step,
                3 if vector else 1,
                dx is not None,
                num_warps=2,
            )
        return dx, dr, du, None, None, None, None, None, None, None, None


def embeddings(model, z, z0, edges, dist, direction, ns, nv, ms, variant=0, ordered=None):
    """Return scalar states on ns nodes and vector states on nv nodes.

    As in cone6, edges=(sender, receiver). All receivers must lie in [0, ns).
    The first ms edges use senders in [0, ns) and receivers in [0, nv).
    ns=nr[depth+1], nv=nr[depth], ms=ne[depth+1]. For a full graph use
    ns=nv=len(z) and ms=len(dist). No host synchronization or graph sorting.

    Variants 0 and 2 use no wide edge buffers. Variants 1 and 3 share a
    temporary [ms,176] prefix only during forward. Channel widths are 64
    for 0/1 and 32 for 2/3. Supports first geometry derivatives only.
    """
    if (
        model.training
        or model.hidden_channels != 176
        or not hasattr(model, "_radial_table")
        or torch.is_autocast_enabled()
        or variant not in (0, 1, 2, 3)
    ):
        raise ValueError("Expected frozen FP32 AlphaNet with +lut and variant 0..3")
    table, step = model._radial_table, model._grid_density
    if (
        not 0 <= nv <= ns <= len(z)
        or not 0 <= ms <= len(dist)
        or z0.shape != (len(z), 176)
        or edges.shape != (2, len(dist))
        or dist.ndim != 1
        or direction.shape != (len(dist), 3)
        or not dist.is_cuda
        or edges.device != dist.device
        or edges.dtype not in (torch.int32, torch.int64)
        or any(
            t.device != dist.device or t.dtype != torch.float32 for t in (z0, dist, direction, table)
        )
    ):
        raise ValueError("Invalid embedding geometry or cone dimensions")
    bh = ordered if ordered is not None else (64 if variant < 2 else 32)
    j, i = edges[0].contiguous(), edges[1].contiguous()
    dist = dist.contiguous()
    emb = model.neighbor_emb
    neighbors = emb.ln_emb(emb.embedding(z)).contiguous()
    if neighbors.requires_grad:
        raise ValueError("Neighbor species weights must be frozen")
    ds, temporary = _Gather.apply(
        neighbors, dist, None, i, j, table, step, ns, ms if variant % 2 else 0, None, bh
    )
    s0 = z0[:ns] + ds[:, 0]
    del ds
    transformed = model.S_vector.lin1(s0).contiguous()
    sij, _ = _Gather.apply(
        transformed,
        dist[:ms],
        direction[:ms].contiguous(),
        i[:ms],
        j[:ms],
        table,
        step,
        nv,
        0,
        temporary,
        bh,
    )
    return s0, sij
