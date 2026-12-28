"""Optional bounded scalarization approximation for the frozen AlphaNet checkpoint.

Chebyshev interpolation of individual shifted SiLU activations on a small
interval is collapsed into one three-variable polynomial. Outside the trust
region use the original MLP. Within the transition include the derivative of
the cubic blending function. This is a first-derivative inference path only.
"""

import math

import numpy as np
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.local_jac import _vjp


@torch.no_grad()
def install(model, degree=5, threshold=0.16):
    if degree not in (3, 4, 5, 6, 7) or not (0.03 <= threshold <= 0.5):
        raise ValueError("Use a degree from 3 to 7, with threshold .03 to .5")
    lin = model.lin
    if model.training or any(x.requires_grad for x in lin.parameters()):
        raise ValueError("Polynomial inference requires frozen parameters")
    if (
        not isinstance(lin[1], torch.nn.SiLU)
        or lin[0].weight.shape != (44, 3)
        or lin[2].weight.shape != (1, 44)
    ):
        raise ValueError("Expected the AlphaNet scalarization MLP")
    w, b, v, c = (
        x.detach().double().cpu().numpy()
        for x in (lin[0].weight, lin[0].bias, lin[2].weight, lin[2].bias)
    )
    # Per-hidden-unit polynomial in u=w@p, evaluated and combined in FP64.
    u = threshold * np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1))
    z = u[:, None] + b[None, :]
    coef = np.linalg.solve(np.vander(u, degree + 1, increasing=True), z / (1.0 + np.exp(-z)))
    coef *= v
    tab = []
    for i in range(degree, -1, -1):
        for j in range(degree - i, -1, -1):
            for k in range(degree - i - j, -1, -1):
                n = i + j + k
                mult = math.comb(n, i) * math.comb(n - i, j)
                value = mult * np.sum(coef[n] * w[:, 0] ** i * w[:, 1] ** j * w[:, 2] ** k)
                if n == 0:
                    value += c.item()
                if n == 1 and i == 1:
                    value += 1.0
                tab.append(value)
    scales = (np.max(np.abs(w), axis=0) / threshold).tolist()
    model._poly7 = (
        torch.tensor(tab, dtype=torch.float32, device=model.a.device),
        degree,
        tuple(scales),
    )
    return model


@triton.jit
def _horner(T, x, y, z, DEG: tl.constexpr, BH: tl.constexpr, JAC: tl.constexpr):
    v = tl.full((BH,), 0.0, tl.float32)
    dx = tl.full((BH,), 0.0, tl.float32)
    dy = tl.full((BH,), 0.0, tl.float32)
    dz = tl.full((BH,), 0.0, tl.float32)
    for a in tl.static_range(DEG + 1):
        by = tl.full((BH,), 0.0, tl.float32)
        by_y = tl.full((BH,), 0.0, tl.float32)
        by_z = tl.full((BH,), 0.0, tl.float32)
        for b in tl.static_range(a + 1):
            bz = tl.full((BH,), 0.0, tl.float32)
            bz_z = tl.full((BH,), 0.0, tl.float32)
            for c in tl.static_range(b + 1):
                if JAC:
                    bz_z = bz_z * z + bz
                bz = bz * z + tl.load(T + a * (a + 1) * (a + 2) // 6 + b * (b + 1) // 2 + c)
            if JAC:
                by_y = by_y * y + by
                by_z = by_z * y + bz_z
            by = by * y + bz
        if JAC:
            dx = dx * x + v
            dy = dy * x + by_y
            dz = dz * x + by_z
        v = v * x + by
    return v, dx, dy, dz


@triton.jit
def _full(W, B, V, C, x, y, z, BH: tl.constexpr, JAC: tl.constexpr):
    result = tl.full((BH,), 0.0, tl.float32)
    dx = tl.full((BH,), 0.0, tl.float32)
    dy = tl.full((BH,), 0.0, tl.float32)
    dz = tl.full((BH,), 0.0, tl.float32)
    for base in tl.static_range(0, 44, 16):
        q = base + tl.arange(0, 16)
        a = tl.load(W + 3 * q, q < 44, 0.0)
        b = tl.load(W + 3 * q + 1, q < 44, 0.0)
        c = tl.load(W + 3 * q + 2, q < 44, 0.0)
        bias = tl.load(B + q, q < 44, 0.0)
        w = tl.load(V + q, q < 44, 0.0)
        arg = (
            a[:, None] * x[None, :] + b[:, None] * y[None, :] + c[:, None] * z[None, :] + bias[:, None]
        )
        sig = tl.sigmoid(arg)
        result += tl.sum(w[:, None] * arg * sig, 0)
        if JAC:
            g = (w[:, None] * sig) * (1.0 + arg * (1.0 - sig))
            dx += tl.sum(a[:, None] * g, 0)
            dy += tl.sum(b[:, None] * g, 0)
            dz += tl.sum(c[:, None] * g, 0)
    return result + tl.load(C) + x, dx + 1.0, dy, dz


@triton.jit
def _eval7(
    S,
    F,
    I,
    J,
    W,
    B,
    V,
    C,
    T,
    A,
    D,
    P,
    H: tl.constexpr,
    SCALE: tl.constexpr,
    DEG: tl.constexpr,
    AX: tl.constexpr,
    AY: tl.constexpr,
    AZ: tl.constexpr,
    BH: tl.constexpr,
    JAC: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    side = tile % 2
    h = tile // 2 * BH + tl.arange(0, BH)
    mask = h < H
    idx = tl.where(side == 0, tl.load(I + e), tl.load(J + e)).to(tl.int64)
    pos = idx * (3 * H) + h
    s0 = tl.load(S + pos, mask, 0.0)
    s1 = tl.load(S + pos + H, mask, 0.0)
    s2 = tl.load(S + pos + 2 * H, mask, 0.0)
    f = F + 9 * e
    x = tl.load(f) * s0 + tl.load(f + 3) * s1 + tl.load(f + 6) * s2
    p1 = tl.load(f + 1) * s0 + tl.load(f + 4) * s1 + tl.load(f + 7) * s2
    z = tl.load(f + 2) * s0 + tl.load(f + 5) * s1 + tl.load(f + 8) * s2
    y = p1 * p1
    t = AX * tl.abs(x) + AY * y + AZ * tl.abs(z)
    # The branch can differ between warps, never between lanes of one
    # polynomial. Blend each channel independently of neighboring values.
    if tl.max(t, 0) <= 0.75:
        value, dx, dy, dz = _horner(T, x, y, z, DEG, BH, JAC)
    else:
        ev, ex, ey, ez = _full(W, B, V, C, x, y, z, BH, JAC)
        # Restrict the polynomial inputs before evaluation even for a single
        # outlier lane. The learned activation is unmodified beyond t=1.
        px = tl.where(t < 1.0, x, 0.0)
        py = tl.where(t < 1.0, y, 0.0)
        pz = tl.where(t < 1.0, z, 0.0)
        approx, ux, uy, uz = _horner(T, px, py, pz, DEG, BH, JAC)
        u = tl.minimum(1.0, tl.maximum(0.0, 4.0 * t - 3.0))
        alpha = u * u * (3.0 - 2.0 * u)
        value = tl.where(t >= 1.0, ev, approx + alpha * (ev - approx))
        mix = 24.0 * u * (1.0 - u) * (ev - approx)
        sx = tl.where(x > 0.0, AX, tl.where(x < 0.0, -AX, 0.0))
        sz = tl.where(z > 0.0, AZ, tl.where(z < 0.0, -AZ, 0.0))
        dx = tl.where(t >= 1.0, ex, ux + alpha * (ex - ux) + mix * sx)
        dy = tl.where(t >= 1.0, ey, uy + alpha * (ey - uy) + mix * AY)
        dz = tl.where(t >= 1.0, ez, uz + alpha * (ez - uz) + mix * sz)
    tl.store(A + e * H + h, value * SCALE, mask & (side == 0))
    tl.store(D + e * H + h, value * SCALE, mask & (side == 1))
    if JAC:
        off = e * (6 * H) + side * (3 * H) + h
        tl.store(P + off, dx, mask)
        tl.store(P + off + H, (2.0 * p1) * dy, mask)
        tl.store(P + off + 2 * H, dz, mask)


class _Poly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, f, i, j, m, need):
        tab, degree, scales = m._poly7
        n, h = len(f), s.size(2)
        a = s.new_empty((n, h))
        d = torch.empty_like(a)
        p = s.new_empty((n, 2, 3, h)) if need else a
        if n:
            lin = m.lin
            _eval7[(n, 2 * triton.cdiv(h, 32))](
                s,
                f,
                i,
                j,
                lin[0].weight,
                lin[0].bias,
                lin[2].weight,
                lin[2].bias,
                tab,
                a,
                d,
                p,
                h,
                1.0 / math.sqrt(h),
                degree,
                *scales,
                32,
                need,
                num_warps=1,
            )
        if need:
            ctx.save_for_backward(s, f, i, j, p)
        return a, d

    @staticmethod
    @once_differentiable
    def backward(ctx, ga, gd):
        s, f, i, j, p = ctx.saved_tensors
        ds, df = torch.zeros_like(s), torch.empty_like(f)
        h = s.size(2)
        if len(f):
            _vjp[(len(f),)](
                s,
                f,
                i,
                j,
                p,
                ga.contiguous(),
                gd.contiguous(),
                ds,
                df,
                h,
                1.0 / math.sqrt(h),
                triton.next_power_of_2(h),
                num_warps=4,
            )
        return ds, df, None, None, None, None


def polynomial(m, sij, frame, i, j):
    needs = torch.is_grad_enabled() and (sij.requires_grad or frame.requires_grad)
    return _Poly.apply(sij.contiguous(), frame.contiguous(), i.contiguous(), j.contiguous(), m, needs)
