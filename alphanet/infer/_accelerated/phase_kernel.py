"""Frozen FP32 AlphaNet phase after weight folding, with first-order VJP.

Call install_phase_kernel after install_folded_phase on the final device.
The two narrow projections remain in cuBLAS. A single Triton launch evaluates
the diagonal activation, reductions, affine maps and phase. Backward recomputes
the phase from the narrow projections instead of saving per-edge fc activations.
"""

from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice


@triton.jit
def _flat_step(t):
    inside = (t > 0.0) & (t < 1.0)
    v = tl.where(inside, t, 0.5)
    p = 1.0 / v
    q = 1.0 / (1.0 - v)
    a = tl.exp(-p)
    b = tl.exp(-q)
    s = a + b
    value = tl.where(inside, a / s, tl.where(t >= 1.0, 1.0, 0.0))
    deriv = tl.where(inside, a * b / (s * s) * (p * p + q * q), 0.0)
    return value, deriv


@triton.jit
def _continued_phase(fi, fr, WIDTH: tl.constexpr, CINF: tl.constexpr):
    # Keep the formula in sync with alphanet.models.phase.continued_phase.
    radius2 = fr * fr + fi * fi
    active = radius2 > 2.5e-13
    x = tl.where(active, fr, 1.0)
    t = tl.maximum(0.0, tl.minimum(1.0, (radius2 - 2.5e-13) / 7.5e-13))
    if CINF:
        gate, dgate = _flat_step(t)
    else:
        gate = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        dgate = 30.0 * t * t * (1.0 - t) * (1.0 - t)
    a = libdevice.atan2(fi, tl.abs(x))
    u = tl.maximum(-1.0, tl.minimum(1.0, a / WIDTH))
    u2 = u * u
    h = u * (1.875 + u2 * (-1.25 + 0.375 * u2))
    dh = 1.875 * (1.0 - u2) * (1.0 - u2)
    if CINF:
        v = tl.abs(u)
        gap = 1.0 - v
        residual = gap * gap * gap * (1.0 + 1.125 * v + 0.375 * u2)
        middle = (v > 0.5) & (v < 1.0)
        y = tl.where(middle, v, 0.75)
        p = 1.0 / (y - 0.5)
        q = 1.0 / (1.0 - y)
        m = 1.0e-4 * tl.exp(2.0 - p) * q * q
        tail = tl.where(middle, tl.exp(-m), 0.0)
        sign = tl.where(u < 0.0, -1.0, 1.0)
        h = tl.where(v > 0.5, sign * (1.0 - residual * tail), h)
        dh = tl.where(v > 0.5, tail * (dh + residual * m * (p * p + 2.0 * q)), dh)
    value = tl.where(x < 0.0, 3.141592653589793 * h - a, a)
    # Derivative with respect to atan2, divided by the squared magnitude.
    slope = (3.141592653589793 / WIDTH) * dh
    angular = gate * tl.where(x < 0.0, 1.0 - slope, 1.0) / tl.where(active, radius2, 1.0)
    # d(gate)/d(fr,fi) contributes even where the angular derivative is zero.
    radial = (2.0 / 7.5e-13) * dgate * value
    return value * gate, angular, radial


@triton.jit(do_not_specialize=["E"])
def _phase(
    C,
    D,
    U,
    V,
    B,
    Y,
    DC,
    DD,
    E,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    BE: tl.constexpr,
    SMOOTH: tl.constexpr,
    WIDTH: tl.constexpr,
    CINF: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    # C[e, 2, K] stores real and imaginary components. D[e, K] is
    # pre-SiLU, so the same loads suffice for both passes.
    row = tl.program_id(0) * BE + tl.arange(0, BE)
    k = tl.arange(0, BK)
    n = tl.arange(0, BN)
    valid_k = (row[:, None] < E) & (k[None, :] < K)
    valid_n = (row[:, None] < E) & (n[None, :] < N)
    off_c = row[:, None] * (2 * K) + k[None, :]
    off_d = row[:, None] * K + k[None, :]
    cr = tl.load(C + off_c, valid_k, 0.0)
    ci = tl.load(C + off_c + K, valid_k, 0.0)
    d = tl.load(D + off_d, valid_k, 0.0)
    sig = tl.sigmoid(d)
    a = d * sig
    u = tl.load(U + n, n < N, 0.0)
    v = tl.load(V + n, n < N, 0.0)
    b = tl.load(B + n, n < N, 0.0)
    ar = tl.sum(cr * a, 1)
    ai = tl.sum(ci * a, 1)
    sr = tl.sum(cr, 1)
    si = tl.sum(ci, 1)
    fr = ar[:, None] * u[None, :] + sr[:, None] * v[None, :] + b[None, :]
    fi = ai[:, None] * u[None, :] + si[:, None] * v[None, :] + b[None, :]
    if SMOOTH:
        off = row[:, None] * (2 * N) + n[None, :]
        inv = tl.rsqrt(fr * fr + fi * fi + 1e-12)
    else:
        off = row[:, None] * N + n[None, :]
    if BACKWARD:
        g = tl.load(Y + off, valid_n, 0.0)
        if SMOOTH:
            gi = tl.load(Y + off + N, valid_n, 0.0)
            dot = (g * fr + gi * fi) * inv * inv
            gr = (g - dot * fr) * inv
            gi = (gi - dot * fi) * inv
        elif WIDTH > 0:
            _, angular, radial = _continued_phase(fi, fr, WIDTH, CINF)
            gr = g * (fr * radial - fi * angular)
            gi = g * (fi * radial + fr * angular)
        else:
            # Padded channels have fr=fi=0. Exclude them before division
            # to avoid NaNs in the reductions. Match atan2 at valid entries.
            inv_sq = 1.0 / tl.where(valid_n, fr * fr + fi * fi, 1.0)
            gr = -g * fi * inv_sq
            gi = g * fr * inv_sq
        dar = tl.sum(gr * u[None, :], 1)
        dai = tl.sum(gi * u[None, :], 1)
        dsr = tl.sum(gr * v[None, :], 1)
        dsi = tl.sum(gi * v[None, :], 1)
        da = cr * dar[:, None] + ci * dai[:, None]
        tl.store(DC + off_c, a * dar[:, None] + dsr[:, None], valid_k)
        tl.store(DC + off_c + K, a * dai[:, None] + dsi[:, None], valid_k)
        tl.store(DD + off_d, da * sig * (1.0 + d * (1.0 - sig)), valid_k)
    else:
        if SMOOTH:
            tl.store(Y + off, fr * inv, valid_n)
            tl.store(Y + off + N, fi * inv, valid_n)
        elif WIDTH > 0:
            value, _, _ = _continued_phase(fi, fr, WIDTH, CINF)
            tl.store(Y + off, value, valid_n)
        else:
            tl.store(Y + off, libdevice.atan2(fi, fr), valid_n)


def _run(saved, y, smooth, phase_width, cinf, dc=None, dd=None):
    c, d, u, v, bias = saved
    e, k = d.shape
    n = u.numel()
    if not e:
        return
    block = 32
    backward = dc is not None
    _phase[(triton.cdiv(e, block),)](
        c,
        d,
        u,
        v,
        bias,
        y,
        dc if backward else c,
        dd if backward else d,
        e,
        n,
        k,
        triton.next_power_of_2(n),
        triton.next_power_of_2(k),
        block,
        smooth,
        phase_width,
        cinf,
        backward,
        num_warps=4,
    )


class _Phase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, conv, diagonal, u, v, bias, smooth, phase_width, cinf):
        saved = conv, diagonal, u, v, bias
        ctx.save_for_backward(*saved)
        ctx.smooth = smooth
        ctx.phase_width = phase_width
        ctx.cinf = cinf
        out = conv.new_empty((conv.size(0), u.numel() * (2 if smooth else 1)))
        _run(saved, out, smooth, phase_width, cinf)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        saved = ctx.saved_tensors
        dc, dd = torch.empty_like(saved[0]), torch.empty_like(saved[1])
        _run(saved, grad.contiguous(), ctx.smooth, ctx.phase_width, ctx.cinf, dc, dd)
        return dc, dd, None, None, None, None, None, None


def _kernel_message(self, x, rbfh_ij):
    if self.training or torch.is_autocast_enabled():
        raise RuntimeError("Use the phase kernel only for frozen FP32 evaluation")
    conv = F.linear(x, self._phase_w, self._phase_b)
    d = self.diagonal(rbfh_ij)
    if conv.ndim != 2 or d.shape != (conv.size(0), self.chi2):
        raise ValueError("Expected one projection row per edge")
    return _Phase.apply(
        conv.contiguous(),
        d.contiguous(),
        self._phase_u.contiguous(),
        self._phase_v.contiguous(),
        self.fc_mps.bias.contiguous(),
        getattr(self, "smooth_angle", False),
        getattr(self, "phase_width", 0.0),
        getattr(self, "cinf", False),
    )


def install_phase_kernel(wrapper):
    """Install after folding. Use inference_only=False to reach _scalar_message."""
    for layer in wrapper.message_layers:
        if layer.training or any(p.requires_grad for p in layer.parameters()):
            raise ValueError("Phase kernel requires eval and frozen weights")
        if not hasattr(layer, "_phase_w") or not isinstance(layer.activation, torch.nn.SiLU):
            raise ValueError("Install folded weights first; only SiLU diagonals are supported")
        if not layer._phase_w.is_cuda or layer._phase_w.dtype != torch.float32:
            raise ValueError("Phase kernel requires CUDA FP32")
        if not (
            layer._phase_w.size(0) == 2 * layer.chi2
            and layer._phase_u.numel() == layer._phase_v.numel() == layer.fc_mps.bias.numel()
        ):
            raise ValueError("Unsupported folded phase dimensions")
        layer._scalar_message = MethodType(_kernel_message, layer)
    return wrapper
