"""Opt-in node transforms and a first-order complex matrix-vector VJP.

The first two output blocks of FTE.xvec_proj are always summed. Fold their
weights and biases once after loading. Optional three-product matrix multiplies
use the same FP16x3 decomposition as the directional projection. No atom types
or geometries are used for calibration. Rounding can affect sensitivity near
zero complex amplitudes. Check atom forces on representative snapshots.
"""

from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.split_gemm import _run
from alphanet.models.fte import interaction, projection_pair

# Node linear layers, quantum matrix projection, fused complex normalization.
VARIANTS = {
    "a": ("fold", "base", False),
    "b": ("split", "base", False),
    "c": ("base", "split", False),
    "d": ("base", "stack", True),
    "e": ("split", "split", True),
    "f": ("split", "split", False),
    "g": ("split", "stack", True),
    "h": ("base", "double", False),
}


def _packed(w):
    def split(t):
        v = t.detach().contiguous() * 1024.0
        if not bool((v.abs().max() <= 65504.0).item()):
            raise ValueError("Weight outside scaled FP16 range")
        hi = v.half()
        return hi, (v - hi.float()).half()

    return split(w), split(w.T)


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, bias):
        fwd, ctx.bwd = weights
        ctx.shape = x.shape
        flat = x.reshape(-1, x.size(-1))
        out = _run(flat, fwd, x if bias is None else bias, x, int(bias is not None), True)
        return out.reshape(*x.shape[:-1], out.size(-1))

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        dx = _run(g.reshape(-1, g.size(-1)), ctx.bwd, g, g, 0, True)
        return dx.view(ctx.shape), None, None


class _MLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spec, save):
        (a, at), (b, bt), ba, bb = spec
        z = x.new_empty(len(x), a[0].size(0)) if save else x
        h = _run(x, a, ba, z, 3 if save else 2, True)
        y = _run(h, b, bb, h, 1, True)
        if save:
            ctx.save_for_backward(z)
            ctx.at, ctx.bt = at, bt
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        (z,) = ctx.saved_tensors
        dh = _run(g, ctx.bt, z, z, 4, True)
        return _run(dh, ctx.at, z, z, 0, True), None, None


def _mlp(self, x):
    return _MLP.apply(x, self._plan32, torch.is_grad_enabled() and x.requires_grad)


def _fte(self, x, vec):
    if self._v32 is not None:
        v = _Linear.apply(vec, self._v32, None)
    else:
        v = self.vec_proj(vec)
    v1, v2 = v.chunk(2, -1)
    normalized = getattr(self, "normalized_fte", False)
    if normalized:
        v1, v2 = projection_pair(v1, v2, self.inv_sqrt_h, torch)
    weight = torch.cat((x, v1.square().sum(1)), dim=-1)
    if self._v32 is not None:
        a, b = self.xvec_proj(weight).chunk(2, -1)
    else:
        h = self.xvec_proj[1](self.xvec_proj[0](weight))
        a, b = F.linear(h, *self._fold32).chunk(2, -1)
    if normalized:
        return interaction(a, b, v1, v2, self.inv_sqrt_h, torch)
    ds = (a + (v1 * v2).sum(1) * self.inv_sqrt_h) * self.inv_sqrt_2
    return ds, b.unsqueeze(1) * v2


@triton.jit
def _complex(
    M, R, I, YR, YI, LEN, GR, GI, DM, DR, DI, EPS, C: tl.constexpr, T: tl.constexpr, BACK: tl.constexpr
):
    site = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, T)
    off = site * C + h
    mat = site * (2 * C * C) + h[:, None] * C + h[None, :]
    ok = h < C
    good = ok[:, None] & ok[None, :]
    r = tl.load(R + off, ok, 0.0)
    i = tl.load(I + off, ok, 0.0)
    mr = tl.load(M + mat, good, 0.0)
    mi = tl.load(M + mat + C * C, good, 0.0)
    if not BACK:
        yr = tl.sum(mr * r[None, :], 1) - tl.sum(mi * i[None, :], 1)
        yi = tl.sum(mr * i[None, :], 1) + tl.sum(mi * r[None, :], 1)
        d = tl.sqrt(yr * yr + yi * yi) + EPS
        tl.store(YR + off, yr / d, ok)
        tl.store(YI + off, yi / d, ok)
        tl.store(LEN + off, d, ok)
    else:
        yr = tl.load(YR + off, ok, 0.0)
        yi = tl.load(YI + off, ok, 0.0)
        d = tl.load(LEN + off, ok, 1.0)
        gr = tl.load(GR + off, ok, 0.0)
        gi = tl.load(GI + off, ok, 0.0)
        # y=a/(|a|+eps). The norm has zero subgradient at zero.
        correction = tl.where(d > EPS, d / tl.maximum(d - EPS, 1.0e-30), 0.0)
        radial = (gr * yr + gi * yi) * correction
        dr = (gr - yr * radial) / d
        di = (gi - yi * radial) / d
        tl.store(DM + mat, dr[:, None] * r[None, :] + di[:, None] * i[None, :], good)
        tl.store(DM + mat + C * C, di[:, None] * r[None, :] - dr[:, None] * i[None, :], good)
        tl.store(DR + off, tl.sum(mr * dr[:, None] + mi * di[:, None], 0), ok)
        tl.store(DI + off, tl.sum(mr * di[:, None] - mi * dr[:, None], 0), ok)


class _Complex(torch.autograd.Function):
    @staticmethod
    def forward(ctx, m, r, i, eps):
        n, c = r.shape
        if (
            m.shape != (n, 2 * c * c)
            or m.dtype != torch.float32
            or c != 24
            or not m.is_contiguous()
            or i.shape != r.shape
            or not r.is_contiguous()
            or not i.is_contiguous()
        ):
            raise ValueError("Expected packed AlphaNet node matrices with 24 quantum channels")
        outs = [torch.empty_like(r) for _ in range(3)]
        if n:
            _complex[(n,)](m, r, i, *outs, m, m, m, m, m, eps, c, 32, False, num_warps=4)
        ctx.eps = eps
        ctx.save_for_backward(m, r, i, *outs)
        ctx.mark_non_differentiable(outs[2])
        return tuple(outs)

    @staticmethod
    @once_differentiable
    def backward(ctx, gr, gi, _):
        m, r, i, yr, yi, d = ctx.saved_tensors
        n, c = r.shape
        grads = [torch.empty_like(v) for v in (m, r, i)]
        if n:
            _complex[(n,)](
                m,
                r,
                i,
                yr,
                yi,
                d,
                gr.contiguous(),
                gi.contiguous(),
                *grads,
                ctx.eps,
                c,
                32,
                True,
                num_warps=4,
            )
        return *grads, None


def quantum(fte, s, r, i, eps):
    variant, weight, fused = fte._q32
    if variant == "split":
        m = _Linear.apply(s, weight, None)
    elif variant == "double":
        m = F.linear(s.double(), weight)
    else:
        m = F.linear(s, weight)
    if fused:
        return _Complex.apply(m, r.contiguous(), i.contiguous(), eps)
    c = r.size(1)
    mr, mi = m.view(len(m), 2, c, c).unbind(1)
    r, i = r.to(m).unsqueeze(-1), i.to(m).unsqueeze(-1)
    a = (mr.bmm(r) - mi.bmm(i)).squeeze(-1)
    b = (mr.bmm(i) + mi.bmm(r)).squeeze(-1)
    norm = torch.linalg.vector_norm(torch.stack((a, b), -1), dim=-1) + eps
    return (a / norm).to(s), (b / norm).to(s), norm


@torch.no_grad()
def install(model, key):
    if (
        key not in VARIANTS
        or model.training
        or model.hidden_channels != 176
        or model.chi1 != 24
        or model._fast_mode != "fp3"
        or hasattr(model, "_edge_graph")
        or torch.is_autocast_enabled()
    ):
        raise ValueError("Node schedules are for uncaptured frozen FP32 AlphaNet")

    def setup(seq, w, b):
        seq._plan32 = (_packed(seq[0].weight), _packed(w), seq[0].bias, b)
        seq.forward = MethodType(_mlp, seq)

    node, q, fused = VARIANTS[key]
    for k, fte in enumerate(model.FTEs):
        if node != "base":
            p = fte.xvec_proj[2]
            a, b, c = p.weight.chunk(3, dim=0)
            u, v, t = p.bias.chunk(3, dim=0)
            w, bb = torch.cat((a + b, c), 0), torch.cat((u + v, t), 0)
            fte._fold32 = w, bb
            fte._v32 = None
            if node == "split":
                fte._v32 = _packed(fte.vec_proj.weight)
                setup(fte.xvec_proj, w, bb)
                x = model.message_layers[k].x_proj
                setup(x, x[2].weight, x[2].bias)
            fte.forward = MethodType(_fte, fte)
        if q != "base":
            w = torch.cat((model.kernels_real[k].flatten(1), model.kernels_imag[k].flatten(1)), 1)
            w = w.T.contiguous()
            fte._q32 = q, (_packed(w) if q == "split" else w.double() if q == "double" else w), fused
    return model
