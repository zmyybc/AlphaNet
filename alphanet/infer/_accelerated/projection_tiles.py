"""Narrow frozen AlphaNet projections and their first transposes on Ampere.

Call install(model, "tile", phase=False) after configure. Use linear(x, w, b)
for the two forward projections, transpose(g, w) in the fused radial VJP and
add_transpose_(scratch, g, w) in the original joint4 VJP. Unconfigured weights
dispatch to the original PyTorch operations. Restore them with install(model,
"native"). Installation changes no model parameter values.

The FP16x3 kernels split activations in registers. Each row of each K tile
has an exact power-of-two scale, allowing small force adjoints and large gate
values in one launch without a preliminary row scan. The TF32x3 option uses
Triton's native decomposition. Both have different rounding from FP32 SGEMM.
"""

import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

VARIANTS = ("tile", "wide", "short", "tf32")


@triton.jit
def _powers(x):
    # floor(log2(max(abs(x)))) from positive IEEE binary32 exponents. The
    # split and its inverse both use normal FP32 powers of two. Weights have
    # already been multiplied by 1024. Padding and all-zero rows remain zero.
    peak = tl.max(tl.abs(x), axis=1)
    exponent = peak.to(tl.int32, bitcast=True) >> 23
    power = tl.minimum(116, tl.maximum(-113, 137 - exponent))
    scale = ((127 + power) << 23).to(tl.float32, bitcast=True)
    inverse = ((117 - power) << 23).to(tl.float32, bitcast=True)
    return scale, inverse


@triton.jit(do_not_specialize=["M"])
def _linear(
    X,
    W,
    Wr,
    Bias,
    Out,
    R,
    GW,
    GB,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    ADD: tl.constexpr,
    BIAS: tl.constexpr,
    TF32: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // tl.cdiv(N, BN) * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    n = pid % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for block in range(0, tl.cdiv(K, BK)):
        k = block * BK + kk
        a = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0)
        if R is not None:
            # The diagonal projection has a single output tile per row.
            # Recompute the eight-term affine gate here in FP32 instead
            # of storing and loading all 528 products per directed edge.
            factor = tl.full((BM, BK), 0.0, tl.float32)
            for j in tl.static_range(8):
                f = tl.load(R + m * 8 + j, m < M, 0.0)
                g = tl.load(GW + j * K + k, k < K, 0.0)
                factor = tl.fma(f[:, None], g[None, :], factor)
            a = a * (factor + tl.load(GB + k, k < K, 0.0)[None, :])
        idx = n[None, :] * K + k[:, None]
        valid = (n[None, :] < N) & (k[:, None] < K)
        w = tl.load(W + idx, valid, 0.0)
        if TF32:
            acc += tl.dot(a, w, input_precision="tf32x3")
        else:
            wr = tl.load(Wr + idx, valid, 0.0)
            scale, inverse = _powers(a)
            scaled = a * scale[:, None]
            high = scaled.to(tl.float16)
            low = (scaled - high.to(tl.float32)).to(tl.float16)
            local = tl.dot(low, w)
            local = tl.dot(high, wr, local)
            local = tl.dot(high, w, local)
            acc += local * inverse[:, None]
    target = Out + m[:, None] * N + n[None, :]
    mask = (m[:, None] < M) & (n[None, :] < N)
    if BIAS:
        acc += tl.load(Bias + n, n < N, 0.0)[None, :]
    if ADD:
        acc += tl.load(target, mask, 0.0)
    tl.store(target, acc, mask)


@dataclass
class _Weights:
    forward: str
    backward: str
    fwd: tuple
    bwd: tuple
    calls: object = None


def _schedule(variant, k, n):
    # Narrow outputs use a single CTA column. The transpose writes wide rows
    # with shorter K and can afford more columns per CTA.
    if n in (12, 48):
        if n == 12:
            return (128, 16, 64, 4, 3) if variant == "wide" else (64, 16, 32, 2, 3)
        if variant == "wide":
            return 128, 64, 64, 4, 3
        if variant == "short":
            return 32, 64, 16, 2, 3
        return 64, 64, 32, 4, 3
    if k == 12:
        return (128, 64, 16, 4, 1) if variant == "wide" else (64, 64, 16, 2, 1)
    if variant == "wide":
        return 64, 128, 64, 4, 1
    if variant == "short":
        return 64, 128, 16, 4, 2
    return 64, 64, 64, 4, 1


def _run(x, spec, reverse=False, bias=None, out=None, radial=None):
    variant = spec.backward if reverse else spec.forward
    w, wr = spec.bwd if reverse else spec.fwd
    m, k = x.shape
    n = w.size(0)
    if (
        x.dtype != torch.float32
        or x.device != w.device
        or k != w.size(1)
        or torch.is_autocast_enabled()
    ):
        raise ValueError("Expected a CUDA FP32 matrix matching the frozen weights")
    if bias is not None and (
        bias.shape != (n,)
        or bias.device != x.device
        or bias.dtype != x.dtype
        or not bias.is_contiguous()
    ):
        raise ValueError("Expected a contiguous FP32 vector bias")
    add = out is not None
    if add:
        if (
            out.shape != (m, n)
            or not out.is_contiguous()
            or out.device != x.device
            or out.dtype != x.dtype
            or out.requires_grad
        ):
            raise ValueError("Expected a contiguous FP32 scratch matrix")
    else:
        out = x.new_empty((m, n))
    if spec.calls is not None:
        spec.calls[1 if reverse else 0] += 1
    if m:
        bm, bn, bk, warps, stages = _schedule(variant, k, n)
        rad = gate = b = None
        if radial is not None:
            rad, gate, b, config = radial
            if (
                k != 528
                or n != 48
                or reverse
                or add
                or rad.shape != (m, 8)
                or gate.shape != (8, 528)
                or b.shape != (528,)
                or not all(
                    v.is_contiguous() and v.dtype == x.dtype and v.device == x.device
                    for v in (rad, gate, b)
                )
            ):
                raise ValueError("Expected an AlphaNet forward radial gate")
            bm, bk, warps, stages = (
                (64, 32, 4, 3),
                (32, 32, 2, 2),
                (64, 16, 4, 3),
                (128, 32, 8, 2),
                (64, 64, 4, 2),
                (32, 16, 2, 3),
            )[config]
            bn = 64
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        if not x.is_cuda and (x.device.type != "cpu" or os.environ.get("TRITON_INTERPRET") != "1"):
            raise ValueError("Use CUDA, or CPU only in the Triton kernel interpreter")
        with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
            _linear[grid](
                x.contiguous(),
                w,
                wr,
                w if bias is None else bias,
                out,
                rad,
                gate,
                b,
                m,
                k,
                n,
                add,
                bias is not None,
                variant == "tf32",
                m * max(k, n) >= 2**31,
                bm,
                bn,
                bk,
                num_warps=warps,
                num_stages=stages,
            )
    return out


def gated38(d, r, w, b, q, bias, config):
    """Called inside a custom autograd operation with its own gate VJP."""
    spec = getattr(q, "_narrow18", None)
    if torch.is_grad_enabled() or spec is None or spec.forward not in ("tile", "wide", "short"):
        raise ValueError("Use a frozen joint operator with an FP16x3 narrow projection")
    return _run(d, spec, bias=bias, radial=(r, w, b, config))


class _Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, spec):
        # Frozen weights need no saved E-by-K activation for input VJP.
        ctx.spec = spec
        if spec.backward == "native":
            ctx.save_for_backward(weight)
        return _run(x, spec, bias=bias)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if ctx.spec.backward == "native":
            dx = grad @ ctx.saved_tensors[0]
        else:
            dx = _run(grad, ctx.spec, reverse=True)
        return dx, None, None, None


def linear(x, w, bias=None):
    """Frozen F.linear replacement, including input autograd for the phase head."""
    spec = getattr(w, "_narrow18", None)
    if spec is None:
        return F.linear(x, w, bias)
    if w.requires_grad or (bias is not None and bias.requires_grad):
        raise ValueError("Narrow projections require frozen weights and bias")
    if spec.forward == "native":
        if torch.is_grad_enabled() and x.requires_grad:
            return _NativeForward.apply(x, w, bias, spec)
        return F.linear(x, w, bias)
    if torch.is_grad_enabled() and x.requires_grad:
        return _Linear.apply(x, w, bias, spec)
    return _run(x, spec, bias=bias)


class _NativeForward(_Linear):
    @staticmethod
    def forward(ctx, x, weight, bias, spec):
        ctx.spec = spec
        return F.linear(x, weight, bias)


def transpose(g, w):
    """Standalone input VJP for joint13."""
    spec = getattr(w, "_narrow18", None)
    if spec is None or spec.backward == "native":
        return g @ w
    return _run(g, spec, reverse=True)


def add_transpose_(out, g, w):
    """Accumulate into joint4's private contiguous VJP scratch space."""
    spec = getattr(w, "_narrow18", None)
    if spec is None or spec.backward == "native":
        return out.addmm_(g, w)
    return _run(g, spec, reverse=True, out=out)


def _prepare(w, variant, trace):
    fwd, bwd = (variant, variant) if isinstance(variant, str) else variant
    if any(name not in (*VARIANTS, "native") for name in (fwd, bwd)):
        raise ValueError(f"Invalid narrow projection schedule {variant!r}")
    if fwd == bwd == "native":
        return None
    if (
        not w.is_cuda
        or w.dtype != torch.float32
        or w.requires_grad
        or w.shape not in ((48, 528), (12, 176))
    ):
        raise ValueError("Expected frozen AlphaNet CUDA FP32 weights")

    def pack(x, name):
        if name == "native":
            return ()
        x = x.detach().contiguous()
        if name == "tf32":
            return x, x
        scaled = x * 1024.0
        hi = scaled.half()
        if not bool(torch.isfinite(hi).all()):
            raise ValueError("Scaled projection weights outside FP16 range")
        return hi, (scaled - hi.float()).half()

    return _Weights(fwd, bwd, pack(w, fwd), pack(w.T, bwd), [0, 0] if trace else None)


@torch.no_grad()
def install(model, variant="tile", phase=False, trace=False):
    """Set q and optionally the folded phase projection.

    variant is a name or (forward, transpose) pair. phase=True uses the same
    schedule, False keeps the original phase GEMM. A name or pair passed to
    phase selects that schedule separately. Reinstall after any weight change.
    """
    if model.training or hasattr(model, "_edge_graph"):
        raise ValueError("Configure a frozen model before CUDA graph capture")
    other = variant if phase is True else ("native" if phase is False else phase)
    updates = []
    for layer in model.message_layers:
        for weight, setting in ((layer.diagonal[0].weight, variant), (layer._phase_w, other)):
            updates.append((weight, _prepare(weight, setting, trace)))
    for weight, packed in updates:
        if packed is not None:
            weight._narrow18 = packed
        elif hasattr(weight, "_narrow18"):
            del weight._narrow18
    return model
