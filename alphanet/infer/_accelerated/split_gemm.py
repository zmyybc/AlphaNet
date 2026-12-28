"""Experimental three-product Tensor Core projection for frozen ML-IAP models.

Inputs, biases, SiLU and accumulators are FP32. Both variants approximate the
FP32 products. Benchmark energy and force errors before enabling them. Install
once after loading and moving the model, before capturing any CUDA Graph.
"""

from types import MethodType

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _row_scales(X, S, K: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    x = tl.load(X + i * K + k, k < K, 0.0)
    peak = tl.max(tl.abs(x), axis=0)
    exponent = tl.minimum(88.0, tl.maximum(-108.0, 10.0 - tl.floor(tl.log2(tl.maximum(peak, 1.0e-30)))))
    tl.store(S + i, tl.exp2(exponent))


@triton.jit
def _linear(
    X,
    W,
    R,
    B,
    Z,
    Y,
    S,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    BF: tl.constexpr,
    HALF: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    # Rows of both matrices are contiguous, including the transposed weights
    # used for the input derivative. Keep the partial K block zero padded.
    pid = tl.program_id(0)
    m = pid // tl.cdiv(N, BN) * BM + tl.arange(0, BM)
    if WIDE:
        m = m.to(tl.int64)
    n = pid % tl.cdiv(N, BN) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    if HALF:
        scale = tl.load(S + m, m < M, 1.0)
    for start in range(0, tl.cdiv(K, BK)):
        k = start * BK + kk
        a = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0)
        b_off = n[None, :] * K + k[:, None]
        b_mask = (n[None, :] < N) & (k[:, None] < K)
        b = tl.load(W + b_off, b_mask, 0.0)
        if BF or HALF:
            br = tl.load(R + b_off, b_mask, 0.0)
            if HALF:
                scaled = a * scale[:, None]
                ah = scaled.to(tl.float16)
                ar = (scaled - ah.to(tl.float32)).to(tl.float16)
            else:
                ah = a.to(tl.bfloat16)
                ar = (a - ah.to(tl.float32)).to(tl.bfloat16)
            # A @ B.T ~ A_low @ B_high.T + A_high @ B_low.T + A_high @ B_high.T
            # Accumulate the two small corrections locally. Updating a large
            # running Tensor Core sum with tiny terms biases the virial.
            local = tl.dot(ar, b)
            local = tl.dot(ah, br, local)
            local = tl.dot(ah, b, local)
            acc += local
        else:
            acc = tl.dot(a, b, acc, input_precision="tf32x3")

    if HALF:
        acc = acc * ((1.0 / 1024.0) / scale[:, None])
    idx = m[:, None] * N + n[None, :]
    ok = (m[:, None] < M) & (n[None, :] < N)
    if EP > 0 and EP < 4:
        acc += tl.load(B + n, n < N, 0.0)[None, :]
    if EP == 2 or EP == 3:
        if EP == 3:
            tl.store(Z + idx, acc, ok)
        acc = acc * tl.sigmoid(acc)
    if EP == 4:
        z = tl.load(Z + idx, ok, 0.0)
        s = tl.sigmoid(z)
        acc = acc * s * (1.0 + z * (1.0 - s))
    tl.store(Y + idx, acc, ok)


def _run(x, weights, bias, z, ep, tune=False):
    w, residual = weights
    m, k = x.shape
    n = w.size(0)
    if w.shape[1] != k or x.dtype != torch.float32 or x.device != w.device:
        raise ValueError("Invalid input for frozen projection")
    y = x.new_empty((m, n))
    if m:
        bf = w.dtype == torch.bfloat16
        half = w.dtype == torch.float16
        x = x.contiguous()
        scale = x.new_empty(m) if half else x
        if half:
            _row_scales[(m,)](x, scale, k, triton.next_power_of_2(k))
        bm, bn, bk = 128, 64, 32
        stages = 3
        if tune and half:
            # A100 sweep. Keep BK and the three-product arithmetic unchanged.
            bm, bn = 64, 128
            if ep == 4 and m <= 16384:
                stages = 4
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _linear[grid](
            x,
            w,
            residual,
            bias,
            z,
            y,
            scale,
            m,
            k,
            n,
            ep,
            bf,
            half,
            m * max(k, n) >= 2**31,
            bm,
            bn,
            bk,
            num_warps=4,
            num_stages=stages,
        )
    return y


class _DirProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj, need_z):
        a, b, at, bt = proj._split_weights
        z = x.new_empty((x.size(0), a[0].size(0))) if need_z else x
        ctx.tune = getattr(proj, "_tune", False)
        h = _run(x, a, proj[0].bias, z, 3 if need_z else 2, ctx.tune)
        out = _run(h, b, proj[2].bias, h, 1, ctx.tune)
        if need_z:
            ctx.save_for_backward(z, *at, *bt)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        z, a, ar, b, br = ctx.saved_tensors
        dh = _run(grad, (b, br), z, z, 4, ctx.tune)
        return _run(dh, (a, ar), z, z, 0, ctx.tune), None, None


def _forward(self, x):
    if self.training or torch.is_autocast_enabled():
        raise RuntimeError("Split GEMM requires frozen eval, without autocast")
    return _DirProjection.apply(x, self, torch.is_grad_enabled() and x.requires_grad)


@torch.no_grad()
def install_split_gemm(wrapper, variant="tf32x3"):
    """Replace dir_proj execution while preserving original state_dict keys."""
    if variant not in ("tf32x3", "bf16x3", "fp16x3"):
        raise ValueError("Use tf32x3, bf16x3 or fp16x3")
    if (
        any(m.training for m in wrapper.modules())
        or any(p.requires_grad for p in wrapper.parameters())
        or hasattr(wrapper, "_edge_graph")
    ):
        raise ValueError("Install on a fresh, frozen eval wrapper before graph capture")

    def pack(w):
        w = w.detach().contiguous()
        if variant == "tf32x3":
            return w, w  # residual pointer unused
        if variant == "fp16x3":
            w = w * 1024
            if not bool((w.abs().max() <= 65504).item()):
                raise ValueError("Projection weights outside scaled FP16 range")
            hi = w.half()
            return hi, (w - hi.float()).half()
        hi = w.bfloat16()
        return hi, (w - hi.float()).bfloat16()

    for layer in wrapper.message_layers:
        p = layer.dir_proj
        if (
            len(p) != 3
            or not isinstance(p[1], torch.nn.SiLU)
            or p[0].bias is None
            or p[2].bias is None
            or any(not x.is_cuda or x.dtype != torch.float32 for x in p.parameters())
        ):
            raise ValueError("Expected CUDA FP32 Linear-SiLU-Linear projection with bias")
        if torch.cuda.get_device_capability(p[0].weight.device)[0] < 8:
            raise ValueError("This implementation requires Ampere or later")
        a, b = getattr(p, "_packed_input", p[0].weight), p[2].weight
        p._split_weights = tuple(pack(w) for w in (a, b, a.T, b.T))
        p.forward = MethodType(_forward, p)
    return wrapper
