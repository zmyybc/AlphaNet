"""Alternative FP32 emulation for frozen AlphaNet projection pairs on SM80.

No row-scale kernel or intermediate tile-maximum tensor. Mode a moves the
activation and weight residuals onto a second power-of-two grid. The main
product receives their sum divided by 1024. Mode b is BF16x3, c scales each
32-entry subrow in registers, d uses fixed FP16 scales, and e retains the
original dynamic VJP. Fixed scales can overflow on unbounded inputs. Use
the dynamic implementation for unfamiliar conditions. No weight fitting.
"""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.projection_tiles import _powers

KINDS = ("a", "b", "c", "d", "e")


@triton.jit(do_not_specialize=["M"])
def _mm43(
    X,
    W,
    R,
    B,
    Z,
    Y,
    C,
    Limit,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    EP: tl.constexpr,
    BF: tl.constexpr,
    DYNAMIC: tl.constexpr,
    BOOST: tl.constexpr,
    GAIN: tl.constexpr,
    WIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    TAIL: tl.constexpr,
):
    pid = tl.program_id(0)
    if TAIL:
        m = pid * BM + tl.arange(0, BM)
        n = 512 + tl.arange(0, BN)
    else:
        m = pid // (N // BN) * BM + tl.arange(0, BM)
        n = pid % (N // BN) * BN + tl.arange(0, BN)
    if WIDE:
        m = m.to(tl.int64)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for group in range(0, tl.cdiv(K, 32)):
        k = group * 32 + tl.arange(0, 32)
        x = tl.load(X + m[:, None] * K + k[None, :], (m[:, None] < M) & (k[None, :] < K), 0.0)
        if BF:
            a = x.to(tl.bfloat16)
            ar = (x - a.to(tl.float32)).to(tl.bfloat16)
        else:
            if DYNAMIC:
                s, inv = _powers(x)
                v = x * s[:, None]
            else:
                v = x * GAIN
            a = v.to(tl.float16)
            ar = ((v - a.to(tl.float32)) * BOOST).to(tl.float16)
        off = n[None, :] * K + k[:, None]
        b = tl.load(W + off, k[:, None] < K, 0.0)
        br = tl.load(R + off, k[:, None] < K, 0.0)
        local = tl.dot(ar, b)
        local = tl.dot(a, br, local)
        if BOOST != 1:
            local = local * (1.0 / BOOST)
        local = tl.dot(a, b, local)
        if DYNAMIC:
            acc += local * inv[:, None]
        else:
            acc += local
    if not BF and not DYNAMIC:
        acc = acc * (1.0 / (GAIN * 1024.0))
    idx = m[:, None] * N + n[None, :]
    ok = m[:, None] < M
    if EP == 1 or EP == 3:
        acc += tl.load(B + n)[None, :]
    if EP == 3:
        tl.store(Z + idx, acc, ok)
        acc = acc * tl.sigmoid(acc)
    if EP == 4:
        z = tl.load(Z + idx, ok, 0.0)
        s = tl.sigmoid(z)
        acc = acc * s * (1.0 + z * (1.0 - s))
    if EP == 5:
        acc += tl.load(C + idx, m[:, None] < Limit, 0.0)
    tl.store(Y + idx, acc, ok)


def linear(x, pair, z, ep, kind, bias=None, carry=None):
    w, r = pair
    m, k = x.shape
    n = w.shape[0]
    if (
        x.dtype != torch.float32
        or not x.is_cuda
        or w.size(1) != k
        or k not in (384, 528)
        or n not in (384, 528)
        or kind not in KINDS
        or (ep == 5 and (carry.size(1) != n or len(carry) > m))
    ):
        raise ValueError("Invalid AlphaNet projection")
    y = x.new_empty((m, n))
    if m:
        gain = 4096 if kind == "d" and ep in (0, 4, 5) else 128
        args = (
            x.contiguous(),
            w,
            r,
            bias,
            z,
            y,
            None if carry is None else carry.contiguous(),
            0 if carry is None else len(carry),
            m,
            k,
            n,
            ep,
            kind == "b",
            kind == "c",
            1024 if kind == "a" else 1,
            gain,
            m * max(k, n) >= 2**31,
        )
        _mm43[(triton.cdiv(m, 64) * (n // 128),)](*args, 64, 128, False, num_warps=4, num_stages=3)
        if n == 528:
            _mm43[(triton.cdiv(m, 64),)](*args, 64, 16, True, num_warps=2, num_stages=3)
    return y


@torch.no_grad()
def install(model, kind):
    if (
        kind not in KINDS
        or getattr(model, "_chain24", None) != 0
        or model.training
        or model._fast_mode != "fp3"
    ):
        raise ValueError("Use one split43 schedule with chain240")
    model._split43 = kind
    for layer in model.message_layers:
        p = layer.dir_proj
        weights = p._split_weights
        if kind == "a":
            # The residuals are already normalized as in the baseline.
            # A power-of-two shift of these stored residuals is exact.
            weights = tuple((h, (r.float() * 1024.0).half()) for h, r in weights)
            if not all(bool(r.isfinite().all().item()) for h, r in weights):
                raise OverflowError("Residual weights outside FP16 range")
        elif kind == "b":

            def halves(w):
                w = w.contiguous()
                a = w.bfloat16()
                return a, (w - a.float()).bfloat16()

            a, b = p._packed_input, p[2].weight
            weights = tuple(halves(w) for w in (a, b, a.T, b.T))
        p._split43 = kind, weights


class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, p, keep):
        ctx.set_materialize_grads(False)
        kind, (a, b, at, bt) = p._split43
        z = x.new_empty((len(x), 528))
        h = linear(x, a, z, 3, kind, p[0].bias)
        y = linear(h, b, None, 1, kind, p[2].bias)
        ctx.kind = kind
        ctx.save_for_backward(z, *at, *bt)
        return y, x[:keep]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad, carry):
        z, a, ar, b, br = ctx.saved_tensors
        if grad is None:
            if carry is None:
                return None, None, None
            dx = carry.new_zeros((len(z), carry.size(1)))
            dx[: len(carry)].copy_(carry)
            return dx, None, None
        ep = 5 if carry is not None and len(carry) else 0
        if ctx.kind == "e":
            from alphanet.infer._accelerated.projection_gemm import _run

            h, peaks = _run(grad, (b, br), z, z, 4, "peaks")
            dx, _ = _run(
                h,
                (a, ar),
                z,
                carry.contiguous() if ep else z,
                ep,
                "peaks",
                peaks,
                grid_ids=len(carry) if ep else None,
            )
        else:
            h = linear(grad, (b, br), z, 4, ctx.kind)
            dx = linear(h, (a, ar), None, ep, ctx.kind, carry=carry if ep else None)
        return dx, None, None
