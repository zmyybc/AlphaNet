"""Opt-in cuBLAS FP16x3 projection for frozen AlphaNet directional weights.

Call install(model) after configure(model, "fp3+rank+tune"). The two low-order
products are accumulated before the main product. The "pair" variant merges
the corrections into one 2K GEMM. "three" uses three separate K GEMMs. The
_nn variants pretranspose the packed weights for cuBLAS NN instead of TN.
Use install(model, "fp3") to restore the configured Triton implementation.

This is an approximation to FP32 with a different reduction order from v4.
Benchmark the deployed model's force and virial errors before use. CuPy 13's
cuBLAS bindings require ordinary execution outside CUDA graph capture.
"""

from contextlib import contextmanager
from types import MethodType

import cupy as cp
import numpy as np
import torch
import triton
import triton.language as tl
from cupy_backends.cuda.libs import cublas
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.split_gemm import _forward as _triton_forward

VARIANTS = ("pair", "pair_nn", "three", "three_nn")
# Persistent host alpha/beta scalars for cublasGemmEx. cudaDataType_t values
# are stable across the CUDA 11 and 12 bindings.
_SCALARS = np.array([0.0, 1.0], dtype=np.float32)
_ZERO, _ONE = _SCALARS.ctypes.data, _SCALARS.ctypes.data + _SCALARS.itemsize
_CUDA_R_16F, _CUDA_R_32F = 2, 0


@triton.jit
def _split(
    X,
    Previous,
    Bias,
    Z,
    Packed,
    Scale,
    M,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    PAIR: tl.constexpr,
    EP: tl.constexpr,
):
    # Fuse the first GEMM's epilogue with packing the next GEMM input.
    # EP 0 = plain input, 2/3 = SiLU without/with save, 4 = SiLU derivative.
    i = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BLOCK)
    p = i * K + k
    x = tl.load(X + p, k < K, 0.0)
    if EP != 0:
        x = x * ((1.0 / 1024.0) / tl.load(Previous + i))
        if EP == 4:
            z = tl.load(Z + p, k < K, 0.0)
            sig = tl.sigmoid(z)
            x = x * sig * (1.0 + z * (1.0 - sig))
        else:
            x += tl.load(Bias + k, k < K, 0.0)
            if EP == 3:
                tl.store(Z + p, x, k < K)
            x = x * tl.sigmoid(x)
    peak = tl.max(tl.abs(x), axis=0)
    exponent = tl.minimum(88.0, tl.maximum(-108.0, 10.0 - tl.floor(tl.log2(tl.maximum(peak, 1.0e-30)))))
    scale = tl.exp2(exponent)
    tl.store(Scale + i, scale)
    scaled = x * scale
    high = scaled.to(tl.float16)
    low = (scaled - high.to(tl.float32)).to(tl.float16)
    if PAIR:
        # Interleave low and high rows. The main GEMM reads the high half with
        # leading dimension 2K. No activation is copied for that second pass.
        tl.store(Packed + i * (2 * K) + k, low, k < K)
        tl.store(Packed + i * (2 * K) + K + k, high, k < K)
    else:
        tl.store(Packed + p, low, k < K)
        tl.store(Packed + (i + M) * K + k, high, k < K)


@triton.jit
def _finish(Y, Scale, Bias, N: tl.constexpr, BLOCK: tl.constexpr, ADD: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    n = tl.arange(0, BLOCK)
    dst = Y + i * N + n
    y = tl.load(dst, n < N, 0.0) * ((1.0 / 1024.0) / tl.load(Scale + i))
    if ADD:
        y += tl.load(Bias + n, n < N, 0.0)
    tl.store(dst, y, n < N)


@contextmanager
def _blas_stream(device):
    # CuPy's gemmEx sets its handle to the current *CuPy* stream per call.
    # Use the active torch stream, never a cached stream from installation.
    with torch.cuda.device(device), cp.cuda.Device(device.index):
        stream = torch.cuda.current_stream(device).cuda_stream
        with cp.cuda.ExternalStream(stream):
            handle = cp.cuda.device.get_cublas_handle()
            mode = cublas.getPointerMode(handle)
            if mode != cublas.CUBLAS_POINTER_MODE_HOST:
                cublas.setPointerMode(handle, cublas.CUBLAS_POINTER_MODE_HOST)
            try:
                yield handle
            finally:
                if mode != cublas.CUBLAS_POINTER_MODE_HOST:
                    cublas.setPointerMode(handle, mode)


def _encode(x, pair, previous=None, bias=None, z=None, ep=0):
    m, k = x.shape
    scale = x.new_empty(m)
    packed = x.new_empty((m, 2 * k) if pair else (2 * m, k), dtype=torch.float16)
    _split[(m,)](
        x,
        previous if previous is not None else x,
        bias if bias is not None else x,
        z if z is not None else x,
        packed,
        scale,
        m,
        k,
        triton.next_power_of_2(k),
        pair,
        ep,
        num_warps=4 if k > 512 else 2,
    )
    return packed, scale


def _gemms(handle, packed, weights, pair, nn, m, k):
    w, correction = weights
    n = w.size(1 if nn else 0)
    y = torch.empty((m, n), device=packed.device, dtype=torch.float32)
    # Row-major Y = X W^T is column-major Y^T = W X^T. A is the weight.
    # The exact same contract is used with prepacked transposed weights in VJP.
    op = cublas.CUBLAS_OP_N if nn else cublas.CUBLAS_OP_T
    low = packed.data_ptr()
    high = low + packed.element_size() * (k if pair else m * k)
    ldb = 2 * k if pair else k

    def product(weight, data, width, beta):
        cublas.gemmEx(
            handle,
            op,
            cublas.CUBLAS_OP_N,
            n,
            m,
            width,
            _ONE,
            weight.data_ptr(),
            _CUDA_R_16F,
            n if nn else width,
            data,
            _CUDA_R_16F,
            ldb,
            beta,
            y.data_ptr(),
            _CUDA_R_32F,
            n,
            cublas.CUBLAS_COMPUTE_32F,
            cublas.CUBLAS_GEMM_DEFAULT,
        )

    if pair:
        # [Xlo, Xhi] [Whi, Wlo]^T
        product(correction, low, 2 * k, _ZERO)
    else:
        product(w, low, k, _ZERO)
        product(correction, high, k, _ONE)
    product(w, high, k, _ONE)
    return y


def _project(x, a, b, pair, nn, z, ep, bias1=None, bias2=None):
    m, k = x.shape
    n = b[0].size(1 if nn else 0)
    if x.dtype != torch.float32 or x.device != a[0].device or a[0].size(0 if nn else 1) != k:
        raise ValueError("Projection input does not match packed FP16x3 weights")
    if not m:
        return x.new_empty((0, n))
    with _blas_stream(x.device) as handle:
        packed, scale = _encode(x.contiguous(), pair)
        h = _gemms(handle, packed, a, pair, nn, m, k)
        del packed
        packed, scale2 = _encode(h, pair, scale, bias1, z, ep)
        hidden = h.size(1)
        del h, scale
        y = _gemms(handle, packed, b, pair, nn, m, hidden)
        del packed
        _finish[(m,)](
            y,
            scale2,
            bias2 if bias2 is not None else y,
            n,
            triton.next_power_of_2(n),
            bias2 is not None,
            num_warps=4 if n > 512 else 2,
        )
    return y


class _BlasProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, proj, save):
        pair, nn, a, b, at, bt = proj._blas9
        z = x.new_empty((x.size(0), proj[0].bias.numel())) if save else None
        out = _project(x, a, b, pair, nn, z, 3 if save else 2, proj[0].bias, proj[2].bias)
        if save:
            ctx.layout = pair, nn
            ctx.save_for_backward(z, *bt, *at)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        z, b, br, a, ar = ctx.saved_tensors
        pair, nn = ctx.layout
        return _project(grad, (b, br), (a, ar), pair, nn, z, 4), None, None


def _forward(self, x):
    if self.training or torch.is_autocast_enabled():
        raise RuntimeError("cuBLAS FP16x3 requires frozen eval without autocast")
    return _BlasProjection.apply(x, self, torch.is_grad_enabled() and x.requires_grad)


@torch.no_grad()
def install(model, variant="pair"):
    """Change only this model's dir_proj methods. Keep the original state_dict."""
    if variant not in (*VARIANTS, "fp3"):
        raise ValueError(f"Unknown cuBLAS variant {variant}")
    if (
        getattr(model, "_fast_mode", None) != "fp3"
        or model.training
        or any(p.requires_grad for p in model.parameters())
        or getattr(model, "_capture_edges", False)
        or hasattr(model, "_edge_graph")
    ):
        raise ValueError("Configure a frozen fp3 wrapper without CUDA graph capture first")
    pair, nn = variant.startswith("pair"), variant.endswith("_nn")

    def pack(weights):
        hi, lo = weights
        if (
            hi.dtype != torch.float16
            or lo.dtype != torch.float16
            or not hi.is_cuda
            or lo.device != hi.device
            or hi.shape != lo.shape
            or hi.ndim != 2
        ):
            raise ValueError("Expected matching CUDA FP16 high and low weights")
        other = torch.cat((hi, lo), dim=1) if pair else lo
        if nn:
            return hi.T.contiguous(), other.T.contiguous()
        return hi.contiguous(), other.contiguous()

    for layer in model.message_layers:
        proj = layer.dir_proj
        if variant == "fp3":
            proj.forward = MethodType(_triton_forward, proj)
            if hasattr(proj, "_blas9"):
                del proj._blas9
        else:
            a, b, at, bt = map(pack, proj._split_weights)
            proj._blas9 = pair, nn, a, b, at, bt
            proj.forward = MethodType(_forward, proj)
    return model
