"""Transient split descriptor for direct, shared AlphaNet projections.

The direct four-layer path consumes only the split descriptor, once per
prefix. The full unsplit tensor has no forward consumer. A stride-zero
placeholder carries its *logical* FP32 adjoint until local21's exact same
VJP consumes it. No split data is reinterpreted as a physical float. This
private interface is for the chain24 path only, without arbitrary adapters.
"""

import torch
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.local_descriptor import _invoke, _Weights
from alphanet.infer._accelerated.scalar_codegen import _program


class Signal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.new_zeros(()).expand_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        return grad


def code(model, threads):
    coeff, d, scales = model._poly7
    head, body, inv = _program(model, coeff.cpu().tolist(), d, scales, False, 0, True)
    text = head + "\n#define NT " + str(threads) + "\n#define INV " + inv + "\n"
    text += r"""
extern "C" __global__ void emit54(const float* S,const float* F,
        const long long* I,const long long* J,const float* Cut,const float* Input,
        unsigned short* Out,float* Scale) {
    const int tx=threadIdx.x;
    const int lane=tx&31;
    const int warp=tx>>5;
    const long long e=blockIdx.x;
    const long long off=768*e;
    const float cut=Cut[e];
    float values[384/NT];
    float peak=0.f;
    #pragma unroll
    for (int k54=0;k54<384/NT;k54++){
        int ch=tx+k54*NT;
        float value;
        if(ch < 352){
            const int side=(ch>=176);
            const int h=ch-side*176;
"""
    text += body
    text += r"""
            value=(v*INV)*cut;
        }else{
            value=Input[32*e+ch-352];
        }
        values[k54]=value;
        peak=fmaxf(peak,fabsf(value));
    }
    #pragma unroll
    for(int r54=16;r54>=1;r54/=2)
        peak=fmaxf(peak,__shfl_down_sync(0xffffffff,peak,r54));
    __shared__ float partial[NT/32];
    if(lane==0) partial[warp]=peak;
    __syncthreads();
    if(tx<32){
        float total=(tx<NT/32)?partial[tx]:0.f;
        #pragma unroll
        for(int j=16;j>=1;j/=2)
            total=fmaxf(total,__shfl_down_sync(0xffffffff,total,j));
        if(tx==0){
            const int exp=__float_as_int(total)>>23;
            int power=137-exp;
            power=power>88?88:(power< -108?-108:power);
            const float scale=__int_as_float((127+power)<<23);
            partial[0]=scale;
            Scale[e]=scale;
        }
    }
    __syncthreads();
    float factor=partial[0];
    #pragma unroll
    for(int k54=0;k54<384/NT;k54++){
        const int ch=tx+k54*NT;
        float z=values[k54]*factor;
        unsigned short hi,lo;
        float rounded;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(z));
        asm("cvt.f32.f16 %0, %1;" : "=f"(rounded) : "h"(hi));
        float residual=z-rounded;
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(residual));
        Out[off+ch]=hi;
        Out[off+384+ch]=lo;
    }
}
"""
    return text


class _Emit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, f, i, j, cut, r, settings, reverse):
        n = len(f)
        kernel, threads = settings
        split = s.new_empty((n, 768), dtype=torch.float16)
        scales = s.new_empty(n)
        _invoke(kernel, threads, n, s, f, i, j, cut, r, split, scales)
        ctx.settings = reverse
        ctx.save_for_backward(s, f, i, j, cut)
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(scales, split)
        return s.new_zeros(()).expand(n, 384), scales, split

    @staticmethod
    def backward(ctx, g, _scale, _split):
        if g is None:
            return (None,) * 8
        return _Weights.backward(ctx, g)


def generate(m, s, f, edges, cut, reduced):
    n = len(f)
    if (
        s.dtype != torch.float32
        or not s.is_cuda
        or s.shape[1:] != (3, 176)
        or f.shape != (n, 3, 3)
        or edges.shape != (2, n)
        or cut.shape != (n, 1)
        or reduced.shape != (n, 32)
        or edges.dtype not in (torch.int32, torch.int64)
        or any(v.dtype != torch.float32 or v.device != s.device for v in (f, cut, reduced))
        or s.device != edges.device
        or torch.is_autocast_enabled()
        or m._chain24 != 1
    ):
        raise ValueError("Expected a CUDA FP32, 384-wide AlphaNet descriptor")
    kernels, threads = m._local21
    return _Emit.apply(
        s.contiguous(),
        f.contiguous(),
        edges[1].long().contiguous(),
        edges[0].long().contiguous(),
        cut.contiguous(),
        reduced.contiguous(),
        m._emit54,
        (kernels[1], threads[1]),
    )


def install(m, variant):
    import cupy as cp

    if m._chain24 != 1 or not hasattr(m, "_local21") or variant not in ("a", "b", "c", "d"):
        raise ValueError("Use emit54a-d with chain241 and local21")
    if variant == "a":
        m._emit54 = None
        return
    threads = {"b": 192, "c": 384, "d": 128}[variant]
    m._emit54 = cp.RawKernel(code(m, threads), "emit54", options=("--std=c++11",)), threads
