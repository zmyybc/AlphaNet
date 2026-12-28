"""Pack the AlphaNet pair descriptor and differentiate it in one reverse kernel.

Values, gate derivatives and Jacobians are recomputed from the same polynomial
and full-network fallback as local10. Only the node S, 3x3 frame, connectivity
and radial envelope are saved. No per-channel endpoint outputs, projected local
coordinates or 1056-wide partial derivative array survive to the reverse pass.
"""

import torch
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.scalar_codegen import _program


def _code(model, jac, threads):
    coeff, d, scales = model._poly7
    head, body, inv = _program(model, coeff.cpu().tolist(), d, scales, jac, 0, True)
    text = head + "\n#define NT " + str(threads) + "\n#define INV " + inv + "\n"
    text += r"""
extern "C" __global__ void local21(const float* S,const float* F,
        const long long* I,const long long* J,const float* Cut,const float* Input,
        float* Out,float* DS,float* DF,float* DC) {
    const int tx = threadIdx.x;
    const long long e = blockIdx.x;
    const long long off = e*384;
    if(tx<32){
#if JAC
        Out[e*32+tx] = Input[off+352+tx];
#else
        Out[off+352+tx] = Input[e*32+tx];
#endif
    }
    const float c0 = Cut[e];
#if JAC
    float a[10]={};
#endif
    #pragma unroll 1
    for(int ch=tx;ch<352;ch+=NT){
        const int side = ch>=176;
        const int h = ch-176*side;
"""
    text += body
    text += r"""
#if JAC
        const float upstream = Input[off+ch];
        const float g = (upstream*c0)*INV;
        const float d0 = g*vx;
        const float d1 = g*((2.f*p)*vy);
        const float d2 = g*vz;
        float* ds = DS+idx*528+h;
        atomicAdd(ds,     f[0]*d0+f[1]*d1+f[2]*d2);
        atomicAdd(ds+176, f[3]*d0+f[4]*d1+f[5]*d2);
        atomicAdd(ds+352, f[6]*d0+f[7]*d1+f[8]*d2);
        a[0] += s0*d0; a[1] += s0*d1; a[2] += s0*d2;
        a[3] += s1*d0; a[4] += s1*d1; a[5] += s1*d2;
        a[6] += s2*d0; a[7] += s2*d1; a[8] += s2*d2;
        a[9] += upstream*(v*INV);
#else
        Out[off+ch] = (v*INV)*c0;
#endif
    }
#if JAC
    // All lanes participate, including inactive channels in the last warp.
    const int warp = tx/32;
    const int lane = tx%32;
    __shared__ float sum[10][NT/32+1];
    #pragma unroll
    for(int j=16;j>=1;j/=2){
        #pragma unroll
        for(int k=0;k<10;k++)
            a[k] += __shfl_down_sync(0xffffffff,a[k],j);
    }
    if(lane==0){
        #pragma unroll
        for(int k=0;k<10;k++)sum[k][warp]=a[k];
    }
    __syncthreads();
    if(tx<10){
        float value = 0.f;
        #pragma unroll
        for(int j=0;j<NT/32;j++) value += sum[tx][j];
        if (tx<9) DF[9*e+tx] = value;
        else DC[e] = value;
    }
#endif
}
"""
    return text


def _invoke(kernel, threads, n, *values):
    if n:
        import cupy as cp

        device = values[0].device
        stream = torch.cuda.current_stream(device)
        with cp.cuda.Device(device.index), cp.cuda.ExternalStream(stream.cuda_stream):
            arrays = tuple(cp.from_dlpack(x.detach()) for x in values)
            kernel((n,), (threads,), arrays)


class _Weights(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, f, i, j, cut, r, kernels, threads):
        result = s.new_empty((len(f), 384))
        _invoke(kernels[0], threads[0], len(f), s, f, i, j, cut, r, result, result, result, result)
        ctx.settings = kernels[1], threads[1]
        ctx.save_for_backward(s, f, i, j, cut)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        s, f, i, j, cut = ctx.saved_tensors
        ds = torch.zeros_like(s)
        df = torch.empty_like(f)
        dc = torch.empty_like(cut)
        dr = s.new_empty((len(f), 32))
        kernel, threads = ctx.settings
        _invoke(kernel, threads, len(f), s, f, i, j, cut, g.contiguous(), dr, ds, df, dc)
        return ds, df, None, None, dc, dr, None, None


def packed(model, s, f, edges, cut, radial):
    n = len(f)
    if (
        s.dtype != torch.float32
        or not s.is_cuda
        or s.shape[1:] != (3, 176)
        or f.shape != (n, 3, 3)
        or edges.shape != (2, n)
        or cut.shape != (n, 1)
        or radial.shape != (n, 32)
        or edges.dtype not in (torch.int32, torch.int64)
        or any(v.device != s.device or v.dtype != torch.float32 for v in (f, cut, radial))
        or edges.device != s.device
        or torch.is_autocast_enabled()
    ):
        raise ValueError("Invalid packed AlphaNet input")
    return _Weights.apply(
        s.contiguous(),
        f.contiguous(),
        edges[1].long().contiguous(),
        edges[0].long().contiguous(),
        cut.contiguous(),
        radial.contiguous(),
        *model._local21,
    )


@torch.no_grad()
def install(m, variant=0):
    import cupy as cp

    if not hasattr(m, "_local10") or not hasattr(m, "_radial_table") or m.training:
        raise ValueError("Use a frozen AlphaNet LUT and +cuda4 or +cuda5")
    if variant not in (0, 1, 2, 3):
        raise ValueError("Expected local kernel 0-3")
    threads = ((352, 352), (352, 192), (192, 128), (352, 96))[variant]
    kernels = [
        cp.RawKernel(_code(m, flag, t), "local21", options=("--std=c++11",))
        for flag, t in zip((False, True), threads)
    ]
    m._local21 = kernels, threads
    return m
