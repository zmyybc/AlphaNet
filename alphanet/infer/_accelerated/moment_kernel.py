"""First derivatives of the optional shell energy for sorted CUDA domains.

The reference implementation is alphanet.models.moment. One warp owns a
complete receiver list, including lists longer than a warp. No global
edge-feature array or atomic accumulation is needed.
"""

from functools import lru_cache

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_SOURCE = r"""
#define INLINE __device__ __forceinline__

// Value and gradient with respect to d/R. Differentiate the same polynomial
// as the energy, including the weight and the regularized denominator.
struct Jet { float v, x, y, z; };

INLINE Jet operator+(Jet a, Jet b) {
    return {a.v+b.v, a.x+b.x, a.y+b.y, a.z+b.z};
}

INLINE Jet operator-(Jet a, Jet b) {
    return {a.v-b.v, a.x-b.x, a.y-b.y, a.z-b.z};
}

INLINE Jet operator*(float a, Jet b) {
    return {a*b.v, a*b.x, a*b.y, a*b.z};
}

INLINE Jet operator*(Jet a, Jet b) {
    return {a.v*b.v, a.x*b.v+a.v*b.x, a.y*b.v+a.v*b.y, a.z*b.v+a.v*b.z};
}

constexpr int K = 22;

template<typename T>
INLINE void basis(T x, T y, T z, T *h) {
    const T xx=x*x, yy=y*y, zz=z*z, r2=xx+yy+zz;
    const T c=xx-yy, s=2.f*x*y;
    const T p=c*x-s*y, q=s*x+c*y;
    // Same order as the six entries and the two real harmonic bases in Python.
    const T avg=(1.f/3.f)*r2;
    h[0]=xx-avg; h[1]=yy-avg; h[2]=zz-avg;
    h[3]=sqrtf(2.f)*x*y; h[4]=sqrtf(2.f)*y*z; h[5]=sqrtf(2.f)*z*x;
    const T a=sqrtf(3.f/8.f)*(5.f*zz-r2), b=sqrtf(15.f/4.f)*z;
    h[6]=0.5f*z*(5.f*zz-3.f*r2);
    h[7]=a*x; h[8]=a*y; h[9]=b*c; h[10]=b*s;
    h[11]=sqrtf(5.f/8.f)*p; h[12]=sqrtf(5.f/8.f)*q;
    const T u=sqrtf(5.f/8.f)*z*(7.f*zz-3.f*r2);
    const T v=sqrtf(5.f/16.f)*(7.f*zz-r2);
    const T w=sqrtf(35.f/8.f)*z;
    const float t=sqrtf(35.f/64.f);
    h[13]=0.125f*((35.f*zz-30.f*r2)*zz+3.f*r2*r2);
    h[14]=u*x; h[15]=u*y; h[16]=v*c; h[17]=v*s;
    h[18]=w*p; h[19]=w*q; h[20]=t*(c*c-s*s); h[21]=2.f*t*c*s;
}

INLINE Jet weight(float x, float y, float z, float distance, float cutoff) {
    const float t=(cutoff-distance)/(0.01f*cutoff);
    if (t <= 0.f) return {0,0,0,0};
    float g=1.f, radial=0.f;
    if (t < 1.f) {
        const float p=1.f/t, q=1.f/(1.f-t);
        const float a=expf(-p), b=expf(-q);
        g=a/(a+b);
        // d S(100(1-rho))/d rho divided by rho, rho=|d|/cutoff.
        radial=-100.f*(cutoff/distance)*(a*b/((a+b)*(a+b)))*(p*p+q*q);
    }
    const float m=1.f-(x*x+y*y+z*z);
    const float k=m*m*(m*radial-6.f*g);
    return {m*m*m*g,k*x,k*y,k*z};
}

INLINE float warp_sum(float a) {
    #pragma unroll
    for (int k=16; k>0; k/=2) a+=__shfl_xor_sync(0xffffffff,a,k);
    return a;
}

extern "C" __global__ void moments(const float3 *d, const float *r, const int *ptr,
                                    int n, float R, float l2, float l3, float l4,
                                    float *energy, float3 *grad) {
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (row>=n) return;
    const int lane=threadIdx.x%32;
    const long long start=(long long)ptr[row]+lane, stop=ptr[row+1];
    const float inv=1.f/R;
    float sum[K]={}, mass=0.f;
    for (long long j=start; j<stop; j+=32) {
        const float3 v=d[j];
        const float x=inv*v.x, y=inv*v.y, z=inv*v.z;
        const float w=weight(x,y,z,r[j],R).v;
        float h[K];
        basis(x,y,z,h);
        mass+=w;
        #pragma unroll
        for (int i=0;i<K;++i) sum[i]+=w*h[i];
    }
    const float denom=0.05f+warp_sum(mass);
    float a[K], twice=0.f;
    #pragma unroll
    for (int i=0;i<K;++i) {
        const float k=(i<6 ? l2 : i<13 ? (2.f/5.f)*l3 : (8.f/35.f)*l4);
        const float h=warp_sum(sum[i]);
        a[i]=k*h/(denom*denom);
        twice+=h*a[i];
    }
    if (lane==0) energy[row]=0.5f*R*R*twice;
    // For E/R^2, adjoints of sum[i] and mass are a[i] and -twice/denom.
    for (long long j=start; j<stop; j+=32) {
        const float3 v=d[j];
        const float x=inv*v.x, y=inv*v.y, z=inv*v.z;
        Jet h[K];
        basis(Jet{x,1,0,0}, Jet{y,0,1,0}, Jet{z,0,0,1}, h);
        Jet val={-twice/denom,0,0,0};
        #pragma unroll
        for (int i=0;i<K;++i) val=val+a[i]*h[i];
        const Jet u=weight(x,y,z,r[j],R)*val;
        grad[j]=make_float3(R*u.x,R*u.y,R*u.z);
    }
}
"""


@lru_cache(maxsize=None)
def _kernel(device):
    import cupy as cp

    return cp.RawKernel(_SOURCE, "moments", options=("--std=c++11",))


class _SortedShell(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vectors, distance, index, count, cutoff, l2, l3, l4):
        import cupy as cp

        if max(count, len(vectors)) >= 2**31:
            raise OverflowError("Use 32-bit addressable receiver lists")
        device = vectors.device
        energy = vectors.new_empty(count)
        grad = vectors.new_empty((len(vectors), 3))
        keys = torch.arange(count + 1, device=device, dtype=index.dtype)
        ptr = torch.searchsorted(index, keys, out_int32=True)
        stream = torch.cuda.current_stream(device)
        with (
            torch.cuda.device(device),
            cp.cuda.Device(device.index),
            cp.cuda.ExternalStream(stream.cuda_stream),
        ):
            view = cp.from_dlpack
            _kernel(device.index)(
                ((count + 3) // 4,),
                (128,),
                (
                    view(vectors.detach()),
                    view(distance),
                    view(ptr),
                    np.int32(count),
                    *map(np.float32, (cutoff, l2, l3, l4)),
                    view(energy),
                    view(grad),
                ),
            )
        ctx.save_for_backward(grad, index)
        return energy

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gradient, index = ctx.saved_tensors
        return gradient * upstream[index, None], None, None, None, None, None, None, None


def sorted_moment(model, vectors, distance, receivers, count):
    """Use only on complete lists in receiver order with distance=norm(vectors)."""
    if (
        not vectors.is_cuda
        or vectors.dtype != torch.float32
        or vectors.shape != (len(vectors), 3)
        or distance.dtype != vectors.dtype
        or distance.shape != (len(vectors),)
        or receivers.dtype not in (torch.int32, torch.int64)
        or receivers.shape != distance.shape
        or distance.device != vectors.device
        or receivers.device != vectors.device
        or count < 1
    ):
        raise ValueError("Expected FP32 CUDA vectors, distances and sorted receiver indices")
    if not len(vectors):
        return vectors.new_zeros(count) + vectors.sum()
    # The kernel already includes d|vector|/dvector. Do not traverse that edge twice.
    return _SortedShell.apply(
        vectors.contiguous(),
        distance.detach().contiguous(),
        receivers.contiguous(),
        count,
        model.cutoff,
        getattr(model, "moment_strength", 0.0),
        getattr(model, "moment_l3", 0.0),
        getattr(model, "moment_l4", 0.0),
    )
