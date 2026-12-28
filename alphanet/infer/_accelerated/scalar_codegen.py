"""Compile a channel-parallel polynomial with frozen constants on the GPU.

The complete SiLU MLP remains available on every channel. There is no assumption
about neighbors, element or small displacements. External execution streams only.
"""

import math

import numpy as np
import torch
import triton
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated import scalar_polynomial as poly7
from alphanet.infer._accelerated.local_jac import _vjp


def _literal(x):
    if not math.isfinite(float(x)):
        raise ValueError("Finite AlphaNet coefficients required")
    return f"{float(x):.10e}f"


def _polynomial(terms, degree, jac):
    # Emit straight-line Horner arithmetic. Per-thread evaluation consumes no
    # lookup tables. A polynomial and its three partials share lower powers.
    lines = ["float v=0.f, vx=0.f, vy=0.f, vz=0.f;"]
    emit = lines.append
    coeff = iter(terms)
    for a in range(degree + 1):
        emit("{ float by=0.f,byy=0.f,byz=0.f;")
        for b in range(a + 1):
            emit("{ float bz=0.f,bzz=0.f;")
            for c in range(b + 1):
                if jac:
                    emit("bzz=bzz*z+bz;")
                emit("bz=bz*z+" + _literal(next(coeff)) + ";")
            if jac:
                emit("byy=byy*y+by; byz=byz*y+bzz;")
            emit("by=by*y+bz; }")
        if jac:
            emit("vx=vx*x+v; vy=vy*x+byy; vz=vz*x+byz;")
        emit("v=v*x+by; }")
    return "\n".join(lines)


def _program(m, tab, degree, scales, jac, layout, fragments=False):
    def const(name, array):
        s = ",".join(map(_literal, array.detach().flatten().cpu().tolist()))
        return "__device__ __constant__ float " + name + "[]={" + s + "};\n"

    lin = m.lin
    text = "".join(
        const(name, arr)
        for name, arr in zip(
            ("W", "B", "V", "C"), (lin[0].weight, lin[0].bias, lin[2].weight, lin[2].bias)
        )
    )
    if layout == 0:
        locate = """
long long threadIndex=(long long)blockIdx.x*blockDim.x+threadIdx.x;
long long e=threadIndex/352;
if(e>=n)return;
int ch=threadIndex-e*352;
int side=ch>=176;
int h=ch-side*176;
"""
    else:
        locate = """
long long e=(long long)blockIdx.x;
int side=threadIdx.x>=192;
int h=threadIdx.x-side*192;
if(h>=176)return;
"""
    text += "#define JAC " + str(int(jac)) + "\n"
    head = text
    text += 'extern "C" __global__ void scalar10(const float* S,const float* F,const long long* I,const long long* J,float* A,float* D,float* P,int n){\n'
    text += locate
    start = len(text)
    text += """
    const long long idx=side?J[e]:I[e];
    const float* s=S+idx*528+h;
    float s0=s[0],s1=s[176],s2=s[352];
    const float* f=F+9*e;
    float x=f[0]*s0+f[3]*s1+f[6]*s2;
    float p=f[1]*s0+f[4]*s1+f[7]*s2;
    float z=f[2]*s0+f[5]*s1+f[8]*s2;
    float y=p*p;
"""
    text += "const float ax=%s,ay=%s,az=%s;\n" % tuple(map(_literal, scales))
    text += "float t=ax*fabsf(x)+ay*y+az*fabsf(z);\n"
    text += _polynomial(tab, degree, jac)
    text += """
    if(t>0.75f){
        float value=0.f, dx=0.f,dy=0.f,dz=0.f;
        #pragma unroll 4
        for (int k=0;k<44;k++){
            float a=W[k*3],b=W[k*3+1],c=W[k*3+2];
            float arg=a*x+b*y+c*z+B[k];
            float sig=1.f/(1.f+__expf(-arg));
            value+=V[k]*arg*sig;
            #if JAC
            float g=(V[k]*sig)*(1.f+arg*(1.f-sig));
            dx+=a*g; dy+=b*g; dz+=c*g;
            #endif
        }
        value+=C[0]+x; dx+=1.f;
        if(t>=1.f){
            v=value; vx=dx; vy=dy; vz=dz;
        }else{
            float u=4.f*t-3.f;
            float alpha=u*u*(3.f-2.f*u);
            #if JAC
            float mix=24.f*u*(1.f-u)*(value-v);
            float sx=(x>0.f)?ax:((x<0.f)?-ax:0.f);
            float sz=(z>0.f)?az:((z<0.f)?-az:0.f);
            vx+=alpha*(dx-vx)+mix*sx;
            vy+=alpha*(dy-vy)+mix*ay;
            vz+=alpha*(dz-vz)+mix*sz;
            #endif
            v+=alpha*(value-v);
        }
    }
"""
    if fragments:
        return head, text[start:], _literal(1 / math.sqrt(176))
    text += """    (side?D:A)[e*176+h]=v*INV;
    #if JAC
    long long off=e*1056+side*528+h;
    P[off]=vx; P[off+176]=(2.f*p)*vy; P[off+352]=vz;
    #endif
}
"""
    return text.replace("*INV;", "*" + _literal(1 / math.sqrt(176)) + ";")


@torch.no_grad()
def install(m, degree=5, threshold=0.16, layout=0):
    import cupy as cp

    if layout not in (0, 1):
        raise ValueError("Use CUDA layout 0 or 1")
    poly7.install(m, degree, threshold)
    tab, d, scales = m._poly7
    coeff = tab.cpu().tolist()
    programs = [
        cp.RawKernel(_program(m, coeff, d, scales, jac, layout), "scalar10", options=("--std=c++11",))
        for jac in (False, True)
    ]
    m._local10 = programs, layout
    return m


class _CudaPoly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, s, f, i, j, m, need):
        import cupy as cp

        n, h = len(f), s.size(2)
        a = s.new_empty((n, h))
        d = torch.empty_like(a)
        p = s.new_empty((n, 2, 3, h)) if need else a
        kernels, layout = m._local10
        if n:
            stream = torch.cuda.current_stream(s.device)
            with cp.cuda.Device(s.device.index), cp.cuda.ExternalStream(stream.cuda_stream):
                arrays = [cp.from_dlpack(t.detach()) for t in (s, f, i, j, a, d, p)]
                size = 384 if layout else 128
                grid = n if layout else (n * 352 + size - 1) // size
                kernels[int(need)]((grid,), (size,), (*arrays, np.int32(n)))
        if need:
            ctx.save_for_backward(s, f, i, j, p)
        return a, d

    @staticmethod
    @once_differentiable
    def backward(ctx, ga, gd):
        s, f, i, j, p = ctx.saved_tensors
        ds = torch.zeros_like(s)
        df = torch.empty_like(f)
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
    if sij.dtype != torch.float32 or frame.dtype != torch.float32 or sij.shape[1:] != (3, 176):
        raise ValueError("CUDA local polynomial expects FP32 AlphaNet geometry")
    need = torch.is_grad_enabled() and (sij.requires_grad or frame.requires_grad)
    return _CudaPoly.apply(
        sij.contiguous(), frame.contiguous(), i.long().contiguous(), j.long().contiguous(), m, need
    )
