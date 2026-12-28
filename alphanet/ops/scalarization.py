"""Tiled frame projection + scalar MLP with complete first/second derivatives.

The MLP's [E,H,H/4] activation is recomputed within each tile, never saved.
Parameter gradients use bounded partial reductions; node gradients use atomics.
CUDA FP32 only; other dtypes use the model's unchanged reference implementation.
"""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _project(f0, f1, f2, f3, f4, f5, f6, f7, f8, s0, s1, s2):
    return (f0 * s0 + f3 * s1 + f6 * s2, f1 * s0 + f4 * s1 + f7 * s2, f2 * s0 + f5 * s1 + f8 * s2)


@triton.jit
def _forward(
    S,
    F,
    I,
    J,
    W,
    B,
    V,
    C,
    O3,
    O4,
    H: tl.constexpr,
    Q: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BQ: tl.constexpr,
):
    e = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    q = tl.arange(0, BQ)
    a = tl.load(W + 3 * q, q < Q, 0)
    b = tl.load(W + 3 * q + 1, q < Q, 0)
    c = tl.load(W + 3 * q + 2, q < Q, 0)
    bias = tl.load(B + q, q < Q, 0)
    v = tl.load(V + q, q < Q, 0)
    f0 = tl.load(F + 9 * e)
    f1 = tl.load(F + 9 * e + 1)
    f2 = tl.load(F + 9 * e + 2)
    f3 = tl.load(F + 9 * e + 3)
    f4 = tl.load(F + 9 * e + 4)
    f5 = tl.load(F + 9 * e + 5)
    f6 = tl.load(F + 9 * e + 6)
    f7 = tl.load(F + 9 * e + 7)
    f8 = tl.load(F + 9 * e + 8)
    for side in tl.static_range(2):
        index = tl.load(I + e) if side == 0 else tl.load(J + e)
        s0 = tl.load(S + index * 3 * H + h, h < H, 0)
        s1 = tl.load(S + index * 3 * H + H + h, h < H, 0)
        s2 = tl.load(S + index * 3 * H + 2 * H + h, h < H, 0)
        p0, p1, p2 = _project(f0, f1, f2, f3, f4, f5, f6, f7, f8, s0, s1, s2)
        z = (
            a[:, None] * p0[None, :]
            + b[:, None] * (p1 * p1)[None, :]
            + c[:, None] * p2[None, :]
            + bias[:, None]
        )
        out = (tl.sum(v[:, None] * z * tl.sigmoid(z), 0) + tl.load(C) + p0) * SCALE
        if side == 0:
            tl.store(O3 + e * H + h, out, h < H)
        else:
            tl.store(O4 + e * H + h, out, h < H)


@triton.jit(do_not_specialize=["E"])
def _derivatives(
    S,
    F,
    I,
    J,
    W,
    B,
    V,
    G3,
    G4,
    DS,
    DF,
    PART,
    VS,
    VF,
    VW,
    VB,
    VV,
    VC,
    DG3,
    DG4,
    E,
    H: tl.constexpr,
    Q: tl.constexpr,
    SCALE: tl.constexpr,
    GROUPS: tl.constexpr,
    BH: tl.constexpr,
    BQ: tl.constexpr,
    SECOND: tl.constexpr,
):
    group = tl.program_id(0)
    block = tl.program_id(1)
    h = block * BH + tl.arange(0, BH)
    q = tl.arange(0, BQ)
    a = tl.load(W + 3 * q, q < Q, 0)
    b = tl.load(W + 3 * q + 1, q < Q, 0)
    c = tl.load(W + 3 * q + 2, q < Q, 0)
    bias = tl.load(B + q, q < Q, 0)
    v = tl.load(V + q, q < Q, 0)
    if SECOND:
        va = tl.load(VW + 3 * q, q < Q, 0)
        vb = tl.load(VW + 3 * q + 1, q < Q, 0)
        vc = tl.load(VW + 3 * q + 2, q < Q, 0)
        v_bias = tl.load(VB + q, q < Q, 0)
        vv = tl.load(VV + q, q < Q, 0)
    gw0 = tl.full((BQ,), 0, tl.float32)
    gw1 = tl.full((BQ,), 0, tl.float32)
    gw2 = tl.full((BQ,), 0, tl.float32)
    gb = tl.full((BQ,), 0, tl.float32)
    gv = tl.full((BQ,), 0, tl.float32)
    gc = 0.0
    for e in range(group, E, GROUPS):
        f0 = tl.load(F + 9 * e)
        f1 = tl.load(F + 9 * e + 1)
        f2 = tl.load(F + 9 * e + 2)
        f3 = tl.load(F + 9 * e + 3)
        f4 = tl.load(F + 9 * e + 4)
        f5 = tl.load(F + 9 * e + 5)
        f6 = tl.load(F + 9 * e + 6)
        f7 = tl.load(F + 9 * e + 7)
        f8 = tl.load(F + 9 * e + 8)
        if SECOND:
            vf0 = tl.load(VF + 9 * e)
            vf1 = tl.load(VF + 9 * e + 1)
            vf2 = tl.load(VF + 9 * e + 2)
            vf3 = tl.load(VF + 9 * e + 3)
            vf4 = tl.load(VF + 9 * e + 4)
            vf5 = tl.load(VF + 9 * e + 5)
            vf6 = tl.load(VF + 9 * e + 6)
            vf7 = tl.load(VF + 9 * e + 7)
            vf8 = tl.load(VF + 9 * e + 8)
        for side in tl.static_range(2):
            index = tl.load(I + e) if side == 0 else tl.load(J + e)
            s0 = tl.load(S + index * 3 * H + h, h < H, 0)
            s1 = tl.load(S + index * 3 * H + H + h, h < H, 0)
            s2 = tl.load(S + index * 3 * H + 2 * H + h, h < H, 0)
            p0, p1, p2 = _project(f0, f1, f2, f3, f4, f5, f6, f7, f8, s0, s1, s2)
            t1 = p1 * p1
            z = (
                a[:, None] * p0[None, :]
                + b[:, None] * t1[None, :]
                + c[:, None] * p2[None, :]
                + bias[:, None]
            )
            sig = tl.sigmoid(z)
            hid = z * sig
            dh = sig * (1 + z * (1 - sig))
            g = tl.load(G3 + e * H + h, h < H, 0) if side == 0 else tl.load(G4 + e * H + h, h < H, 0)
            g = g * SCALE
            dz = v[:, None] * dh * g[None, :]
            dp0 = tl.sum(a[:, None] * dz, 0) + g
            d_t1 = tl.sum(b[:, None] * dz, 0)
            dp1 = 2 * p1 * d_t1
            dp2 = tl.sum(c[:, None] * dz, 0)
            if SECOND:
                vs0 = tl.load(VS + index * 3 * H + h, h < H, 0)
                vs1 = tl.load(VS + index * 3 * H + H + h, h < H, 0)
                vs2 = tl.load(VS + index * 3 * H + 2 * H + h, h < H, 0)
                vp0, vp1, vp2 = _project(f0, f1, f2, f3, f4, f5, f6, f7, f8, vs0, vs1, vs2)
                uf0, uf1, uf2 = _project(vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7, vf8, s0, s1, s2)
                vp0 = vp0 + uf0
                vp1 = vp1 + uf1
                vp2 = vp2 + uf2
                vt1 = 2 * p1 * vp1
                vz = (
                    va[:, None] * p0[None, :]
                    + vb[:, None] * t1[None, :]
                    + vc[:, None] * p2[None, :]
                    + a[:, None] * vp0[None, :]
                    + b[:, None] * vt1[None, :]
                    + c[:, None] * vp2[None, :]
                    + v_bias[:, None]
                )
                ddh = sig * (1 - sig) * (2 + z * (1 - 2 * sig))
                vdz = (vv[:, None] * dh + v[:, None] * ddh * vz) * g[None, :]
                vdp0 = tl.sum(va[:, None] * dz + a[:, None] * vdz, 0)
                vdp1 = 2 * vp1 * d_t1 + 2 * p1 * tl.sum(vb[:, None] * dz + b[:, None] * vdz, 0)
                vdp2 = tl.sum(vc[:, None] * dz + c[:, None] * vdz, 0)
                gs0 = vf0 * dp0 + vf1 * dp1 + vf2 * dp2 + f0 * vdp0 + f1 * vdp1 + f2 * vdp2
                gs1 = vf3 * dp0 + vf4 * dp1 + vf5 * dp2 + f3 * vdp0 + f4 * vdp1 + f5 * vdp2
                gs2 = vf6 * dp0 + vf7 * dp1 + vf8 * dp2 + f6 * vdp0 + f7 * vdp1 + f8 * vdp2
                gf0 = vs0 * dp0 + s0 * vdp0
                gf1 = vs0 * dp1 + s0 * vdp1
                gf2 = vs0 * dp2 + s0 * vdp2
                gf3 = vs1 * dp0 + s1 * vdp0
                gf4 = vs1 * dp1 + s1 * vdp1
                gf5 = vs1 * dp2 + s1 * vdp2
                gf6 = vs2 * dp0 + s2 * vdp0
                gf7 = vs2 * dp1 + s2 * vdp1
                gf8 = vs2 * dp2 + s2 * vdp2
                gw0 += tl.sum(vdz * p0[None, :] + dz * vp0[None, :], 1)
                gw1 += tl.sum(vdz * t1[None, :] + dz * vt1[None, :], 1)
                gw2 += tl.sum(vdz * p2[None, :] + dz * vp2[None, :], 1)
                gb += tl.sum(vdz, 1)
                gv += tl.sum(g[None, :] * dh * vz, 1)
                dg = (tl.sum(vv[:, None] * hid + v[:, None] * dh * vz, 0) + tl.load(VC) + vp0) * SCALE
                if side == 0:
                    tl.store(DG3 + e * H + h, dg, h < H)
                else:
                    tl.store(DG4 + e * H + h, dg, h < H)
            else:
                gs0 = f0 * dp0 + f1 * dp1 + f2 * dp2
                gs1 = f3 * dp0 + f4 * dp1 + f5 * dp2
                gs2 = f6 * dp0 + f7 * dp1 + f8 * dp2
                gf0 = s0 * dp0
                gf1 = s0 * dp1
                gf2 = s0 * dp2
                gf3 = s1 * dp0
                gf4 = s1 * dp1
                gf5 = s1 * dp2
                gf6 = s2 * dp0
                gf7 = s2 * dp1
                gf8 = s2 * dp2
                gw0 += tl.sum(dz * p0[None, :], 1)
                gw1 += tl.sum(dz * t1[None, :], 1)
                gw2 += tl.sum(dz * p2[None, :], 1)
                gb += tl.sum(dz, 1)
                gv += tl.sum(g[None, :] * hid, 1)
                gc += tl.sum(g, 0)
            tl.atomic_add(DS + index * 3 * H + h, gs0, h < H, sem="relaxed")
            tl.atomic_add(DS + index * 3 * H + H + h, gs1, h < H, sem="relaxed")
            tl.atomic_add(DS + index * 3 * H + 2 * H + h, gs2, h < H, sem="relaxed")
            tl.atomic_add(DF + 9 * e, tl.sum(tl.where(h < H, gf0, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 1, tl.sum(tl.where(h < H, gf1, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 2, tl.sum(tl.where(h < H, gf2, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 3, tl.sum(tl.where(h < H, gf3, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 4, tl.sum(tl.where(h < H, gf4, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 5, tl.sum(tl.where(h < H, gf5, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 6, tl.sum(tl.where(h < H, gf6, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 7, tl.sum(tl.where(h < H, gf7, 0), 0), sem="relaxed")
            tl.atomic_add(DF + 9 * e + 8, tl.sum(tl.where(h < H, gf8, 0), 0), sem="relaxed")
    part = PART + (group * tl.num_programs(1) + block) * (5 * Q + 1)
    tl.store(part + 3 * q, gw0, q < Q)
    tl.store(part + 3 * q + 1, gw1, q < Q)
    tl.store(part + 3 * q + 2, gw2, q < Q)
    tl.store(part + 3 * Q + q, gb, q < Q)
    tl.store(part + 4 * Q + q, gv, q < Q)
    tl.store(part + 5 * Q, gc)


@triton.jit
def _geometry_backward(
    S,
    F,
    I,
    J,
    W,
    B,
    V,
    G3,
    G4,
    DS,
    DF,
    H: tl.constexpr,
    Q: tl.constexpr,
    SCALE: tl.constexpr,
    BH: tl.constexpr,
    BQ: tl.constexpr,
):
    e = tl.program_id(0)
    h = tl.program_id(1) * BH + tl.arange(0, BH)
    q = tl.arange(0, BQ)
    a = tl.load(W + 3 * q, q < Q, 0)
    b = tl.load(W + 3 * q + 1, q < Q, 0)
    c = tl.load(W + 3 * q + 2, q < Q, 0)
    bias = tl.load(B + q, q < Q, 0)
    v = tl.load(V + q, q < Q, 0)
    f0 = tl.load(F + 9 * e)
    f1 = tl.load(F + 9 * e + 1)
    f2 = tl.load(F + 9 * e + 2)
    f3 = tl.load(F + 9 * e + 3)
    f4 = tl.load(F + 9 * e + 4)
    f5 = tl.load(F + 9 * e + 5)
    f6 = tl.load(F + 9 * e + 6)
    f7 = tl.load(F + 9 * e + 7)
    f8 = tl.load(F + 9 * e + 8)
    gf0 = 0.0
    gf1 = 0.0
    gf2 = 0.0
    gf3 = 0.0
    gf4 = 0.0
    gf5 = 0.0
    gf6 = 0.0
    gf7 = 0.0
    gf8 = 0.0
    for side in tl.static_range(2):
        index = tl.load(I + e) if side == 0 else tl.load(J + e)
        s0 = tl.load(S + index * 3 * H + h, h < H, 0)
        s1 = tl.load(S + index * 3 * H + H + h, h < H, 0)
        s2 = tl.load(S + index * 3 * H + 2 * H + h, h < H, 0)
        p0, p1, p2 = _project(f0, f1, f2, f3, f4, f5, f6, f7, f8, s0, s1, s2)
        z = (
            a[:, None] * p0[None, :]
            + b[:, None] * (p1 * p1)[None, :]
            + c[:, None] * p2[None, :]
            + bias[:, None]
        )
        sig = tl.sigmoid(z)
        g = tl.load(G3 + e * H + h, h < H, 0) if side == 0 else tl.load(G4 + e * H + h, h < H, 0)
        g = g * SCALE
        dz = v[:, None] * sig * (1 + z * (1 - sig)) * g[None, :]
        dp0 = tl.sum(a[:, None] * dz, 0) + g
        dp1 = 2 * p1 * tl.sum(b[:, None] * dz, 0)
        dp2 = tl.sum(c[:, None] * dz, 0)
        tl.atomic_add(DS + index * 3 * H + h, f0 * dp0 + f1 * dp1 + f2 * dp2, h < H, sem="relaxed")
        tl.atomic_add(DS + index * 3 * H + H + h, f3 * dp0 + f4 * dp1 + f5 * dp2, h < H, sem="relaxed")
        tl.atomic_add(
            DS + index * 3 * H + 2 * H + h, f6 * dp0 + f7 * dp1 + f8 * dp2, h < H, sem="relaxed"
        )
        gf0 += tl.sum(tl.where(h < H, s0 * dp0, 0), 0)
        gf1 += tl.sum(tl.where(h < H, s0 * dp1, 0), 0)
        gf2 += tl.sum(tl.where(h < H, s0 * dp2, 0), 0)
        gf3 += tl.sum(tl.where(h < H, s1 * dp0, 0), 0)
        gf4 += tl.sum(tl.where(h < H, s1 * dp1, 0), 0)
        gf5 += tl.sum(tl.where(h < H, s1 * dp2, 0), 0)
        gf6 += tl.sum(tl.where(h < H, s2 * dp0, 0), 0)
        gf7 += tl.sum(tl.where(h < H, s2 * dp1, 0), 0)
        gf8 += tl.sum(tl.where(h < H, s2 * dp2, 0), 0)
    tl.atomic_add(DF + 9 * e, gf0, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 1, gf1, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 2, gf2, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 3, gf3, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 4, gf4, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 5, gf5, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 6, gf6, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 7, gf7, sem="relaxed")
    tl.atomic_add(DF + 9 * e + 8, gf8, sem="relaxed")


def _differentiate(inputs, g3, g4, vectors=None, weight_grad=True):
    S, frame, W, b, v, c, i, j = inputs
    if not weight_grad:
        ds, df = torch.zeros_like(S), torch.zeros_like(frame)
        E, H, Q = frame.shape[0], S.shape[2], W.shape[0]
        if E:
            _geometry_backward[(E, triton.cdiv(H, 64))](
                S,
                frame,
                i,
                j,
                W,
                b,
                v,
                g3,
                g4,
                ds,
                df,
                H,
                Q,
                1 / math.sqrt(H),
                64,
                triton.next_power_of_2(Q),
                enable_fp_fusion=True,
            )
        return ds, df, None, None, None, None
    E, H, Q = frame.shape[0], S.shape[2], W.shape[0]
    ds, df = torch.zeros_like(S), torch.zeros_like(frame)
    dg3, dg4 = (torch.empty_like(g3), torch.empty_like(g4)) if vectors is not None else (S, S)
    groups, bh = min(E, 256), 32
    blocks = triton.cdiv(H, bh)
    parts = torch.empty(groups * blocks, 5 * Q + 1, dtype=S.dtype, device=S.device)
    if E:
        vecs = vectors if vectors is not None else (S, frame, W, b, v, c)
        _derivatives[(groups, blocks)](
            S,
            frame,
            i,
            j,
            W,
            b,
            v,
            g3,
            g4,
            ds,
            df,
            parts,
            *vecs,
            dg3,
            dg4,
            E,
            H,
            Q,
            1.0 / math.sqrt(H),
            groups,
            bh,
            triton.next_power_of_2(Q),
            vectors is not None,
            num_warps=4,
            enable_fp_fusion=True,
        )
    parameters = parts.sum(0)
    grads = (
        ds,
        df,
        parameters[: 3 * Q].view_as(W),
        parameters[3 * Q : 4 * Q],
        parameters[4 * Q : 5 * Q],
        parameters[5 * Q :].view_as(c),
    )
    return grads + ((dg3, dg4) if vectors is not None else ())


class _ScalarizationBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, frame, W, b, v, c, i, j, g3, g4):
        inputs = S, frame, W, b, v, c, i, j
        ctx.save_for_backward(*inputs, g3, g4)
        ctx.set_materialize_grads(False)
        return _differentiate(inputs, g3, g4)

    @staticmethod
    def backward(ctx, *vectors):
        *inputs, g3, g4 = ctx.saved_tensors
        vectors = tuple(
            torch.zeros_like(x) if u is None else u.contiguous() for x, u in zip(inputs[:6], vectors)
        )
        grads = _differentiate(inputs, g3, g4, vectors)
        return *grads[:6], None, None, *grads[6:]


class _FusedScalarizationMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, S, frame, i, j, W, b, v, c, scale, inference_only=False):
        ctx.inference_only = inference_only
        E, H, Q = frame.shape[0], S.shape[2], W.shape[0]
        out3 = torch.empty(E, H, dtype=S.dtype, device=S.device)
        out4 = torch.empty_like(out3)
        if E:
            _forward[(E, triton.cdiv(H, 64))](
                S,
                frame,
                i,
                j,
                W,
                b,
                v,
                c,
                out3,
                out4,
                H,
                Q,
                scale,
                64,
                triton.next_power_of_2(Q),
                enable_fp_fusion=True,
            )
        ctx.save_for_backward(S, frame, W, b, v, c, i, j)
        ctx.set_materialize_grads(False)
        return out3, out4

    @staticmethod
    def backward(ctx, g3, g4):
        inputs = ctx.saved_tensors
        S, frame = inputs[:2]
        shape = (frame.shape[0], S.shape[2])
        g3 = torch.zeros(shape, device=S.device, dtype=S.dtype) if g3 is None else g3.contiguous()
        g4 = torch.zeros(shape, device=S.device, dtype=S.dtype) if g4 is None else g4.contiguous()
        if ctx.inference_only and not torch.is_grad_enabled():
            # The caller explicitly requests only geometry derivatives (E/F/S inference).
            grads = _differentiate(inputs, g3, g4, weight_grad=False)
        else:
            grads = _ScalarizationBackward.apply(*inputs, g3, g4)
        result = (grads[0], grads[1], None, None, *grads[2:], None)
        return result + (None,) if len(ctx.needs_input_grad) == 10 else result


def fused_scalarization_mlp(S, edge_frame, idx_i, idx_j, lin, hidden_channels, inference_only=False):
    """Exact scalarization formula, with gradients for geometry and MLP weights."""
    W, b = lin[0].weight.contiguous(), lin[0].bias.contiguous()
    v = lin[2].weight.reshape(-1).contiguous()
    c = lin[2].bias.contiguous() if lin[2].bias is not None else S.new_zeros(1)
    tensors = (S, edge_frame, W, b, v, c)
    if not all(t.is_cuda and t.dtype == torch.float32 and t.device == S.device for t in tensors):
        raise ValueError("fused scalarization requires same-device CUDA float32 inputs and weights")
    return _FusedScalarizationMLP.apply(
        S.contiguous(),
        edge_frame.contiguous(),
        idx_i.contiguous(),
        idx_j.contiguous(),
        W,
        b,
        v,
        c,
        1.0 / math.sqrt(hidden_channels),
        inference_only,
    )
