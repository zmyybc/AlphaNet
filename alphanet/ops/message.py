"""Fused EquiMessagePassing message+aggregate (plan phase-3 operator A).

Reference (EquiMessagePassing.message/aggregate, real-arithmetic form):
    x1, xh2, xh3 = split(xh[j] * rbfh, H)          # per edge
    (qr | qi)    = scale(x1)                       # edge GEMM, stays in cuBLAS
    conv         = q @ K[C:] + bias(K[:C])         # complex via real pairs
    ker          = (conv*a).sum() * u + conv.sum() * v      # rank-1 collapse
    msg_kernel   = atan2(fc(ker_i), fc(ker_r))     # [E, chi1]
    agg          = cat(msg_kernel, x1) * mask      # -> scatter_add -> dx
    vec_msg      = (vec[j]*xh2/sqrt3 + xh3 (x) r_ij)/sqrt(H) * mask
                                                    # -> scatter_add -> dvec

The wrapper keeps the three cuBLAS GEMMs (scale, diagonal MLP) outside; the
kernel fuses everything per edge in registers and accumulates straight into
the node outputs, so the [E,3H] gathers, [E,3,H] vector messages and
[E,chi1+H] message tensors (and their autograd copies) never exist.
Backward recomputes the chain per edge and emits grads for the tensor
inputs only (weights: inference-only, model gates on `not self.training`).

fp32 + CUDA only.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _fwd_kernel(
    xh_ptr,
    vec_ptr,
    rbfh_ptr,
    x1_ptr,
    qr_ptr,
    qi_ptr,
    a_ptr,
    r_ptr,
    mask_ptr,
    idx_i_ptr,
    idx_j_ptr,
    Kr_ptr,
    Ki_ptr,
    u_ptr,
    v_ptr,
    fcw_ptr,
    fcb_ptr,
    dx_ptr,
    dvec_ptr,
    H,
    HCHI,
    CHI1,
    CHI2,
    C,
    inv_sqrt_3,
    inv_sqrt_h,
    HAS_MASK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HCHI: tl.constexpr,
    BLOCK_C1: tl.constexpr,
    BLOCK_C2: tl.constexpr,
):
    e = tl.program_id(0)
    i = tl.load(idx_i_ptr + e)
    j = tl.load(idx_j_ptr + e)
    if HAS_MASK:
        m = tl.load(mask_ptr + e)
    else:
        m = 1.0

    # ---- MPS contraction: conv[k] = sum_c qr/qi[c] * K[C+c, k] + bias_k ----
    c2 = tl.arange(0, BLOCK_C2)
    c2m = c2 < CHI2
    cc = tl.arange(0, BLOCK_HCHI)
    ccm = cc < HCHI
    qr = tl.load(qr_ptr + e * HCHI + cc, mask=ccm, other=0.0)
    qi = tl.load(qi_ptr + e * HCHI + cc, mask=ccm, other=0.0)
    # K rows: first C rows are the "ones" bias, then HCHI rows
    kr_bias = tl.zeros([BLOCK_C2], dtype=tl.float32)
    ki_bias = tl.zeros([BLOCK_C2], dtype=tl.float32)
    for cidx in range(0, C):
        kr_bias += tl.load(Kr_ptr + cidx * CHI2 + c2, mask=c2m, other=0.0)
        ki_bias += tl.load(Ki_ptr + cidx * CHI2 + c2, mask=c2m, other=0.0)
    Krm = tl.load(
        Kr_ptr + (C + cc[:, None]) * CHI2 + c2[None, :], mask=ccm[:, None] & c2m[None, :], other=0.0
    )
    Kim = tl.load(
        Ki_ptr + (C + cc[:, None]) * CHI2 + c2[None, :], mask=ccm[:, None] & c2m[None, :], other=0.0
    )
    conv_r = tl.sum(qr[:, None] * Krm - qi[:, None] * Kim, axis=0) + kr_bias
    conv_i = tl.sum(qr[:, None] * Kim + qi[:, None] * Krm, axis=0) + ki_bias

    # ---- rank-1 dia collapse + fc_mps + atan2 ----
    a = tl.load(a_ptr + e * CHI2 + c2, mask=c2m, other=0.0)
    ca_r = tl.sum(conv_r * a)
    ca_i = tl.sum(conv_i * a)
    cs_r = tl.sum(tl.where(c2m, conv_r, 0.0))
    cs_i = tl.sum(tl.where(c2m, conv_i, 0.0))
    c1 = tl.arange(0, BLOCK_C1)
    c1m = c1 < CHI1
    u = tl.load(u_ptr + c1, mask=c1m, other=0.0)
    v = tl.load(v_ptr + c1, mask=c1m, other=0.0)
    ker_r = ca_r * u + cs_r * v
    ker_i = ca_i * u + cs_i * v
    fcw = tl.load(
        fcw_ptr + c1[:, None] * CHI1 + c1[None, :], mask=c1m[:, None] & c1m[None, :], other=0.0
    )
    fcb = tl.load(fcb_ptr + c1, mask=c1m, other=0.0)
    fr = tl.sum(fcw * ker_r[None, :], axis=1) + fcb
    fi = tl.sum(fcw * ker_i[None, :], axis=1) + fcb
    msg_kernel = libdevice.atan2(fi, fr) * m

    # ---- accumulate dx[i] = [msg_kernel, x1] ----
    tl.atomic_add(dx_ptr + i * (CHI1 + H) + c1, msg_kernel, mask=c1m)
    h = tl.arange(0, BLOCK_H)
    hm = h < H
    x1 = tl.load(x1_ptr + e * H + h, mask=hm, other=0.0)
    tl.atomic_add(dx_ptr + i * (CHI1 + H) + CHI1 + h, x1 * m, mask=hm)

    # ---- vector message ----
    xh2 = (
        tl.load(xh_ptr + j * 3 * H + H + h, mask=hm, other=0.0)
        * tl.load(rbfh_ptr + e * 3 * H + H + h, mask=hm, other=0.0)
    ) * inv_sqrt_3
    xh3 = tl.load(xh_ptr + j * 3 * H + 2 * H + h, mask=hm, other=0.0) * tl.load(
        rbfh_ptr + e * 3 * H + 2 * H + h, mask=hm, other=0.0
    )
    coef = inv_sqrt_h * m
    for d in range(0, 3):
        vj = tl.load(vec_ptr + j * 3 * H + d * H + h, mask=hm, other=0.0)
        rd = tl.load(r_ptr + e * 3 + d)
        vmsg = (vj * xh2 + xh3 * rd) * coef
        tl.atomic_add(dvec_ptr + i * 3 * H + d * H + h, vmsg, mask=hm)


@triton.jit
def _bwd_kernel(
    xh_ptr,
    vec_ptr,
    rbfh_ptr,
    x1_ptr,
    qr_ptr,
    qi_ptr,
    a_ptr,
    r_ptr,
    mask_ptr,
    idx_i_ptr,
    idx_j_ptr,
    Kr_ptr,
    Ki_ptr,
    u_ptr,
    v_ptr,
    fcw_ptr,
    fcb_ptr,
    gdx_ptr,
    gdvec_ptr,
    gxh_ptr,
    gvec_ptr,
    grbfh_ptr,
    gx1_ptr,
    gqr_ptr,
    gqi_ptr,
    ga_ptr,
    gr_ptr,
    H,
    HCHI,
    CHI1,
    CHI2,
    C,
    inv_sqrt_3,
    inv_sqrt_h,
    HAS_MASK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_HCHI: tl.constexpr,
    BLOCK_C1: tl.constexpr,
    BLOCK_C2: tl.constexpr,
):
    e = tl.program_id(0)
    i = tl.load(idx_i_ptr + e)
    j = tl.load(idx_j_ptr + e)
    if HAS_MASK:
        m = tl.load(mask_ptr + e)
    else:
        m = 1.0

    # ---- recompute forward chi chain ----
    c2 = tl.arange(0, BLOCK_C2)
    c2m = c2 < CHI2
    cc = tl.arange(0, BLOCK_HCHI)
    ccm = cc < HCHI
    qr = tl.load(qr_ptr + e * HCHI + cc, mask=ccm, other=0.0)
    qi = tl.load(qi_ptr + e * HCHI + cc, mask=ccm, other=0.0)
    kr_bias = tl.zeros([BLOCK_C2], dtype=tl.float32)
    ki_bias = tl.zeros([BLOCK_C2], dtype=tl.float32)
    for cidx in range(0, C):
        kr_bias += tl.load(Kr_ptr + cidx * CHI2 + c2, mask=c2m, other=0.0)
        ki_bias += tl.load(Ki_ptr + cidx * CHI2 + c2, mask=c2m, other=0.0)
    Krm = tl.load(
        Kr_ptr + (C + cc[:, None]) * CHI2 + c2[None, :], mask=ccm[:, None] & c2m[None, :], other=0.0
    )
    Kim = tl.load(
        Ki_ptr + (C + cc[:, None]) * CHI2 + c2[None, :], mask=ccm[:, None] & c2m[None, :], other=0.0
    )
    conv_r = tl.sum(qr[:, None] * Krm - qi[:, None] * Kim, axis=0) + kr_bias
    conv_i = tl.sum(qr[:, None] * Kim + qi[:, None] * Krm, axis=0) + ki_bias
    a = tl.load(a_ptr + e * CHI2 + c2, mask=c2m, other=0.0)
    ca_r = tl.sum(conv_r * a)
    ca_i = tl.sum(conv_i * a)
    cs_r = tl.sum(tl.where(c2m, conv_r, 0.0))
    cs_i = tl.sum(tl.where(c2m, conv_i, 0.0))
    c1 = tl.arange(0, BLOCK_C1)
    c1m = c1 < CHI1
    u = tl.load(u_ptr + c1, mask=c1m, other=0.0)
    v = tl.load(v_ptr + c1, mask=c1m, other=0.0)
    ker_r = ca_r * u + cs_r * v
    ker_i = ca_i * u + cs_i * v
    fcw = tl.load(
        fcw_ptr + c1[:, None] * CHI1 + c1[None, :], mask=c1m[:, None] & c1m[None, :], other=0.0
    )
    fcb = tl.load(fcb_ptr + c1, mask=c1m, other=0.0)
    fr = tl.sum(fcw * ker_r[None, :], axis=1) + fcb
    fi = tl.sum(fcw * ker_i[None, :], axis=1) + fcb

    # ---- backward through atan2 -> fc_mps -> rank-1 -> conv -> q ----
    gk = tl.load(gdx_ptr + i * (CHI1 + H) + c1, mask=c1m, other=0.0) * m
    denom = fr * fr + fi * fi + 1e-30
    gfr = -gk * fi / denom
    gfi = gk * fr / denom
    # fc_mps^T
    gker_r = tl.sum(fcw * gfr[:, None], axis=0)
    gker_i = tl.sum(fcw * gfi[:, None], axis=0)
    gca_r = tl.sum(gker_r * u)
    gcs_r = tl.sum(tl.where(c1m, gker_r * v, 0.0))
    gca_i = tl.sum(gker_i * u)
    gcs_i = tl.sum(tl.where(c1m, gker_i * v, 0.0))
    gconv_r = gca_r * a + gcs_r
    gconv_i = gca_i * a + gcs_i
    gconv_r = tl.where(c2m, gconv_r, 0.0)
    gconv_i = tl.where(c2m, gconv_i, 0.0)
    ga = conv_r * gca_r + conv_i * gca_i
    tl.store(ga_ptr + e * CHI2 + c2, tl.where(c2m, ga, 0.0), mask=c2m)
    gqr = tl.sum(Krm * gconv_r[None, :] + Kim * gconv_i[None, :], axis=1)
    gqi = tl.sum(Krm * gconv_i[None, :] - Kim * gconv_r[None, :], axis=1)
    tl.store(gqr_ptr + e * HCHI + cc, gqr, mask=ccm)
    tl.store(gqi_ptr + e * HCHI + cc, gqi, mask=ccm)

    # ---- x1 part of agg ----
    h = tl.arange(0, BLOCK_H)
    hm = h < H
    gx1 = tl.load(gdx_ptr + i * (CHI1 + H) + CHI1 + h, mask=hm, other=0.0) * m
    tl.store(gx1_ptr + e * H + h, gx1, mask=hm)

    # ---- vector message backward ----
    rbf2 = tl.load(rbfh_ptr + e * 3 * H + H + h, mask=hm, other=0.0)
    rbf3 = tl.load(rbfh_ptr + e * 3 * H + 2 * H + h, mask=hm, other=0.0)
    xhj2 = tl.load(xh_ptr + j * 3 * H + H + h, mask=hm, other=0.0)
    xhj3 = tl.load(xh_ptr + j * 3 * H + 2 * H + h, mask=hm, other=0.0)
    xh2 = xhj2 * rbf2 * inv_sqrt_3
    xh3 = xhj3 * rbf3
    coef = inv_sqrt_h * m
    gxh2 = tl.zeros([BLOCK_H], dtype=tl.float32)
    gxh3 = tl.zeros([BLOCK_H], dtype=tl.float32)
    for d in range(0, 3):
        gv = tl.load(gdvec_ptr + i * 3 * H + d * H + h, mask=hm, other=0.0) * coef
        vj = tl.load(vec_ptr + j * 3 * H + d * H + h, mask=hm, other=0.0)
        rd = tl.load(r_ptr + e * 3 + d)
        # d/dvec_j and d/dr accumulate; d/dxh2 += gv*vj; d/dxh3 += gv*rd
        tl.atomic_add(gvec_ptr + j * 3 * H + d * H + h, gv * xh2, mask=hm)
        gxh2 += gv * vj
        gxh3 += gv * rd
        gr_d = tl.sum(tl.where(hm, gv * xh3, 0.0))
        tl.atomic_add(gr_ptr + e * 3 + d, gr_d)
    # chain to xh (blocks 1,2) and rbfh (blocks 1,2); atomic over j for xh
    tl.atomic_add(gxh_ptr + j * 3 * H + H + h, gxh2 * rbf2 * inv_sqrt_3, mask=hm)
    tl.atomic_add(gxh_ptr + j * 3 * H + 2 * H + h, gxh3 * rbf3, mask=hm)
    tl.store(grbfh_ptr + e * 3 * H + H + h, gxh2 * xhj2 * inv_sqrt_3, mask=hm)
    tl.store(grbfh_ptr + e * 3 * H + 2 * H + h, gxh3 * xhj3, mask=hm)


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 2))


class _FusedEquiMessage(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        xh,
        vec,
        rbfh,
        x1,
        qr,
        qi,
        a_dia,
        r_ij,
        edge_mask,
        idx_i,
        idx_j,
        Kr,
        Ki,
        u,
        v,
        fc_w,
        fc_b,
        chi1,
        chi2,
        head,
    ):
        N, H3 = xh.shape
        H = H3 // 3
        E = rbfh.shape[0]
        HCHI = qr.shape[1]
        C = HCHI // head
        dx = torch.zeros(N, chi1 + H, dtype=xh.dtype, device=xh.device)
        dvec = torch.zeros(N, 3, H, dtype=xh.dtype, device=xh.device)
        args = dict(
            H=H,
            HCHI=HCHI,
            CHI1=chi1,
            CHI2=chi2,
            C=C,
            inv_sqrt_3=1.0 / math.sqrt(3.0),
            inv_sqrt_h=1.0 / math.sqrt(H),
            HAS_MASK=edge_mask is not None,
            BLOCK_H=_pow2(H),
            BLOCK_HCHI=_pow2(HCHI),
            BLOCK_C1=_pow2(chi1),
            BLOCK_C2=_pow2(chi2),
        )
        mask_arg = edge_mask if edge_mask is not None else rbfh  # dummy ptr
        if E > 0:
            _fwd_kernel[(E,)](
                xh,
                vec,
                rbfh,
                x1,
                qr,
                qi,
                a_dia,
                r_ij,
                mask_arg,
                idx_i,
                idx_j,
                Kr,
                Ki,
                u,
                v,
                fc_w,
                fc_b,
                dx,
                dvec,
                **args,
            )
        ctx.save_for_backward(
            xh,
            vec,
            rbfh,
            x1,
            qr,
            qi,
            a_dia,
            r_ij,
            edge_mask if edge_mask is not None else rbfh.new_empty(0),
            idx_i,
            idx_j,
            Kr,
            Ki,
            u,
            v,
            fc_w,
            fc_b,
        )
        ctx.meta = (H, HCHI, chi1, chi2, C, edge_mask is not None)
        return dx, dvec

    @staticmethod
    def backward(ctx, gdx, gdvec):
        (xh, vec, rbfh, x1, qr, qi, a_dia, r_ij, mask, idx_i, idx_j, Kr, Ki, u, v, fc_w, fc_b) = (
            ctx.saved_tensors
        )
        H, HCHI, chi1, chi2, C, has_mask = ctx.meta
        E = rbfh.shape[0]
        gxh = torch.zeros_like(xh)
        gvec = torch.zeros_like(vec)
        grbfh = torch.zeros_like(rbfh)  # blocks 1,2 written; block 0 stays 0
        gx1 = torch.empty_like(x1)
        gqr = torch.empty_like(qr)
        gqi = torch.empty_like(qi)
        ga = torch.empty_like(a_dia)
        gr = torch.zeros_like(r_ij)
        if E > 0:
            args = dict(
                H=H,
                HCHI=HCHI,
                CHI1=chi1,
                CHI2=chi2,
                C=C,
                inv_sqrt_3=1.0 / math.sqrt(3.0),
                inv_sqrt_h=1.0 / math.sqrt(H),
                HAS_MASK=has_mask,
                BLOCK_H=_pow2(H),
                BLOCK_HCHI=_pow2(HCHI),
                BLOCK_C1=_pow2(chi1),
                BLOCK_C2=_pow2(chi2),
            )
            mask_arg = mask if has_mask else rbfh
            _bwd_kernel[(E,)](
                xh,
                vec,
                rbfh,
                x1,
                qr,
                qi,
                a_dia,
                r_ij,
                mask_arg,
                idx_i,
                idx_j,
                Kr,
                Ki,
                u,
                v,
                fc_w,
                fc_b,
                gdx.contiguous(),
                gdvec.contiguous(),
                gxh,
                gvec,
                grbfh,
                gx1,
                gqr,
                gqi,
                ga,
                gr,
                **args,
            )
        else:
            gx1.zero_()
            gqr.zero_()
            gqi.zero_()
            ga.zero_()
        return (
            gxh,
            gvec,
            grbfh,
            gx1,
            gqr,
            gqi,
            ga,
            gr,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def fused_equi_message(layer, xh, vec, rbfh, edge_vector, edge_index, edge_mask):
    """Fused replacement for EquiMessagePassing.propagate (inference, fp32).

    ``layer`` is the EquiMessagePassing module; the scale GEMM and the
    diagonal MLP run in cuBLAS/torch here (autograd handles their weights'
    chain), the rest of the message + aggregation is one Triton kernel.
    Returns (dx, dvec) with dx already [N, chi1+H] as the reference
    scatter produces.
    """
    assert layer.reduce_mode == "sum", "fused message requires sum reduction"
    j, i = edge_index[0], edge_index[1]
    H = layer.hidden_channels
    x1 = xh[:, :H].index_select(0, j) * rbfh[:, :H]
    qr, qi = torch.split(layer.scale(x1), layer.hidden_channels_chi, dim=-1)
    a_dia = layer.activation(layer.diagonal(rbfh))
    norm_factor = math.sqrt(H // layer.head)
    Kr = (layer.kernel_real / norm_factor).reshape(-1, layer.chi2)
    Ki = (layer.kernel_imag / norm_factor).reshape(-1, layer.chi2)
    u = torch.matmul(layer.dia.weight, layer.diachi1)
    v = layer.dia.weight.sum(1) + layer.dia.bias
    mask_flat = edge_mask.reshape(-1).contiguous() if edge_mask is not None else None
    return _FusedEquiMessage.apply(
        xh.contiguous(),
        vec.contiguous(),
        rbfh.contiguous(),
        x1.contiguous(),
        qr.contiguous(),
        qi.contiguous(),
        a_dia.contiguous(),
        edge_vector.contiguous(),
        mask_flat,
        i.contiguous(),
        j.contiguous(),
        Kr.contiguous(),
        Ki.contiguous(),
        u.contiguous(),
        v.contiguous(),
        layer.fc_mps.weight.contiguous(),
        layer.fc_mps.bias.contiguous(),
        layer.chi1,
        layer.chi2,
        layer.head,
    )


@triton.jit(do_not_specialize=["E"])
def _gather_product_kernel(
    X,
    B,
    C,
    I,
    J,
    G,
    VX,
    VB,
    VC,
    DX,
    DB,
    DC,
    DG,
    E,
    H: tl.constexpr,
    D: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    i = tl.load(I + e)
    j = tl.load(J + e)
    x = tl.load(X + j * H + h, h < H, 0)
    b = tl.load(B + e * H + h, h < H, 0)
    if MODE == 2:
        vx = tl.load(VX + j * H + h, h < H, 0)
        vb = tl.load(VB + e * H + h, h < H, 0)
    dx = tl.full((BLOCK,), 0, tl.float32)
    db = tl.full((BLOCK,), 0, tl.float32)
    for d in tl.static_range(D):
        c = tl.load(C + e * D + d)
        if MODE == 0:
            tl.atomic_add(DG + i * D * H + d * H + h, (b * c) * x, h < H, sem="relaxed")
        else:
            g = tl.load(G + i * D * H + d * H + h, h < H, 0)
            if MODE == 1:
                dx += g * b * c
                db += g * x * c
                dc = g * x * b
            else:
                vc = tl.load(VC + e * D + d)
                dx += g * (vb * c + b * vc)
                db += g * (vx * c + x * vc)
                dc = g * (vx * b + x * vb)
                tl.atomic_add(
                    DG + i * D * H + d * H + h,
                    vx * b * c + x * vb * c + x * b * vc,
                    h < H,
                    sem="relaxed",
                )
            tl.atomic_add(DC + e * D + d, tl.sum(tl.where(h < H, dc, 0), 0), sem="relaxed")
    if MODE != 0:
        tl.atomic_add(DX + j * H + h, dx, h < H, sem="relaxed")
        tl.store(DB + e * H + h, db, h < H)


def _gather_product_derivatives(inputs, g, vectors=None):
    x, b, c, i, j = inputs
    dx, db, dc = torch.zeros_like(x), torch.empty_like(b), torch.zeros_like(c)
    dg = torch.zeros_like(g) if vectors is not None else g
    E, H, D = b.shape[0], b.shape[1], c.shape[1]
    if E:
        vx, vb, vc = vectors if vectors is not None else (x, b, c)
        _gather_product_kernel[(E, triton.cdiv(H, 128))](
            x,
            b,
            c,
            i,
            j,
            g,
            vx,
            vb,
            vc,
            dx,
            db,
            dc,
            dg,
            E,
            H,
            D,
            2 if vectors is not None else 1,
            128,
            enable_fp_fusion=True,
        )
    return (dx, db, dc, dg) if vectors is not None else (dx, db, dc)


class _GatherProductBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, c, i, j, g):
        ctx.save_for_backward(x, b, c, i, j, g)
        ctx.set_materialize_grads(False)
        return _gather_product_derivatives((x, b, c, i, j), g)

    @staticmethod
    def backward(ctx, *vectors):
        *inputs, g = ctx.saved_tensors
        vectors = tuple(
            torch.zeros_like(x) if v is None else v.contiguous() for x, v in zip(inputs[:3], vectors)
        )
        dx, db, dc, dg = _gather_product_derivatives(inputs, g, vectors)
        return dx, db, dc, None, None, dg


class _GatherProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, b, c, i, j):
        E, H, D = b.shape[0], b.shape[1], c.shape[1]
        out = torch.zeros(x.shape[0], D, H, device=x.device, dtype=x.dtype)
        if E:
            _gather_product_kernel[(E, triton.cdiv(H, 128))](
                x, b, c, i, j, out, x, b, c, x, b, c, out, E, H, D, 0, 128, enable_fp_fusion=True
            )
        ctx.save_for_backward(x, b, c, i, j)
        return out

    @staticmethod
    def backward(ctx, g):
        dx, db, dc = _GatherProductBackward.apply(*ctx.saved_tensors, g.contiguous())
        return dx, db, dc, None, None


@triton.jit
def _vector_message_kernel(
    X,
    V,
    B,
    R,
    M,
    I,
    J,
    G,
    VX,
    VV,
    VB,
    VR,
    VM,
    DX,
    DV,
    DB,
    DR,
    DM,
    DG,
    H: tl.constexpr,
    S3: tl.constexpr,
    SH: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    e = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = h < H
    i = tl.load(I + e)
    j = tl.load(J + e)
    x2 = tl.load(X + j * 3 * H + H + h, valid, 0)
    x3 = tl.load(X + j * 3 * H + 2 * H + h, valid, 0)
    b2 = tl.load(B + e * 3 * H + H + h, valid, 0)
    b3 = tl.load(B + e * 3 * H + 2 * H + h, valid, 0)
    m = tl.load(M + e)
    a = (x2 * b2) * S3
    b = x3 * b3
    if MODE == 2:
        vx2 = tl.load(VX + j * 3 * H + H + h, valid, 0)
        vx3 = tl.load(VX + j * 3 * H + 2 * H + h, valid, 0)
        vb2 = tl.load(VB + e * 3 * H + H + h, valid, 0)
        vb3 = tl.load(VB + e * 3 * H + 2 * H + h, valid, 0)
        vm = tl.load(VM + e)
        va = (vx2 * b2 + x2 * vb2) * S3
        vb = vx3 * b3 + x3 * vb3
    dx2 = tl.full((BLOCK,), 0, tl.float32)
    dx3 = tl.full((BLOCK,), 0, tl.float32)
    db2 = tl.full((BLOCK,), 0, tl.float32)
    db3 = tl.full((BLOCK,), 0, tl.float32)
    dm = 0.0
    for d in tl.static_range(3):
        vec = tl.load(V + j * 3 * H + d * H + h, valid, 0)
        r = tl.load(R + e * 3 + d)
        message = vec * a + b * r
        if MODE == 0:
            tl.atomic_add(DG + i * 3 * H + d * H + h, (message * SH) * m, valid, sem="relaxed")
        else:
            g = tl.load(G + i * 3 * H + d * H + h, valid, 0)
            t = (g * m) * SH
            if MODE == 1:
                dv = t * a
                dx2 += (t * vec) * b2 * S3
                dx3 += (t * r) * b3
                db2 += (t * vec) * x2 * S3
                db3 += (t * r) * x3
                dr = t * b
                dm += tl.sum(tl.where(valid, (g * message) * SH, 0), 0)
            else:
                vvec = tl.load(VV + j * 3 * H + d * H + h, valid, 0)
                vr = tl.load(VR + e * 3 + d)
                vt = (g * vm) * SH
                vmessage = vvec * a + vec * va + vb * r + b * vr
                dv = vt * a + t * va
                dx2 += (vt * vec * b2 + t * vvec * b2 + t * vec * vb2) * S3
                dx3 += vt * r * b3 + t * vr * b3 + t * r * vb3
                db2 += (vt * vec * x2 + t * vvec * x2 + t * vec * vx2) * S3
                db3 += vt * r * x3 + t * vr * x3 + t * r * vx3
                dr = vt * b + t * vb
                dm += tl.sum(tl.where(valid, (g * vmessage) * SH, 0), 0)
                dg = (vm * message + m * vmessage) * SH
                tl.atomic_add(DG + i * 3 * H + d * H + h, dg, valid, sem="relaxed")
            tl.atomic_add(DV + j * 3 * H + d * H + h, dv, valid, sem="relaxed")
            tl.atomic_add(DR + e * 3 + d, tl.sum(tl.where(valid, dr, 0), 0), sem="relaxed")
    if MODE != 0:
        tl.atomic_add(DX + j * 3 * H + H + h, dx2, valid, sem="relaxed")
        tl.atomic_add(DX + j * 3 * H + 2 * H + h, dx3, valid, sem="relaxed")
        tl.store(DB + e * 3 * H + H + h, db2, valid)
        tl.store(DB + e * 3 * H + 2 * H + h, db3, valid)
        tl.atomic_add(DM + e, dm, sem="relaxed")


def _vector_message_derivatives(inputs, g, vectors=None):
    x, vec, radial, direction, mask, i, j = inputs
    grads = tuple(torch.zeros_like(t) for t in inputs[:5])
    dg = torch.zeros_like(g) if vectors is not None else g
    E, H = radial.shape[0], vec.shape[2]
    if E:
        tangent = vectors if vectors is not None else inputs[:5]
        _vector_message_kernel[(E, triton.cdiv(H, 128))](
            x,
            vec,
            radial,
            direction,
            mask,
            i,
            j,
            g,
            *tangent,
            *grads,
            dg,
            H,
            1 / math.sqrt(3),
            1 / math.sqrt(H),
            2 if vectors is not None else 1,
            128,
            enable_fp_fusion=True,
        )
    return grads + ((dg,) if vectors is not None else ())


class _VectorMessageBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, vec, radial, direction, mask, i, j, g):
        inputs = x, vec, radial, direction, mask, i, j
        ctx.save_for_backward(*inputs, g)
        ctx.set_materialize_grads(False)
        return _vector_message_derivatives(inputs, g)

    @staticmethod
    def backward(ctx, *vectors):
        *inputs, g = ctx.saved_tensors
        vectors = tuple(
            torch.zeros_like(t) if v is None else v.contiguous() for t, v in zip(inputs[:5], vectors)
        )
        grads = _vector_message_derivatives(inputs, g, vectors)
        return *grads[:5], None, None, grads[5]


class _VectorMessage(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, vec, radial, direction, mask, i, j):
        E, H = radial.shape[0], vec.shape[2]
        out = torch.zeros_like(vec)
        if E:
            _vector_message_kernel[(E, triton.cdiv(H, 128))](
                x,
                vec,
                radial,
                direction,
                mask,
                i,
                j,
                out,
                x,
                vec,
                radial,
                direction,
                mask,
                x,
                vec,
                radial,
                direction,
                mask,
                out,
                H,
                1 / math.sqrt(3),
                1 / math.sqrt(H),
                0,
                128,
                enable_fp_fusion=True,
            )
        ctx.save_for_backward(x, vec, radial, direction, mask, i, j)
        return out

    @staticmethod
    def backward(ctx, g):
        grads = _VectorMessageBackward.apply(*ctx.saved_tensors, g.contiguous())
        return *grads, None, None


def fused_vector_message(xh, vec, radial, direction, edge_index, edge_mask=None):
    """Original vector message and node sum, including differentiable masks.

    Complete first/double backward without edge-level [E,3,H] messages.
    """
    mask = radial.new_ones(radial.shape[0]) if edge_mask is None else edge_mask.reshape(-1)
    return _VectorMessage.apply(
        xh.contiguous(),
        vec.contiguous(),
        radial.contiguous(),
        direction.contiguous(),
        mask.contiguous(),
        edge_index[1].contiguous(),
        edge_index[0].contiguous(),
    )


def fused_gather_product(x, radial, direction, edge_index):
    """Sum radial[e,h]*direction[e,d]*x[source[e],h] into target nodes.

    Supports parameter/input gradients and double backward without an [E,D,H]
    intermediate. A constant unit direction implements scalar NeighborEmb.
    """
    return _GatherProduct.apply(
        x.contiguous(),
        radial.contiguous(),
        direction.contiguous(),
        edge_index[1].contiguous(),
        edge_index[0].contiguous(),
    )
