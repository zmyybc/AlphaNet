"""Direct AlphaNet with bounded scratch for each projection and message stage.

All layers read a single packed descriptor. A chunk contains consecutive
directed edges. Gate generation and both narrow projections finish before
the next chunk. The saved VJP coefficients are contiguous for the full
prefix. In reverse only one chunk of dD, dH and the narrow adjoints is live.
There is no extra projection computation and no CPU copy. The per-node
reductions can still depend on the ordering of FP32 atomic additions.
"""

import math

import torch
import triton
from torch.autograd.function import once_differentiable

from alphanet.infer._accelerated.chained_projection import schedule62
from alphanet.infer._accelerated.forward_projection import _forward
from alphanet.infer._accelerated.projection_gemm import _run
from alphanet.infer._accelerated.projection_tiles import linear, transpose
from alphanet.infer._accelerated.transpose import _transpose18

SIZES = {"a": 32768, "b": 131072, "c": 524288, "d": 1048576, "e": 8192, "f": 65536, "g": 4194304}
# Warp count for the whole-row VJP, followed by the GEMM schedule.
# P78 is never exposed as a PyTorch gradient. It is a private temporary.
PACK78 = {
    "a": (4, None),
    "b": (2, None),
    "c": (4, (64, 128, 4, 3, 1)),
    "d": (4, (128, 64, 4, 3, 1)),
    "e": (2, (128, 64, 4, 3, 1)),
    "f": (1, (128, 64, 4, 3, 1)),
    "g": (8, (64, 128, 4, 3, 1)),
}
C3 = 1.0 / math.sqrt(3.0)
CH = 1.0 / math.sqrt(176.0)


class Work:
    """One-use bridge across the phase rotation and per-node linear map."""

    def __init__(self, carrier, keep, shared, bins):
        self.carrier = carrier
        self.keep = keep
        self.shared = shared
        self.bins = bins
        self.prefix = None

    def run(self, layer, x, v, r, u, edges, mask):
        n, m = len(x), len(r)
        scales, split = self.shared
        f = (self.carrier, x, v, r, u, scales)
        if (
            not isinstance(self.keep, int)
            or not 0 <= self.keep <= m
            or self.prefix is not None
            or x.shape != (n, 528)
            or v.shape != (n, 3, 176)
            or r.shape != (m, 8)
            or u.shape != (m, 3)
            or self.carrier.shape != (m, 384)
            or scales.ndim != 1
            or len(scales) < m
            or split is None
            or split.shape != (len(scales), 768)
            or split.dtype != torch.float16
            or split.device != x.device
            or not scales.is_contiguous()
            or not split.is_contiguous()
            or edges.shape != (2, m)
            or edges.dtype not in (torch.int32, torch.int64)
            or edges.device != x.device
            or mask is not None
            or layer.training
            or any(t.dtype != torch.float32 or t.device != x.device for t in f)
            or torch.is_autocast_enabled()
            or layer.reduce_mode != "sum"
        ):
            raise ValueError("Expected a fresh packed AlphaNet chunk on a hard-cutoff cone")
        if self.bins is not None and (
            self.bins.shape != (m,)
            or self.bins.dtype != torch.int32
            or self.bins.device != x.device
            or not self.bins.is_contiguous()
        ):
            raise ValueError("Invalid prediction grid")
        conv, summed, dv, pre, self.prefix = _Batch.apply(
            self.carrier,
            x.contiguous(),
            v.contiguous(),
            r.contiguous(),
            u.contiguous(),
            edges[1].contiguous(),
            edges[0].contiguous(),
            layer,
            self.keep,
            scales,
            split,
            self.bins,
            layer._chunk75,
        )
        return conv, summed, dv, pre


def stripe(m, chunk):
    for a in range(0, m, chunk):
        b = min(m, a + chunk)
        yield slice(a, b), b - a


def _part(slopes, key):
    if slopes is None:
        return None
    # Scales are laid out by strip inside this chunk. The same boundaries
    # are used in reverse, including the final, potentially odd-sized chunk.
    return slopes[9 * key.start : 9 * key.stop].view(9, -1)


class _Batch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, carrier, x, v, r, u, i, j, layer, keep, scales, split, bins, chunk):
        proj = layer.dir_proj
        q = layer.diagonal[0]
        m, n = len(r), len(x)
        a, b, _, _ = proj._split_weights
        pred = getattr(proj, "_slope63", None)
        bits = getattr(q.weight, "_delta60", 0)
        table = layer._base17[1] if bits else None
        if (
            bits not in (0, 17)
            or (bits or pred is not None)
            and bins is None
            or getattr(proj, "_tape34", "") not in ("", "tape34a")
            or getattr(proj, "_pack35", None) != "pair59c"
            or layer._front14 != 1
            or layer._trans18 != 0
            or chunk < 1
        ):
            raise ValueError("Unsupported AlphaNet chunk cache or schedule")
        compressed = pred is not None or hasattr(proj, "_tape34")
        z = r.new_empty((m, 528), dtype=torch.int16 if compressed else torch.float32)
        saved = r.new_empty((m, 528), dtype=torch.int16 if bits else torch.float32)
        strips = r.new_empty((m, 9)) if bits else None
        slopes = r.new_empty(9 * m) if pred is not None else None
        conv = r.new_empty((m, 12))
        pre = r.new_empty((m, 48))
        summed = r.new_zeros((n, 176))
        dv = torch.zeros_like(v)
        r1, r2, r3, r4 = getattr(proj, "_sum62", (None,) * 4)
        s1 = schedule62((128, 64, 4, 3, 1), r1)
        s2 = schedule62((64, 128, 4, 3, 1), r2)
        for k, size in stripe(m, chunk):
            ids = None if bins is None else bins[k]
            h, peaks = _run(
                carrier[k],
                a,
                proj[0].bias,
                z[k],
                3,
                "peaks",
                shared=(scales[k], split[k]),
                base=pred,
                exchange=2,
                schedule=s1,
                arithmetic=r1,
                slopes=_part(slopes, k),
                grid_ids=ids,
            )
            d, _ = _run(
                h,
                b,
                proj[2].bias,
                h,
                1,
                "peaks",
                peaks,
                exchange=2,
                schedule=s2,
                arithmetic=r2,
                destination=None if bits else saved[k],
            )
            del h
            # D is a private scratch array in the residual mode. Each
            # front14 lane reads one D entry before writing that entry of
            # the gate. With full FP32 saving, D belongs to the VJP.
            gate = d if bits else torch.empty_like(d)
            xe = r.new_empty((size, 176))
            _forward[(triton.cdiv(size, 4), 3)](
                x,
                v,
                r[k],
                d,
                u[k],
                i[k],
                j[k],
                layer._gate_w,
                layer.rbf_proj.bias,
                gate,
                xe,
                summed,
                dv,
                saved[k] if bits else None,
                table,
                ids,
                size,
                176,
                C3,
                CH,
                max(n, size) * 528 >= 2**31,
                64,
                bits,
                strips[k] if bits else None,
                num_warps=1,
            )
            pre[k].copy_(linear(gate, q.weight, q.bias))
            conv[k].copy_(linear(xe, layer._phase_w, layer._phase_b))
            del d, gate, xe
        ctx.save_for_backward(x, v, r, u, i, j, z, saved, strips, slopes, bins)
        ctx.settings = layer, chunk, bits, r3, r4, getattr(layer, "_pack78", None)
        return conv, summed, dv, pre, carrier[:keep]

    @staticmethod
    @once_differentiable
    def backward(ctx, gconv, gs, gv, gpre, carry):
        layer, chunk, bits, r3, r4, policy = ctx.settings
        x, v, r, u, i, j, z, saved, strips, slopes, bins = ctx.saved_tensors
        proj = layer.dir_proj
        _, _, at, bt = proj._split_weights
        pred = getattr(proj, "_slope63", None)
        table = layer._base17[1] if bits else None
        need_x, need_v = ctx.needs_input_grad[1:3]
        zero = bool(layer._first18 and not need_v)
        dx = torch.zeros_like(x) if need_x else None
        dv = torch.zeros_like(v) if need_v else None
        dr, du = torch.empty_like(r), torch.empty_like(u)
        gs, gv = gs.contiguous(), gv.contiguous()
        grad = r.new_empty((len(r), 384))
        warps, layout = PACK78[policy] if policy else (1, None)
        s3, s4 = schedule62(layout, r3), schedule62(None, r4)
        for k, size in stripe(len(r), chunk):
            ids = None if bins is None else bins[k]
            ge = transpose(gconv[k].contiguous(), layer._phase_w)
            dd = transpose(gpre[k].contiguous(), layer.diagonal[0].weight)
            scales = r.new_empty(size)
            pair = dd.view(torch.float16) if policy else None
            wide = max(size, len(x)) * (1056 if policy else 528) >= 2**31
            _transpose18[(size,)](
                x,
                v,
                r[k],
                saved[k],
                u[k],
                i[k],
                j[k],
                layer._gate_w,
                layer.rbf_proj.bias,
                ge,
                gs,
                gv,
                dd,
                dx if need_x else x,
                dv if need_v else v,
                dr[k],
                du[k],
                C3,
                CH,
                zero,
                need_x,
                need_v,
                wide,
                256 if policy else 64,
                scales,
                strips[k] if bits else None,
                bits,
                table,
                ids,
                pair,
                num_warps=warps,
                num_stages=1,
            )
            del ge
            h, peaks = _run(
                dd,
                bt,
                z[k],
                z[k],
                4,
                "peaks",
                base=pred,
                exchange=2,
                shared=(scales, pair),
                schedule=s3,
                arithmetic=r3,
                slopes=_part(slopes, k),
                grid_ids=ids,
            )
            del dd, pair
            tail = carry[k].contiguous() if k.start < len(carry) else None
            _run(
                h,
                at,
                z[k],
                z[k] if tail is None else tail,
                0 if tail is None else 5,
                "peaks",
                peaks,
                grid_ids=None if tail is None else len(tail),
                exchange=2,
                schedule=s4,
                arithmetic=r4,
                destination=grad[k],
            )
            del h, tail
        return grad, dx, dv, dr, du, None, None, None, None, None, None, None, None
