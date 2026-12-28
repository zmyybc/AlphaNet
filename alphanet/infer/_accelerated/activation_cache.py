"""Optional reduced storage for first-derivative intermediates on AlphaNet.

The forward path and all evaluation weights are unchanged. Only tensors saved
for the reverse pass are packed. The 16-bit predictor is distance-only and
deterministic: evaluate the unperturbed local frame at S=0, then the two affine
layers on each radius grid point. Store *differences* from those values. The
prediction never changes a forward value and is not part of the graph. The
gradient is approximate due to the packing error. There is no cross-step state.
"""

import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import triton
import triton.language as tl

# Restrict the predictor to the current forward call. Backward receives all
# references via ctx.save_for_backward and never reads this transient value.
active = ContextVar("alphanet_residual", default=None)


@contextmanager
def predictive(layer, grid):
    token = active.set((grid, *layer._base17))
    try:
        yield
    finally:
        active.reset(token)


@torch.no_grad()
def install(model, variant):
    if (
        variant not in (0, 16, 24)
        or model.training
        or not hasattr(model, "_radial_table")
        or model.hidden_channels != 176
        or not model._use_jac
    ):
        raise ValueError("Use frozen AlphaNet and +rank+jac+lut for activation packing")
    model._stash17 = variant
    if variant != 16:
        return
    table, step = model._radial_table, model._grid_density
    x = torch.arange(len(table), device=table.device, dtype=torch.float32) / step
    # Local MLP at zero relative to its fixed, frozen weights.
    lin = model.lin
    v = lin[0].bias.detach()
    sig = torch.sigmoid(v)
    z0 = lin[2](v * sig) / math.sqrt(176.0)
    dx = ((sig * (1.0 + v * (1.0 - sig))) * lin[2].weight[0]) @ lin[0].weight
    dx = dx + dx.new_tensor([1.0, 0.0, 0.0])
    dx[1] = 0.0  # d/dp1 of p1**2 vanishes at zero
    model._jac17 = dx[:, None].expand(-1, 176).reshape(1, 528).contiguous()
    env = 0.5 * (1.0 + torch.cos(x * math.pi / 5.0))
    init = torch.cat(((env[:, None] * z0).expand(-1, 352), table[:, 0, 184:216]), dim=1)
    for layer in model.message_layers:
        proj = layer.dir_proj
        z = torch.nn.functional.linear(init, proj._packed_input, proj[0].bias)
        d = proj[2](torch.nn.functional.silu(z, inplace=False))
        layer._base17 = (z.contiguous(), d.contiguous())


@triton.jit
def _residual(X, Center, R, Half, STEP: tl.constexpr, PACK: tl.constexpr):
    m = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, 1024)
    ok = h < 528
    if STEP:
        r = tl.load(R + m)
        idx = tl.maximum(0, tl.minimum((r * STEP + 0.5).to(tl.int32), 5 * STEP))
        base = tl.load(Center + idx * 528 + h, ok, 0.0)
    else:
        base = tl.load(Center + h, ok, 0.0)
    off = m * 528 + h
    if PACK:
        a = tl.load(X + off, ok, 0.0)
        tl.store(Half + off, a - base, ok)
    else:
        y = tl.load(Half + off, ok, 0.0).to(tl.float32)
        tl.store(X + off, y + base, ok)


@triton.jit
def _round24(X, H, L, N, PACK: tl.constexpr):
    offset = tl.program_id(0).to(tl.int64) * 1024 + tl.arange(0, 1024)
    ok = offset < N
    if PACK:
        x = tl.load(X + offset, ok, 0.0)
        bits = x.to(tl.uint32, bitcast=True)
        keep = bits >> 8
        # Round-to-nearest-even at the last retained mantissa bit.
        add = ((bits & 255) > 128) | (((bits & 255) == 128) & ((keep & 1) != 0))
        reduced = keep + add.to(tl.uint32)
        reduced = tl.where(
            (bits & 0x7F800000) == 0x7F800000, keep | ((bits & 0x7FFFFF) != 0).to(tl.uint32), reduced
        )
        tl.store(H + offset, (reduced >> 8).to(tl.int16), ok)
        tl.store(L + offset, (reduced & 255).to(tl.uint8), ok)
    else:
        hi = tl.load(H + offset, ok, 0).to(tl.uint32)
        lo = tl.load(L + offset, ok, 0).to(tl.uint32)
        u = ((hi << 16) | (lo << 8)).to(tl.uint32)
        tl.store(X + offset, u.to(tl.float32, bitcast=True), ok)


def _unpack(obj):
    if isinstance(obj, torch.Tensor):
        return obj
    variant, buf, aux, r, step = obj
    if variant == 0:
        return buf.float()
    x = torch.empty_like(buf, dtype=torch.float32)
    if variant == 24:
        _round24[(triton.cdiv(x.numel(), 1024),)](x, buf, aux, x.numel(), False)
    else:
        _residual[(x.numel() // 528,)](x, aux, r, buf, step, False, num_warps=4)
    return x


class _Pack:
    def __init__(self, model, dist=None, layer=None, n=0):
        self.jac = layer is None
        self.variant = model._stash17
        self.keys = getattr(model, "_store17", "jzd")
        self.dist = dist.detach() if dist is not None else None
        self.step = 0 if self.jac else model._grid_density
        self.index = 0
        self.n = n
        if self.variant == 16:
            self.bases = (model._jac17,) if self.jac else layer._base17

    def __call__(self, x):
        # Only the two saved E x 528 projection tensors have this shape in
        # the configured direct layer. Never mistake frozen parameter buffers
        # or a [nodes,528] state for them, even in a sparse gas.
        if self.jac:
            accepted = x.ndim == 4 and x.shape[1:] == (2, 3, 176)
        else:
            e = len(self.dist)
            accepted = e > 528 and e != self.n and x.shape == (e, 528)
        if (
            not accepted
            or x.dtype != torch.float32
            or not x.is_contiguous()
            or x.numel() == 0
            or self.index >= 1 + int(not self.jac)
        ):
            return x.detach()
        k = self.index
        self.index += 1
        if ("j" if self.jac else "zd"[k]) not in self.keys:
            return x.detach()
        if self.variant == 0:
            return 0, x.half(), None, None, 0
        if self.variant == 24:
            hi = torch.empty_like(x, dtype=torch.int16)
            lo = torch.empty_like(x, dtype=torch.uint8)
            _round24[(triton.cdiv(x.numel(), 1024),)](x, hi, lo, x.numel(), True)
            return 24, hi, lo, None, 0
        base = self.bases[k]
        buf = torch.empty_like(x, dtype=torch.float16)
        r = base if self.jac else self.dist
        _residual[(x.numel() // 528,)](x, base, r, buf, self.step, True, num_warps=4)
        return 16, buf, base, r, self.step


def packing(model, dist=None, layer=None, n=0):
    return torch.autograd.graph.saved_tensors_hooks(_Pack(model, dist, layer, n), _unpack)
