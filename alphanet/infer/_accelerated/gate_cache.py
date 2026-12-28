"""Optional short cache for the AlphaNet gate VJP only.

a saves a half residual from the distance-only prediction. b saves a
symmetric int16 residual with one FP32 scale per strip of up to 64 channels.
c skips prediction and codes the projected vector itself with those strips.
All modes use the original FP32 D for *every* forward consumer. Only the
reverse kernel reads the approximate reconstruction. No cross-step state.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def encode60(d, cache, table, bins, s, off, e, h, ok, valid, group: tl.constexpr, kind: tl.constexpr):
    if kind != 18:
        row = tl.load(bins + e, valid, 0)
        at = row[:, None] * 528 + 176 * group + h[None, :]
        v = d - tl.load(table + at, ok, 0.0)
    else:
        v = d
    if kind == 16:
        tl.store(cache + off, v, ok)
    else:
        # A program owns all 64 channels in this strip. Invalid rows and
        # lanes have already been zeroed by the input masks.
        limit = tl.maximum(1.0e-30, tl.max(tl.abs(v), axis=1))
        y = v * (32767.0 / limit)[:, None]
        code = tl.floor(tl.minimum(32767.0, tl.maximum(-32767.0, y)) + 0.5)
        tl.store(cache + off, code.to(tl.int16), ok)
        slot = e * 9 + group * 3 + tl.program_id(1)
        tl.store(s + slot, limit * (1.0 / 32767.0), valid)


@triton.jit
def decode60(d, scale, table, bins, off, e, h, ok, strip, group: tl.constexpr, kind: tl.constexpr):
    v = tl.load(d + off, ok, 0).to(tl.float32)
    if kind != 16:
        v *= tl.load(scale + e * 9 + group * 3 + strip)
    if kind != 18:
        at = tl.load(bins + e) * 528 + 176 * group + h
        v += tl.load(table + at, ok, 0.0)
    return v


@torch.no_grad()
def install(model, name, slope63=False):
    mode = {"delta60a": 16, "delta60b": 17, "delta60c": 18, None: 0}[name]
    if slope63 or mode in (16, 17):
        from alphanet.infer._accelerated.activation_cache import install as prepare

        prepare(model, 16)
        del model._stash17
        model._predict60 = True
        for layer in model.message_layers:
            z, d = layer._base17
            if slope63:
                sig = z.sigmoid()
                layer.dir_proj._slope63 = (sig * (1.0 + z * (1.0 - sig))).contiguous()
            layer._base17 = (None, d if mode in (16, 17) else None)
    for layer in model.message_layers:
        layer.diagonal[0].weight._delta60 = mode
    return model
