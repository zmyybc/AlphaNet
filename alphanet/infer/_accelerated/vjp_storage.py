"""FP24 and E6M13 storage for the second projection's VJP cache.

These codecs only change saved activations. Coverage is pairs of contiguous
channels in one front14 program. No two programs write the same byte.
E6M13 uses a bias of 31, flushes exponents below -30 to zero and encodes
overflow as infinity, so downstream non-finite checks fail visibly.
"""

import triton
import triton.language as tl


@triton.jit
def store51(
    value, high, low, off, e, ok, valid, group: tl.constexpr, BH: tl.constexpr, BITS: tl.constexpr
):
    raw = value.to(tl.uint32, bitcast=True)
    if BITS == 24:
        rounded = raw + 127 + ((raw >> 8) & 1)
        tl.store(high + off, (rounded >> 16).to(tl.int16), ok)
        tl.store(low + off, ((rounded >> 8) & 255).to(tl.uint8), ok)
    else:
        # Retain 13 fraction bits. Handle the sign separately, even after
        # the magnitude has been rounded onto a power-of-two boundary.
        rounded = (raw & 0x7FFFFFFF) + 511 + ((raw >> 10) & 1)
        body = (rounded >> 10).to(tl.int32) - (96 << 13)
        body = tl.where(body < (1 << 13), 0, tl.minimum(body, (63 << 13)))
        code = body | ((raw >> 12).to(tl.int32) & 0x80000)
        tl.store(high + off, (code >> 4).to(tl.int16), ok)
        a, b = tl.split(tl.reshape(code & 15, (4, BH // 2, 2)))
        pair = tl.program_id(1) * (BH // 2) + tl.arange(0, BH // 2)
        dst = e[:, None] * 264 + group * 88 + pair[None, :]
        tl.store(low + dst, (a | (b << 4)).to(tl.uint8), valid[:, None] & (pair[None, :] < 88))


@triton.jit
def load51(high, low, off, ok, BITS: tl.constexpr):
    v = tl.load(high + off, ok, 0)
    if BITS == 0:
        return v.to(tl.float32)
    elif BITS == 24:
        h = v.to(tl.uint32)
        l = tl.load(low + off, ok, 0).to(tl.uint32)
        raw = (h << 16) | (l << 8)
        return raw.to(tl.float32, bitcast=True)
    else:
        h = v.to(tl.int32) & 65535
        buf = tl.load(low + (off // 2), ok, 0).to(tl.int32)
        bits = (h << 4) | ((buf >> ((off.to(tl.int32) & 1) * 4)) & 15)
        mag = bits & 0x7FFFF
        raw = (mag + (96 << 13)) << 10
        raw = tl.where(mag == 0, 0, tl.where(mag >= (63 << 13), 0x7F800000, raw))
        raw = raw | ((bits & 0x80000) << 12)
        return raw.to(tl.float32, bitcast=True)
