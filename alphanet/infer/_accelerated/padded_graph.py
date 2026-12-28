"""Single-pool CUDA Graph replay with variable shell populations.

Every shell is a prefix difference, not a cumulative size. Insert disjoint
dummy nodes and edges at the end of each shell. Valid senders are remapped
after node padding. Valid receivers retain their original order. Padded
components never read from or write to a real atom. The graph returns only
the true site prefix, and only derivatives of real displacements are used
for forces and the virial. No topology or physical value survives a call.
"""

import itertools
import math

import torch
import triton
import triton.language as tl

from alphanet.infer._accelerated.partition import DomainGraph


def widths(nr, ne):
    if len(nr) != len(ne) or len(nr) < 3 or ne[0] != 0 or nr[0] < 1 or ne[-1] < 1:
        raise ValueError("Expected nonempty nested node and directed edge prefixes")
    n = [nr[0]] + [b - a for a, b in zip(nr, nr[1:])]
    e = [b - a for a, b in zip(ne, ne[1:])]
    if min(n + e) < 0 or max(nr[-1], ne[-1]) >= 2**31:
        raise ValueError("Unordered or oversized input")
    return n, e


def envelope(counts, margin):
    def up(value, grain):
        return (math.ceil(value) + grain - 1) // grain * grain

    # One independent padding receiver is mandatory even if only the number
    # of bonds changes. Extra receivers bound the typical segment length.
    nmax = [max(row) for row in zip(*(entry[0] for entry in counts))]
    emax = [max(row) for row in zip(*(entry[1] for entry in counts))]
    emin = [min(row) for row in zip(*(entry[1] for entry in counts))]
    e = [up((1 + margin) * value, 64) for value in emax]
    n = [up(max(value + 1, (1 + margin) * value), 8) for value in nmax]
    for i in range(len(e)):
        n[i] = max(n[i], up(nmax[i] + max(1, math.ceil((e[i] - emin[i]) / 64)), 8))
    if max(sum(n), sum(e)) >= 2**31:
        raise OverflowError("Padded shell capacity exceeds int32")
    return n, e


def layout(nr, ne, capacity):
    n, e = widths(nr, ne)
    cn, ce = capacity
    if len(n) != len(cn) or len(e) != len(ce):
        raise ValueError("Incompatible shell depths")
    if any(a >= b for a, b in zip(n, cn)) or any(a > b for a, b in zip(e, ce)):
        return None
    pr = list(itertools.accumulate(cn))
    pe = [0] + list(itertools.accumulate(ce))
    # 8 integers per shell: old and new [atom, atom+width) bounds, then
    # old and new edge bounds. The last sender shell has no outgoing list.
    meta = []
    for j in range(len(pr)):
        meta.extend([nr[j - 1] if j else 0, nr[j], pr[j - 1] if j else 0, pr[j]])
        meta.extend([ne[j], ne[j + 1], pe[j], pe[j + 1]] if j < len(ce) else [0] * 4)
    return pr, pe, meta


@triton.jit
def _nodes(Z, LUT, PZ, Meta, Q: tl.constexpr):
    sh = tl.program_id(1)
    idx = tl.program_id(0) * Q + tl.arange(0, Q)
    row = Meta + 8 * sh
    a = tl.load(row)
    b = tl.load(row + 1)
    lo = tl.load(row + 2)
    hi = tl.load(row + 3)
    keep = idx < b - a
    values = tl.load(Z + a + idx, keep, 14)
    tl.store(LUT + a + idx, lo + idx, keep)
    tl.store(PZ + lo + idx, values, idx < hi - lo)


@triton.jit(do_not_specialize=["E", "P"])
def _bonds(S, PS, R, PR, LUT, Meta, E, P, Q: tl.constexpr):
    sh = tl.program_id(1)
    idx = tl.program_id(0) * Q + tl.arange(0, Q)
    row = Meta + 8 * sh
    a = tl.load(row)
    b = tl.load(row + 1)
    lo = tl.load(row + 2)
    hi = tl.load(row + 3)
    start = tl.load(row + 4)
    stop = tl.load(row + 5)
    left = tl.load(row + 6)
    right = tl.load(row + 7)
    valid = idx < right - left
    real = idx < stop - start
    dst = (left + idx).to(tl.int64)
    src = (start + idx).to(tl.int64)
    sender = tl.load(S + src, real, 0)
    receiver = tl.load(S + E + src, real, 0)
    new = tl.load(LUT + sender, real, 0)
    # Padding uses independent dummy receivers with only dummy senders.
    # The self indexes below stand for placeholders, never physical edges.
    first = lo + (b - a)
    per = tl.maximum(1, tl.cdiv(right - left - (stop - start), hi - first))
    dummy = first + (idx - (stop - start)) // per
    tl.store(PS + dst, tl.where(real, new, dummy), valid)
    tl.store(PS + P + dst, tl.where(real, receiver - a + lo, dummy), valid)
    for k in tl.static_range(3):
        v = tl.load(R + 3 * src + k, real, 0.0)
        # Nonzero lengths and varying directions keep the dummy branch finite.
        fake = tl.where((idx % 3) == k, 2.32, 0.13)
        tl.store(PR + 3 * dst + k, tl.where(real, v, fake), valid)


@triton.jit
def _restore(Grad, Result, Meta, Q: tl.constexpr):
    j = tl.program_id(0) * Q + tl.arange(0, Q)
    row = Meta + 8 * tl.program_id(1)
    a = tl.load(row + 4).to(tl.int64)
    b = tl.load(row + 5).to(tl.int64)
    lo = tl.load(row + 6).to(tl.int64)
    ok = j < 3 * (b - a)
    tl.store(Result + 3 * a + j, tl.load(Grad + 3 * lo + j, ok, 0.0), ok)


def pack(z, edges, r, plan, capacity, buffers=None):
    pr, pe, metadata = plan
    cn, ce = capacity
    meta = torch.tensor(metadata, dtype=torch.int32, device=z.device)
    lut = torch.empty(len(z), device=z.device, dtype=torch.int32)
    if buffers is None:
        buffers = [z.new_empty(pr[-1]), edges.new_empty(2, pe[-1]), r.new_empty(pe[-1], 3)]
    pz, ps, rr = buffers
    if (
        not all(t.is_contiguous() for t in (z, edges, r))
        or edges.shape != (2, len(r))
        or r.shape != (len(r), 3)
        or len(pz) != pr[-1]
        or len(rr) != pe[-1]
    ):
        raise ValueError("Invalid shell storage")
    _nodes[(triton.cdiv(max(cn), 256), len(cn))](z, lut, pz, meta, 256)
    _bonds[(triton.cdiv(max(ce), 256), len(ce))](edges, ps, r, rr, lut, meta, len(r), len(rr), 256)
    return buffers, meta


def restore(grad, meta, count, capacity):
    out = grad.new_empty((count, 3))
    ce = capacity[1]
    _restore[(triton.cdiv(3 * max(ce), 256), len(ce))](grad, out, meta, 256)
    return out


class PaddedGraph:
    """Collect initial shell sizes, capture one envelope, retire on excess."""

    def __init__(self, margin=0.075, warmup=4, recaptures=1):
        if (
            not 0.0 <= margin <= 0.75
            or type(warmup) is not int
            or not 0 <= warmup <= 128
            or type(recaptures) is not int
            or not 0 <= recaptures <= 8
        ):
            raise ValueError("Expected margin in [0,.75], warmup 0..128 and recaptures 0..8")
        self.margin, self.warmup, self.remaining = margin, warmup, recaptures
        self.observed = []
        self.capacity = self.key = self.runner = None
        self.disabled = False
        self.misses = self.hits = self.captures = self.overflows = 0
        self.capture_s = 0.0
        self.real_work = self.actual_work = 0

    @property
    def overhead(self):
        return self.actual_work / max(1, self.real_work)

    def _retire(self):
        # Never retain a second graph pool while executing the fallback.
        self.runner = self.capacity = None
        if self.remaining:
            self.remaining -= 1
        else:
            self.disabled = True
        self.overflows += 1

    @torch.no_grad()
    def run(self, evaluate, model, z, edges, r, nr, ne, settings):
        if settings[0] or not settings[1]:
            raise ValueError("Padded replay requires shrinking, direct domains")
        key = id(model), len(nr), z.device, r.dtype, settings
        real = sum(ne[1:-2])
        self.real_work += real

        def eager():
            self.misses += 1
            self.actual_work += real
            return evaluate(model, z, edges, r, nr, ne, *settings)

        if self.key is not None and self.key != key:
            raise ValueError("Do not change model, device or domain mode during replay")
        self.key = key
        if self.disabled:
            return eager()
        if self.capacity is not None:
            plan = layout(nr, ne, self.capacity)
            if plan is None:
                self._retire()
                if self.disabled:
                    return eager()
        if self.capacity is None:
            self.observed.append(widths(nr, ne))
            if len(self.observed) <= self.warmup:
                return eager()
            self.capacity = envelope(self.observed, self.margin)
            plan = layout(nr, ne, self.capacity)
            self.runner = DomainGraph()
            self.captures += 1
        pr, pe, _ = plan
        self.actual_work += sum(pe[1:-2])
        holder = self.runner
        first = holder.graph is None
        data, meta = pack(z, edges, r, plan, self.capacity, None if first else holder.buffers)
        e, g = holder.run(evaluate, model, *data, pr, pe, settings)
        if first:
            self.capture_s += holder.capture_s
        self.hits += 1
        return e[: nr[0]], restore(g, meta, len(r), self.capacity)
