"""Out-of-core AlphaNet with overlapped input and output via bounded pinned slots.
All hidden states and gradients are FP32. Per-bond derivative sums are FP64.
Only the next block is prefetched, and CPU updates are serialized in edge order.
"""

import resource
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from alphanet.infer._accelerated.hermite import lookup
from alphanet.infer._accelerated.layer_tiles import _message, partition
from alphanet.models.moment import has_moments, torch_moment


def _compute(m, k, c, packet, reverse, nstate):
    raw_edges, raw_r, z, *fields = packet
    e = raw_edges.long()
    r = raw_r.float().requires_grad_(reverse)
    dist = r.norm(dim=1)
    state = [v.requires_grad_(reverse) for v in fields[:nstate]]
    last = k == len(m.message_layers) - 1
    targets = [r] + state
    if k < 0:
        hidden = lookup(m, dist, 0, 176)
        if k == -2:
            z0 = m.z_emb_ln(m.z_emb(z))
            out = (m.neighbor_emb(z, z0, e, hidden, True)[:c],)
        else:
            direction = r / (dist[:, None] + m.eps)
            out = (m.S_vector(state[0], direction.unsqueeze(-1), e, hidden, True)[:c],)
    else:
        sij = fields[nstate].requires_grad_(reverse)
        targets.append(sij)
        out = _message(m, k, z[:c], c, e, r, dist, sij, state)
        if last:
            x, _, _, qr, qi = out
            head = m.last_layer(x) + m.last_layer_quantum(torch.cat((qr, qi), -1)) / m.chi1
            energy = m.a[z[:c]] * head.squeeze(-1) + m.b[z[:c]]
            if has_moments(m):
                energy = energy + torch_moment(m, r, dist, e[1], c)
    if not reverse:
        return out
    if last:
        return (*torch.autograd.grad(energy.sum(), targets), energy.detach())
    return torch.autograd.grad(out, targets, fields[nstate + int(k >= 0) :])


class _Slot:
    def __init__(self):
        self.buffers = {}
        self.ready = None

    def space(self, key, shape, dtype):
        count = int(np.prod(shape))
        slot = self.buffers.get(key)
        if slot is None or slot.numel() < count or slot.dtype != dtype:
            slot = torch.empty(count, dtype=dtype, device="cpu", pin_memory=True)
            self.buffers[key] = slot
        return slot[:count].view(shape)

    @torch.no_grad()
    def upload(self, b, z, vectors, reads, stream):
        with torch.cuda.stream(stream):
            if self.ready is not None:
                self.ready.synchronize()
            data = []
            for key, t in enumerate([b.edges, vectors[b.lo : b.hi]]):
                buf = self.space(key, t.shape, t.dtype)
                buf.copy_(t)
                data.append(buf.to(stream.device, non_blocking=True))
            c = b.b - b.a
            for key, (t, halo) in enumerate([(z, True), *reads], 2):
                size = c + (len(b.halo) if halo else 0)
                buf = self.space(key, (size, *t.shape[1:]), t.dtype)
                buf[:c].copy_(t[b.a : b.b])
                if size != c:
                    torch.index_select(t, 0, b.halo, out=buf[c:])
                data.append(buf.to(stream.device, non_blocking=True))
            self.ready = stream.record_event()
            return data, self.ready

    def download(self, data, stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            unpack = []
            for key, t in enumerate(data):
                buf = self.space(key, t.shape, t.dtype)
                buf.copy_(t.detach(), non_blocking=True)
                unpack.append(buf)
            return unpack, stream.record_event()


@torch.no_grad()
def _commit(b, writes, transfer, keep_alive):
    data, event = transfer
    event.synchronize()
    # Hold both upload and download device storage until CUDA has finished with it.
    del keep_alive
    if len(writes) != len(data):
        raise ValueError("Wrong number of block outputs")
    for (dest, kind), src in zip(writes, data):
        if kind == "put":
            dest[b.a : b.b].copy_(src)
        elif kind == "edge":
            dest[b.lo : b.hi].add_(src)
        else:
            b.add(dest, src)


def _phase(
    m,
    k,
    blocks,
    z,
    vectors,
    state,
    sij,
    upstream,
    this,
    dsij,
    dr,
    energy,
    streams,
    threads,
    inputs,
    outputs,
    log,
):
    reverse = dr is not None
    reads = [(buf, t < 3) for t, buf in enumerate(state)]
    if k >= 0:
        reads.append((sij, True))
    if reverse:
        reads.extend((buf, False) for buf in upstream)
        writes = [(dr, "edge")] + [(buf, "add") for buf in this]
        if k >= 0:
            writes.append((dsij, "add"))
        if k == len(m.message_layers) - 1:
            writes.append((energy, "put"))
    else:
        writes = [(buf, "put") for buf in this]
    h2d, d2h = streams
    stage, flush = threads

    def submit(j):
        return stage.submit(inputs[j % len(inputs)].upload, blocks[j], z, vectors, reads, h2d)

    next_input = submit(0)
    pending = deque()
    stamp = time.perf_counter()
    waits = [0.0, 0.0, 0.0]
    timers = []
    for j, b in enumerate(blocks):
        before = time.perf_counter()
        if len(pending) == len(outputs):
            pending.popleft().result()
        middle = time.perf_counter()
        packet, uploaded = next_input.result()
        waits[0] += middle - before
        waits[1] += time.perf_counter() - middle
        if j + 1 < len(blocks):
            next_input = submit(j + 1)
        torch.cuda.current_stream().wait_event(uploaded)
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        with torch.set_grad_enabled(reverse):
            out = _compute(m, k, b.b - b.a, packet, reverse, len(state))
        t1.record()
        timers.append((t0, t1))
        start = time.perf_counter()
        download = outputs[j % len(outputs)].download(out, d2h)
        pending.append(flush.submit(_commit, b, writes, download, (packet, out)))
        waits[2] += time.perf_counter() - start
        del packet, out, download
        if time.perf_counter() - stamp >= 30:
            log(j + 1)
            stamp = time.perf_counter()
    for f in pending:
        f.result()
    cuda = sum(a.elapsed_time(b) for a, b in timers) / 1000.0
    return dict(
        cuda_compute_s=round(cuda, 4),
        commit_wait_s=round(waits[0], 4),
        pack_wait_s=round(waits[1], 4),
        submit_d2h_s=round(waits[2], 4),
    )


class PipelineEngine:
    def __init__(self, block=32768, verbose=False, slots=3):
        if block < 1 or not 2 <= slots <= 5:
            raise ValueError("Require block>=1 and 2<=slots<=5")
        self.block, self.verbose, self.slots = block, verbose, slots

    @torch.no_grad()
    def __call__(self, m, z, edges, vectors):
        if not (
            hasattr(m, "_radial_table")
            and m.hidden_channels == 176
            and m._fast_mode == "fp3"
            and not m.training
            and m.a.is_cuda
        ):
            raise ValueError("Use a frozen CUDA AlphaNet fp3+rank+lut model")
        start = time.perf_counter()
        n, h, q = len(z), m.hidden_channels, m.kernel1.shape[1] // 2
        blocks, perm = partition(n, edges, self.block)
        if any(b.lo == b.hi for b in blocks):
            from alphanet.infer._accelerated.isolated import skip_empty

            del blocks, perm
            return skip_empty(self, m, z, edges, vectors)
        vec = torch.from_numpy(np.asarray(vectors) if perm is None else np.asarray(vectors)[perm])
        species = torch.from_numpy(z)
        self.halo_ratio = sum(len(b.halo) for b in blocks) / n
        self.profile = []

        def record(name, t0, stats=None, done=True):
            t = time.perf_counter()
            row = dict(
                stage=name,
                sec=round(t - t0, 4),
                elapsed=round(t - start, 4),
                rss_GiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
                gpu_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                **(stats or {}),
            )
            if done:
                self.profile.append(row)
            if self.verbose:
                print("STAGE", row, flush=True)

        def empty(*dims):
            return torch.empty((n, *dims), dtype=torch.float32, device="cpu")

        record(f"map {len(blocks)} blocks, halo/core={self.halo_ratio:.4f}", start)
        length = len(m.message_layers)
        states = {}
        dr = dsij = energy = sij = None
        upstream = ()
        inputs = [_Slot() for _ in range(2)]
        outputs = [_Slot() for _ in range(self.slots)]
        with (
            torch.cuda.device(m.a.device),
            ThreadPoolExecutor(1) as reader,
            ThreadPoolExecutor(1) as writer,
        ):
            streams = torch.cuda.Stream(), torch.cuda.Stream()

            def phase(name, k, state, this, t0):
                stats = _phase(
                    m,
                    k,
                    blocks,
                    species,
                    vec,
                    state,
                    sij,
                    upstream,
                    this,
                    dsij,
                    dr,
                    energy,
                    streams,
                    (reader, writer),
                    inputs,
                    outputs,
                    lambda j: record(f"{name} {j}/{len(blocks)}", t0, done=False),
                )
                record(name, t0, stats)

            for k in range(-2, length - 1):
                t0 = time.perf_counter()
                state = states[max(k, 0)] if k != -2 else ()
                if k == -2:
                    this = states[0] = (empty(h),)
                elif k == -1:
                    sij = empty(3, h)
                    this = (sij,)
                else:
                    this = states[k + 1] = (empty(h), empty(3, h), empty(h), empty(q), empty(q))
                phase(f"F{k}", k, state, this, t0)
            energy = torch.empty(n, dtype=torch.float64)
            dr = torch.zeros_like(vec, dtype=torch.float64)
            dsij = torch.zeros_like(sij)
            for k in range(length - 1, -3, -1):
                t0 = time.perf_counter()
                if k >= 0:
                    state = states.pop(k)
                    this = tuple(torch.zeros_like(t) for t in state)
                elif k == -1:
                    this, upstream = upstream, (dsij,)
                else:
                    state, this = (), ()
                phase(f"B{k}", k, state, this, t0)
                upstream = this
                if k > 0:
                    del state
                elif k == 0:
                    sij = None
                elif k == -1:
                    dsij = None
        if perm is not None:
            grad = np.empty((len(vec), 3), np.float64)
            grad[perm] = dr.numpy()
        else:
            grad = dr.numpy()
        return energy.numpy(), grad
