"""Two-level spatial and layer tiling with all intermediate states on the GPU.

The outer dependency cone is cropped to the exact number of required hops.
Inside a cone, each stripe owns full incoming neighbor lists. The last layer
and site-energy adjoint are evaluated together. No edge activations or global
latent states are transferred to the CPU.
"""

import torch

from alphanet.infer._accelerated.pipeline import _compute


class _Stripe:
    def __init__(self, start, stop, lo, hi, edges, lut):
        self.core = slice(start, stop)
        self.edges = slice(lo, hi)
        self.c = stop - start
        self.stop = stop
        j, i = edges[:, lo:hi]
        halo = torch.unique(j[(j < start) | (j >= stop)], sorted=True)
        self.halo = halo
        self.rows = torch.cat((torch.arange(start, stop, device=j.device), halo))
        lut[self.rows] = torch.arange(len(self.rows), device=j.device)
        self.local = torch.stack((lut[j], i - start))

    def read(self, t, include_halo):
        if include_halo and len(self.halo):
            return t.index_select(0, self.rows)
        return t[self.core].detach()

    def add(self, t, src):
        t[self.core].add_(src[: self.c])
        if len(src) > self.c:
            t.index_add_(0, self.halo, src[self.c :])


def _partition(edges, nr, block):
    # Put every shell boundary on a stripe boundary. No need to look up
    # per-edge global indices while propagating the adjoints.
    bounds = [0]
    for count in nr[:-1]:
        bounds.extend(range(bounds[-1] + block, count, block))
        if count > bounds[-1]:
            bounds.append(count)
    offsets = torch.searchsorted(edges[1], edges.new_tensor(bounds)).tolist()
    lut = edges.new_empty(nr[-1])
    return [
        _Stripe(a, b, lo, hi, edges, lut)
        for a, b, lo, hi in zip(bounds, bounds[1:], offsets, offsets[1:])
        if hi > lo
    ]


@torch.no_grad()
def evaluate(model, species, edges, vectors, nr, ne, block):
    if block < 1 or len(nr) != len(model.message_layers) + 3:
        raise ValueError("Invalid inner block or shell schedule")
    depth = len(model.message_layers)
    h = model.hidden_channels
    q = model.kernel1.shape[1] // 2
    stripes = _partition(edges, nr, block)
    # One device copy of the narrow geometry, shared by all passes.
    vec = vectors.float()
    dr = torch.zeros_like(vec, dtype=torch.float64)
    site = model.a.new_empty(nr[0])
    states = {}
    sij = dsij = None
    upstream = ()

    def visit(k, state, output, reverse):
        active = nr[depth - 1 - k]
        for st in stripes:
            if st.stop > active:
                break
            packet = [st.local, vec[st.edges].detach(), st.read(species, True)]
            packet.extend(st.read(x, index < 3) for index, x in enumerate(state))
            if k >= 0:
                packet.append(st.read(sij, True))
            if reverse:
                packet.extend(v[st.core] for v in upstream)
            with torch.set_grad_enabled(reverse):
                values = _compute(model, k, st.c, packet, reverse, len(state))
            if reverse:
                dr[st.edges].add_(values[0])
                for t, g in zip(output, values[1:]):
                    st.add(t, g)
                if k >= 0:
                    st.add(dsij, values[1 + len(state)])
                if k == depth - 1:
                    site[st.core].copy_(values[-1])
            else:
                for t, g in zip(output, values):
                    t[st.core].copy_(g)
            del packet, values

    for k in range(-2, depth - 1):
        n = nr[depth - 1 - k]
        state = () if k == -2 else states[max(k, 0)]
        if k == -2:
            out = states[0] = (vec.new_empty(n, h),)
        elif k == -1:
            sij = vec.new_empty(n, 3, h)
            out = (sij,)
        else:
            out = states[k + 1] = (
                vec.new_empty(n, h),
                vec.new_empty(n, 3, h),
                vec.new_empty(n, h),
                vec.new_empty(n, q),
                vec.new_empty(n, q),
            )
        visit(k, state, out, False)
    del state, out
    dsij = torch.zeros_like(sij)
    for k in range(depth - 1, -3, -1):
        if k >= 0:
            state = states.pop(k)
            prev = tuple(torch.zeros_like(x) for x in state)
        elif k == -1:
            prev, upstream = upstream, (dsij,)
        else:
            state, prev = (), ()
        visit(k, state, prev, True)
        upstream = prev
        if k > 0:
            del state
        elif k == 0:
            sij = None
        elif k == -1:
            dsij = None
    if sum(st.c for st in stripes if st.stop <= nr[0]) < nr[0]:
        from alphanet.infer._accelerated.isolated import site_energy

        missing = torch.ones(nr[0], device=site.device, dtype=torch.bool)
        for st in stripes:
            if st.stop <= nr[0]:
                missing[st.core] = False
        site[missing] = site_energy(model, species[: nr[0]][missing])
    return site, dr
