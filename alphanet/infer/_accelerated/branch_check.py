"""Check sparse atan2 branch decisions against a native FP64 prefix.

An almost-real negative complex value can change its angle by a full turn
when the imaginary part rounds across zero. Before applying a radial mask,
find those edges, compute only their required FP64 phase inputs and choose
the same turn. The integer turn has zero derivative away from the branch
cut. The original phase VJP and all derivatives of the radial mask remain
active. This does not remove the discontinuity of a fitted atan2 model.
"""

import math

import torch


def _project(m, field, direction, mean, dr, src, dst, cutoff, hidden, radial):
    cross = torch.cross(dr, mean[dst], dim=-1)
    vertical = torch.cross(direction, cross, dim=-1)
    frame = torch.stack((direction, cross, vertical), dim=-1)

    def scalar(ids):
        x = (field[ids].unsqueeze(2) * frame.unsqueeze(-1)).sum(1)
        x[:, 1].square_()
        x = x.transpose(1, 2)
        return (m.lin(x).squeeze(-1) + x[:, :, 0]) / math.sqrt(m.hidden_channels)

    pair = torch.cat((scalar(dst), scalar(src)), dim=-1) * cutoff
    return torch.cat((pair, hidden, radial), dim=-1)


@torch.no_grad()
def native_phase(m, z, edges, dr, nr, ne, layer, query):
    """Compute raw phases for local (source, receiver) pairs on a compact graph.

    dr contains the graph vectors followed by the query vectors. Duplicated
    queries never enter neighborhood sums. nr and ne give cumulative counts
    by hop, starting with the roots and zero edges.
    """
    ngraph = edges.shape[1]
    r = torch.linalg.vector_norm(dr, dim=1)
    direction = dr / (r[:, None] + m.eps)
    cutoff = 0.5 * (torch.cos(r[:, None] * m.pi / m.cutoff) + 1.0)
    radial = m.radial_emb(r)
    hidden = m.radial_lin(radial) * cutoff
    s = m.neighbor_emb(z, m.z_emb_ln(m.z_emb(z)), edges, hidden[:ngraph])

    # Only the neighbor embedding reads the outermost shell. A directed
    # query j -> i needs the local frame at i and projected fields at i,j.
    ns, es = nr[layer + 1], ne[layer + 1]
    field = m.S_vector(s[:ns], direction[:es, :, None], edges[:, :es], hidden[:es])
    dst = edges[1, :es]
    weights = cutoff[:es] if m.smooth_cutoff else torch.ones_like(cutoff[:es])
    denominator = weights.new_zeros((ns, 1)).index_add_(0, dst, weights)
    mean = dr.new_zeros((ns, 3)).index_add_(0, dst, dr[:es] * weights)
    mean = mean / denominator.clamp_min(m.eps)

    # Compute wide edge descriptors only for those used by an actual message.
    active = ne[layer]
    rows = torch.cat(
        (
            torch.arange(active, device=z.device),
            torch.arange(ngraph, len(r), device=z.device),
        )
    )
    src, dst = torch.cat((edges[:, :active], query), dim=1)
    features = _project(
        m, field, direction[rows], mean, dr[rows], src, dst, cutoff[rows], hidden[rows], radial[rows]
    )
    s = s[: nr[layer]]
    v = s.new_zeros((len(s), 3, m.hidden_channels))
    rope = None
    for k in range(layer):
        end = ne[layer - k]
        count = nr[layer - k - 1]
        rope, ds, dv = m.message_layers[k](
            s,
            v,
            edges[:, :end],
            radial[:end],
            features[:end],
            direction[:end],
            rope,
            cutoff[:end] if m.smooth_cutoff else None,
        )
        rope = rope[:count]
        s = s[:count] + ds[:count]
        v = v[:count] + dv[:count]
        ds, dv = m.FTEs[k](s, v)
        s, v = s + ds, v + dv

    # The atom-local complex readout does not feed subsequent messages.
    # At the requested layer only the projected *source* enters the phase.
    x = s[query[0]]
    if rope is not None:
        rc, rs = rope[query[0]].chunk(2, dim=-1)
        xr, xi = x.chunk(2, dim=-1)
        x = torch.cat((xr * rc - xi * rs, xr * rs + xi * rc), dim=-1)
    op = m.message_layers[layer]
    xh = op.x_proj(op.x_layernorm(x))
    gate = op.rbf_proj(radial[ngraph:]) * op.dir_proj(features[active:])
    width = op.hidden_channels
    return op._scalar_message(xh[:, :width] * gate[:, :width], gate)


def turn_offset(phase, reference, angle):
    """Return a piecewise constant 2π shift only on near-cut channels."""
    with torch.no_grad():
        turns = ((reference - phase) / math.tau).round()
        turns = turns.masked_fill(phase.abs() < math.pi - angle, 0)
        return (turns * math.tau).to(phase.dtype)


class BranchCheck:
    """One observer per domain. The graph and coordinate tensors are shared."""

    def __init__(self, model, rows, graph, settings, stats):
        self.m = model
        self.rows = rows
        self.graph = graph
        self.settings = settings
        self.stats = stats
        self.layer = 0

    def quantum(self, norm):
        pass

    def mask(self, site):
        return site

    @torch.no_grad()
    def _query(self, layer, send, recv):
        from alphanet.infer._accelerated.domains import _domain

        xyz, types, size, ptr, neighbors, lut = self.graph
        # A layer-k source needs k message hops plus two embedding hops.
        # For k>=1 the receiver and its complete field are already covered.
        roots = send if layer else torch.cat((send, recv))
        roots = roots.unique().int()
        rows, edges, src, dst, nr, ne = _domain(0, len(roots), ptr, neighbors, lut, layer, roots=roots)
        if ne[-1] > self.settings["edge_budget"] and len(send) > 1:
            del rows, edges, src, dst
            mid = len(send) // 2
            return torch.cat(
                (
                    self._query(layer, send[:mid], recv[:mid]),
                    self._query(layer, send[mid:], recv[mid:]),
                )
            )
        lut[rows] = torch.arange(len(rows), device=rows.device, dtype=lut.dtype)
        query = torch.stack((lut[send], lut[recv])).long()
        lut[rows] = -1
        dr = xyz[torch.cat((src, send))] - xyz[torch.cat((dst, recv))]
        dr -= (dr / size).round() * size
        self.stats["phase_batches"] += 1
        return native_phase(self.m, types[rows], edges, dr, nr, ne, layer, query)

    def phase(self, phi, target, source, n):
        layer = self.layer
        self.layer += 1
        angle = self.settings["angle"]
        with torch.no_grad():
            near = phi.detach().abs().amax(dim=1) >= (math.pi - angle)
            indices = near.nonzero().flatten()
            if not len(indices):
                return phi
            self.stats["phase_queries"] += len(indices)
            shifts = []
            for subset in indices.split(self.settings["batch"]):
                send = self.rows[source[subset]]
                recv = self.rows[target[subset]]
                exact = self._query(layer, send, recv)
                shifts.append(turn_offset(phi[subset], exact, angle))
            delta = torch.cat(shifts)
            self.stats["phase_corrections"].add_(torch.count_nonzero(delta))
        # Keep the original derivative through phase. The subsequent
        # multiplication by the envelope must see the corrected value.
        return phi.index_add(0, indices, delta)
