"""Check local phase queries against independent full-network messages."""

import math

import pytest
import torch

from alphanet.infer._accelerated.branch_check import native_phase, turn_offset


def test_branch_turn_preserves_both_derivatives():
    phase = torch.tensor([math.pi - 1e-6, 0.25, -math.pi + 2e-6], requires_grad=True)
    native = torch.tensor([-math.pi + 1e-6, -3.0, math.pi - 1.0e-6], dtype=torch.float64)
    envelope = torch.tensor(0.4, requires_grad=True)
    corrected = phase + turn_offset(phase, native, 1e-5)
    assert not turn_offset(phase, native, 1e-5).requires_grad
    torch.testing.assert_close(corrected, phase + phase.new_tensor([-math.tau, 0, math.tau]))
    (corrected * envelope).sum().backward()
    torch.testing.assert_close(phase.grad, envelope.expand_as(phase))
    torch.testing.assert_close(envelope.grad, corrected.sum())


def _cone(edges, query, k, size):
    # Build a compact query graph independently of the GPU partitioner.
    roots = query[0].tolist() if k else query.flatten().tolist()
    rows = list(dict.fromkeys(roots))
    active = rows[:]
    nr, ne, indices = [len(rows)], [0], []
    for _ in range(k + 2):
        ids = torch.isin(edges[1], torch.tensor(active)).nonzero().flatten().tolist()
        next_nodes = [i for i in edges[0, ids].tolist() if i not in rows]
        active = list(dict.fromkeys(next_nodes))
        indices.extend(ids)
        rows.extend(active)
        nr.append(len(rows))
        ne.append(len(indices))
    lut = torch.full((size,), -1, dtype=torch.long)
    lut[rows] = torch.arange(len(rows))
    return rows, lut[edges[:, indices]], indices, nr, ne, lut[query]


@pytest.mark.parametrize("smooth", [True, False])
def test_local_prefix_matches_every_layer(raw_scalar_omat24, monkeypatch, smooth):
    from alphanet.checkpoints import load_model
    from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper

    model, _ = load_model(raw_scalar_omat24, precision="64")
    w = AlphaNetEdgeForcesWrapper(model.model).eval().requires_grad_(False)
    w.smooth_cutoff = smooth
    recorded = []
    for op in w.message_layers:
        op.use_fused_ops = False
        op.smooth_cutoff = smooth

        def capture(*args, fn=op._scalar_message, **kwargs):
            actual = fn(*args, **kwargs)
            recorded.append(actual.detach().clone())
            return actual

        monkeypatch.setattr(op, "_scalar_message", capture)
    # The finite chain is longer than the largest local dependency cone.
    # The first and last sites have different neighborhoods from the interior.
    rng = torch.Generator().manual_seed(732)
    n = 41
    x = torch.randn(n, 3, generator=rng, dtype=torch.float64) * 0.21
    x[:, 0] += torch.arange(n, dtype=torch.float64) * 2.2
    z = torch.randint(1, 16, (n,), generator=rng)
    d = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    edges = ((d > 0) & (d < w.cutoff)).nonzero().T.contiguous()
    dr = x[edges[0]] - x[edges[1]]
    w(dict(positions=x, vectors=dr.clone(), node_attrs=z, edge_index=edges, natoms=(n, n)))
    assert len(recorded) == 4
    monkeypatch.undo()
    ids = torch.tensor([0, 2, edges.shape[1] // 2, 2])
    for layer, expected in enumerate(recorded):
        rows, sub, take, nr, ne, query = _cone(edges, edges[:, ids], layer, n)
        assert len(rows) < n
        vectors = torch.cat((dr[take], dr[ids]))
        got = native_phase(w, z[rows], sub, vectors, nr, ne, layer, query)
        torch.testing.assert_close(got, expected[ids], atol=5.0e-12, rtol=0, check_dtype=True)
