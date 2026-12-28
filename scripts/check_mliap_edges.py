"""FP32 edge-wrapper regression checks. Local ghost emulation is not MPI."""

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from bench_mliap_edges import build, outputs, wrapper
from benchmark_ops import make_model

from alphanet.infer.fast_mliap import configure
from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


class Mirror:
    """Each ghost copies a local atom. Reverse accumulates the ghost adjoint."""

    def __init__(self, owners, width):
        self.owners = owners
        self.ndescriptors = width
        self.nf = self.nb = 0

    def forward_exchange(self, src, dst, width):
        assert width == self.ndescriptors and src.dtype == torch.float64
        self.nf += 1
        dst.copy_(src)
        dst[-len(self.owners) :].copy_(src[self.owners])

    def reverse_exchange(self, src, dst, width):
        assert width == self.ndescriptors and src.dtype == torch.float64
        self.nb += 1
        dst.copy_(src)
        dst.index_add_(0, self.owners, src[-len(self.owners) :])
        dst[-len(self.owners) :].zero_()


def ghost_graph(data, h):
    z = data["node_attrs"]
    n = len(z)
    owner = torch.arange(0, n, 3, device=z.device)
    mapping = torch.arange(n, device=z.device)
    mapping[owner] = n + torch.arange(len(owner), device=z.device)
    edges = data["edge_index"].clone()
    edges[0, ::2] = mapping[edges[0, ::2]]
    return dict(
        data,
        node_attrs=torch.cat((z, z[owner])),
        edge_index=edges,
        positions=data["positions"].new_zeros((n + len(owner), 3)),
        natoms=z.new_tensor([n, n + len(owner)]),
        lammps_ptr=Mirror(owner, 3 * h),
    )


def compare(out, ref, label):
    for x, y in zip(out, ref):
        torch.testing.assert_close(x, y, atol=2e-5, rtol=5e-5)
    print(label, "max|dPair|", float((out[2] - ref[2]).abs().max()))


def main():
    torch.manual_seed(0)
    data, vol = build("NaCl", 2, 12)
    # Random order, a non-contiguous index view and a partial final tile.
    p = torch.randperm(data["vectors"].size(0), device="cuda")
    data["edge_index"] = data["edge_index"][:, p].T.contiguous().T
    data["vectors"] = data["vectors"].detach()[p].requires_grad_()
    ref = wrapper("native")(data)
    for mode in (
        "native",
        "partial",
        "fused",
        "folded",
        "partial:257",
        "fused:257",
        "folded:257",
        "phase",
        "split",
        "fp3",
        "bf3",
        "fp3:257",
        "phase+stream:257",
        "fp3+stream:257",
        "phase+gate+jac",
        "fp3+gate+rank+jac",
        "fp3+gate+rank+jac:257",
        "fp3+gate+rank+jac+stream:257",
        "fp3+gate+rank+jac+lut+tune+seg+pack",
        "fp3+gate+rank+jac+lut+tune+seg+joint+pack",
        "fp3+gate+rank+jac+lut+tune+seg+joint+pack+nodes:257",
        "fp3+gate+rank+lut+tune+seg+pack+stream:257",
        "fp3+gate+rank+jac+lut+tune+seg+joint+pack+stream:257",
    ):
        w = wrapper(mode)
        out = w(data)
        compare(out, ref, mode)
        ghosts = ghost_graph(data, w.hidden_channels)
        ptr = ghosts["lammps_ptr"]
        compare(w(ghosts), ref, mode + " ghost")
        assert ptr.nf == (13 if mode == "native" else 8)
        print("mock exchanges", ptr.nf, ptr.nb)
        force = outputs(data, vol, out)["force"]
        torch.testing.assert_close(force, outputs(data, vol, ref)["force"], atol=3e-5, rtol=5e-5)

    # Perturb coordinates, relabel sites and reshuffle neighbors after capture.
    w = wrapper("fp3+graph")
    old = w(data)
    old_copy = tuple(t.clone() for t in old)
    changed, _ = build("NaCl", 2, 20)
    assert changed["vectors"].shape == data["vectors"].shape
    perm = torch.randperm(len(changed["node_attrs"]), device="cuda")
    changed["node_attrs"] = changed["node_attrs"][perm]
    changed["edge_index"] = perm.argsort()[changed["edge_index"]]
    compare(w(changed), wrapper("native")(changed), "graph new geometry and numbering")
    smaller, _ = build("Si", 1, 5)
    compare(w(smaller), wrapper("native")(smaller), "graph size fallback")
    compare(w(data), ref, "graph replay after fallback")
    for a, b in zip(old, old_copy):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    # Exercise expansion and contraction within a fixed capacity, then
    # overflow it without losing any real edges. No graph data is shared
    # between frames except the working buffers.
    w = wrapper("fp3+gate+rank+jac+lut+tune+seg+joint+pack+buffer")
    for change in (0, -72, 15, -1, 0, 250, 2):
        e = len(data["vectors"])
        idx = torch.arange(e + change, device="cuda") % e
        graph = dict(data, vectors=data["vectors"][idx], edge_index=data["edge_index"][:, idx])
        hits = w._graph_hits
        got = w(graph)
        assert (w._graph_hits - hits) == int(len(idx) < w._buffer_size[1])
        compare(got, wrapper("native")(graph), f"buffer delta {change:+d}")
    compare(w(smaller), wrapper("native")(smaller), "buffer node count fallback")
    compare(w(changed), wrapper("native")(changed), "buffer new geometry and numbering")

    for angle, smooth in ((True, False), (False, True), (True, True)):

        def create(angle=angle, smooth=smooth):
            model, _ = make_model(angle=angle, cutoff=smooth)
            return AlphaNetEdgeForcesWrapper(model.model).eval().cuda()

        reference = create()(data)
        for mode in (
            "fused",
            "folded",
            "phase",
            "fp3+stream",
            "phase+gate+jac",
            "phase+gate+jac+seg",
            "phase+gate+jac+joint+seg",
        ):
            w = configure(create(), mode, 257)
            compare(w(data), reference, f"random angle={angle} cutoff={smooth} {mode}")

    try:
        configure(wrapper("native").double())
    except RuntimeError as exc:
        assert "FP32" in str(exc)
    else:
        raise AssertionError("Unexpected FP64 dispatch")
    # Stress unaligned dimensions, low-magnitude adjoints and row scaling.
    plain = wrapper("folded").message_layers[0].dir_proj
    test = wrapper("fp3").message_layers[0].dir_proj
    for n in (1, 131, 2053):
        x = torch.randn((n, plain[0].in_features), device="cuda")
        x *= torch.logspace(-6, 0, n, device="cuda")[:, None]
        x.requires_grad_()
        u, v = plain(x), test(x)
        tangent = torch.randn_like(u) * 1e-6
        (gu,) = torch.autograd.grad(u, x, tangent)
        (gv,) = torch.autograd.grad(v, x, tangent)
        for a, b in ((u, v), (gu, gv)):
            err = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(a))
            print("projection", n, "relative L2", err)
            assert err < 8.0e-6
    print("PASS")


if __name__ == "__main__":
    main()
