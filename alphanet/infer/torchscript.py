"""Export the differentiable, single-structure energy on a supplied graph.

Create directed edges [sender, receiver] in each direction for all pairs
with 0 < distance <= cutoff. Supply the actual sender-minus-receiver
vectors, including periodic images. Neighbor search stays outside the trace.
"""

from pathlib import Path

import torch

from alphanet._files import atomic_output, same_input
from alphanet.checkpoints import load_model
from alphanet.models.graph import GraphData


class EdgeEnergy(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, numbers, edges, vectors):
        graph = GraphData(
            pos=vectors.new_zeros((numbers.size(0), 3)),
            z=numbers,
            batch=torch.zeros_like(numbers),
            natoms=torch._shape_as_tensor(numbers),
            edge_index=edges,
            edge_attr=vectors.norm(dim=-1),
            edge_vec=vectors,
        )
        total, _, _, site = self.model.forward_graph(
            graph,
            compute_forces=False,
            compute_stress=False,
            return_atom_energy=True,
        )
        return total, site


def _example(n, dtype):
    xyz = torch.tensor([[0, 0, 0], [0.83, 0, 0], [0.01, 1.15, 0.1]], dtype=dtype)[:n]
    edges = torch.where(~torch.eye(n, dtype=torch.bool))
    numbers = torch.tensor([1, 8, 6])[:n]
    return numbers, torch.stack(edges), xyz[edges[0]] - xyz[edges[1]]


def export_graph(checkpoint, destination, config=None, *, overwrite=False, phase_width=None):
    """Export a CPU TorchScript graph and verify a second atom/edge count."""
    path = Path(destination)
    if same_input(path, checkpoint, config):
        raise ValueError("Use an output path different from the source")
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    model, cfg = load_model(checkpoint, config, device="cpu", phase_width=phase_width)
    if cfg.use_sigmoid or cfg.readout != "sum" or cfg.reduce_mode != "sum":
        raise ValueError("Export requires additive energy and sum reduction")
    model.model.use_fused_ops = False
    adapter = EdgeEnergy(model).eval().requires_grad_(False)
    traced = torch.jit.trace(adapter, _example(3, model.precision), check_trace=False)
    frozen = torch.jit.freeze(traced.eval())
    for n in (2, 3):
        numbers, edges, vectors = _example(n, model.precision)
        vectors.requires_grad_()

        def result(fn, numbers=numbers, edges=edges, vectors=vectors):
            energy, site = fn(numbers, edges, vectors)
            (gradient,) = torch.autograd.grad(energy, vectors)
            return energy, site, gradient

        torch.testing.assert_close(result(frozen), result(adapter))
    with atomic_output(path, overwrite=overwrite) as temporary:
        torch.jit.save(frozen, str(temporary))
    return path
