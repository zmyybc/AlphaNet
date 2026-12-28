"""Exact harmonic response of a finite-range AlphaNet in a periodic crystal.

A unit-cell derivative uses three phase samples of the same crystal. These
samples propagate only the constant and first harmonics, sufficient for the
mean energy through second order. They are not a finite-amplitude model.
"""

import math
from types import SimpleNamespace

import numpy as np
import torch
from ase import units
from matscipy.neighbours import neighbour_list

from alphanet.checkpoints import load_model
from alphanet.models.graph import GraphData

THZ = math.sqrt(units._e / units._amu) / (2.0 * math.pi * 100.0)


def _cell_energy(cfg, amplitudes, p, q, z, mass, edges, vectors, images):
    import jax.numpy as jnp

    from alphanet.models.jax_inference import energy

    # Sign convention for D_ij(q) is exp(+2 pi i q . R), with R the cell
    # translation of the sender. The basis position is absent from the phase.
    n = z.size
    j, i = edges
    theta = (2 * jnp.pi) * (images @ q)

    def shift(samples):
        y = samples.reshape((3, j.size, *samples.shape[1:]))
        shape = (1, j.size) + (1,) * (y.ndim - 2)
        mean = y.mean(axis=0)
        quadrature = (jnp.roll(y, -1, axis=0) - jnp.roll(y, 1, axis=0)) / math.sqrt(3.0)
        shifted = mean + jnp.cos(theta).reshape(shape) * (y - mean)
        return (shifted + jnp.sin(theta).reshape(shape) * quadrature).reshape(samples.shape)

    # Real cos and sin coordinates. 2/3 times their phase sum has unit
    # norm on each harmonic, including Gamma and zone-boundary q points.
    basis = jnp.array([[1.0, 0.0], [-0.5, math.sqrt(0.75)], [-0.5, -math.sqrt(0.75)]])
    u = (basis @ amplitudes).reshape((3, n, 3)) / jnp.sqrt(mass)[None, :, None]
    delta = shift(u[:, j, :].reshape((-1, 3))) - u[:, i, :].reshape((-1, 3))
    dr = jnp.tile(vectors, (3, 1)) + delta
    offsets = n * jnp.arange(3, dtype=edges.dtype)[:, None]
    ij = jnp.stack([(end[None, :] + offsets).reshape(-1) for end in (j, i)])
    graph = SimpleNamespace(
        z=jnp.tile(z, 3), edge_index=ij, edge_vec=dr, edge_attr=jnp.linalg.norm(dr, axis=1)
    )
    total = energy(p, graph, cfg, transport=shift)
    return (2.0 / 3.0) * total


def _response(cfg):
    import jax
    import jax.numpy as jnp

    def averaged(amplitudes, *args):
        return _cell_energy(cfg, amplitudes, *args)

    gradient = jax.grad(averaged)

    @jax.jit
    def compute(p, q, numbers, masses, edges, vectors, images):
        size = numbers.size * 3
        u0 = jnp.zeros((size,), dtype=vectors.dtype)

        def columns(u):
            amplitude = jnp.stack((u, u0))
            return gradient(amplitude, p, q, numbers, masses, edges, vectors, images)

        # Columns for cosine perturbations already determine the full
        # complex dynamical matrix. The lower block is minus its imaginary part.
        h = jax.jacfwd(columns)(u0)
        return (h[0] - 1j * h[1]) * THZ**2

    return compute


class _Base:
    def _prepare(self, atoms, qpoints):
        q = np.asarray(qpoints, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 3 or len(q) == 0 or not np.isfinite(q).all():
            raise ValueError("Provide a finite array of fractional q points with shape (M, 3)")
        if not atoms.pbc.all() or len(atoms) == 0:
            raise ValueError("Use a nonempty periodic 3D cell")
        masses = atoms.get_masses()
        if not np.isfinite(masses).all() or np.any(masses <= 0.0):
            raise ValueError("Atomic masses must be finite and positive")
        if np.any((atoms.numbers < 1) | (atoms.numbers > 94)):
            raise ValueError("Expected atomic numbers from 1 to 94")
        cell = np.asarray(atoms.cell)
        if (
            not np.isfinite(cell).all()
            or not np.isfinite(atoms.positions).all()
            or atoms.cell.rank != 3
            or not np.isfinite(np.linalg.det(cell))
            or np.linalg.det(cell) == 0
        ):
            raise ValueError("Use finite coordinates and a nonsingular cell")
        i, j, images = neighbour_list("ijS", atoms=atoms, cutoff=self.config.cutoff)
        vectors = atoms.positions[j] - atoms.positions[i] + images @ cell
        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Coincident nuclei have undefined distance derivatives")
        return q, masses, j, i, vectors, images

    @staticmethod
    def _hermitian(d):
        adjoint = d.conj().swapaxes(-2, -1)
        if not np.isfinite(d).all() or not np.allclose(d, adjoint, rtol=1.0e-9, atol=1.0e-8):
            raise ArithmeticError("Harmonic response failed its finite Hermitian check")
        return (d + adjoint) * 0.5

    def frequencies(self, atoms, qpoints):
        """Return signed frequencies in THz, preserving negative curvatures."""
        values = np.linalg.eigvalsh(self.dynamical_matrices(atoms, qpoints))
        return np.sign(values) * np.sqrt(np.abs(values))


class BlochPhonons(_Base):
    """JAX FP64 harmonic response, one 3N x 3N matrix per fractional q point.

    Input masses are in amu. Results are in THz². Includes all periodic
    images in the model, without a non-analytic dipole correction.
    Use small input cells. The number of derivatives grows with cell size.
    """

    def __init__(self, checkpoint, config=None, *, device="cpu"):
        from alphanet.infer.jax_calc import AlphaNetCalculator

        self.calculator = AlphaNetCalculator(checkpoint, config, device=device, precision="64")
        self.config = cfg = self.calculator.config
        if not cfg.cinf or not cfg.use_pbc:
            raise ValueError("Bloch response requires a C∞ periodic potential")
        self._compute = _response(cfg)

    def dynamical_matrices(self, atoms, qpoints):
        """Return Hermitian matrices in the cell-periodic basis at each q."""
        import jax
        import jax.numpy as jnp

        q, masses, j, i, vectors, images = self._prepare(atoms, qpoints)
        if not len(j):
            size = 3 * len(atoms)
            return np.zeros((len(q), size, size), dtype=np.complex128)
        calc = self.calculator
        with jax.default_device(calc.device):
            args = (
                jnp.asarray(atoms.numbers, dtype=jnp.int32),
                jnp.asarray(masses, dtype=jnp.float64),
                jnp.asarray(np.stack((j, i)), dtype=jnp.int32),
                jnp.asarray(vectors, dtype=jnp.float64),
                jnp.asarray(images, dtype=jnp.int32),
            )
            result = []
            for point in q:
                d = np.asarray(self._compute(calc.params, jnp.asarray(point), *args))
                result.append(self._hermitian(d))
            return np.stack(result)


def _torch_response(model, q, z, masses, j, i, vectors, images):
    """Differentiate all q points in a batch with a single graph of the unit cell."""
    count, n, edges = q.size(0), z.numel(), j.numel()
    phases = (q @ images.T) * (2.0 * math.pi)
    cosine, sine = phases.cos(), phases.sin()

    def shift(values):
        y = values.reshape(count, 3, edges, *values.shape[1:])
        shape = (count, 1, edges) + (1,) * (y.ndim - 3)
        mean = y.mean(dim=1, keepdim=True)
        quadrature = (y.roll(-1, 1) - y.roll(1, 1)) / math.sqrt(3.0)
        output = mean + cosine.view(shape) * (y - mean) + sine.view(shape) * quadrature
        return output.reshape_as(values)

    # Two independent sets of amplitudes per wave vector. A cosine
    # displacement in column k gives both components of D[:, k].
    amplitudes = q.new_zeros((count, 2, 3 * n), requires_grad=True)
    a, b = amplitudes.unbind(dim=1)
    u = torch.stack((a, -0.5 * a + math.sqrt(0.75) * b, -0.5 * a - math.sqrt(0.75) * b), dim=1)
    u = u.view(count * 3, n, 3) * masses.rsqrt().view(1, n, 1)
    offsets = n * torch.arange(3 * count, device=q.device).view(-1, 1)
    indices = torch.stack(tuple((end + offsets).flatten() for end in (j, i)))
    delta = shift(u[:, j].reshape(-1, 3)) - u[:, i].reshape(-1, 3)
    dr = vectors.repeat(count * 3, 1) + delta
    numbers = z.repeat(count * 3)
    graph = GraphData(
        u.reshape(-1, 3),
        torch.zeros_like(numbers),
        numbers,
        numbers.new_full((1,), numbers.numel()),
        indices,
        dr.norm(dim=1),
        dr,
    )
    energy = model(graph, "infer", compute_forces=False, compute_stress=False, transport=shift)[0]
    (grad,) = torch.autograd.grad(energy * (2.0 / 3.0), amplitudes, create_graph=True)
    columns = []
    for k in range(3 * n):
        (col,) = torch.autograd.grad(grad[:, 0, k].sum(), amplitudes, retain_graph=k + 1 < 3 * n)
        columns.append(col)
    h = torch.stack(columns, dim=-1)
    return torch.complex(h[:, 0], -h[:, 1]) * THZ**2


class TorchBlochPhonons(_Base):
    """FP64 Bloch response from the original PyTorch model, in THz².

    Batching shares each backward pass over independent q points. Memory
    increases with batch size, edges per primitive cell and model width.
    Use small cells, complete periodic image lists and physical masses.
    """

    def __init__(self, checkpoint, config=None, *, device="cpu", batch_size=1):
        wrapper, cfg = load_model(checkpoint, config, device=device, precision="64")
        if not cfg.cinf or not cfg.use_pbc or cfg.use_sigmoid or cfg.num_targets != 1:
            raise ValueError("Bloch response requires a scalar C∞ periodic potential")
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.config = cfg
        self.batch_size = batch_size
        self.model = wrapper.model.eval().requires_grad_(False)
        self.model.use_fused_ops = False
        for layer in self.model.message_layers:
            layer.use_fused_ops = False
        self.device = next(self.model.parameters()).device

    @torch.enable_grad()
    def dynamical_matrices(self, atoms, qpoints):
        """Return Hermitian matrices in the cell-periodic basis at each q."""
        q, masses, j, i, vectors, images = self._prepare(atoms, qpoints)
        if not len(j):
            size = 3 * len(atoms)
            return np.zeros((len(q), size, size), dtype=np.complex128)
        data = tuple(
            torch.as_tensor(a, device=self.device, dtype=d)
            for a, d in (
                (atoms.numbers, torch.long),
                (masses, torch.double),
                (j, torch.long),
                (i, torch.long),
                (vectors, torch.double),
                (images, torch.double),
            )
        )
        points = torch.as_tensor(q, device=self.device, dtype=torch.double)
        blocks = []
        for batch in points.split(self.batch_size):
            d = _torch_response(self.model, batch, *data)
            blocks.append(self._hermitian(d.cpu().numpy()))
        return np.concatenate(blocks)
