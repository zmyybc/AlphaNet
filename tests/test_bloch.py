"""Primitive-cell harmonic response against an explicit repeated-cell Hessian."""

import numpy as np
import pytest
import torch
from ase import Atoms

from alphanet.checkpoints import export_model
from alphanet.config import AlphaConfig
from alphanet.models.model import AlphaNetWrapper


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("strength", [0.0, 0.4])
def test_primitive_bloch_matches_supercell(tmp_path, strength, backend):
    from alphanet.infer.phonons import THZ, BlochPhonons, TorchBlochPhonons

    if backend == "jax" and not pytest.importorskip("jax").config.x64_enabled:
        pytest.skip("requires JAX_ENABLE_X64=1")

    torch.manual_seed(37)
    cfg = AlphaConfig(
        num_layers=2,
        hidden_channels=32,
        num_radial=8,
        dtype="64",
        cinf=True,
        moment_strength=strength,
        moment_l3=strength / 2,
        moment_l4=-strength / 4,
        phase_width=0.2,
        smooth_cutoff=True,
        has_dropout_flag=False,
    )
    model = AlphaNetWrapper(cfg).double().eval().requires_grad_(False)
    source, path = tmp_path / "source.pt", tmp_path / "test.safetensors"
    torch.save(dict(model=model.state_dict(), model_config=cfg.model_dump()), source)
    export_model(source, path)
    calc = BlochPhonons(path) if backend == "jax" else TorchBlochPhonons(path, batch_size=3)
    atoms = Atoms(
        "SiC",
        scaled_positions=[[0.2, 0.5, 0.8], [0.68, 0.41, 0.72]],
        cell=[[3.8, 0.0, 0.2], [0.3, 5.9, 0.7], [0.1, 0.5, 6.1]],
        pbc=True,
    )
    atoms.set_masses([30.0, 13.0])
    large = atoms.repeat((4, 1, 1))
    x = torch.tensor(large.positions, dtype=torch.double, requires_grad=True)
    z = torch.tensor(large.numbers)
    e = model(
        x,
        z,
        torch.zeros_like(z),
        torch.tensor([len(z)]),
        torch.tensor(large.cell.array)[None],
        prefix="train",
    )[0]
    (force_grad,) = torch.autograd.grad(e.sum(), x, create_graph=True)
    block = (
        torch.stack(
            [
                torch.autograd.grad(y, x, retain_graph=True)[0].flatten()
                for y in force_grad[:2].flatten()
            ]
        )
        .detach()
        .numpy()
    )
    scale = np.repeat(large.get_masses(), 3) ** -0.5
    block *= scale[:6, None] * scale[None, :] * THZ**2
    q = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [-0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [1.25, 0.0, 0.0]]
    )
    phases = np.exp(2j * np.pi * q[:, 0, None] * np.arange(4))
    reference = np.einsum("itj,qt->qij", block.reshape(6, 4, 6), phases)
    matrices = calc.dynamical_matrices(atoms, q)
    assert abs(reference[1].imag).max() > 1e-7
    np.testing.assert_allclose(matrices, reference, atol=2e-8, rtol=2e-8)
    np.testing.assert_allclose(matrices[1].conj(), matrices[2], atol=1e-10)
    np.testing.assert_allclose(matrices[1], matrices[-1], atol=1e-10)
    translations = (
        np.repeat(np.eye(3)[None, :, :], 2, axis=0) * np.sqrt(atoms.get_masses())[:, None, None]
    )
    np.testing.assert_allclose(matrices[0] @ translations.reshape(6, 3), 0.0, atol=1e-8)
    values = np.linalg.eigvalsh(reference)
    actual = calc.frequencies(atoms, q)
    np.testing.assert_allclose(actual * abs(actual), values, atol=2e-8, rtol=2e-8)
    for invalid in ([], [0, 0, 0], [[0, 0, np.inf]]):
        with pytest.raises(ValueError, match="fractional"):
            calc.frequencies(atoms, invalid)
    if backend == "torch":
        from alphanet.infer.modes import commensurate_mode

        spectrum, waves = np.linalg.eigh(matrices[1])
        # Check the cell-translation phase, sign convention and mass factors
        # against a second derivative of the ordinary commensurate cell.
        frozen = commensurate_mode(atoms, q[1], waves[:, 2])
        v = torch.tensor(frozen.arrays["mode"], dtype=torch.float64)
        t = torch.zeros((), dtype=torch.float64, requires_grad=True)
        z = torch.tensor(frozen.numbers)
        energy = model(
            torch.tensor(frozen.positions) + t * v,
            z,
            torch.zeros_like(z),
            torch.tensor([len(z)]),
            torch.tensor(frozen.cell.array)[None],
            prefix="train",
            compute_forces=False,
            compute_stress=False,
        )[0]
        (slope,) = torch.autograd.grad(energy, t, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, t)
        mass = (v.square().sum(dim=1) * torch.tensor(frozen.get_masses())).sum()
        assert float(curvature / mass) * THZ**2 == pytest.approx(spectrum[2], abs=2e-8)
    isolated = Atoms("He", positions=[[0.0, 0.0, 0.0]], cell=[16] * 3, pbc=True)
    empty = calc.dynamical_matrices(isolated, q)
    assert empty.shape == (len(q), 3, 3) and not np.count_nonzero(empty)
    with pytest.raises(ValueError, match="Coincident"):
        calc.dynamical_matrices(isolated + isolated, q)
    with pytest.raises(ValueError, match="masses"):
        isolated.set_masses([0.0])
        calc.dynamical_matrices(isolated, q)
    atoms.pbc[2] = False
    with pytest.raises(ValueError, match="3D"):
        calc.frequencies(atoms, q)
