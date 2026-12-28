"""Normalization, internal relaxation and the geometry of a single-shell crystal."""

import numpy as np
import pytest
import torch
from ase.build import bulk
from ase.units import GPa

from alphanet.config import AlphaConfig
from alphanet.models.model import AlphaNetWrapper
from scripts.check_elastic import _coordinates, _response, elastic_response


def test_kelvin_coordinates_and_internal_modes():
    basis, modes = _coordinates(5)
    np.testing.assert_allclose(basis.reshape(6, 9) @ basis.reshape(6, 9).T, np.eye(6), atol=1.0e-14)
    np.testing.assert_allclose(modes.T @ modes, np.eye(4), atol=1.0e-14)
    np.testing.assert_allclose(modes.sum(axis=0), 0.0, atol=1.0e-14)


def test_internal_relaxation():
    # E = 3 |strain|^2 + |u|^2 + 2 strain_xx u_x
    def energy(q):
        return 3 * q[:6].square().sum() + q[6:].square().sum() + 2 * q[0] * q[6]

    result = _response(energy, 2, 1.0 / GPa)
    assert result["internal_min_eV_A2"] == pytest.approx(2.0)
    np.testing.assert_allclose(result["clamped"]["voigt_GPa"], np.diag([6.0, 6.0, 6.0, 3.0, 3.0, 3.0]))
    np.testing.assert_allclose(
        result["relaxed"]["kelvin_eigenvalues_GPa"], [4.0, 6.0, 6.0, 6.0, 6.0, 6.0]
    )
    for fd in result["relaxed"]["finite_difference_GPa"].values():
        assert fd == pytest.approx(4.0)
    soft = _response(lambda q: -q[-1].square(), 2, 1.0)
    assert soft["relaxed"] is None and soft["internal_min_eV_A2"] < 0.0
    assert np.isfinite(soft["clamped"]["voigt_GPa"]).all()


def test_six_neighbor_inversion_symmetry():
    # In a rock salt cell with just the axial shell in range, opposite
    # neighbors have equal features. A length-preserving tilt cannot enter
    # the sum of vectors. The traceless second moment distinguishes it.
    atoms = bulk("RbI", "rocksalt", a=7.4)
    results = []
    for strength in (0.0, 0.4):
        torch.manual_seed(5)
        cfg = AlphaConfig(
            hidden_channels=32,
            num_layers=2,
            num_radial=8,
            has_dropout_flag=False,
            smooth_cutoff=True,
            phase_width=0.5,
            cinf=True,
            moment_strength=strength,
            dtype="64",
            cutoff=5.0,
            device="cpu",
        )
        model = AlphaNetWrapper(cfg).double().eval().requires_grad_(False)
        r = elastic_response(model, atoms, internal=False)
        results.append(np.array(r["clamped"]["voigt_GPa"]))
    np.testing.assert_allclose(results[0][3:, :], 0.0, atol=1.0e-9)
    assert np.all(np.diag(results[1])[3:] > 1.0)
    atoms.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        elastic_response(model, atoms)


def test_one_atom_limit():
    def energy(q):
        return q[3] + 2 * q.square().sum()

    r = _response(energy, 1, 1.0 / GPa)
    assert r["relaxed"] == r["clamped"]
    assert r["stress_GPa"][1][2] == pytest.approx(2**-0.5)
    assert r["max_force_eV_A"] == 0
