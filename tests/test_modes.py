"""Real displacements commensurate with a fractional reciprocal vector."""

import numpy as np
import pytest
from ase import Atoms

from alphanet.infer.modes import commensurate_mode


@pytest.mark.parametrize(
    "q,order",
    [
        ([0.0, 0.0, 0.0], 1),
        ([0.5, -0.5, 0.0], 2),
        ([1.2, 0.0, 0.4], 5),
        ([0.5, -1 / 3, 0.0], 6),
        ([2 / 3, 0.5, 0.2], 30),
        ([6 / 19, 6 / 19, 7 / 15], 285),
    ],
)
def test_minimal_commensurate_mode(q, order):
    atoms = Atoms(
        "SiC",
        scaled_positions=[[0.35, 0.6, 0.3], [0.27, 0.2, 0.4]],
        cell=[[3.8, 0.0, 0.2], [0.3, 5.9, 0.7], [0.1, 0.5, 6.1]],
        pbc=True,
    )
    v = np.array([[0.0, 1j, 0.0], [0.0, 0.0, 1j]])
    out = commensurate_mode(atoms, q, v, max_cells=order)
    M = np.asarray(out.info["supercell_matrix"])
    assert len(out) == order * 2 and round(np.linalg.det(M)) == order
    np.testing.assert_allclose(M @ q, np.rint(M @ q), atol=1e-10)
    np.testing.assert_allclose(out.cell, M @ atoms.cell.array, atol=1e-10)
    np.testing.assert_array_equal(out.get_masses(), np.tile(atoms.get_masses(), order))
    w = out.arrays["mode"]
    assert np.linalg.norm(w, axis=1).max() == pytest.approx(1.0)
    k = 2 * np.argmax(abs(w[::2, 1]))
    assert abs(w[k, 1] / w[k + 1, 2]) == pytest.approx(
        np.sqrt(atoms.get_masses()[1] / atoms.get_masses()[0])
    )
    if order > 1:
        np.testing.assert_allclose(w.reshape(order, 2, 3).sum(axis=0), 0.0, atol=1e-10)
    assert "mode" not in atoms.arrays


def test_invalid_mode_inputs():
    a = Atoms("C", cell=[3, 3, 3], pbc=True)
    for q in ([1 / 7, 0, 0], [1 / 3, 0.2, 0], [np.pi, 0, 0]):
        with pytest.raises(ValueError, match="commensurate"):
            commensurate_mode(a, q, [1, 0, 0], max_cells=6)
    for v in ([0, 0, 0], [1j, np.inf, 0], [1, 0, 0, 0]):
        with pytest.raises(ValueError, match="eigenvector"):
            commensurate_mode(a, [0, 0, 0], v)
    a.set_masses([0.0])
    with pytest.raises(ValueError, match="masses"):
        commensurate_mode(a, [0, 0, 0], [1, 0, 0])
