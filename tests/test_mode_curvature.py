"""Signed directional curvatures, normalization and a release model smoke test."""

import json
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.io import write

from scripts.check_mode_curvature import THZ, main, normalize_mode, scan


@pytest.mark.parametrize("curvature", [-2.0, 3.0])
def test_harmonic_curvature_and_frequency_sign(curvature):
    m = 5.0
    report = scan(lambda h: 4.0 + 0.02 * h + 0.5 * curvature * h * h, m, [0.01, 0.002])
    assert THZ == pytest.approx(15.6333, rel=2e-5)
    expected = np.sign(curvature) * THZ * np.sqrt(abs(curvature) / m)
    assert report["autodiff"]["signed_frequency_THz"] == pytest.approx(expected)
    assert report["projected_force_eV_A"] == pytest.approx(-0.02)
    for row in report["differences"]:
        assert row["trapezoid_error_meV"] < 1.0e-11
        for kind in ("from_energy", "from_force"):
            assert row[kind]["signed_frequency_THz"] == pytest.approx(expected)


def test_normalize_cartesian_mode():
    atoms = Atoms("NaCl", pbc=True, cell=[4, 4, 4])
    atoms.set_masses([20.0, 30.0])
    direction, mass = normalize_mode(atoms, np.array([[0, 3, 4], [0, 0, -2.5]]))
    assert mass == pytest.approx(27.5)
    np.testing.assert_allclose(np.linalg.norm(direction, axis=1), [1.0, 0.5])
    for bad in (np.zeros((2, 3)), np.zeros((1, 3)), direction * 1j, direction * np.nan):
        with pytest.raises(ValueError):
            normalize_mode(atoms, bad)
    atoms.pbc = False
    with pytest.raises(ValueError, match="periodic"):
        normalize_mode(atoms, direction)
    with pytest.raises(ValueError, match="displacements"):
        scan(lambda x: x**2, mass, [0.0])


def test_cli_two_widths_at_one_geometry(release_omat24, tmp_path, monkeypatch):
    atoms = bulk("Si", "diamond", a=5.435)
    direction = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    atoms.new_array("mode", direction)
    system = tmp_path / "si.extxyz"
    output = tmp_path / "result.json"
    write(system, atoms)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "check_mode_curvature",
            "--model",
            str(release_omat24),
            "--input",
            str(system),
            "--output",
            str(output),
            "--phase-width",
            ".1",
            "--phase-width",
            ".2",
            "--amplitudes",
            "0.0001",
        ],
    )
    main()
    data = json.loads(output.read_text())
    assert [x["phase_width"] for x in data["runs"]] == [0.1, 0.2]
    assert all(row["cinf"] for row in data["runs"])
    assert data["atoms"] == 2
    for report in data["runs"]:
        h = report["autodiff"]["curvature_eV_A2"]
        assert abs(h) > 1.0e-3
        for kind in ("from_energy", "from_force"):
            k = report["differences"][0][kind]["curvature_eV_A2"]
            assert k == pytest.approx(h, rel=2.0e-4, abs=1.0e-4)
