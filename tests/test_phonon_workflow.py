"""Checks for local phonon screening and mode-resolved conductivity."""

import numpy as np
import pytest

pytest.importorskip("phono3py")
pytest.importorskip("moyopy")
from scripts import benchmark_phonondb as bench  # noqa: E402


def test_gamma_tolerance_is_only_for_three_translations():
    # The three smallest magnitudes need not be the first three entries.
    f = np.array([[2.0, -0.009, 0.0, 0.003, 1.2, 1.3], [0.1, 0.4, 0.6, 0.8, 1.0, 1.4]])
    assert not bench.imaginary(f)
    for index, value in [((0, 1), -0.011), ((0, 0), -0.04), ((1, 0), -1e-12)]:
        bad = f.copy()
        bad[index] = value
        assert bench.imaginary(bad)
    f[1, 1] = np.nan
    with pytest.raises(ArithmeticError, match="Nonfinite"):
        bench.imaginary(f)


def _sample():
    q = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0]])
    w = np.array([1, 2])
    target = dict(
        q_points=q.tolist(),
        weights=w.tolist(),
        kappa_tot_avg=[3.0],
        mode_kappa_tot_avg=[[[1.0, 2.0], [4.0, 2.0]]],
    )
    return q, w, target


def test_mode_errors_do_not_cancel_at_equal_total_conductivity():
    q, w, target = _sample()
    ref = np.asarray(target["mode_kappa_tot_avg"])
    assert bench.score(3.0, ref, w, q, target) == 0.0
    pred = np.array([[[2.0, 1.0], [2.0, 4.0]]])
    # The sum of absolute errors is six. Multiplicities are already included.
    assert bench.score(3.0, pred, w, q - 1.0, target) == pytest.approx(2.0 / 3.0)
    assert bench.score(0.0, np.zeros_like(pred), w, q, target) == 2.0


def test_conductivity_rejects_unmatched_modes_and_incorrect_sums():
    q, w, target = _sample()
    ref = np.asarray(target["mode_kappa_tot_avg"])
    for wrong in (w[::-1], w[1:]):
        with pytest.raises(ValueError, match="weights"):
            bench.score(3.0, ref, wrong, q, target)
    with pytest.raises(ValueError, match="grids"):
        bench.score(3.0, ref, w, q + 0.25, target)
    with pytest.raises(ArithmeticError, match="mode sum"):
        bench.score(1.0, ref, w, q, target)
    with pytest.raises(ArithmeticError, match="conductivity"):
        bench.score(float("nan"), ref, w, q, target)


def test_pbe_checksums_and_periodic_translations(tmp_path):
    import hashlib

    from scripts import benchmark_pbe as pbe

    freq = np.array([[-0.52, -1e-8, 0.0, 1e-7, 2.0, 3.0], [-0.22, 0.2, 0.3, 1.0, 3.0, 4.0]])
    assert pbe.lowest(freq) == -0.52
    source = tmp_path / "mp-1.yaml.bz2"
    row = dict(material_id="mp-1", bytes="3", sha256=hashlib.sha256(b"123").hexdigest())
    with pytest.raises(FileNotFoundError):
        pbe.input_path(tmp_path, row)
    source.write_bytes(b"123")
    assert pbe.input_path(tmp_path, row) == source
    source.write_bytes(b"321")
    with pytest.raises(ValueError, match="SHA-256"):
        pbe.input_path(tmp_path, row, download=True)
    with pytest.raises(ValueError, match="material"):
        pbe.input_path(tmp_path, dict(row, material_id="../example"))


def test_pbe_uses_both_error_directions_and_equal_crystal_weights():
    from scripts import benchmark_pbe as pbe

    rows = [
        dict(mae_THz=0.2, n_displacements=15, reference_min_THz=0.1, predicted_min_THz=-0.11),
        dict(mae_THz=0.6, n_displacements=1, reference_min_THz=-0.3, predicted_min_THz=-0.1),
    ]
    output = pbe.summarize(rows)
    assert output["mean_mae_THz"] == pytest.approx(0.4)
    assert output["n_displacements"] == 16
    assert output["predicted_unstable_on_stable"] == 1
    assert output["predicted_stable_on_unstable"] == 1
