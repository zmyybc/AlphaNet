"""Cross-backend energy, derivative and neighbor-list regressions."""

import numpy as np
import pytest
import torch
from ase import Atoms

from alphanet.checkpoints import export_model
from alphanet.config import AlphaConfig
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.models.model import AlphaNetWrapper

jax = pytest.importorskip("jax")
from alphanet.infer.jax_calc import AlphaNetCalculator as JaxCalculator


@pytest.mark.parametrize(
    "smooth_angle, cutoff, zbl, phase_width, cinf, normalized_fte, norm_before",
    [
        (False, True, False, 0.0, False, False, True),
        (True, True, True, 0.0, False, False, True),
        (False, False, False, 0.0, False, False, True),
        (False, True, False, 0.2, False, False, True),
        (False, True, False, 0.2, True, False, True),
        (False, True, False, 0.5, True, True, True),
        (False, True, False, 0.5, True, True, False),
    ],
)
def test_jax_same_weights(
    tmp_path, smooth_angle, cutoff, zbl, phase_width, cinf, normalized_fte, norm_before
):
    precision = "64" if jax.config.x64_enabled else "32"
    torch.manual_seed(18)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        has_dropout_flag=False,
        dtype=precision,
        smooth_angle=smooth_angle,
        phase_width=phase_width,
        cinf=cinf,
        normalized_fte=normalized_fte,
        has_norm_before_flag=norm_before,
        moment_strength=0.4 if cinf else 0.0,
        moment_l3=-0.2 if cinf else 0.0,
        moment_l4=0.1 if cinf else 0.0,
        smooth_cutoff=cutoff,
        zbl=zbl,
        apply_zbl=zbl,
        compute_stress=True,
        compute_forces=True,
    )
    model = AlphaNetWrapper(cfg)
    if precision == "64":
        model.double()
    src = tmp_path / "state.pt"
    dst = tmp_path / "release.safetensors"
    torch.save({"model": model.state_dict(), "model_config": cfg.model_dump()}, src)
    export_model(src, dst)
    calc = JaxCalculator(dst, precision=precision)
    ref = AlphaNetCalculator(dst, precision=precision, reuse_neighbors=False)
    tol = 2e-8 if precision == "64" else 2e-4
    a = Atoms(
        "HOC", [[0.2, 0, 1], [0.97, 0.1, 1.1], [6.2, 1, 1.6]], pbc=[True, True, False], cell=[14, 13, 9]
    )
    # Preserve the edge count while changing its endpoints, then change
    # species and image shifts. Captured topology must never leak across calls.
    for step in range(3):
        if step == 1:
            a.positions[[0, 2]] = a.positions[[2, 0]]
        if step == 2:
            a.positions[2, 0] += 14
            a.numbers[1] = 7
        a.calc = ref
        expected = a.get_stress(), a.get_forces(), a.get_potential_energy()
        a.calc = calc
        actual = a.get_stress(), a.get_forces(), a.get_potential_energy()
        for x, y in zip(expected, actual):
            np.testing.assert_allclose(x, y, rtol=tol, atol=tol)
