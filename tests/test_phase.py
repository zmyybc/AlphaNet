"""A compact C² seam for scalar phase checkpoints."""

import math

import numpy as np
import pytest
import torch

from alphanet.config import AlphaConfig
from alphanet.models.phase import continued_phase


def test_phase_width_constraints():
    assert AlphaConfig().phase_width == 0.0
    for value in [-1.0, float("nan"), float("inf"), math.pi, True]:
        with pytest.raises(ValueError):
            AlphaConfig(phase_width=value)
    with pytest.raises(ValueError, match="scalar atan2"):
        AlphaConfig(smooth_angle=True, phase_width=0.2)


@pytest.mark.parametrize("width", [0.02, 0.2, math.pi / 2])
def test_continuation_value_and_derivatives(width):
    def jet(delta):
        a = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        phase = continued_phase(a.sin(), -a.cos(), width, torch)
        (slope,) = torch.autograd.grad(phase, a, create_graph=True)
        (curvature,) = torch.autograd.grad(slope, a)
        return float(phase), float(slope), float(curvature)

    np.testing.assert_allclose(
        jet(0.0), [0.0, 1.875 * math.pi / width - 1, 0], atol=1.0e-10, rtol=1.0e-12
    )
    for sign in [1, -1]:
        for d in [width, width + 0.4]:
            np.testing.assert_allclose(
                jet(sign * d), [sign * (math.pi - d), -1.0, 0.0], atol=1.0e-8, rtol=1.0e-12
            )
    y = torch.tensor(
        [-0.0, 0.0, 0.005, 0.15, -0.15, 0.32, 0.3], dtype=torch.float64, requires_grad=True
    )
    x = torch.tensor([-1.0, -1.0, -2.0, -1.0, -1.0, 0.0, 1.0], dtype=torch.float64, requires_grad=True)

    def fn(y, x):
        return continued_phase(y, x, width, torch)

    assert torch.autograd.gradcheck(fn, (y, x), eps=1.0e-7)
    assert torch.autograd.gradgradcheck(fn, (y, x), eps=1.0e-7)


def test_phase_origin_and_unaffected_region():
    xy = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    out = continued_phase(xy[1], xy[0], 0.2, torch)
    (g,) = torch.autograd.grad(out, xy, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), xy)
    assert out.item() == 0.0
    torch.testing.assert_close(g, torch.zeros_like(g))
    torch.testing.assert_close(h, torch.zeros_like(h))
    t = torch.linspace(-math.pi + 0.2, math.pi - 0.2, 1024, dtype=torch.float64)
    torch.testing.assert_close(continued_phase(t.sin(), t.cos(), 0.2, torch), t, atol=1e-14, rtol=0)


def test_save_and_reload_phase_width(release_omat24, tmp_path):
    from click.testing import CliRunner
    from safetensors.torch import load_file

    from alphanet.checkpoints import load_model
    from alphanet.freeze import freeze_model

    path = tmp_path / "smooth.safetensors"
    result = CliRunner().invoke(
        freeze_model,
        ["-m", str(release_omat24), "-o", str(path), "--phase-width", "0.2", "--smooth-cutoff"],
    )
    assert result.exit_code == 0, result.output
    _, cfg = load_model(path)
    assert cfg.smooth_cutoff and cfg.phase_width == 0.2 and not cfg.smooth_angle
    src, dst = load_file(str(release_omat24)), load_file(str(path))
    torch.testing.assert_close(src, dst, rtol=0, atol=0)


def test_floor_keeps_normal_weights_and_matches_derivatives():
    from alphanet.models.phase import smooth_floor

    x = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64, requires_grad=True)
    y = smooth_floor(x, 1.0, torch)
    (dy,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    (ddy,) = torch.autograd.grad(dy.sum(), x)
    torch.testing.assert_close(y, x.new_tensor([1.0 / 3, 1, 2]))
    torch.testing.assert_close(dy, x.new_tensor([0.0, 1.0, 1.0]))
    torch.testing.assert_close(ddy[1:], torch.zeros_like(ddy[1:]))


def test_conversion_keeps_all_tensors(release_omat24):
    from alphanet.checkpoints import load_model

    raw, original = load_model(
        release_omat24, phase_width=0.0, cinf=False, moment_strength=0.0, moment_l3=0.0, moment_l4=0.0
    )
    assert all(getattr(original, key) == 0.0 for key in ("moment_strength", "moment_l3", "moment_l4"))
    capped, cfg = load_model(release_omat24, phase_width=0.2, cinf=True)
    assert not cfg.smooth_angle and cfg.phase_width == 0.2 and not original.phase_width
    assert cfg.cinf and not original.cinf
    assert (cfg.moment_strength, cfg.moment_l3, cfg.moment_l4) == (0.02,) * 3
    assert all(op.cinf and op.phase_width == 0.2 for op in capped.model.message_layers)
    torch.testing.assert_close(raw.state_dict(), capped.state_dict(), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cinf", [False, True])
@pytest.mark.parametrize("width", [0.2, 0.5])
def test_continued_phase_kernel_vjp(cinf, width):
    pytest.importorskip("triton")
    from alphanet.infer._accelerated.phase_kernel import _Phase

    # Pick a rank-one map so its input is the projected (real, imaginary)
    # pair. Exercise the seam, the radial transition and the inner disk.
    xy = torch.tensor(
        [
            [-1, 0],
            [-1, 0.12],
            [-1, -0.17],
            [-1, -0.192],
            [-1, 0.191],
            [-1, 0.2004],
            [-1, -0.2025],
            [-1, math.tan(0.51 * width)],
            [-1, -math.tan(0.91 * width)],
            [-1, math.tan(0.995 * width)],
            [0, -1],
            [1, 0],
            [1, 2],
            [0, 0],
            [4.0e-7, 0],
            [-8.0e-7, 1.1e-7],
            [1.0e-7, 7.0e-7],
        ],
        dtype=torch.float32,
        device="cuda",
        requires_grad=True,
    )
    v = torch.ones(1, dtype=xy.dtype, device=xy.device)
    d = xy.new_zeros((len(xy), 1))
    ref = continued_phase(xy[:, 1], xy[:, 0], width, torch, cinf)
    got = _Phase.apply(xy, d, v * 0, v, v * 0, False, width, cinf).flatten()
    torch.testing.assert_close(got, ref, atol=1e-6, rtol=5e-6)
    (expect,) = torch.autograd.grad(ref.sum(), xy)
    (actual,) = torch.autograd.grad(got.sum(), xy)
    torch.testing.assert_close(actual, expect, atol=3e-5, rtol=2e-5)
