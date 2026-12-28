"""Structural bounds for FTEs. No checkpoint, chemistry or fitted thresholds required."""

import math

import pytest
import torch
from click.testing import CliRunner

from alphanet.checkpoints import load_model
from alphanet.config import AlphaConfig
from alphanet.freeze import freeze_model
from alphanet.models.alphanet import FTE
from alphanet.models.fte import interaction, projection_pair, scalar_channels, vector_message
from alphanet.models.model import AlphaNetWrapper


@pytest.mark.parametrize("h", [32, 176])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_norm_bound_at_arbitrary_input_scales(h, dtype):
    torch.manual_seed(39)
    c = 1 / math.sqrt(h)
    scales = torch.tensor([0, 1e-7, 1, h**0.25, 1e3, 1e7, 1e12], dtype=dtype)
    shape = len(scales), 3, h
    raw = torch.randn(2, *shape, dtype=dtype) * scales[:, None, None]
    a, b = projection_pair(*raw, c, torch)
    # One vector alone may carry almost all the norm. Bound the whole pair.
    bound = h**0.25

    def rms(z):
        return z.flatten(1).square().mean(1).sqrt()

    assert (rms(torch.cat((a, b), 1)) <= bound + 1e-6).all()
    msg = vector_message(raw[0], c, torch)
    assert (rms(msg) <= bound + 1e-6).all()
    outputs = torch.randn(2, len(scales), h, dtype=dtype) * scales[:, None]
    ds, dv = interaction(*outputs, a, b, c, torch)
    dot = (a * b).sum(1) / math.sqrt(2 * h)
    assert (rms(ds - dot) <= bound + 1e-5).all()
    assert (rms(ds) <= bound + 3 * bound**2 / math.sqrt(2) + 1e-5).all()
    assert (rms(dv) <= math.sqrt(2 * h) * bound**2 + 1e-5).all()
    assert not (ds[0].count_nonzero() or dv[0].count_nonzero())
    for t in (a, b, ds, dv, msg):
        assert torch.isfinite(t).all()


def test_increasing_response_and_radial_derivative():
    h = 32
    r = torch.tensor([0, 1e-5, 1.0, h**0.25, 10, 100], dtype=torch.double, requires_grad=True)
    out = scalar_channels(r[:, None].expand(-1, h), 1 / math.sqrt(h), torch)[:, 0]
    derivative = torch.autograd.grad(out.sum(), r)[0]
    torch.testing.assert_close(derivative, (1 + r**4 / h) ** -1.25, rtol=1e-6, atol=1e-14)
    assert (out.diff() > 0).all()
    assert (derivative > 0).all() and (derivative <= 1).all()


def test_feature_interaction_is_local_and_equivariant():
    torch.manual_seed(1)
    f = FTE(32, normalized_fte=True).double()
    x = torch.randn(3, 32, dtype=torch.double)
    v = torch.randn(3, 3, 32, dtype=torch.double)
    x[-1] *= 1e6
    v[-1] *= 1e5
    s, w = f(x, v)
    torch.testing.assert_close(f(x[:1], v[:1]), (s[:1], w[:1]))
    rot = torch.linalg.qr(torch.randn(3, 3, dtype=torch.double)).Q
    for transform in (rot, -rot):
        torch.testing.assert_close(f(x, transform @ v), (s, transform @ w))
        torch.testing.assert_close(
            vector_message(transform @ v, f.inv_sqrt_h, torch),
            transform @ vector_message(v, f.inv_sqrt_h, torch),
        )


def test_feature_interaction_smooth_through_zero():
    torch.manual_seed(2)
    layer = FTE(8, normalized_fte=True).double().requires_grad_(False)
    x = torch.randn(2, 8, dtype=torch.double, requires_grad=True)
    v = torch.zeros(2, 3, 8, dtype=torch.double, requires_grad=True)

    def f(s, vec):
        return layer(s, vector_message(vec, layer.inv_sqrt_h, torch))

    for a in (v, torch.randn_like(v, requires_grad=True)):
        assert torch.autograd.gradcheck(f, (x, a), fast_mode=True)
        assert torch.autograd.gradgradcheck(f, (x, a), fast_mode=True)


def test_normalized_fte_migration_is_explicit_and_lossless(tmp_path):
    config = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        has_dropout_flag=False,
        phase_width=0.5,
        cinf=True,
        smooth_cutoff=True,
    )
    old = AlphaNetWrapper(config)
    src, dst = tmp_path / "input.pt", tmp_path / "output.safetensors"
    # Prior models have no flag. Merely reading an old checkpoint must preserve its formula.
    torch.save(
        {"model": old.state_dict(), "model_config": config.model_dump(exclude={"normalized_fte"})}, src
    )
    ref, cfg = load_model(src)
    assert not cfg.normalized_fte and not ref.model.FTEs[0].normalized_fte
    result = CliRunner().invoke(freeze_model, ["-m", str(src), "-o", str(dst), "--normalized-fte"])
    assert result.exit_code == 0, result.output
    model, cfg = load_model(dst)
    assert cfg.normalized_fte and model.model.normalized_fte
    assert all(layer.normalized_fte for layer in (*model.model.FTEs, *model.model.message_layers))
    assert model.state_dict().keys() == ref.state_dict().keys()
    for k, t in model.state_dict().items():
        torch.testing.assert_close(t, ref.state_dict()[k], atol=0, rtol=0)
    with pytest.raises(ValueError, match="normalized_fte"):
        load_model(dst, config)
    with pytest.raises(ValueError):
        AlphaConfig(normalized_fte="false")
