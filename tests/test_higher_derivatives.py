"""Reference checks for layer normalization and higher directional derivatives."""

import math

import pytest
import torch

from alphanet.config import AlphaConfig
from alphanet.models.alphanet import _LayerNorm
from alphanet.models.model import AlphaNetWrapper


def jet(y, t, degree):
    terms = [y.detach()]
    for k in range(degree):
        (y,) = torch.autograd.grad(y, t, create_graph=k + 1 < degree)
        terms.append(y.detach())
    return torch.stack(terms)


@pytest.mark.parametrize("affine", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_layernorm_derivatives_match_power_series(affine, constant):
    """Expand the scalar projection along a line independently of autograd."""
    torch.manual_seed(49)
    layer = _LayerNorm(12, elementwise_affine=affine).double()
    x, dx, w = torch.randn(3, 12, dtype=torch.double)
    if constant:
        x.fill_(2.0)
        dx *= math.sqrt(layer.eps)
    if affine:
        with torch.no_grad():
            layer.weight.normal_()
            layer.bias.normal_()
    t = x.new_zeros((), requires_grad=True)
    actual = jet(layer(x + t * dx) @ w, t, 5)
    # The denominator squared is a + b*t + c*t**2. Its inverse square
    # root g obeys 2*(a + b*t + c*t**2)*g' + (b + 2*c*t)*g = 0.
    v, d = x - x.mean(), dx - dx.mean()
    a = v.square().mean() + layer.eps
    b = 2 * (v * d).mean()
    c = d.square().mean()
    u = w * layer.weight.detach() if affine else w
    bias = layer.bias.detach() @ w if affine else 0
    g = [a.rsqrt()]
    expected = [(v @ u) * g[0] + bias]
    for n in range(5):
        term = (2 * n + 1) * b * g[n]
        if n:
            term += 2 * n * c * g[n - 1]
        g.append(-term / (2 * (n + 1) * a))
        expected.append(math.factorial(n + 1) * ((v @ u) * g[n + 1] + (d @ u) * g[n]))
    torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("affine", [False, True])
def test_training_normalization_preserves_fp32(device, affine):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    torch.manual_seed(3)
    kwargs = dict(device=device, dtype=torch.float32, elementwise_affine=affine)
    native = torch.nn.LayerNorm(176, **kwargs)
    checked = _LayerNorm(176, **kwargs)
    checked.load_state_dict(native.state_dict(), strict=True)
    x, dx, w = torch.randn(3, 4, 176, device=device, dtype=torch.float32)

    def project(layer):
        t = x.new_zeros((), requires_grad=True)
        return jet((layer(x + t * dx) * w).sum(), t, 2)

    torch.testing.assert_close(project(checked), project(native), rtol=0, atol=0)


@pytest.mark.parametrize("normalize", [False, True])
def test_energy_through_fourth_order_matches_neighboring_derivatives(normalize):
    """A smooth nonuniform displacement changes several messages at once."""
    torch.manual_seed(23)
    config = AlphaConfig(
        num_layers=2,
        hidden_channels=32,
        num_radial=8,
        has_dropout_flag=False,
        normalized_fte=normalize,
        smooth_cutoff=True,
        cinf=True,
        phase_width=0.5,
        dtype="64",
        moment_strength=0.02,
        moment_l3=0.02,
        moment_l4=0.02,
    )
    model = AlphaNetWrapper(config).double().eval().requires_grad_(False)
    x = torch.tensor(
        [[0.2, 0.1, 0.3], [2.4, 0.5, 0.1], [1.3, 2.1, 1.2], [1.2, 0.7, 2.8]], dtype=torch.double
    )
    dx = torch.randn_like(x) * 0.2
    z = torch.tensor([6, 8, 14, 14])
    cell = 15 * torch.eye(3, dtype=torch.double)[None]

    def evaluate(offset):
        t = x.new_tensor(offset, requires_grad=True)
        e = model(x + t * dx, z, torch.zeros_like(z), torch.tensor([len(z)]), cell, prefix="train")[0]
        return jet(e.sum(), t, 4)

    def central(h):
        return (evaluate(h)[:-1] - evaluate(-h)[:-1]) / (2 * h)

    expected = (4 * central(5e-5) - central(1e-4)) / 3
    actual = evaluate(0)[1:]
    assert (actual.abs() > 1e-10).all()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-9)
