"""All-order joins in the potential. Numerical probes complement the derivation in docs/phase.md."""

import json
import math
from pathlib import Path

import pytest
import torch

from alphanet.config import AlphaConfig
from alphanet.models.graph import GraphData
from alphanet.models.model import AlphaNetWrapper
from alphanet.models.moment import torch_moment
from alphanet.models.phase import continued_phase, envelope, flat_step, smooth_floor


def derivatives(y, x, order):
    values = [y.detach()]
    for _ in range(order):
        (y,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        values.append(y.detach())
    result = torch.stack(values)
    assert torch.isfinite(result).all()
    return result


def test_training_examples_use_release_phase():
    examples = Path(__file__).resolve().parents[1] / "examples"
    paths = sorted(examples.glob("config_*.json"))
    assert paths
    for path in paths:
        cfg = AlphaConfig.model_validate(json.loads(path.read_text(encoding="utf-8"))["model"])
        assert cfg.cinf and cfg.phase_width == 0.5 and cfg.smooth_cutoff, path
        assert not cfg.smooth_angle and not cfg.apply_zbl and cfg.normalized_fte, path
        assert cfg.moment_strength == cfg.moment_l3 == cfg.moment_l4 == 0.02, path


def test_cinf_configuration():
    base = dict(phase_width=0.2, cinf=True, smooth_cutoff=True)
    assert AlphaConfig(**base).cinf
    for delta in (
        dict(smooth_cutoff=False),
        dict(phase_width=0.0),
        dict(smooth_angle=True),
        dict(apply_zbl=True),
        dict(reduce_mode="mean"),
        dict(readout="max"),
        dict(cinf="False"),
        dict(moment_strength=-0.1),
        dict(moment_strength=float("inf")),
        dict(moment_strength=1.0, cinf=False),
        dict(moment_strength=0.1, use_sigmoid=True),
    ):
        with pytest.raises(ValueError):
            AlphaConfig(**{**base, **delta})


def test_four_layer_mixed_gradients_match_finite_differences():
    """Differentiate energy, force and shear separately with respect to the kernel."""
    path = Path(__file__).resolve().parents[1] / "examples" / "config_pretrained.json"
    settings = json.loads(path.read_text(encoding="utf-8"))["model"]
    cfg = AlphaConfig(**{**settings, "dtype": "64", "compute_stress": True})
    torch.manual_seed(71)
    model = AlphaNetWrapper(cfg).double().train()
    param = model.model.kernels_imag
    base = param.detach().clone()
    direction = torch.randn_like(param)
    direction /= direction.norm()
    cell = torch.tensor([[[9.1, 0.2, 0.0], [0.0, 8.5, 0.1], [0.3, 0.0, 9.5]]], dtype=torch.double)

    def observables():
        pos = param.new_tensor(
            [[0.3, 2.1, 2.0], [8.4, 0.7, 2.1], [1.1, 2.9, 3.7], [2.2, 0.3, 0.8]],
            requires_grad=True,
        )
        energy, force, stress = model(
            pos,
            torch.tensor([14, 8, 14, 8]),
            torch.zeros(4, dtype=torch.long),
            torch.tensor([4]),
            cell=cell,
            prefix="train",
        )
        return torch.stack([energy.sum(), force[0, 1] - force[2, 0], stress[0, 1] * cell.det()[0]])

    values = observables()
    analytic = torch.stack(
        [
            (torch.autograd.grad(value, param, retain_graph=True)[0] * direction).sum()
            for value in values.unbind()
        ]
    )
    assert (analytic.abs() > 1e-9).all()

    def displaced(step):
        with torch.no_grad():
            param.copy_(base + step * direction)
        return observables().detach()

    h = 1e-3
    difference = (displaced(h) - displaced(-h)) / (2 * h)
    torch.testing.assert_close(difference, analytic, rtol=2e-5, atol=1e-9)


def test_flat_joins_and_floor():
    t = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=torch.double, requires_grad=True)
    jet = derivatives(flat_step(t, torch), t, 5)
    torch.testing.assert_close(jet[0], t.new_tensor([0.0, 0.0, 1.0, 1.0]))
    assert not jet[1:].count_nonzero()
    r = torch.tensor([5.0, 5.001], dtype=torch.double, requires_grad=True)
    jet = derivatives(envelope(r, 5.0, 0.2, torch, True), r, 5)
    assert not jet.count_nonzero()
    z = torch.tensor([1.0, 2.0], dtype=torch.double, requires_grad=True)
    jet = derivatives(smooth_floor(z, 1.0, torch, True), z, 5)
    torch.testing.assert_close(jet[0], z)
    torch.testing.assert_close(jet[1], torch.ones_like(z))
    assert not jet[2:].count_nonzero()


@pytest.mark.parametrize("width", [0.2, 0.5])
def test_phase_joins_to_fifth_order(width):
    # On the boundary of the wedge the phase and its derivatives
    # agree with atan2. At the axis the odd polynomial is regular.
    a = torch.tensor(
        [-width, width, -width * 1.5, width * 1.5, 0.0, math.pi / 2],
        dtype=torch.double,
        requires_grad=True,
    )
    y = continued_phase(a.sin(), -a.cos(), width, torch, True)
    jet = derivatives(y, a, 5)
    torch.testing.assert_close(jet[0], a.sign() * math.pi - a, atol=1e-13, rtol=0)
    torch.testing.assert_close(jet[1, a != 0], -torch.ones_like(a[a != 0]), atol=1e-12, rtol=0)
    torch.testing.assert_close(jet[2:, a != 0], torch.zeros_like(jet[2:, a != 0]), atol=1e-8, rtol=0)
    assert jet[1, 4].item() == pytest.approx(1.875 * math.pi / width - 1)
    assert not jet[::2, 4].count_nonzero()


def test_phase_inner_disk_and_transition():
    r = torch.tensor([0.0, 0.3, 0.5, 0.72, 1.0, 1.2], dtype=torch.double, requires_grad=True)
    y = continued_phase(1e-6 * r, torch.zeros_like(r), 0.2, torch, True)
    jet = derivatives(y, r, 4)
    assert not jet[:, :3].count_nonzero()
    assert 0 < jet[0, 3] < math.pi / 2 and jet[1, 3] > 0
    torch.testing.assert_close(jet[0, 4:], r.new_full((2,), math.pi / 2))
    assert jet[1:, 4:].abs().max() < 1.0e-10


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_float32_derivatives_at_all_joins(device):
    """Probe the FP32 scales used for training, including force backpropagation."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    delta = torch.logspace(-9, -0.04, 80, device=device, dtype=torch.float32)
    anchors = delta.new_tensor([0.0, 0.5, 1.0])
    grid = torch.cat([anchors, delta, 1 - delta, 0.5 - delta, 0.5 + delta])
    u = torch.cat([-grid, grid]).requires_grad_()
    radius = u.new_tensor([0.0, 4.9e-7, 5e-7, 7e-7, 9.99e-7, 1e-6, 1.0])[:, None]
    phase = continued_phase(radius * (0.5 * u).sin(), -radius * (0.5 * u).cos(), 0.5, torch, True)
    derivatives(phase.sum(dim=0), u, 2)
    r = (grid.abs() * 1e-6).requires_grad_()
    derivatives(continued_phase(r * math.sin(0.25), -r * math.cos(0.25), 0.5, torch, True), r, 2)
    s = (grid.abs() * 1e-9).requires_grad_()
    derivatives(smooth_floor(s, 1e-9, torch, True), s, 2)
    q = (u.detach() * 1e-9).requires_grad_()
    derivatives(q / (1e-9 + smooth_floor(q.square(), 1e-18, torch, True).sqrt()), q, 2)
    dist = (5.0 - 0.05 * u.detach()).requires_grad_()
    derivatives(envelope(dist, 5.0, 0.5, torch, True), dist, 3)
    model = AlphaConfig(
        cinf=True,
        phase_width=0.5,
        smooth_cutoff=True,
        moment_strength=0.02,
        moment_l3=0.02,
        moment_l4=0.02,
    )
    vectors = torch.stack([dist, dist * 0, dist * 0], dim=1)
    receivers = torch.arange(dist.numel(), device=device)
    energy = torch_moment(model, vectors, vectors.norm(dim=1), receivers, dist.numel())
    derivatives(energy, dist, 3)


@pytest.mark.parametrize(
    "strength,l3,l4,width", [(0.0, 0.0, 0.0, 0.2), (0.4, 0.2, -0.1, 0.2), (0.02, 0.02, 0.02, 0.5)]
)
def test_edge_removal_preserves_energy_force_and_higher_derivatives(strength, l3, l4, width):
    torch.manual_seed(17)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_radial=8,
        num_layers=2,
        has_dropout_flag=False,
        moment_strength=strength,
        moment_l3=l3,
        moment_l4=l4,
        smooth_cutoff=True,
        phase_width=width,
        cinf=True,
        normalized_fte=width == 0.5,
        dtype="64",
    )
    model = AlphaNetWrapper(cfg).double().eval().requires_grad_(False)

    def jet(count, position, padded=False):
        t = torch.tensor(position, requires_grad=True, dtype=torch.double)
        # The 0-1 bond varies along the same coordinate as the cutoff
        # crossing. Atom 2 becomes isolated when edges 0-2 and 2-0 vanish.
        x = t.new_tensor([[0.0, 0.0, 0.0], [-1.4, 0.6, 0.1], [0.0, 0.0, 0.0]]) + t * t.new_tensor(
            [[0.0, 0.0, 0.0], [-0.1, 0.0, 0.0], [1.0, 0.0, 0.0]]
        )
        edges = torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]])[:, :count]
        v = x[edges[0]] - x[edges[1]]
        mask = None
        if padded:
            mask = t.new_tensor([[1.0], [1.0], [0.0], [0.0]])
            v = v * mask
        g = GraphData(
            x,
            torch.zeros(3, dtype=torch.long),
            torch.tensor([14, 8, 6]),
            torch.tensor([3]),
            edges,
            v.norm(dim=1),
            v,
            edge_mask=mask,
        )
        return derivatives(model.forward_graph(g)[0].sum(), t, 3)

    for r in (5.0, 5.001, 4.99999):
        torch.testing.assert_close(jet(4, r), jet(2, r), rtol=1.0e-8, atol=1.0e-9)
    torch.testing.assert_close(jet(4, 5.01, padded=True), jet(2, 5.01), rtol=1.0e-8, atol=1.0e-9)
    assert not torch.equal(jet(4, 4.96), jet(2, 4.96))


def test_release_contains_cinf_settings(release_omat24):
    from alphanet.checkpoints import load_model

    model, cfg = load_model(release_omat24)
    assert model.model.cinf and cfg.cinf and cfg.smooth_cutoff and cfg.phase_width == 0.5
    for key in ("moment_strength", "moment_l3", "moment_l4"):
        assert getattr(cfg, key) == getattr(model.model, key) == 0.02
    assert all(layer.cinf for layer in (*model.model.message_layers, *model.model.FTEs))
    with pytest.raises(ValueError, match="cinf"):
        load_model(release_omat24, phase_width=0.0)
    with pytest.raises(ValueError, match="cinf"):
        load_model(release_omat24, smooth_cutoff=False)


def test_cinf_radial_shape():
    # Compare the first two derivatives with the analytic chain rule near
    # the cutoff. The change in the cosine's value is bounded everywhere by c.
    gap = torch.logspace(-6, math.log10(4.99), 401, dtype=torch.double)
    x = (5 - gap).requires_grad_()
    jet = derivatives(envelope(x, 5.0, 0.2, torch, True), x, 2)
    angle = (5 - x.detach()) * math.pi / 5
    b = (angle * 0.5).sin().square()
    d1 = -0.5 * math.pi / 5 * angle.sin()
    d2 = 0.5 * (math.pi / 5) ** 2 * angle.cos()
    c = (0.001 * math.pi) ** 2
    e = torch.exp(-c * (1 / b - 1))
    slope = e * (1 + c / b)
    torch.testing.assert_close(jet[1], d1 * slope, rtol=1e-11, atol=1e-14)
    torch.testing.assert_close(
        jet[2], d2 * slope + d1.square() * e * c**2 / b**3, rtol=1e-10, atol=1e-12
    )
    assert (b - jet[0]).abs().max() <= c
    assert jet[1].max() <= 0
    assert jet[2, gap < 2.5].min() >= 0


@pytest.mark.parametrize("width", [0.2, 0.5])
def test_cinf_phase_inner_join(width):
    u = torch.tensor([-0.501, -0.5, 0.5, 0.501], dtype=torch.double, requires_grad=True)
    a = width * u
    jet = derivatives(continued_phase(a.sin(), -a.cos(), width, torch, True), u, 5)
    h = u * (1.875 - 1.25 * u**2 + 0.375 * u**4)
    target = derivatives(math.pi * h - a, u, 5)
    torch.testing.assert_close(jet, target, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("width", [0.2, 0.5])
def test_phase_roundoff_near_boundaries(width):
    for dtype in (torch.float32, torch.float64):
        x = torch.tensor([0, 0.5, 1], dtype=dtype)
        x = torch.nextafter(x, x.flip(0).add(0.25)).requires_grad_()
        a = width * x
        derivatives(continued_phase(a.sin(), -a.cos(), width, torch, True), x, 3)
        r = torch.nextafter(x.new_tensor([5.0]), x.new_tensor([0.0])).requires_grad_()
        derivatives(envelope(r, 5, width, torch, True), r, 3)
