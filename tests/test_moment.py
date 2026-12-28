"""Independent checks of the optional anisotropy energy and its derivatives."""

from types import SimpleNamespace

import pytest
import torch

from alphanet.checkpoints import export_model, load_model
from alphanet.config import AlphaConfig
from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper
from alphanet.infer.torchscript import EdgeEnergy, export_graph
from alphanet.models.model import AlphaNetWrapper
from alphanet.models.moment import torch_moment


def test_moment_isotropic_and_deformed_shell():
    cfg = SimpleNamespace(cutoff=5.0, moment_strength=0.4)
    axis = torch.eye(3, dtype=torch.double)
    octahedron = 2.7 * torch.cat((axis, -axis))
    receivers = torch.zeros(6, dtype=torch.long)

    def energy(x):
        e = torch_moment(cfg, x, x.norm(dim=1), receivers, 2)
        assert e[1] == 0
        return e[0]

    assert abs(energy(octahedron)) < 1.0e-26
    shear = torch.zeros((), dtype=torch.double, requires_grad=True)
    displacement = torch.outer(octahedron[:, 0], axis[2])
    e = energy(octahedron + shear * displacement)
    (first,) = torch.autograd.grad(e, shear, create_graph=True)
    (second,) = torch.autograd.grad(first, shear)
    assert abs(first) < 1.0e-14 and second > 0
    x = (octahedron + 0.17 * displacement).requires_grad_()
    assert torch.autograd.gradcheck(energy, (x,))
    assert torch.autograd.gradgradcheck(energy, (x,))
    rot = axis - 2 * torch.ones_like(axis) / 3
    torch.testing.assert_close(energy(x), energy(x @ rot))


@pytest.mark.parametrize("normalize", [False, True])
def test_calibrated_ase_mliap_and_traced_agree(tmp_path, normalize):
    torch.manual_seed(18)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        num_radial=8,
        has_dropout_flag=False,
        smooth_cutoff=True,
        phase_width=0.2,
        cinf=True,
        moment_strength=0.4,
        normalized_fte=normalize,
        moment_l3=-0.15,
        moment_l4=0.25,
        dtype="64",
        compute_forces=True,
        compute_stress=True,
    )
    src, path = tmp_path / "state.pt", tmp_path / "smooth.safetensors"
    torch.save(
        dict(model=AlphaNetWrapper(cfg).double().state_dict(), model_config=cfg.model_dump()), src
    )
    export_model(src, path)
    with pytest.raises(ValueError, match="moment_strength"):
        load_model(path, cfg.model_copy(update={"moment_strength": 0.0}))
    model, settings = load_model(path)
    assert settings.moment_strength == model.model.moment_strength == 0.4
    z = torch.tensor([14, 8, 6, 1])
    x = torch.tensor(
        [[0, 0, 0], [1.6, 0.2, 0.1], [0.1, 2.1, 0.2], [2.7, 1.2, -0.3]], dtype=torch.double
    )
    ij = torch.nonzero(~torch.eye(4, dtype=torch.bool)).T.contiguous()
    v = (x[ij[0]] - x[ij[1]]).requires_grad_()

    def result(fn):
        e, site = fn(z, ij, v)
        (gradient,) = torch.autograd.grad(e, v)
        return e, site, gradient

    ref = result(EdgeEnergy(model))
    compiled = torch.jit.load(str(export_graph(path, tmp_path / "compiled.jit")))
    torch.testing.assert_close(result(compiled), ref)
    edge_model = AlphaNetEdgeForcesWrapper(model.model).double().eval()
    values = edge_model(
        dict(positions=x, node_attrs=z, vectors=v, edge_index=ij, natoms=torch.tensor([4, 4]))
    )
    torch.testing.assert_close(values, ref, atol=1.0e-9, rtol=1.0e-7)

    def evaluate(scale):
        return model(
            scale * x,
            z,
            torch.zeros_like(z),
            torch.tensor([4]),
            scale * torch.eye(3, dtype=x.dtype) * 16,
            return_atom_energy=True,
        )

    total, forces, stress, sites = evaluate(1.0)
    torch.testing.assert_close(total, ref[0])
    torch.testing.assert_close(sites, ref[1])
    expected = torch.zeros_like(x).index_add_(0, ij[1], ref[2]).index_add_(0, ij[0], -ref[2])
    torch.testing.assert_close(forces, expected)
    dx = 1.0e-5
    fd = (evaluate(1 + dx)[0] - evaluate(1 - dx)[0]) / (2 * dx)
    torch.testing.assert_close(fd, torch.trace(stress.reshape(3, 3)) * 16**3, atol=1.0e-6, rtol=1.0e-5)


@pytest.mark.parametrize("suffix", [".safetensors", ".pt"])
def test_shell_coefficient_requires_an_explicit_override(tmp_path, suffix):
    from click.testing import CliRunner

    from alphanet.freeze import freeze_model

    cfg = AlphaConfig(hidden_channels=32, num_layers=2, num_radial=8, dtype="64")
    w = AlphaNetWrapper(cfg).double().state_dict()
    source = tmp_path / "original.pt"
    target = tmp_path / ("test" + suffix)
    torch.save(dict(model=w, model_config=cfg.model_dump()), source)
    runner = CliRunner()
    base = [
        "-m",
        str(source),
        "-o",
        str(target),
        "--moment-strength",
        "0.1",
        "--moment-l3",
        "-0.2",
        "--moment-l4",
        "0.25",
    ]
    bad = runner.invoke(freeze_model, base)
    assert bad.exit_code != 0 and not target.exists()
    result = runner.invoke(freeze_model, [*base, "--smooth-cutoff", "--phase-width", "0.5", "--cinf"])
    assert result.exit_code == 0, result.output
    model, new = load_model(target)
    assert new.cinf and new.moment_strength == model.model.moment_strength == 0.1
    assert new.moment_l3 == model.model.moment_l3 == -0.2
    assert new.moment_l4 == model.model.moment_l4 == 0.25
    torch.testing.assert_close(w, model.state_dict(), atol=0, rtol=0)
    original, _ = load_model(source)
    assert original.model.moment_strength == 0.0
    path = tmp_path / "disabled.safetensors"
    export_model(target, path, moment_strength=0.0, moment_l3=0.0, moment_l4=0.0)
    restored, settings = load_model(path)
    assert settings.cinf and restored.model.moment_strength == 0
    assert settings.moment_l3 == settings.moment_l4 == 0
    torch.testing.assert_close(w, restored.state_dict(), atol=0, rtol=0)


def _invariant(v, order):
    model = SimpleNamespace(
        cutoff=5.0,
        moment_strength=float(order == 2),
        moment_l3=float(order == 3),
        moment_l4=float(order == 4),
    )
    index = torch.zeros(len(v), dtype=torch.long)
    return torch_moment(model, v, v.norm(dim=1), index, 1)[0]


@pytest.mark.parametrize("order", [2, 3, 4])
def test_legendre_identity_and_derivatives(order):
    # Independent, deliberately quadratic double sum over neighbor pairs.
    torch.manual_seed(109)
    v = torch.randn(9, 3, dtype=torch.double)
    v = (
        v / v.norm(dim=1)[:, None] * torch.linspace(0.5, 4.6, len(v), dtype=v.dtype)[:, None]
    ).requires_grad_()
    r = v.norm(dim=1)
    t = (v @ v.T) / r[:, None] / r[None, :]
    w = (1.0 - (r / 5.0) ** 2) ** 3
    if order == 2:
        factor, p = 2 / 3, (3 * t**2 - 1.0) / 2.0
    elif order == 3:
        factor, p = 2 / 5, (5 * t**3 - 3 * t) / 2.0
    else:
        factor, p = 8 / 35, (35 * t**4 - 30 * t**2 + 3.0) / 8.0
    s = w * r**order / (5.0 ** (order - 1) * (0.05 + w.sum()))
    expected = 0.5 * factor * (s @ p @ s)
    actual = _invariant(v, order)
    u = torch.randn_like(v)
    for _ in range(3):
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
        actual = (torch.autograd.grad(actual, v, create_graph=True)[0] * u).sum()
        expected = (torch.autograd.grad(expected, v, create_graph=True)[0] * u).sum()
    torch.testing.assert_close(actual, expected, rtol=1e-9, atol=1e-11)


def test_independent_angular_orders():
    import itertools
    import math

    # Two threefold rings at z = ±1/sqrt(3) form a triangular prism or
    # an octahedron, depending on their relative azimuth.
    def rings(angle):
        return 1.5 * torch.tensor(
            [
                [math.sqrt(2) * math.cos(t), math.sqrt(2) * math.sin(t), z]
                for z, phi in [(1, 0), (-1, angle)]
                for t in (phi, phi + 2 * math.pi / 3, phi + 4 * math.pi / 3)
            ],
            dtype=torch.double,
        )

    octahedron, prism = rings(math.pi / 3), rings(0)
    for v in (octahedron, prism):
        assert _invariant(v, 2) < 1.0e-27
    assert _invariant(octahedron, 3) < 1.0e-27
    assert _invariant(prism, 3) > 1.0e-5

    # A cuboctahedron and a regular icosahedron both have inversion
    # symmetry and an isotropic second moment at the same radius.
    def vertices(ratio):
        base = torch.tensor(
            [[0.0, x, y * ratio] for x, y in itertools.product((-1.0, 1.0), repeat=2)],
            dtype=torch.double,
        )
        return torch.cat([base.roll(k, 1) for k in range(3)]) * (2.8 / math.sqrt(1 + ratio * ratio))

    cubo = vertices(1.0)
    icosa = vertices((1.0 + math.sqrt(5.0)) / 2.0)
    for v in (cubo, icosa):
        assert _invariant(v, 2) < 1.0e-27
        assert _invariant(v, 3) < 1.0e-27
    assert _invariant(cubo, 4) > 1.0e-5
    assert _invariant(icosa, 4) < 1.0e-27


@pytest.mark.parametrize("field", ["moment_l3", "moment_l4"])
def test_higher_order_requires_cinf(field):
    with pytest.raises(ValueError):
        AlphaConfig(**{field: 1.0})
    with pytest.raises(ValueError):
        AlphaConfig(cinf=True, smooth_cutoff=True, phase_width=0.5, **{field: float("inf")})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("coeff", [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.4, -0.7, 1.1)])
def test_sorted_shell_cuda(coeff):
    pytest.importorskip("cupy")
    from alphanet.infer._accelerated.moment_kernel import sorted_moment

    model = SimpleNamespace(
        cutoff=5.0, moment_strength=coeff[0], moment_l3=coeff[1], moment_l4=coeff[2]
    )
    torch.manual_seed(1701)
    degrees = torch.tensor([0, 1, 2, 3, 31, 32, 33, 64, 0, 315, 11, 0, 1])
    index = torch.arange(len(degrees)).repeat_interleave(degrees)
    x = torch.randn(len(index), 3)
    radius = torch.empty(len(index)).uniform_(0.01, 5.21)
    radius[::4] = torch.linspace(4.95, 5.0, len(radius[::4]))
    x = x / x.norm(dim=1)[:, None] * radius[:, None]
    weights = torch.randn(len(degrees), dtype=torch.double)
    v = x.double().requires_grad_()
    ref = torch_moment(model, v, v.norm(dim=1), index, len(degrees))
    (grad,) = torch.autograd.grad(ref, v, weights)

    # Non-default stream and nonuniform adjoints, also probing empty lists,
    # the radial taper and multiple iterations of the per-warp loop.
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        d = x.cuda().requires_grad_()
        out = sorted_moment(model, d, d.norm(dim=1), index.cuda(), len(degrees))
        (actual,) = torch.autograd.grad(out, d, weights.float().cuda())
        torch.testing.assert_close(out.cpu().double(), ref, atol=2e-6, rtol=2e-5)
        torch.testing.assert_close(actual.cpu().double(), grad, atol=2e-6, rtol=2e-5)
        assert torch.count_nonzero(out.cpu()[degrees == 0]).item() == 0
        empty = sorted_moment(model, d[:0], d[:0].norm(dim=1), index[:0].cuda(), 3)
        assert torch.count_nonzero(empty).item() == 0
