import copy
import pathlib
import sys

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from benchmark_ops import checkpoint_path, make_atoms, make_graph, make_model, precision

from alphanet.config import All_Config
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.models.model import AlphaNetWrapper

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def deterministic_training():
    # Fix PyTorch reduction order. Custom CUDA kernels still use atomic sums.
    previous = torch.get_deterministic_debug_mode()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def _training_loss(model, atoms):
    e, f, s, ae = model.forward_graph(make_graph(atoms), "train", True, True, True)
    loss = 4 * e.abs().mean() + 100 * f.abs().mean() + 10 * s.abs().mean()
    return e, f, s, ae, loss


@pytest.mark.parametrize(
    "angle,cutoff",
    [
        (False, False),
        (False, True),
        (True, False),
        (True, True),
        pytest.param(None, None, id="cinf-moments"),
    ],
)
def test_efs_training_updates(angle, cutoff, deterministic_training):
    atoms = make_atoms(1)
    if angle is None:
        # Cold start with the current four-layer profile, even without local weights.
        precision("32")
        torch.manual_seed(0)
        config = All_Config.from_json(ROOT / "examples" / "config_pretrained.json").model
        config.compute_stress = True
        reference = AlphaNetWrapper(config, init_device="cuda").cuda()
        optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-5)
    else:
        # Test switching kernels on a resumed legacy fit. A common warm-up
        # populates Adam's moments before comparing independent updates.
        # A cold Adam step can turn a rounded near-zero gradient into a full
        # learning-rate difference in a single parameter.
        reference, _ = make_model(angle=angle, cutoff=cutoff)
        optimizer = torch.optim.Adam(reference.parameters(), lr=1e-5)
        reference.train()
        earlier = make_atoms(1)
        earlier[0].rattle(0.01, seed=37)
        _training_loss(reference, earlier)[-1].backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    optimized = copy.deepcopy(reference)
    optimized.model.use_fused_ops = True
    for layer in optimized.model.message_layers:
        layer.use_fused_ops = True
    assert reference.state_dict().keys() == optimized.state_dict().keys()
    other = type(optimizer)(optimized.parameters(), lr=1e-5)
    other.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    optimizers = [optimizer, other]
    for _ in range(3):
        values = []
        for m, opt in zip((reference, optimized), optimizers):
            m.train()
            opt.zero_grad(set_to_none=True)
            e, f, s, ae, loss = _training_loss(m, atoms)
            loss.backward()
            gradients = {
                name: p.grad.detach().clone() if p.grad is not None else None
                for name, p in m.named_parameters()
            }
            values.append((tuple(x.detach() for x in (e, f, s, ae, loss)), gradients))
            opt.step()
        for a, b in zip(values[0][0], values[1][0]):
            torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-4)
        for name, a in values[0][1].items():
            b = values[1][1][name]
            assert (a is None) == (b is None), name
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-3, atol=3e-4, msg=name)
        # Also bound the full gradient error so an absolute per-entry
        # tolerance cannot mask systematic drift across many small entries.
        g0, g1 = (
            torch.cat([x.flatten() for x in gs.values() if x is not None]).double() for _, gs in values
        )
        assert g0.norm() > 0 and (g0 - g1).norm() < 2e-5 * g0.norm()
        for name, a in reference.state_dict().items():
            b = optimized.state_dict()[name]
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1.2e-5, msg=name)
            error = torch.linalg.vector_norm(a - b)
            assert error <= 1e-6 * torch.linalg.vector_norm(a) + 1e-6, name


@pytest.mark.parametrize("with_forces", [False, True])
def test_eval_mode_parameter_gradients(with_forces):
    reference, _ = make_model(angle=False, cutoff=True)
    optimized = copy.deepcopy(reference)
    optimized.model.use_fused_ops = True
    for layer in optimized.model.message_layers:
        layer.use_fused_ops = True
    gradients = []
    for model in (reference, optimized):
        model.eval()
        e, f, s = model.forward_graph(
            make_graph(make_atoms(1)), "train" if with_forces else "infer", with_forces, with_forces
        )
        loss = e.abs().mean()
        if with_forces:
            loss = loss + f.square().mean() + s.square().mean()
        loss.backward()
        gradients.append({name: p.grad for name, p in model.named_parameters()})
    for name, a in gradients[0].items():
        b = gradients[1][name]
        assert (a is None) == (b is None), name
        if a is not None:
            torch.testing.assert_close(a, b, rtol=1e-3, atol=3e-4, msg=name)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fp64_fallback_and_config(device, monkeypatch):
    try:
        checkpoint_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from alphanet import ops

    def unsupported(*args, **kwargs):
        raise AssertionError("FP64 must not dispatch to a fused FP32 kernel")

    for name in (
        "fused_scalarization_mlp",
        "fused_gather_product",
        "fused_vector_message",
        "fused_equi_message",
    ):
        monkeypatch.setattr(ops, name, unsupported)
    m, cfg = make_model("64", fused=False, device=device)
    assert not m.model.use_fused_ops
    cfg.use_fused_ops = True
    enabled = AlphaNetWrapper(cfg).to(device=device, dtype=torch.float64)
    enabled.load_state_dict(m.state_dict())
    assert enabled.model.use_fused_ops
    assert all(layer.use_fused_ops for layer in enabled.model.message_layers)
    atoms = make_atoms(1)
    outputs = [
        model.forward_graph(make_graph(atoms, "64", device), "train", True, True)
        for model in (m, enabled)
    ]
    outputs.append(m.forward_graph(make_graph(atoms, "64", device), "train", True, True))
    # CUDA native scatter/gradient accumulation is not bitwise deterministic.
    tolerance = 0 if device == "cpu" else 1e-12
    for result in outputs[1:]:
        for a, b in zip(outputs[0], result):
            torch.testing.assert_close(a, b, rtol=tolerance, atol=tolerance)
    precision("32")


def test_ase_capture_replay_and_topology():
    try:
        checkpoint_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    precision("32")
    _, cfg = make_model()
    checkpoint = str(checkpoint_path())
    native = AlphaNetCalculator(
        checkpoint,
        cfg,
        device="cuda",
        precision="32",
        reuse_neighbors=False,
        use_cuda_graph=False,
        use_fused_ops=False,
    )
    optimized = AlphaNetCalculator(
        checkpoint,
        cfg,
        device="cuda",
        precision="32",
        reuse_neighbors=True,
        use_cuda_graph=True,
        use_fused_ops=True,
    )
    precision("32")
    atoms = make_atoms(2)[0]
    for step in range(5):
        if step == 1:
            atoms.positions[0, 0] += 0.02
        elif step == 2:
            atoms.positions[0, 0] += 0.4
        elif step == 3:
            atoms.set_cell(np.asarray(atoms.cell) * 1.001, scale_atoms=True)
        elif step == 4:
            atoms.numbers[0] = 13
        for calc in (native, optimized):
            calc.calculate(atoms, ["energy", "forces", "stress"])
        for key in ("energy", "forces", "stress"):
            np.testing.assert_allclose(
                optimized.results[key], native.results[key], rtol=5e-4, atol=2e-3, err_msg=key
            )
    assert optimized.cuda_graph_stats["captures"] > 0
    assert optimized.cuda_graph_stats["replays"] >= 5
    assert optimized.neighbor_cache_stats["rebuilds"] >= 2
    assert optimized.neighbor_cache_stats["reuses"] >= 1
    optimized.reset_neighbor_cache()


def test_short_nve_trajectory():
    try:
        checkpoint_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from ase import units
    from ase.md.verlet import VelocityVerlet

    _, cfg = make_model()
    checkpoint = str(checkpoint_path())
    calculators = [
        AlphaNetCalculator(
            checkpoint,
            cfg,
            device="cuda",
            precision="32",
            use_fused_ops=fused,
            use_cuda_graph=fused,
            reuse_neighbors=True,
        )
        for fused in (False, True)
    ]
    precision("32")
    trajectories = []
    for calc in calculators:
        atoms = make_atoms(1)[0]
        atoms.set_momenta(np.random.default_rng(4).normal(0, 0.01, (len(atoms), 3)))
        atoms.calc = calc
        dynamics = VelocityVerlet(atoms, timestep=0.05 * units.fs)
        trajectory = []
        for _ in range(10):
            dynamics.run(1)
            trajectory.append(
                (atoms.get_total_energy(), atoms.positions.copy(), atoms.get_momenta().copy())
            )
        trajectories.append(trajectory)
        calc.reset_neighbor_cache()
    for a, b in zip(*trajectories):
        np.testing.assert_allclose(a[0], b[0], rtol=2e-5, atol=5e-4)
        np.testing.assert_allclose(a[1], b[1], rtol=0, atol=1e-7)
        np.testing.assert_allclose(a[2], b[2], rtol=2e-4, atol=1e-7)


@pytest.mark.parametrize("angle,cutoff", [(False, False), (False, True), (True, False), (True, True)])
def test_empty_edges_cutoff_and_periodic_wrapping(angle, cutoff):
    from ase import Atoms

    reference, _ = make_model(angle=angle, cutoff=cutoff)
    optimized = copy.deepcopy(reference)
    optimized.model.use_fused_ops = True
    for layer in optimized.model.message_layers:
        layer.use_fused_ops = True
    for model in (reference, optimized):
        model.eval()
    for distance in (1.1, 4.99, 4.9999, 5.0001, 5.01, 8.0):
        atoms = Atoms(
            "Si2",
            positions=[[1.0, 1.0, 1.0], [1.0 + distance, 1.0, 1.0]],
            cell=[20.0, 20.0, 20.0],
            pbc=True,
        )
        values = [
            m.forward_graph(make_graph([atoms]), "infer", True, True, True)
            for m in (reference, optimized)
        ]
        for a, b in zip(*values):
            torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-4)
    atoms = make_atoms(1)[0]
    changed = atoms.copy()
    changed.positions[0] += np.asarray(atoms.cell)[0]
    outputs = [optimized.forward_graph(make_graph([a]), "infer", True, True) for a in (atoms, changed)]
    for a, b in zip(*outputs):
        torch.testing.assert_close(a, b, rtol=5e-4, atol=2e-4)


@pytest.mark.parametrize("smooth", [False, True])
def test_force_stress_finite_differences(smooth):
    model, _ = make_model("64", device="cpu", angle=smooth, cutoff=smooth)
    optimized, _ = make_model(fused=True, angle=smooth, cutoff=smooth)
    optimized.load_state_dict(model.state_dict())
    model.eval()
    optimized.eval()
    atoms = make_atoms(1)
    e, f, s = model.forward_graph(make_graph(atoms, "64", "cpu"), "infer", True, True)
    eo, fo, so = optimized.forward_graph(make_graph(atoms), "infer", True, True)
    torch.testing.assert_close(f.float().cuda(), fo, rtol=5e-4, atol=2e-4)
    torch.testing.assert_close(s.float().cuda(), so, rtol=5e-4, atol=2e-5)
    eps = 1e-5
    for atom, axis in ((0, 0), (0, 1), (1, 2)):
        energies = []
        for sign in (-1, 1):
            changed = atoms[0].copy()
            changed.positions[atom, axis] += sign * eps
            energies.append(
                model.forward_graph(
                    make_graph([changed], "64", "cpu", compute_stress=False), "infer", False, False
                )[0].item()
            )
        fd = -(energies[1] - energies[0]) / (2 * eps)
        assert abs(fd - f[atom, axis].item()) < 1e-5
        assert abs(fd - fo[atom, axis].item()) < 2e-4
    for axis in range(3):
        energies = []
        for sign in (-1, 1):
            changed = atoms[0].copy()
            cell = np.asarray(changed.cell).copy()
            cell[:, axis] *= 1 + sign * eps
            changed.set_cell(cell, scale_atoms=True)
            energies.append(
                model.forward_graph(
                    make_graph([changed], "64", "cpu", compute_stress=False), "infer", False, False
                )[0].item()
            )
        fd = (energies[1] - energies[0]) / (2 * eps * atoms[0].get_volume())
        assert abs(fd - s[axis, axis].item()) < 1e-6
        assert abs(fd - so[axis, axis].item()) < 2e-5
    precision("32")


def test_rotation_and_translation():
    try:
        checkpoint_path()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    from check_continuity import random_rotation

    atoms = make_atoms(2)
    rotation = random_rotation(7)
    changed = atoms[0].copy()
    changed.set_cell(np.asarray(changed.cell) @ rotation.T, scale_atoms=True)
    changed.translate([0.7, 0.9, 1.1])
    for fused in (False, True):
        model, _ = make_model(fused=fused)
        model.eval()
        outputs = [model.forward_graph(make_graph(a), "infer", True, True) for a in (atoms, [changed])]
        e, f, s = outputs[0]
        er, fr, sr = outputs[1]
        torch.testing.assert_close(e, er, rtol=3e-5, atol=1e-3)
        R = torch.tensor(rotation, device="cuda", dtype=f.dtype)
        torch.testing.assert_close(f @ R.T, fr, rtol=3e-4, atol=2e-4)
        torch.testing.assert_close(R @ s.reshape(3, 3) @ R.T, sr.reshape(3, 3), rtol=4e-4, atol=2e-5)
