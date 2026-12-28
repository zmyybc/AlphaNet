"""Compare CUDA domain inference to the full model on a small, identical frame."""

import numpy as np
import pytest
import torch
from ase.build import bulk

from alphanet.infer.calc import AlphaNetCalculator
from alphanet.infer.domains import DomainCalculator, DomainSettings


def test_invalid_domain_settings():
    for kw in (
        dict(block=0),
        dict(lattice="hex"),
        dict(preset="auto"),
        dict(grid=(1, 0, 2)),
        dict(window=-1),
        dict(vram_gib=float("nan")),
        dict(replay=True, vram_gib=2.0),
        dict(preset="refined", replay=True),
        dict(preset="refined", vram_gib=5.0),
    ):
        with pytest.raises(ValueError):
            DomainSettings(**kw)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "settings",
    [
        DomainSettings(block=64),
        DomainSettings(preset="balanced", block=128),
        DomainSettings(preset="fast", block=64, lattice="bcc"),
        DomainSettings(preset="refined", block=64, lattice="bcc"),
        DomainSettings(block=64, lattice="bcc", grid=(2, 2, 2), window=2, replay=True),
    ],
)
def test_periodic_gpu_domains(settings, release_omat24, request):
    pytest.importorskip("triton")
    pytest.importorskip("cupy")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("accelerated kernels target Ampere or newer")
    if settings.preset == "refined":
        with pytest.raises(ValueError, match="raw atan2"):
            DomainCalculator(release_omat24, settings=settings)
        release_omat24 = request.getfixturevalue("raw_scalar_omat24")
    inputs = (release_omat24,)
    a = bulk("Si", "diamond", a=5.435, cubic=True).repeat(3)
    a.rattle(0.02, seed=29)
    a.calc = AlphaNetCalculator(*inputs, device="cuda", use_fused_ops=False, use_cuda_graph=False)
    stress, energy, forces = a.get_stress(), a.get_potential_energy(), a.get_forces()
    a.calc = DomainCalculator(*inputs, settings=settings)
    assert abs(energy - a.get_potential_energy()) / len(a) < 1e-5
    assert abs(a.get_potential_energies().sum(dtype=np.float64) - a.get_potential_energy()) < 1e-8
    np.testing.assert_allclose(a.get_forces(), forces, atol=1e-4, rtol=0)
    np.testing.assert_allclose(a.get_stress(), stress, atol=1e-5, rtol=0)
    a.pbc[2] = False
    with pytest.raises(ValueError, match="orthorhombic"):
        a.get_forces()


def test_refinement_follows_all_message_paths():
    from alphanet.infer._accelerated.refine import Observer, configure

    # Only the first layer should trigger new events. An existing event
    # affects a receiver through residuals and all later neighbor messages.
    mask = torch.zeros(5, dtype=torch.bool)
    watcher = Observer(mask, qfloor=0.0, angle=1.0e-5, phase_layers=1)
    incoming = torch.arange(1, 5)
    outgoing = torch.arange(4)
    first = torch.tensor([[-np.pi + 1.0e-6], [1.0], [2.0], [0.1]])
    watcher.phase(first, incoming, outgoing, 5)
    assert watcher.crossed.tolist() == [False, True, False, False, False]
    late = torch.flip(first, [0])
    watcher.phase(late, incoming, outgoing, 5)
    watcher.phase(late, incoming, outgoing, 5)
    sites = torch.ones(5, requires_grad=True)
    masked = watcher.mask(sites)
    assert mask.tolist() == [False, True, True, True, False]
    masked.sum().backward()
    assert sites.grad.tolist() == [1.0, 0.0, 0.0, 0.0, 1.0]
    all_layers = Observer(torch.zeros_like(mask), qfloor=0.0, angle=1.0e-5)
    all_layers.phase(first, incoming, outgoing, 5)
    all_layers.phase(late, incoming, outgoing, 5)
    assert all_layers.crossed.tolist() == [False, True, True, False, True]
    for invalid in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="phase_layers"):
            configure({"phase_layers": invalid})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_refined_replay_all_sites(raw_scalar_omat24):
    pytest.importorskip("triton")
    pytest.importorskip("cupy")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("accelerated kernels target Ampere or newer")
    atoms = bulk("Si", "diamond", a=5.435, cubic=True).repeat(3)
    atoms.rattle(0.02, seed=29)
    atoms.calc = AlphaNetCalculator(
        raw_scalar_omat24, device="cuda", precision="64", use_fused_ops=False, use_cuda_graph=False
    )
    expected_stress = atoms.get_stress()
    expected_forces = atoms.get_forces()
    expected_energy = atoms.get_potential_energy()
    calc = DomainCalculator(raw_scalar_omat24, settings=DomainSettings(preset="refined", block=64))
    # Force every site into replay to test the double-precision path, including
    # contributions to atoms outside the block and multiple replay batches.
    engine = calc.potential.engine
    engine.refine = dict(method="site", qfloor=1.0e9, batch=99, edge_budget=200000)
    atoms.calc = calc
    np.testing.assert_allclose(atoms.get_stress(), expected_stress, atol=1e-8, rtol=0)
    np.testing.assert_allclose(atoms.get_forces(), expected_forces, atol=1e-7, rtol=0)
    assert abs(atoms.get_potential_energy() - expected_energy) / len(atoms) < 1e-8
    assert engine.refine_totals["sites"] == len(atoms)
    assert engine.refine_totals["batches"] == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_higher_moment_domains(release_omat24, tmp_path):
    pytest.importorskip("triton")
    pytest.importorskip("cupy")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("accelerated kernels target Ampere or newer")
    from alphanet.checkpoints import export_model

    path = tmp_path / "moments.safetensors"
    export_model(release_omat24, path, moment_strength=0.6, moment_l3=-0.75, moment_l4=1.2)
    a = bulk("Si", "diamond", a=5.435, cubic=True).repeat(3)
    a.rattle(0.025, seed=8)
    a.calc = AlphaNetCalculator(path, device="cuda", use_fused_ops=False, use_cuda_graph=False)
    stress, energy, forces = a.get_stress(), a.get_potential_energy(), a.get_forces()
    a.calc = DomainCalculator(path, settings=DomainSettings(preset="fp32", block=64))
    assert abs(energy - a.get_potential_energy()) / len(a) < 1e-5
    np.testing.assert_allclose(a.get_forces(), forces, atol=1e-4, rtol=0)
    np.testing.assert_allclose(a.get_stress(), stress, atol=1e-5, rtol=0)
