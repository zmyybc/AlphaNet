"""CPU coverage for loading, graph reuse, forces and close contacts."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.build import bulk, molecule
from safetensors import safe_open

from alphanet import pretrained
from alphanet.checkpoints import export_model, load_model, load_weights
from alphanet.config import All_Config, AlphaConfig
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper
from alphanet.models.model import AlphaNetWrapper
from alphanet.models.zbl import ZBLPotential

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def trained(tmp_path):
    torch.manual_seed(8)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        num_radial=8,
        has_dropout_flag=False,
        dtype="64",
        smooth_angle=True,
        smooth_cutoff=True,
        compute_forces=True,
        compute_stress=True,
    )
    ref = AlphaNetWrapper(cfg).double().eval()
    path = tmp_path / "training.pt"
    torch.save(
        {
            "model": ref.state_dict(),
            "model_config": cfg.model_dump(),
            "optimizer": {"lr": 0.1},
            "rng_cpu": torch.get_rng_state(),
            "train_args": {"run_dir": "private-training-run"},
        },
        path,
    )
    return path, cfg, ref


@pytest.mark.parametrize("index", [0, 1, 2])
def test_bad_outputs_never_enter_ase_cache(trained, monkeypatch, index):
    from alphanet.predict import predict_frames

    calc = AlphaNetCalculator(trained[0], precision="64")
    atoms = bulk("Si", "diamond", a=5.435)
    atoms.calc = calc
    assert np.isfinite(atoms.get_stress()).all()
    values = [torch.tensor(1.0), torch.zeros(len(atoms), 3), torch.zeros(3, 3)]
    values[index].view(-1)[0] = float("nan")
    monkeypatch.setattr(calc.model, "forward_graph", lambda *a, **kw: tuple(values))
    atoms.positions[1, 0] += 0.01
    with pytest.raises(FloatingPointError, match="Non-finite"):
        atoms.get_stress()
    assert not calc.results
    out = io.StringIO()
    with pytest.raises(ValueError, match="frame 1"):
        predict_frames([atoms], calc, out, stress=True)
    assert not out.getvalue() and not calc.results


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mliap_rejects_nonfinite_outputs_before_write(device):
    from types import SimpleNamespace

    from alphanet.infer._checks import checked_total
    from alphanet.infer.lammps_mliap_alphanet import LAMMPS_MLIAP_ALPHANET

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    e = torch.tensor(1.0, device=device)
    sites = torch.tensor([1.0], device=device)
    pairs = torch.empty((0, 3), device=device)
    assert checked_total(e, sites, pairs) == 1.0
    receiver = SimpleNamespace(dtype=torch.float32)
    data = SimpleNamespace(eflag=True, energy=9.0, eatoms=np.array([10.0]))
    for i in range(3):
        inp = [e.clone(), sites.clone(), torch.zeros(1, 3, device=device)]
        inp[i].view(-1)[0] = float("nan") if i != 1 else -float("inf")
        with pytest.raises(FloatingPointError, match="Non-finite"):
            LAMMPS_MLIAP_ALPHANET._update_lammps_data(receiver, data, inp[1], inp[2], 1, inp[0])
        assert data.energy == 9.0 and data.eatoms[0] == 10.0


def test_tensor_export_and_architecture(trained, tmp_path):
    path, cfg, expected = trained
    output = tmp_path / "release.safetensors"
    export_model(path, output)
    with safe_open(str(output), framework="pt") as f:
        assert set(f.metadata()) == {"format", "model_config"}
        assert "private-training-run" not in str(f.metadata())
        assert json.loads(f.metadata()["model_config"])["smooth_cutoff"]
        assert set(f.keys()) == set(expected.state_dict())
    actual, config = load_model(output)
    assert config.dtype == "64" and config.smooth_angle
    assert not actual.training
    for key, value in actual.state_dict().items():
        assert torch.equal(value, expected.state_dict()[key])
    with pytest.raises(FileExistsError):
        export_model(path, output)
    with pytest.raises(ValueError, match="smooth_cutoff"):
        load_model(output, cfg.model_copy(update={"smooth_cutoff": False}))


def test_strict_loader_and_prefixes(trained, tmp_path):
    _, cfg, ref = trained
    mapping = {"module.model." + k: v for k, v in ref.state_dict().items()}
    checkpoint = tmp_path / "lightning.ckpt"
    torch.save(dict(state_dict=mapping), checkpoint)
    check, _ = load_model(checkpoint, cfg)
    assert torch.equal(check.model.a, ref.model.a)
    with pytest.raises(ValueError, match="Duplicate"):
        load_weights(check, {**mapping, "model.a": ref.model.a})
    with pytest.raises(ValueError, match="Non-finite"):
        load_weights(check, {**ref.state_dict(), "model.a": torch.tensor(float("nan"))})
    mapping.pop(next(iter(mapping)))
    with pytest.raises(ValueError, match="Missing"):
        load_weights(check, mapping)


def test_job_environment_does_not_supply_missing_settings(monkeypatch, tmp_path):
    # Batch scripts often export short names like EPS or B. Loading the same
    # JSON in another process must produce the same energy function.
    path = tmp_path / "model.json"
    path.write_text('{"model": {"cutoff": 4.75}}', encoding="utf-8")
    expected = All_Config.from_json(path)
    for key, value in {
        "EPS": "0.1",
        "HEAD": "1",
        "A": "0",
        "B": "not a number",
        "CINF": "1",
        "PHASE_WIDTH": "0.5",
        "ROOT": "another-dataset",
        "LR": "8",
        "CUTOFF": "3",
    }.items():
        monkeypatch.setenv(key, value)
    actual = All_Config.from_json(path)
    assert actual.model == expected.model
    assert actual.model.eps == 1e-10
    assert actual.model.cutoff == 4.75
    assert actual.train == expected.train
    assert actual.data == expected.data


def test_release_omat24_smoke(release_omat24, monkeypatch):
    monkeypatch.setenv("B", "unrelated")
    monkeypatch.setenv("EPS", "0.1")
    atoms = bulk("Si", "diamond", a=5.435, cubic=True)
    atoms.rattle(0.02, seed=4)
    atoms.calc = AlphaNetCalculator(release_omat24)
    assert np.isfinite(atoms.get_stress()).all()
    reference = atoms.copy()
    reference.calc = AlphaNetCalculator(
        release_omat24, precision="64", reuse_neighbors=False, use_fused_ops=False
    )
    assert atoms.get_potential_energy() == pytest.approx(reference.get_potential_energy(), abs=4e-4)
    np.testing.assert_allclose(atoms.get_forces(), reference.get_forces(), atol=1.0e-4, rtol=1.0e-4)
    assert np.linalg.norm(atoms.get_forces().sum(0)) < 1e-4


def test_rebuild_after_insertion_partial_pbc_and_periodic_crossing(trained):
    path, _, _ = trained
    atoms = Atoms(
        "COS",
        positions=[[0.05, 0, 1], [7.0, 0.3, 1], [6.2, 1.2, 5.8]],
        cell=[8, 8, 6],
        pbc=[True, True, False],
    )
    cached = AlphaNetCalculator(path, precision="64")
    for step in range(4):
        if step == 1:
            atoms.positions[0, 0] -= 0.12
            atoms.wrap()
        elif step == 2:
            atoms += Atoms("H", positions=[[3.1, 1.3, 1.7]])
        elif step == 3:
            del atoms[1]
        atoms.calc = cached
        ref = atoms.copy()
        ref.calc = AlphaNetCalculator(path, precision="64", reuse_neighbors=False)
        np.testing.assert_allclose(atoms.get_forces(), ref.get_forces(), atol=2e-8)
        np.testing.assert_allclose(atoms.get_stress(), ref.get_stress(), atol=2e-9)
    assert cached.neighbor_cache_stats["rebuilds"] == 3
    assert cached.neighbor_cache_stats["reuses"] > 0
    # A short cell must not introduce neighbors across a nonperiodic axis.
    isolated = Atoms("HH", [[1, 1, 0.1], [1, 1, 5.9]], cell=[12, 12, 6], pbc=[True, True, False])
    isolated.calc = cached
    np.testing.assert_allclose(isolated.get_forces(), 0, atol=1e-12)


def test_molecule_does_not_mutate_input(trained):
    atoms = molecule("H2O")
    before = atoms.copy()
    config = trained[1]
    atoms.calc = AlphaNetCalculator(trained[0], config, precision="64")
    assert np.isfinite(atoms.get_forces()).all()
    assert atoms == before
    assert not atoms.pbc.any()
    assert config.dtype == "64"


def test_short_range_correction_and_force_derivative(trained):
    _, cfg, baseline = trained
    cfg = cfg.model_copy(update={"zbl": True, "apply_zbl": True})
    corrected = AlphaNetWrapper(cfg).double().eval()
    load_weights(corrected, baseline.state_dict())
    z = torch.tensor([1, 8])
    cell = torch.eye(3, dtype=torch.float64) * 14

    def run(m, r):
        pos = torch.tensor([[0, 0, 0], [r, 0, 0]], dtype=cell.dtype)
        return m(pos, z, z * 0, torch.tensor([2]), cell, return_atom_energy=True)

    r = 0.79
    e0, f0, _, _ = run(baseline, r)
    e, f, _, sites = run(corrected, r)
    expected = ZBLPotential(cfg).double()(torch.tensor([r], dtype=cell.dtype), z[:1], z[1:])
    torch.testing.assert_close((e - e0).reshape(1), expected)
    torch.testing.assert_close(sites.sum(), e)
    h = 1e-5
    fd = (run(corrected, r - h)[0] - run(corrected, r + h)[0]) / (2 * h)
    torch.testing.assert_close(f[1, 0], fd, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(run(corrected, 1.1)[1], run(baseline, 1.1)[1])
    wrapper = AlphaNetEdgeForcesWrapper(corrected.model).double().eval()
    pair = torch.tensor([[r, 0, 0], [-r, 0, 0]], dtype=cell.dtype)
    edges = torch.tensor([[1, 0], [0, 1]])
    total, _, grad = wrapper(
        dict(positions=pair, node_attrs=z, vectors=pair, edge_index=edges, natoms=torch.tensor([2, 2]))
    )
    torch.testing.assert_close(total.squeeze(), e, rtol=1e-7, atol=1e-8)
    torch.testing.assert_close(grad[1] - grad[0], f[1], rtol=1e-6, atol=1e-7)
    assert (f[1] - f0[1])[0] > 0


def test_pending_models_do_not_download_or_trust_local_files(monkeypatch, tmp_path):
    from click.testing import CliRunner

    entry = {"filename": "demo.safetensors", "sha256": None, "bytes": None}
    monkeypatch.setitem(pretrained.MODELS, "demo", entry)
    monkeypatch.setattr(pretrained, "urlopen", lambda *args, **kwargs: pytest.fail("network access"))
    path = tmp_path / entry["filename"]
    with pytest.raises(FileNotFoundError):
        pretrained.local_model("demo", tmp_path)
    path.write_bytes(b"local candidate")
    assert pretrained.local_model("demo", tmp_path) == path
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="No official"):
            pretrained.download_model("demo", tmp_path, overwrite=overwrite)
    assert path.read_bytes() == b"local candidate"
    result = CliRunner().invoke(pretrained.main, ["--list"])
    assert result.exit_code == 0 and "demo  pending" in result.output


def test_download_checks_before_replace(monkeypatch, tmp_path):
    content = b"test-weights"
    entry = dict(
        sha256=hashlib.sha256(content).hexdigest(), filename="a.safetensors", bytes=len(content)
    )
    monkeypatch.setitem(pretrained.MODELS, "demo", entry)
    monkeypatch.setattr(pretrained, "urlopen", lambda *a, **kw: io.BytesIO(content))
    target = pretrained.download_model("demo", tmp_path)
    assert target.read_bytes() == content
    monkeypatch.setattr(pretrained, "urlopen", lambda *a, **kw: io.BytesIO(b"corrupt"))
    assert pretrained.download_model("demo", tmp_path) == target
    with pytest.raises(ValueError, match="corrupt"):
        pretrained.download_model("demo", tmp_path, overwrite=True)
    assert target.read_bytes() == content
    assert not list(tmp_path.glob("*.part"))


def test_torchscript_dynamic_graph(trained, tmp_path):
    from alphanet.infer.torchscript import EdgeEnergy, export_graph

    path, _, model = trained
    target = export_graph(path, tmp_path / "edge.jit")
    loaded = torch.jit.load(str(target))
    numbers = torch.tensor([1, 1, 6, 7, 8])
    edges = torch.tensor([[0, 1, 1, 2, 0, 2, 3, 4], [1, 0, 2, 1, 2, 0, 4, 3]])
    positions = torch.randn(5, 3, dtype=torch.float64)
    vectors = (positions[edges[0]] - positions[edges[1]]).requires_grad_()

    def result(fn):
        energy, sites = fn(numbers, edges, vectors)
        (gradient,) = torch.autograd.grad(energy, vectors)
        return energy, sites, gradient

    torch.testing.assert_close(result(loaded), result(EdgeEnergy(model)))


def test_predict_multiple_frames_without_input_labels(trained, tmp_path):
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    from click.testing import CliRunner

    from alphanet.predict import main

    checkpoint, _, _ = trained
    frames = [bulk("Si", "diamond", a=5.435, cubic=True), molecule("CO")]
    for a in frames:
        a.calc = SinglePointCalculator(a, energy=1234.0, forces=np.full((len(a), 3), 321.0))
    path = tmp_path / "frames.extxyz"
    write(path, frames)
    out = tmp_path / "output.extxyz"
    runner = CliRunner()
    args = [str(path), "-m", str(checkpoint), "--precision", "64", "-o", str(out)]
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    calc = AlphaNetCalculator(checkpoint, precision="64")
    actual = read(out, index=":")
    assert len(actual) == 2
    for original, prediction in zip(frames, actual):
        assert np.array_equal(original.numbers, prediction.numbers)
        assert np.array_equal(original.pbc, prediction.pbc)
        original.calc = calc
        assert prediction.get_potential_energy() == pytest.approx(
            original.get_potential_energy(), abs=1e-6
        )
        np.testing.assert_allclose(prediction.get_forces(), original.get_forces(), atol=1e-6)
        assert "stress" not in prediction.calc.results
    saved = out.read_bytes()
    assert runner.invoke(main, args).exit_code != 0
    assert saved == out.read_bytes()

    partial = tmp_path / "partial.xyz"
    result = runner.invoke(main, args[:-1] + [str(partial), "--stress"])
    assert result.exit_code != 0 and "frame 2" in result.output
    assert not partial.exists()

    write(path, frames[0].copy())
    result = runner.invoke(main, args[:-1] + [str(partial), "--stress"])
    assert result.exit_code == 0, result.output
    assert np.isfinite(read(partial).get_stress()).all()


def test_predict_rejects_ambiguous_model_selection(trained, tmp_path):
    from click.testing import CliRunner

    from alphanet.predict import main

    checkpoint, _, _ = trained
    xyz = tmp_path / "input.xyz"
    xyz.write_text("1\n\nHe 0 0 0\n")
    cli = CliRunner()
    for options in ([], ["--model", "omat24", "--checkpoint", str(checkpoint)]):
        result = cli.invoke(main, [str(xyz), "-o", str(tmp_path / "out.xyz"), *options])
        assert result.exit_code == 2
        assert "exactly one" in result.output

    output = tmp_path / "invalid.extxyz"
    result = cli.invoke(
        main, [str(xyz), "-m", str(checkpoint), "--format", "unknown-structure-type", "-o", str(output)]
    )
    assert result.exit_code == 1 and "Error:" in result.output
    assert not output.exists()
