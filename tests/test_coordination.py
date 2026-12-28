"""Coverage for the checkpoint coordination diagnostic without external weights."""

import hashlib
import json
import runpy
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write

from alphanet.config import AlphaConfig
from alphanet.infer.calc import AlphaNetCalculator
from alphanet.models.model import AlphaNetWrapper

probe = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_coordination.py"))


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(108)
    cfg = AlphaConfig(
        hidden_channels=32,
        num_layers=2,
        num_radial=8,
        has_dropout_flag=False,
        dtype="64",
        smooth_cutoff=True,
        cinf=True,
        phase_width=0.5,
        moment_strength=0.02,
        moment_l3=0.02,
        moment_l4=0.02,
    )
    model = AlphaNetWrapper(cfg).double().eval()
    path = tmp_path / "snapshot.pt"
    torch.save({"model": model.state_dict(), "model_config": cfg.model_dump()}, path)
    return path


def test_coordination_and_force_limit(tmp_path, checkpoint):
    path = tmp_path / "report.json"
    source = tmp_path / "slab.extxyz"
    slab = Atoms(
        "CO",
        positions=[[0.2, 0, 0], [11.0, 0, 0]],
        pbc=[True, True, False],
        cell=[12, 12, 3],
        constraint=FixAtoms(indices=[0, 1]),
    )
    write(source, [Atoms("C"), slab])
    argv = [
        "--model",
        str(checkpoint),
        "--input",
        str(source),
        "--molecules",
        "CO",
        "--pair",
        "C",
        "O",
        "--distances",
        "1.2",
        "6",
        "--output",
        str(path),
    ]
    assert probe["main"](argv + ["--max-force", "0"]) == 1
    out = json.loads(path.read_text())
    assert not out["passed"]
    assert out["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert out["settings"]["moment_l4"] == 0.02
    gas, close, far, atom, wrapped = out["frames"]
    assert all(row["finite"] and len(row["layers"]) == 2 for row in out["frames"])
    assert gas["name"] == "CO"
    for row in [far, atom]:
        assert row["max_neighbors"] == 0 and row["nearest_A"] is None
        assert row["passed"] and row["max_force_eV_per_A"] == 0
    assert wrapped["pbc"] == [True, True, False]
    assert wrapped["max_neighbors"] == wrapped["min_neighbors"] == 1
    assert wrapped["nearest_A"] == pytest.approx(1.2)
    slab.calc = AlphaNetCalculator(checkpoint, precision="64")
    actual = np.linalg.norm(slab.get_forces(apply_constraint=False), axis=1).max()
    assert actual > 0
    for row in [wrapped, close]:
        assert not row["passed"]
        assert row["force_site_neighbors"] == 1
        assert row["max_force_eV_per_A"] == pytest.approx(actual)
        assert row["energy_eV_per_atom"] == pytest.approx(slab.get_potential_energy() / 2)


def test_coordination_report_protects_inputs(tmp_path, checkpoint, capsys):
    args = ["--model", str(checkpoint), "--molecules", "CH4"]
    assert probe["main"](args) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    existing = tmp_path / "report.json"
    existing.write_text("prior")
    for extra in [
        ["--output", str(existing)],
        ["--output", str(checkpoint)],
        ["--max-force", "nan"],
        ["--pair", "C", "O"],
        ["--distances", "1.2"],
    ]:
        with pytest.raises(SystemExit) as exc:
            probe["main"](args + extra)
        assert exc.value.code == 2
    assert existing.read_text() == "prior"


def test_coordination_errors_do_not_leak_hooks(checkpoint):
    calc = AlphaNetCalculator(checkpoint, precision="64")
    with pytest.raises(ValueError, match="overlapping"):
        probe["inspect_frame"](calc, "overlap", Atoms("OO"), None)
    with pytest.raises(ValueError, match="lattice"):
        probe["inspect_frame"](calc, "singular", Atoms("O", pbc=True), None)
    with torch.no_grad():
        next(calc.model.model.FTEs[0].parameters()).fill_(float("nan"))
    bad = probe["inspect_frame"](calc, "invalid", Atoms("CO", positions=[[0, 0, 0], [1.2, 0, 0]]), None)
    assert not bad["passed"] and not bad["finite"]
    assert all(not layer._forward_hooks for layer in calc.model.model.FTEs)
    json.dumps(bad, allow_nan=False)
