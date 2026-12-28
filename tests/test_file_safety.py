"""Protect source checkpoints and previously completed exports."""

import runpy
import sys
from pathlib import Path

import pytest
import torch
from click.testing import CliRunner

from alphanet._files import atomic_output, same_input
from alphanet.checkpoints import export_model
from alphanet.freeze import freeze_model
from alphanet.infer.torchscript import export_graph
from alphanet.state_dict import process_checkpoint

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def linked(source, target, kind="hard"):
    try:
        if kind == "hard":
            target.hardlink_to(source)
        else:
            target.symlink_to(source)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Cannot create a {kind} link on this filesystem: {exc}")
    return target


@pytest.mark.parametrize("kind", ["hard", "symbolic"])
def test_exporters_preserve_source_aliases(tmp_path, kind):
    original = tmp_path / "input.ckpt"
    original.write_bytes(b"original checkpoint")
    destination = linked(original, tmp_path / "export.safetensors", kind)
    assert same_input(destination, None, {}, original)
    assert not same_input(tmp_path / "new", original)
    with pytest.raises(ValueError, match="different"):
        export_model(original, destination, overwrite=True)
    with pytest.raises(ValueError, match="different"):
        export_graph(original, destination, overwrite=True)
    with pytest.raises(ValueError, match="different"):
        process_checkpoint(original, destination, "model.", "", overwrite=True)
    result = CliRunner().invoke(freeze_model, ["-m", str(original), "-o", str(destination), "--force"])
    assert result.exit_code != 0 and "different" in result.output
    assert original.read_bytes() == b"original checkpoint"
    assert destination.samefile(original)


def test_aborted_write_and_late_collision(tmp_path):
    output = tmp_path / "export.pt"
    output.write_bytes(b"previous")
    with pytest.raises(OSError, match="interrupted"), atomic_output(output, overwrite=True) as staging:
        staging.write_bytes(b"incomplete")
        raise OSError("interrupted")
    assert output.read_bytes() == b"previous"
    with atomic_output(output, overwrite=True) as staging:
        staging.write_bytes(b"complete")
        assert output.read_bytes() == b"previous"
    assert output.read_bytes() == b"complete"
    target = tmp_path / "other.pt"
    with pytest.raises(FileExistsError), atomic_output(target) as staging:
        staging.write_bytes(b"late")
        with atomic_output(target) as winner:
            winner.write_bytes(b"first")
    assert target.read_bytes() == b"first"
    assert set(tmp_path.iterdir()) == {output, target}


@pytest.mark.parametrize(
    "script",
    ["check_cutoff.py", "check_continuity.py", "check_phase_training.py", "validate_release.py"],
)
def test_reports_reject_checkpoint_aliases(script, tmp_path, monkeypatch, capsys):
    checkpoint = tmp_path / "alphanet-omat24.safetensors"
    checkpoint.write_bytes(b"diagnostic input")
    target = linked(checkpoint, tmp_path / "report.json")
    args = [str(SCRIPTS / script), "--output", str(target)]
    if script in ("check_phase_training.py", "validate_release.py"):
        args.extend(["--directory", str(tmp_path)])
    monkeypatch.setenv("ALPHANET_CHECKPOINT", str(checkpoint))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.setattr(sys, "argv", args)
    dtype, threads = torch.get_default_dtype(), torch.get_num_threads()
    try:
        with pytest.raises(SystemExit) as result:
            runpy.run_path(args[0], run_name="__main__")
        assert result.value.code == 2
        assert "different" in capsys.readouterr().err
        assert checkpoint.read_bytes() == b"diagnostic input"
    finally:
        torch.set_default_dtype(dtype)
        torch.set_num_threads(threads)
