"""Check units, split isolation and guarded CLI behavior."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import write
from click.testing import CliRunner

from alphanet.config import All_Config, AlphaConfig, DataConfig, StrictConfig, TrainConfig
from alphanet.convert import from_deepmd, from_xyz, write_dataset

pytest.importorskip("joblib")
pytest.importorskip("sklearn")
from alphanet.data import CustomPickleDataset, split_indices


def test_seeded_subsets():
    split = split_indices(21, 7, 3, 4, seed=11)
    assert split == split_indices(21, 7, 3, 4, seed=11)
    assert list(map(len, split.values())) == [7, 3, 4]
    assert len(set().union(*split.values())) == 14
    assert len(set().union(*split_indices(12).values())) == 12
    assert split_indices(1) == {"train": [0], "valid": [], "test": []}
    with pytest.raises(ValueError):
        split_indices(12, 10, 5, 5)


def test_deepmd_conversion_units_and_splits(tmp_path):
    src = tmp_path / "system"
    folder = src / "set.000"
    folder.mkdir(parents=True)
    (src / "type_map.raw").write_text("H O\n")
    (src / "type.raw").write_text("1\n0\n")
    for key, value in dict(
        energy=np.array([-1.25, -3.0]),
        coord=np.arange(12).reshape(2, 6) / 10.0,
        force=np.ones((2, 6)),
        box=np.array([np.eye(3) * 2, np.eye(3) * 4]),
        virial=np.array([np.eye(3) * 8, np.eye(3) * -32]),
    ).items():
        np.save(folder / f"{key}.npy", value)
    dest = tmp_path / "demo"
    assert write_dataset(from_deepmd(src, stress=True), dest, chunk_size=1) == 2
    dataset = CustomPickleDataset(
        tmp_path,
        "demo",
        config=All_Config(model=dict(compute_forces=True, compute_stress=True, dtype="64")),
    )
    assert dataset[0].z.tolist() == [8, 1]
    np.testing.assert_allclose(dataset[0].stress.numpy(), [-1, -1, -1, 0, 0, 0])
    np.testing.assert_allclose(dataset[1].stress.numpy(), [0.5, 0.5, 0.5, 0, 0, 0])
    with pytest.raises(FileExistsError):
        write_dataset(from_deepmd(src, stress=True), dest)


def test_xyz_retains_molecular_labels(tmp_path):
    atoms = Atoms("CO", [[0, 0, 0], [1.13, 0, 0]])
    atoms.calc = SinglePointCalculator(atoms, energy=-3.75, forces=np.ones((2, 3)))
    path = tmp_path / "source.extxyz"
    write(path, atoms)
    (row,) = from_xyz(path)
    assert row["E"] == pytest.approx(-3.75)
    np.testing.assert_array_equal(row["F"], np.ones((2, 3)))
    assert np.min(np.diag(row["cell"])) >= 20
    with pytest.raises(ValueError, match="stress"):
        list(from_xyz(path, stress=True))


def test_partial_dataset_is_removed_on_failure(tmp_path):
    def bad():
        yield {"E": 1}
        raise ValueError("missing frame")

    with pytest.raises(ValueError, match="missing frame"):
        write_dataset(bad(), tmp_path, chunk_size=1)
    assert not list((tmp_path / "raw").glob("*"))


def test_resume_requires_checkpoint(tmp_path):
    from alphanet.cli import main

    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    result = CliRunner().invoke(main, [str(cfg), "--resume"])
    assert result.exit_code == 2 and "--ckpt_path" in result.output


def test_phase_resume_only_changes_the_original_scalar_phase(tmp_path):
    import torch

    from alphanet.cli import main

    cfg_path = tmp_path / "config.json"
    cfg_path.write_text("{}")
    result = CliRunner().invoke(main, [str(cfg_path), "--continue-phase"])
    assert result.exit_code == 2 and "--resume" in result.output
    pytest.importorskip("pytorch_lightning")
    from alphanet.mul_trainer import Trainer

    cfg = All_Config(model=dict(phase_width=0.2, smooth_cutoff=True))
    model = torch.nn.Linear(1, 1)
    plain = Trainer(cfg, model, [], [], [])
    migrate = Trainer(cfg, model, [], [], [], continue_phase=True)
    state = {"optimizer_states": [{"state": {}}]}
    with pytest.raises(ValueError, match="model_config"):
        migrate.on_load_checkpoint(state)
    plain.on_save_checkpoint(state)
    with pytest.raises(ValueError, match="phase_width"):
        migrate.on_load_checkpoint(state)
    del state["model_config"]["phase_width"]
    with pytest.raises(ValueError, match="phase_width"):
        plain.on_load_checkpoint(state)
    migrate.on_load_checkpoint(state)
    assert "phase_width" not in state["model_config"]
    state["model_config"]["smooth_cutoff"] = False
    with pytest.raises(ValueError, match="smooth_cutoff"):
        migrate.on_load_checkpoint(state)
    migrate.on_save_checkpoint(state)
    assert state["model_config"]["phase_width"] == 0.2
    plain.on_load_checkpoint(state)
    inf_cfg = All_Config(model=dict(phase_width=0.2, smooth_cutoff=True, cinf=True))
    inf = Trainer(inf_cfg, model, [], [], [], continue_phase=True)
    inf.on_load_checkpoint(state)
    assert not state["model_config"]["cinf"]
    state["model_config"]["phase_width"] = 0.1
    with pytest.raises(ValueError, match="phase_width"):
        inf.on_load_checkpoint(state)
    state["model_config"]["phase_width"] = 0.0
    inf.on_load_checkpoint(state)
    inf.on_save_checkpoint(state)
    assert state["model_config"]["cinf"]
    with pytest.raises(ValueError, match="cinf"):
        inf.on_load_checkpoint(state)


def test_moment_migration_is_explicit_and_preserves_training_state(tmp_path):
    import torch

    from alphanet.cli import main

    path = tmp_path / "config.json"
    path.write_text("{}")
    result = CliRunner().invoke(main, [str(path), "--continue-moments"])
    assert result.exit_code == 2 and "--resume" in result.output
    pytest.importorskip("pytorch_lightning")
    from alphanet.mul_trainer import Trainer

    terms = dict(moment_strength=0.02, moment_l3=0.02, moment_l4=0.02)
    smooth = dict(phase_width=0.5, cinf=True, smooth_cutoff=True)
    cfg = All_Config(model={**smooth, **terms})

    def trainer(settings=cfg, **kw):
        return Trainer(settings, torch.nn.Linear(1, 1), [], [], [], **kw)

    old = All_Config(model={"smooth_cutoff": True})
    source = old.model.model_dump(mode="json")
    for k in terms:
        del source[k]
    state = {
        "model_config": source,
        "optimizer_states": [{"state": {0: {"step": 231}}}],
        "global_step": 231,
    }
    migrate = trainer(continue_phase=True, continue_moments=True)
    with pytest.raises(ValueError, match="optimizer"):
        migrate.on_load_checkpoint({"model_config": source})
    with pytest.raises(ValueError, match="model_config"):
        trainer().on_load_checkpoint({})
    with pytest.raises(ValueError, match="moment"):
        trainer(continue_phase=True).on_load_checkpoint(state)
    with pytest.raises(ValueError, match="phase_width"):
        trainer(continue_moments=True).on_load_checkpoint(state)
    migrate.on_load_checkpoint(state)
    assert source["phase_width"] == 0 and "moment_l3" not in source
    source.update(smooth)
    with pytest.raises(ValueError, match="nonzero"):
        trainer(All_Config(model=smooth), continue_moments=True).on_load_checkpoint(state)
    switch = trainer(continue_moments=True)
    switch.on_load_checkpoint(state)
    source["cutoff"] += 0.2
    with pytest.raises(ValueError, match="cutoff"):
        switch.on_load_checkpoint(state)
    source["cutoff"] = cfg.model.cutoff
    switch.on_save_checkpoint(state)
    trainer().on_load_checkpoint(state)
    assert all(state["model_config"][k] == v for k, v in terms.items())
    assert state["global_step"] == 231 and state["optimizer_states"][0]["state"][0]["step"] == 231
    with pytest.raises(ValueError, match="moment"):
        switch.on_load_checkpoint(state)
    state["model_config"]["moment_l3"] = 0.0
    with pytest.raises(ValueError, match="moment_l3"):
        trainer().on_load_checkpoint(state)


def test_normalized_fte_resume_requires_explicit_migration(tmp_path):
    import torch

    from alphanet.cli import main

    path = tmp_path / "config.json"
    path.write_text("{}")
    result = CliRunner().invoke(main, [str(path), "--continue-fte"])
    assert result.exit_code == 2 and "--resume" in result.output
    pytest.importorskip("pytorch_lightning")
    from alphanet.mul_trainer import Trainer

    target = All_Config(model=dict(normalized_fte=True))
    model = torch.nn.Linear(1, 1)
    resume = Trainer(target, model, [], [], [])
    convert = Trainer(target, model, [], [], [], continue_fte=True)
    source = target.model.model_dump(mode="json", exclude={"normalized_fte"})
    state = {
        "model_config": source,
        "optimizer_states": [{"state": {0: {"step": 123}}}],
        "global_step": 123,
    }
    with pytest.raises(ValueError, match="optimizer"):
        convert.on_load_checkpoint({"model_config": source})
    with pytest.raises(ValueError, match="normalized_fte"):
        resume.on_load_checkpoint(state)
    convert.on_load_checkpoint(state)
    assert "normalized_fte" not in source
    convert.on_save_checkpoint(state)
    assert state["model_config"]["normalized_fte"]
    assert state["global_step"] == state["optimizer_states"][0]["state"][0]["step"] == 123
    resume.on_load_checkpoint(state)
    with pytest.raises(ValueError, match="normalized_fte"):
        convert.on_load_checkpoint(state)


def test_settings_validate_defaults():
    assert all(issubclass(cls, StrictConfig) for cls in (AlphaConfig, DataConfig, TrainConfig))

    class InvalidDefaults(StrictConfig):
        value: float = float("nan")

    with pytest.raises(ValueError, match="value"):
        InvalidDefaults()


def test_config_is_explicit(monkeypatch):
    monkeypatch.setenv("ROOT", "/other")
    monkeypatch.setenv("SMOOTH_CUTOFF", "True")
    for name in ("EPS", "HEAD", "A", "B", "MOMENT_L4"):
        monkeypatch.setenv(name, "99")
    cfg = All_Config()
    assert cfg.data.root == "dataset/"
    assert not cfg.model.smooth_cutoff
    assert (cfg.model.eps, cfg.model.head, cfg.model.a, cfg.model.b, cfg.model.moment_l4) == (
        1e-10,
        16,
        1,
        1,
        0,
    )
    with pytest.raises(ValueError, match="smooth_cutof"):
        All_Config(model=dict(smooth_cutof=True))
    with pytest.raises(ValueError, match="eval_steps"):
        All_Config(train=dict(eval_steps=0))


def test_cached_missing_force_labels(tmp_path):
    import joblib

    raw = tmp_path / "demo" / "raw"
    raw.mkdir(parents=True)
    item = dict(E=[1.0], cell=[np.eye(3) * 8], z=[[1]], R=[np.zeros((1, 3))], natoms=[1])
    joblib.dump(item, raw / "example.pkl")
    ds = CustomPickleDataset(tmp_path, "demo", config=All_Config())
    assert len(ds) == 1
    with pytest.raises(ValueError, match="Missing force"):
        CustomPickleDataset(tmp_path, "demo", config=All_Config(model=dict(compute_forces=True)))


def test_metrics_and_plateau_follow_validation(monkeypatch):
    from types import SimpleNamespace

    import torch

    pytest.importorskip("pytorch_lightning")
    from alphanet.mul_trainer import Trainer

    cfg = All_Config(
        model=dict(compute_forces=True),
        train=dict(
            energy_loss="mse",
            energy_metric="mae",
            energy_per_atom=True,
            force_loss="mae",
            force_metric="mse",
            force_coef=2.0,
            scheduler="reducelronplateau",
            eval_steps=3,
        ),
    )
    t = Trainer(cfg, torch.nn.Linear(1, 1), [0], [1], [])
    state = {}
    t.on_save_checkpoint(state)
    t.on_load_checkpoint(state)
    state["model_config"]["smooth_cutoff"] = True
    with pytest.raises(ValueError, match="smooth_cutoff"):
        t.on_load_checkpoint(state)
    sched = t.configure_optimizers()["lr_scheduler"]
    assert sched["frequency"] == 3 and sched["monitor"] == "val_loss"
    scheduler = sched["scheduler"]
    monkeypatch.setattr(t, "lr_schedulers", lambda: scheduler)
    trainer = SimpleNamespace(current_epoch=1, callback_metrics={"val_loss": 1.25})
    monkeypatch.setattr(t, "_trainer", trainer)
    t.on_train_epoch_end()
    assert scheduler.last_epoch == 0
    trainer.current_epoch = 2
    t.on_train_epoch_end()
    assert scheduler.last_epoch == 1
    t.lr_scheduler_step(scheduler, 1.25)
    assert scheduler.last_epoch == 1
    batch = SimpleNamespace(
        num_graphs=2,
        y=torch.tensor([1.0, 1.0]),
        natoms=torch.tensor([1, 3]),
        force=torch.zeros(4, 3),
    )
    logged = {}

    def collect(key, value, **opts):
        logged[key] = (value.item(), opts["batch_size"])

    monkeypatch.setattr(t, "log", collect)
    monkeypatch.setattr(t, "log_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        t, "forward", lambda *args: (torch.tensor([2.0, 7.0]), torch.full((4, 3), 2.0), None)
    )
    assert t.validation_step(batch, 0).item() == pytest.approx(2.5 + 2 * 2)
    assert logged["val_energy_mae"] == pytest.approx((1.5, 2))
    assert logged["val_force_mse"] == pytest.approx((4.0, 12))
