"""Training, resume and fine-tuning with PyTorch Lightning."""

from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from torch_geometric.loader import DataLoader

from alphanet.checkpoints import load_model
from alphanet.data import get_pic_datasets
from alphanet.models.model import AlphaNetWrapper
from alphanet.models.moment import has_moments
from alphanet.mul_trainer import Trainer


def training_statistics(train_dataset):
    """Estimate force scale and site energy using only the selected training rows."""
    count = atoms = 0
    energy = first = second = 0.0
    for batch in DataLoader(train_dataset, batch_size=128):
        atoms += int(batch.natoms.sum())
        energy += batch.y.double().sum().item()
        if getattr(batch, "force", None) is not None:
            f = batch.force.double()
            count += f.numel()
            first += f.sum().item()
            second += f.square().sum().item()
    if not atoms:
        raise ValueError("The training split is empty")
    variance = (second - first**2 / count) / (count - 1) if count > 1 else 0.0
    return (variance**0.5 if variance > 0 else 1.0), energy / atoms


def run_training(config1, runtime_config):
    """Train with fresh optimizer state, or resume a full Lightning checkpoint.

    Fine-tuning starts from weights only. Validation needs autograd for the
    derivatives of energy even when no parameter gradients will be updated.
    """
    cfg = config1
    run = runtime_config
    num_devices, nodes = run["num_devices"], run["num_nodes"]
    if run["resume"] and (run.get("finetune_path") or not run.get("ckpt_path")):
        raise ValueError("Resume needs --ckpt_path and cannot be combined with --finetune")
    continue_phase = run.get("continue_phase", False)
    continue_moments = run.get("continue_moments", False)
    continue_fte = run.get("continue_fte", False)
    if continue_fte and (not run["resume"] or not cfg.model.normalized_fte):
        raise ValueError("--continue-fte requires resume and normalized_fte=true")
    if continue_moments and (not run["resume"] or not has_moments(cfg.model)):
        raise ValueError("--continue-moments requires resume and a nonzero moment coefficient")
    if continue_phase and (
        not run["resume"] or not cfg.model.phase_width or not cfg.model.smooth_cutoff
    ):
        raise ValueError(
            "--continue-phase requires resume, smooth_cutoff=true and a positive phase_width"
        )
    for name, enabled in (("force", cfg.model.compute_forces), ("stress", cfg.model.compute_stress)):
        if getattr(cfg.train, f"{name}_coef") and not enabled:
            raise ValueError(f"Enable {name} computation before giving it a nonzero loss coefficient")
    if not any([cfg.train.energy_coef, cfg.train.force_coef, cfg.train.stress_coef]):
        raise ValueError("At least one loss coefficient must be positive")
    pl.seed_everything(cfg.seed, workers=True)
    train, valid, test = get_pic_datasets(cfg.data.root, cfg.dataset_name, cfg)
    if not len(train):
        raise ValueError("The training split is empty")
    if run.get("finetune_path"):
        model, _ = load_model(run["finetune_path"], cfg.model)
        model.train()
    else:
        cfg.model.a, cfg.model.b = training_statistics(train)
        model = AlphaNetWrapper(cfg.model)
        model.to(dtype=torch.float64 if cfg.dtype == "64" else torch.float32)
    out = Path(cfg.train.save_dir or "checkpoints")
    checkpoint = ModelCheckpoint(
        dirpath=out,
        filename="{epoch:04d}-{step:08d}",
        every_n_epochs=1,
        save_top_k=-1,
        save_last=True,
        save_on_train_epoch_end=True,
    )
    use_cuda = cfg.train.device != "cpu" and num_devices > 0 and torch.cuda.is_available()
    devices = num_devices if use_cuda else 1
    trainer = pl.Trainer(
        devices=devices,
        num_nodes=nodes,
        accelerator="gpu" if use_cuda else "cpu",
        strategy="ddp_find_unused_parameters_true" if devices * nodes > 1 else "auto",
        max_epochs=cfg.train.epochs,
        callbacks=[checkpoint],
        enable_checkpointing=True,
        gradient_clip_val=0.1,
        default_root_dir=cfg.train.log_dir or out,
        accumulate_grad_batches=cfg.train.accumulation_steps,
        enable_progress_bar=not cfg.train.disable_tqdm,
        check_val_every_n_epoch=cfg.train.eval_steps,
        limit_val_batches=1.0 if len(valid) else 0,
        inference_mode=False,
    )
    module = Trainer(
        cfg,
        model,
        train,
        valid,
        test,
        continue_phase=continue_phase,
        continue_moments=continue_moments,
        continue_fte=continue_fte,
    )
    trainer.fit(module, ckpt_path=run["ckpt_path"] if run["resume"] else None)
