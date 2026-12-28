"""Lightning module for energy, force and stress supervision."""

import pytorch_lightning as pl
import torch
from torch.optim import Adam, AdamW, RAdam
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, StepLR
from torch_geometric.loader import DataLoader

from alphanet.checkpoints import check_model_settings
from alphanet.models.moment import has_moments


def reshape_stress_tensor(stress_tensor):
    """Map an ASE six-vector per image to stacked symmetric 3x3 matrices."""
    index = [0, 5, 4, 5, 1, 3, 4, 3, 2]
    return stress_tensor.reshape(-1, 6)[:, index].reshape(-1, 3)


def expand_stress_components(stress_6):
    return reshape_stress_tensor(stress_6).reshape(9)


def _loss(name):
    if name.lower() == "mae":
        return torch.nn.L1Loss()
    if name.lower() == "mse":
        return torch.nn.MSELoss()
    raise ValueError(f"Unknown loss {name!r}, choose mae or mse")


class Trainer(pl.LightningModule):
    def __init__(
        self,
        config,
        model,
        train_dataset,
        valid_dataset,
        test_dataset,
        *,
        continue_phase=False,
        continue_moments=False,
        continue_fte=False,
    ):
        super().__init__()
        self.config = config
        self.continue_phase = continue_phase
        self.continue_moments = continue_moments
        self.continue_fte = continue_fte
        self.model = model
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.test_dataset = test_dataset
        self.target = config.data.target
        self.energy_loss = _loss(config.energy_loss)
        self.energy_metric = _loss(config.energy_metric)
        if config.compute_forces:
            self.force_loss = _loss(config.force_loss)
            self.force_metric = _loss(config.force_metric)
        if config.compute_stress:
            self.stress_loss = _loss(config.stress_loss)
            self.stress_metric = _loss(config.stress_metric)

    def on_load_checkpoint(self, checkpoint):
        cfg = self.config.model
        if self.continue_phase or self.continue_moments or self.continue_fte:
            if not checkpoint.get("model_config") or not checkpoint.get("optimizer_states"):
                raise ValueError(
                    "Continuation needs a full checkpoint with model_config and optimizer state"
                )
        if self.continue_fte:
            if not cfg.normalized_fte:
                raise ValueError("--continue-fte requires normalized_fte=true")
            cfg = cfg.model_copy(update={"normalized_fte": False})
        elif cfg.normalized_fte and not checkpoint.get("model_config"):
            raise ValueError("Resuming with normalized_fte requires an embedded model_config")
        if self.continue_moments:
            if not has_moments(cfg):
                raise ValueError("--continue-moments requires a nonzero target moment coefficient")
            # Compare against a source with all moments disabled. The regular
            # settings check rejects a second conversion or a coefficient change.
            cfg = cfg.model_copy(update={"moment_strength": 0.0, "moment_l3": 0.0, "moment_l4": 0.0})
        elif has_moments(cfg) and not checkpoint.get("model_config"):
            raise ValueError("Resuming with moments requires an embedded model_config")
        if self.continue_phase:
            if not cfg.phase_width or not cfg.smooth_cutoff:
                raise ValueError(
                    "Set smooth_cutoff=true and a positive phase_width for --continue-phase"
                )
            # A raw scalar model can enter either continuation. A C²
            # checkpoint can enter C∞ at its existing width. All remaining
            # settings, weights and optimizer state must still match.
            old_width = checkpoint["model_config"].get("phase_width", 0.0)
            source_width = cfg.phase_width if cfg.cinf and old_width else 0.0
            cfg = cfg.model_copy(update={"phase_width": source_width, "cinf": False})
        if "model_config" in checkpoint:
            check_model_settings(checkpoint["model_config"], cfg)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["model_config"] = self.config.model.model_dump(mode="json")

    def forward(self, batch, prefix="infer"):
        return self.model(batch.pos, batch.z, batch.batch, batch.natoms, batch.cell, prefix)

    def _step(self, batch, stage):
        training = stage == "train"
        cfg = self.config
        with torch.set_grad_enabled(training or cfg.compute_forces or cfg.compute_stress):
            energy, forces, stress = self(batch, "train" if training else "infer")
            energy, labels = energy.reshape(-1), batch.y.reshape(-1)
            if cfg.train.energy_per_atom:
                sizes = batch.natoms.reshape(-1)
                energy, labels = energy / sizes, labels / sizes
            supervised = {"energy": (energy, labels)}
            if cfg.compute_forces:
                supervised["force"] = (forces, batch.force)
            if cfg.compute_stress:
                supervised["stress"] = (stress, reshape_stress_tensor(batch.stress))
            terms = {
                name: getattr(self, f"{name}_loss")(predicted, actual)
                for name, (predicted, actual) in supervised.items()
            }
            loss = sum(getattr(cfg.train, f"{name}_coef") * value for name, value in terms.items())

        # Aggregate each unweighted metric over its actual components. A batch
        # of larger structures contributes more force components, for example.
        for name, (predicted, actual) in supervised.items():
            method = getattr(cfg.train, f"{name}_metric").lower()
            if method == getattr(cfg.train, f"{name}_loss").lower():
                metric = terms[name].detach()
            else:
                metric = getattr(self, f"{name}_metric")(predicted.detach(), actual)
            self.log(
                f"{stage}_{name}_{method}",
                metric,
                batch_size=actual.numel(),
                on_step=False,
                on_epoch=True,
                sync_dist=True,
            )

        values = {f"{stage}_{name}_loss": value for name, value in terms.items()}
        values[f"{stage}_loss"] = loss
        self.log_dict(
            values,
            batch_size=batch.num_graphs,
            prog_bar=True,
            on_step=training,
            on_epoch=True,
            sync_dist=not training,
        )
        return loss if training else loss.detach()

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        return self._step(batch, "test")

    def on_train_epoch_end(self):
        # Lightning normally advances plateau schedules after checkpoint callbacks.
        # Apply this validation result before the epoch checkpoint so a resumed
        # run has exactly the same optimizer LR and patience counter.
        cfg = self.config.train
        if cfg.scheduler.lower() != "reducelronplateau" or (self.current_epoch + 1) % cfg.eval_steps:
            return
        self.lr_schedulers().step(self.trainer.callback_metrics["val_loss"])

    def lr_scheduler_step(self, scheduler, metric):
        # Lightning still handles scheduler state, device placement and resume.
        if not isinstance(scheduler, ReduceLROnPlateau):
            super().lr_scheduler_step(scheduler, metric)

    def configure_optimizers(self):
        cfg = self.config.train
        optimizers = {"adam": Adam, "adamw": AdamW, "radam": RAdam}
        name = cfg.optimizer.lower()
        if name not in optimizers:
            raise ValueError(f"Unknown optimizer {name!r}")
        opt = optimizers[name](self.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        schedule = cfg.scheduler.lower()
        if schedule == "steplr":
            scheduler = StepLR(opt, step_size=cfg.lr_decay_step_size, gamma=cfg.lr_decay_factor)
        elif schedule == "cosineannealinglr":
            scheduler = CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-8)
        elif schedule == "reducelronplateau":
            if not len(self.valid_dataset):
                raise ValueError("ReduceLROnPlateau requires a validation split")
            scheduler = ReduceLROnPlateau(
                opt, factor=cfg.lr_decay_factor, patience=cfg.lr_decay_step_size
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val_loss",
                    "frequency": cfg.eval_steps,
                },
            }
        elif schedule == "none":
            return opt
        else:
            raise ValueError(f"Unknown scheduler {cfg.scheduler!r}")
        return [opt], [scheduler]

    def train_dataloader(self):
        cfg = self.config.train
        return DataLoader(
            self.train_dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers
        )

    def val_dataloader(self):
        cfg = self.config.train
        return DataLoader(self.valid_dataset, batch_size=cfg.vt_batch_size, num_workers=cfg.num_workers)

    def test_dataloader(self):
        cfg = self.config.train
        return DataLoader(self.test_dataset, batch_size=cfg.vt_batch_size, num_workers=cfg.num_workers)
