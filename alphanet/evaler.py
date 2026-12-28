"""Evaluate all requested quantities in one pass over each split."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from alphanet.checkpoints import load_model

UNITS = {"energy": "eV/atom", "force": "eV/Å", "stress": "eV/Å³"}


class _Parity:
    """All finite components contribute to metrics. Bound only the plot size."""

    def __init__(self, limit=50000):
        self.count = self.excluded = 0
        self.absolute = self.squared = 0.0
        self.limit = limit
        self.points = np.empty((0, 3))
        self.rng = np.random.default_rng(42)

    def add(self, target, prediction):
        x, y = (a.detach().cpu().double().numpy().reshape(-1) for a in (target, prediction))
        if x.shape != y.shape:
            raise ValueError(f"Target and prediction shapes differ {x.shape} vs {y.shape}")
        keep = np.isfinite(x) & np.isfinite(y)
        self.excluded += int((~keep).sum())
        x, y = x[keep], y[keep]
        delta = y - x
        self.count += len(delta)
        self.absolute += np.abs(delta).sum()
        self.squared += np.square(delta).sum()
        # Retain a uniform sample by assigning independent random priorities.
        sample = np.column_stack((self.rng.random(len(x)), x, y))
        if len(self.points) == self.limit:
            sample = sample[sample[:, 0] < self.points[:, 0].max()]
            if not len(sample):
                return
        self.points = np.concatenate((self.points, sample))
        if len(self.points) > self.limit:
            self.points = self.points[np.argpartition(self.points[:, 0], self.limit)[: self.limit]]

    def summary(self):
        return dict(
            count=self.count,
            excluded=self.excluded,
            mae=float(self.absolute / self.count) if self.count else None,
            rmse=float(np.sqrt(self.squared / self.count)) if self.count else None,
        )


class Evaluator:
    def __init__(self, model_path, config, device="cpu"):
        self.device = torch.device(device)
        self.config = config
        self.load_model(model_path)

    def load_model(self, model_path):
        self.model, _ = load_model(model_path, self.config, device=self.device)

    def evaluate(self, loaders, plots_dir=".", disable=False, quantities=None):
        path = Path(plots_dir or ".")
        path.mkdir(parents=True, exist_ok=True)
        if quantities is None:
            quantities = ["energy"]
            if self.config.compute_forces:
                quantities.append("force")
            if self.config.compute_stress:
                quantities.append("stress")
        need_f, need_s = "force" in quantities, "stress" in quantities
        results = {}
        for split, batches in loaders.items():
            stats = {key: _Parity() for key in quantities}
            for batch in tqdm(batches, desc=split, disable=disable):
                batch = batch.to(self.device)
                with torch.set_grad_enabled(need_f or need_s):
                    energy, force, stress = self.model(
                        batch.pos,
                        batch.z,
                        batch.batch,
                        batch.natoms,
                        batch.cell,
                        compute_forces=need_f,
                        compute_stress=need_s,
                    )
                if "energy" in stats:
                    n = batch.natoms.reshape(-1)
                    stats["energy"].add(batch.y.reshape(-1) / n, energy.reshape(-1) / n)
                if need_f:
                    stats["force"].add(batch.force, force)
                if need_s:
                    voigt = stress.reshape(-1, 3, 3)[:, [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                    stats["stress"].add(batch.stress, voigt)
            results[split] = stats
        metrics = {
            split: {key: dict(unit=UNITS[key], **values.summary()) for key, values in stats.items()}
            for split, stats in results.items()
        }
        (path / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        for key in quantities:
            self._plot(key, results, path)
        return metrics

    @staticmethod
    def _plot(key, results, path):
        fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
        for split, stats in results.items():
            series = stats[key]
            if not series.count:
                continue
            _, x, y = series.points.T
            info = series.summary()
            label = f"{split}  MAE {info['mae']:.4g}  RMSE {info['rmse']:.4g}"
            ax.scatter(x, y, label=label, alpha=0.5, s=8, linewidths=0)
        if not ax.has_data():
            plt.close(fig)
            raise ValueError(f"No finite {key} labels or predictions in any split")
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color="#334155", linestyle="--", linewidth=1)
        ax.legend()
        ax.set(
            title=f"{key.title()} parity",
            xlabel=f"Reference ({UNITS[key]})",
            ylabel=f"Prediction ({UNITS[key]})",
            xlim=(lo, hi),
            ylim=(lo, hi),
            aspect="equal",
        )
        fig.savefig(path / f"{key}_parity_plot_combined.png", dpi=200)
        plt.close(fig)

    def plot_energy_parity(self, train_loader, val_loader, test_loader, plots_dir=None, disable=False):
        loaders = dict(train=train_loader, valid=val_loader, test=test_loader)
        return self.evaluate(loaders, plots_dir, disable, ["energy"])

    def plot_force_parity(self, train_loader, val_loader, test_loader, plots_dir=None, disable=False):
        loaders = dict(train=train_loader, valid=val_loader, test=test_loader)
        return self.evaluate(loaders, plots_dir, disable, ["force"])
