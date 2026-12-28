"""Screened short-range pair repulsion with a cosine switch at 1 Å."""

import math

import torch
from torch import nn


def register_zbl_buffers(module, config):
    """Preserve the flat buffer names of published checkpoints."""

    def setting(name, default):
        value = getattr(config, f"zbl_{name}", None)
        return torch.as_tensor(default if value is None else value, dtype=torch.get_default_dtype())

    w = setting("w", [0.187, 0.3769, 0.189, 0.081, 0.003, 0.037, 0.0546, 0.0715])
    b = setting("b", [3.2, 1.1, 0.102, 0.958, 1.28, 1.14, 1.69, 5.0])
    if w.ndim != 1 or w.shape != b.shape or not torch.isfinite(w).all() or not torch.isfinite(b).all():
        raise ValueError("zbl_w and zbl_b must be finite vectors of equal length")
    if (w < 0).any() or w.sum() <= 0 or (b <= 0).any():
        raise ValueError("Expected nonnegative ZBL weights of positive sum and positive exponents")
    module.register_buffer("fzbl_w", w / (w.sum() + 1e-12))
    module.register_buffer("fzbl_b", b)
    for name, default in (
        ("gamma", 1.001),
        ("alpha", 0.6032),
        ("E2", 14.399645478425),
        ("A0", 0.529177210903),
    ):
        value = setting(name, default)
        if not torch.isfinite(value) or value <= 0:
            raise ValueError(f"zbl_{name} must be finite and positive")
        module.register_buffer(f"fzbl_{name}", value)


def pair_energy(module, dist, z_i, z_j, cutoff=1.0):
    """Compute one energy per directed edge. Count each unordered pair once at reduction."""
    zi, zj = z_i.to(dist), z_j.to(dist)
    denominator = zi.pow(module.fzbl_alpha) + zj.pow(module.fzbl_alpha)
    length = module.fzbl_gamma * 0.8854 * module.fzbl_A0 / denominator.clamp_min(1e-12)
    r = dist.clamp_min(torch.finfo(dist.dtype).eps)
    phi = torch.exp(-(r / length).unsqueeze(-1) * module.fzbl_b.to(dist)) @ module.fzbl_w.to(dist)
    switch = 0.5 * (torch.cos(math.pi * (r / cutoff).clamp(max=1)) + 1)
    value = zi * zj * module.fzbl_E2 * (phi / r) * switch
    return torch.where((dist > 0) & (dist < cutoff), value, torch.zeros_like(value))


class ZBLPotential(nn.Module):
    """Per-pair repulsion. Callers own the factor of 1/2 for a full neighbor list."""

    def __init__(self, config):
        super().__init__()
        register_zbl_buffers(self, config)
        self.r_cut = 1.0

    def forward(self, dist, z_i, z_j):
        return pair_energy(self, dist, z_i, z_j, self.r_cut)
