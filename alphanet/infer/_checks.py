"""Validate numerical results before ASE caches or ML-IAP consumes a step."""

import math

import numpy as np


def finite_results(**values):
    """Reject a partial step, without allocating a boolean array the size of the graph."""
    for name, value in values.items():
        a = np.asarray(value)
        if a.size and not (np.isfinite(a.min()) and np.isfinite(a.max())):
            raise FloatingPointError(
                f"Non-finite {name} from AlphaNet. Check close contacts, cell and precision."
            )
    return values


def checked_total(energy, sites, pairs):
    """Reduce device checks into the existing scalar energy transfer."""
    import torch

    total = energy.detach()
    valid = torch.isfinite(total)
    for x in (sites, pairs):
        if x.numel():
            low, high = torch.aminmax(x.detach())
            valid = valid & torch.isfinite(low) & torch.isfinite(high)
    result = torch.where(valid, total, torch.full_like(total, float("nan"))).item()
    if not math.isfinite(result):
        raise FloatingPointError(
            "Non-finite ML-IAP energy or force. Check close contacts, cell and precision."
        )
    return result
