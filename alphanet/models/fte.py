"""Smooth, rotation-invariant normalization inside the feature interaction.

The PyTorch, folded inference and JAX implementations use the same contractions.
All reductions stay on one site. Neither edges nor atoms share normalization.
"""

import math


def _factor(mean_square, inv_sqrt_h, xp):
    # Fourth root keeps the radial response strictly increasing. hypot
    # evaluates the inner square root without forming q**2 explicitly.
    t = mean_square * inv_sqrt_h
    return 1.0 / xp.sqrt(xp.hypot(xp.ones_like(t), t))


def scalar_channels(x, inv_sqrt_h, xp):
    """Use a separate invariant scale for each scalar or gate bank."""
    return x * _factor((x * x).mean(axis=-1, keepdims=True), inv_sqrt_h, xp)


def vector_message(v, inv_sqrt_h, xp):
    """Normalize after summing the full neighborhood, before the residual add."""
    q = (v * v).mean(axis=(1, 2), keepdims=True)
    return v * _factor(q, inv_sqrt_h, xp)


def projection_pair(a, b, inv_sqrt_h, xp):
    """Use one scale per site across both banks of projected three-vectors."""
    q = (a * a + b * b).mean(axis=(1, 2), keepdims=True) * 0.5
    factor = _factor(q, inv_sqrt_h, xp)
    return a * factor, b * factor


def interaction(scalar_sum, gate, a, b, inv_sqrt_h, xp):
    """Normalize scalar coefficients and vector gates before coupling them."""
    scalar = scalar_channels(scalar_sum * (1.0 / math.sqrt(2.0)), inv_sqrt_h, xp)
    gate = scalar_channels(gate, inv_sqrt_h, xp)
    dot = (a * b).sum(axis=1) * (inv_sqrt_h / math.sqrt(2.0))
    return scalar + dot, b * gate[:, None, :]
