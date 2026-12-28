"""Scalar phase and radial maps shared by PyTorch and JAX."""

import math


def flat_step(t, xp):
    """C-infinite step, identically zero below 0 and one above 1.

    Both endpoints are flat. Use a regular argument in every inactive
    branch. Autodiff must never see a reciprocal of zero, even when its
    adjoint is zero.
    """
    inside = (t > 0.0) & (t < 1.0)
    v = xp.where(inside, t, xp.full_like(t, 0.5))
    a = xp.exp(-1.0 / v)
    b = xp.exp(-1.0 / (1.0 - v))
    exterior = xp.where(t >= 1.0, xp.ones_like(t), xp.zeros_like(t))
    return xp.where(inside, a / (a + b), exterior)


def continued_phase(imag, real, width: float, xp, cinf=False):
    """Scalar continuation on a disk and a wedge around the atan2 cut.

    The legacy quintic h joins atan2 with two derivatives. For cinf=True
    also flatten 1 - |h| on the outer half of the wedge. This leaves the
    odd polynomial at its center and exactly restores atan2 at its rim.
    The disk handles the independent singularity at the origin. Call
    only for 0 < width <= pi / 2 and xp equal to torch or jax.numpy.
    """
    radius2 = real * real + imag * imag
    # Avoid even a hidden atan2(0, 0) in autodiff.
    x = xp.where(radius2 > 2.5e-13, real, xp.ones_like(real))
    t = xp.clip((radius2 - 2.5e-13) / 7.5e-13, 0.0, 1.0)
    gate = flat_step(t, xp) if cinf else t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
    negative = x < 0
    a = xp.arctan2(imag, xp.where(negative, -x, x))
    u = xp.clip(a / width, -1.0, 1.0)
    u2 = u * u
    h = u * (1.875 + u2 * (-1.25 + 0.375 * u2))
    if cinf:
        v = xp.abs(u)
        # Factored residual avoids loss of significance near |u| = 1.
        residual = (1.0 - v) ** 3 * (1.0 + 1.125 * v + 0.375 * u2)
        # m is flat at 1/2 and grows as (0.01 / (1 - v))**2 at the rim.
        # This keeps the residual close to its cubic shape throughout the wedge.
        middle = (v > 0.5) & (v < 1.0)
        y = xp.where(middle, v, xp.full_like(v, 0.75))
        p = 1.0 / (y - 0.5)
        q = 1.0 / (1.0 - y)
        m = 1.0e-4 * xp.exp(2.0 - p) * q * q
        tail = xp.where(middle, xp.exp(-m), xp.zeros_like(v))
        h = xp.where(v > 0.5, xp.sign(u) * (1.0 - residual * tail), h)
    return gate * xp.where(negative, math.pi * h - a, a)


def smooth_floor(value, eps, xp, cinf=False):
    """Positive extension of the identity below eps for nonnegative input."""
    if cinf:
        # A flat correction at eps with derivative -1 at the origin.
        small = value < eps
        z = xp.where(small, value / eps, xp.zeros_like(value))
        delta = xp.exp((-3.0 * z) / (1.0 - z))
        return value + (eps / 3.0) * xp.where(small, delta, xp.zeros_like(delta))
    a = xp.clip(1.0 - value / eps, 0.0, 1.0)
    return value + (eps / 3.0) * a * a * a


def envelope(distance, cutoff, width, xp, cinf=False):
    """Cosine envelope with an optional flat continuation at the cutoff.

    F(b) = b exp[-c(1/b - 1)] preserves F(1) = 1. Its slope in b is
    nonnegative and bounded by 1 + c, unlike a narrow multiplicative step.
    """
    if width:
        gap = cutoff - distance
        v = xp.sin(gap * (math.pi / (2.0 * cutoff)))
        if cinf:
            b = v * v
            inside = distance < cutoff
            # Divide by sin, then square. The reciprocal of sin² overflows
            # in the third FP32 derivative at nextafter(cutoff, 0).
            safe = xp.where(inside, v, xp.ones_like(v))
            z = (0.001 * math.pi) / safe
            return xp.where(inside, b * xp.exp(-(z * z) * (1.0 - b)), xp.zeros_like(b))
        return v * v
    return 0.5 * (xp.cos(distance * math.pi / cutoff) + 1.0)


def weight_sum(value, eps, width, xp, cinf=False):
    """Keep the original floor for unmodified checkpoints."""
    return smooth_floor(value, eps, xp, cinf) if width else xp.clip(value, eps, None)
