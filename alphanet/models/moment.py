"""Optional conservative energies of traceless neighbor moments."""

import math

import torch

from alphanet.models.phase import flat_step


def has_moments(model):
    """Legacy checkpoints have no angular shell terms."""
    return bool(
        getattr(model, "moment_strength", 0.0)
        or getattr(model, "moment_l3", 0.0)
        or getattr(model, "moment_l4", 0.0)
    )


def _solid_harmonics(x, y, z, square, third, fourth):
    """Real solid harmonics in m=0,1c,1s,... order.

    The dot product of two rows of degree l is (r r')**l P_l(cos theta).
    Cartesian polynomials avoid both a polar axis and an angular branch cut.
    """
    zz = z * z
    c2 = x * x - y * y
    s2 = 2 * x * y
    c3 = c2 * x - s2 * y
    s3 = s2 * x + c2 * y
    if third:
        a = math.sqrt(3 / 8) * (5 * zz - square)
        b = math.sqrt(15 / 4) * z
        c = math.sqrt(5 / 8)
        yield (z * (5 * zz - 3 * square) * 0.5, a * x, a * y, b * c2, b * s2, c * c3, c * s3)
    if fourth:
        a = math.sqrt(5 / 8) * z * (7 * zz - 3 * square)
        b = math.sqrt(5 / 16) * (7 * zz - square)
        c = math.sqrt(35 / 8) * z
        d = math.sqrt(35 / 64)
        yield (
            ((35 * zz - 30 * square) * zz + 3 * square * square) / 8,
            a * x,
            a * y,
            b * c2,
            b * s2,
            c * c3,
            c * s3,
            d * (c2 * c2 - s2 * s2),
            d * (2 * c2 * s2),
        )


def moment_energy(vectors, distance, cutoff, strength, xp, reduce, mask=None, *, l3=0.0, l4=0.0):
    """Sum 1/2 times each coefficient times the squared STF tensor norm.

    For order l, divide the weighted symmetric trace-free moment by
    cutoff**(l-1) and the regularized total weight. The result has units
    of length. All active orders share a single scatter. The default
    coefficients are zero and the caller skips this entire path.
    """
    x, y, z = vectors[:, 0], vectors[:, 1], vectors[:, 2]
    square = x * x + y * y + z * z
    taper = flat_step((cutoff - distance) / (0.01 * cutoff), xp)
    w = (1.0 - square / (cutoff * cutoff)) ** 3 * taper
    if mask is not None:
        w = w * mask.reshape(-1)
    components = []
    terms = []
    if strength:
        # Store each symmetric off-diagonal once with a factor of sqrt(2).
        third = square / 3.0
        root = math.sqrt(2.0)
        components.extend(
            (x * x - third, y * y - third, z * z - third, root * x * y, root * y * z, root * z * x)
        )
        terms.append((6, cutoff, strength))
    if l3 or l4:
        for group in _solid_harmonics(x, y, z, square, l3, l4):
            components.extend(group)
        # Normalized harmonics -> squared Frobenius norm of an STF tensor.
        # l!/(2l-1)!! equals 2/5 for l=3 and 8/35 for l=4.
        if l3:
            terms.append((7, cutoff**2, l3 * (2 / 5)))
        if l4:
            terms.append((9, cutoff**3, l4 * (8 / 35)))
    if not components:
        return reduce((w * 0.0)[:, None])[:, 0]
    values = xp.stack(components, axis=1)
    total = reduce(xp.concatenate((w[:, None], w[:, None] * values), axis=1))
    denom = 0.05 + total[:, :1]
    start = 1
    energy = 0.0
    for channels, scale, coefficient in terms:
        q = total[:, start : start + channels] / (scale * denom)
        energy = energy + (coefficient * 0.5) * (q * q).sum(axis=1)
        start += channels
    return energy


def torch_moment(model, vectors, distance, receivers, count, mask=None):
    """Sum the directed edges of each receiver, including periodic images."""

    def reduce(fields):
        return fields.new_zeros((count, fields.shape[1])).index_add(0, receivers, fields)

    return moment_energy(
        vectors,
        distance,
        model.cutoff,
        getattr(model, "moment_strength", 0.0),
        torch,
        reduce,
        mask,
        l3=getattr(model, "moment_l3", 0.0),
        l4=getattr(model, "moment_l4", 0.0),
    )
