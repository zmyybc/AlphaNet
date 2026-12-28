"""Differentiable JAX evaluation of the current AlphaNet PyTorch state layout.

Parameter names follow the training module so checkpoints need no translation
tables, random initializers, or lossy conversion. This implements sum readout
for a scalar site energy. Gradients with respect to geometry are taken by JAX.
"""

import math

import jax
import jax.numpy as jnp

from alphanet.models.fte import interaction, projection_pair, scalar_channels, vector_message
from alphanet.models.moment import has_moments, moment_energy
from alphanet.models.phase import continued_phase, envelope, smooth_floor, weight_sum
from alphanet.models.zbl_jax import zbl_interaction


def _linear(p, name, x):
    return x @ p[name + ".weight"].T + p.get(name + ".bias", 0)


def _mlp(p, name, x):
    return _linear(p, name + ".2", jax.nn.silu(_linear(p, name + ".0", x)))


def _norm(x, p=None, name="", eps=1e-5):
    centered = x - x.mean(axis=-1, keepdims=True)
    y = centered * jax.lax.rsqrt((centered**2).mean(axis=-1, keepdims=True) + eps)
    if p is not None:
        y = y * p[name + ".weight"] + p[name + ".bias"]
    return y


def _phase(p, name, x, gate, cfg):
    """Real/imaginary contractions, followed by the configured phase map."""
    width = cfg.hidden_channels_chi // cfg.head
    qr, qi = jnp.split(_linear(p, name + "scale", x), 2, axis=-1)
    scale = math.sqrt(cfg.hidden_channels // cfg.head)
    kr = p[name + "kernel_real"].reshape(-1, cfg.chi2) / scale
    ki = p[name + "kernel_imag"].reshape(-1, cfg.chi2) / scale
    real = qr @ kr[width:] - qi @ ki[width:] + kr[:width].sum(0)
    imag = qr @ ki[width:] + qi @ kr[width:] + ki[:width].sum(0)
    a = jax.nn.silu(_mlp(p, name + "diagonal", gate))
    matrix = p[name + "dia.weight"]
    u = matrix @ p[name + "diachi1"]
    v = matrix.sum(1) + p[name + "dia.bias"]

    def project(value):
        y = (value * a).sum(-1, keepdims=True) * u + value.sum(-1, keepdims=True) * v
        return _linear(p, name + "fc_mps", y)

    fr, fi = project(real), project(imag)
    if cfg.smooth_angle:
        inv = jax.lax.rsqrt(fr * fr + fi * fi + 1e-12)
        return jnp.concatenate((fr * inv, fi * inv), axis=-1)
    if getattr(cfg, "phase_width", 0.0):
        return continued_phase(fi, fr, cfg.phase_width, jnp, getattr(cfg, "cinf", False))
    return jnp.arctan2(fi, fr)


def energy(p, graph, cfg, *, transport=None):
    """Total energy on directed edges.

    For harmonic Bloch response, transport shifts the three phase samples
    of each sender to its periodic image. The ordinary path is unchanged.
    """
    z, vecs, dist = graph.z, graph.edge_vec, graph.edge_attr
    j, i = graph.edge_index
    n, h = z.shape[0], cfg.hidden_channels
    normalized = getattr(cfg, "normalized_fte", False)

    def source(x):
        gathered = x[j]
        return gathered if transport is None else transport(gathered)

    def reduce(x):
        return jax.ops.segment_sum(x, i, num_segments=n)

    z_emb = _norm(p["z_emb.weight"][z])
    r = dist[:, None]
    radial = (2.0 / cfg.cutoff) * (jnp.sin(p["radial_emb.bessel_weights"] * r / cfg.cutoff) / r)
    width = getattr(cfg, "phase_width", 0.0)
    bounds = envelope(r, cfg.cutoff, width, jnp, getattr(cfg, "cinf", False))
    features = bounds * _mlp(p, "radial_lin", radial)
    s = z_emb + reduce(features * _norm(p["neighbor_emb.embedding.weight"][z])[j])
    direction = vecs / (r + 1e-9)
    weight = bounds if cfg.smooth_cutoff else jnp.ones_like(bounds)
    mean = reduce(vecs * weight) / weight_sum(
        reduce(weight), 1e-9, width, jnp, getattr(cfg, "cinf", False)
    )
    cross = jnp.cross(vecs, mean[i])
    frame = jnp.stack((direction, cross, jnp.cross(direction, cross)), axis=-1)
    sender = jax.nn.silu(_norm(_linear(p, "S_vector.lin1.0", s)))
    vectors = reduce(direction[:, :, None] * features[:, None, :] * source(sender)[:, None, :])

    def descriptor(endpoint):
        projected = jnp.einsum("edf,edh->ehf", frame, endpoint)
        projected = projected.at[:, :, 1].set(projected[:, :, 1] ** 2)
        return (_mlp(p, "lin", projected).squeeze(-1) + projected[:, :, 0]) / math.sqrt(h)

    edge = jnp.concatenate(
        (descriptor(vectors[i]) * bounds, descriptor(source(vectors)) * bounds, features, radial),
        axis=-1,
    )
    vec = jnp.zeros((n, 3, h), dtype=s.dtype)
    qr, qi = jnp.split(z_emb @ p["kernel1"], 2, axis=-1)
    rotation = None
    for k in range(cfg.num_layers):
        name = f"message_layers.{k}."
        x = s
        if rotation is not None:
            xr, xi = jnp.split(x, 2, axis=-1)
            rc, rs = rotation
            x = jnp.concatenate((xr * rc - xi * rs, xr * rs + xi * rc), axis=-1)
        xh = _mlp(p, name + "x_proj", _norm(x, p, name + "x_layernorm"))
        gate = _linear(p, name + "rbf_proj", radial) * _mlp(p, name + "dir_proj", edge)
        x, v, d = jnp.split(source(xh) * gate, 3, axis=-1)
        phase = _phase(p, name, x, gate, cfg)
        agg = reduce(jnp.concatenate((phase, x), axis=-1) * weight)
        message = source(vec) * (v / math.sqrt(3))[:, None, :] + d[:, None, :] * direction[:, :, None]
        update = reduce(message * weight[:, :, None] / math.sqrt(h))
        if normalized:
            update = vector_message(update, 1.0 / math.sqrt(h), jnp)
        vec = vec + update
        if cfg.has_norm_before_flag:
            eps = 1.0 / agg.shape[-1] if normalized else 1e-5
            agg = _norm(agg, p, name + "dx_layer_norm", eps)
        angle, delta = agg[:, :-h], agg[:, -h:]
        if normalized and not cfg.has_norm_before_flag:
            delta = scalar_channels(delta, 1.0 / math.sqrt(h), jnp)
        if cfg.has_norm_after_flag:
            eps = 1.0 / angle.shape[-1] if normalized else 1e-5
            angle = _norm(angle, p, name + "dx_layer_norm", eps)
        angle = _linear(p, name + "scale2.0", angle)
        rotation = (jnp.cos(angle), jnp.sin(angle))
        s = s + delta

        real, imag = (
            jnp.einsum("bi,ikl->bkl", s, p[key][k]) for key in ("kernels_real", "kernels_imag")
        )
        nr = jnp.einsum("bkl,bl->bk", real, qr) - jnp.einsum("bkl,bl->bk", imag, qi)
        ni = jnp.einsum("bkl,bl->bk", real, qi) + jnp.einsum("bkl,bl->bk", imag, qr)
        square = nr**2 + ni**2
        norm = (
            jnp.sqrt(smooth_floor(square, 1e-18, jnp, getattr(cfg, "cinf", False)) if width else square)
            + 1e-9
        )
        qr, qi = nr / norm, ni / norm
        name = f"FTEs.{k}."
        v1, v2 = jnp.split(_linear(p, name + "vec_proj", vec), 2, axis=-1)
        if normalized:
            v1, v2 = projection_pair(v1, v2, 1.0 / math.sqrt(h), jnp)
        scalar = jnp.concatenate((s, (v1**2).sum(1)), axis=-1)
        dx, dy, dv = jnp.split(_mlp(p, name + "xvec_proj", scalar), 3, axis=-1)
        if normalized:
            ds, dvec = interaction(dx + dy, dv, v1, v2, 1.0 / math.sqrt(h), jnp)
            s = s + ds
            vec = vec + dvec
        else:
            s = s + (dx + dy + (v1 * v2).sum(1) / math.sqrt(h)) / math.sqrt(2)
            vec = vec + dv[:, None, :] * v2

    output = _linear(p, "last_layer", s)
    output += _linear(p, "last_layer_quantum", jnp.concatenate((qr, qi), -1)) / cfg.main_chi1
    total = (p["a"][z] * output[:, 0] + p["b"][z]).sum()
    if has_moments(cfg):
        total += moment_energy(
            vecs,
            dist,
            cfg.cutoff,
            cfg.moment_strength,
            jnp,
            reduce,
            l3=getattr(cfg, "moment_l3", 0.0),
            l4=getattr(cfg, "moment_l4", 0.0),
        ).sum()
    if cfg.apply_zbl:
        constants = [p["fzbl_" + key] for key in ("w", "b", "gamma", "alpha", "E2", "A0")]
        total += zbl_interaction(dist, z[i], z[j], *constants).sum() * 0.5
    return total
