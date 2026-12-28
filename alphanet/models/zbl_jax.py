import jax.numpy as jnp


def zbl_interaction(dist, z_i, z_j, w, b, gamma, alpha, E2, A0, r_cut=1.0):
    """Repulsion on directed edges. Use half the sum for a bidirectional graph."""
    r = jnp.maximum(dist, jnp.finfo(dist.dtype).eps)
    denominator = jnp.maximum(jnp.power(z_j, alpha) + jnp.power(z_i, alpha), 1e-12)
    length = gamma * 0.8854 * A0 / denominator
    phi = jnp.exp(-(r / length)[:, None] * b[None, :]) @ w
    switch = 0.5 * (jnp.cos(jnp.pi * jnp.minimum(r / r_cut, 1.0)) + 1.0)
    pair = z_i * z_j * E2 * (phi / r) * switch
    return jnp.where((dist > 0) & (dist < r_cut), pair, jnp.zeros_like(pair))
