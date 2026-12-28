"""JAX geometry for AlphaNet with directed edges supplied by the caller."""

from typing import NamedTuple

import jax.numpy as jnp


class GraphData(NamedTuple):
    pos: jnp.ndarray
    z: jnp.ndarray
    natoms: jnp.ndarray
    batch: jnp.ndarray
    edge_index: jnp.ndarray
    edge_attr: jnp.ndarray
    edge_vec: jnp.ndarray
    cell: jnp.ndarray
    cell_offsets: jnp.ndarray
    displacement: jnp.ndarray


def process_positions_and_edges(
    pos, z, natoms, batch, edge_index, shift, cell, displacement=None, dtype=jnp.float32
):
    """Deform coordinates and image vectors using the same symmetric strain."""
    pos = jnp.asarray(pos, dtype=dtype)
    cell = jnp.asarray(cell, dtype=dtype).reshape(-1, 3, 3)
    if displacement is None:
        displacement = jnp.zeros_like(cell)
    strain = 0.5 * (displacement + displacement.swapaxes(-1, -2))
    pos = pos + jnp.einsum("ni,nij->nj", pos, strain[batch])
    cell = cell + cell @ strain
    src, dst = edge_index
    offsets = jnp.einsum("ei,eij->ej", shift.astype(dtype), cell[batch[dst]])
    vectors = pos[src] - pos[dst] + offsets
    distances = jnp.linalg.norm(vectors, axis=-1)
    return GraphData(
        pos,
        z.astype(jnp.int32),
        natoms,
        batch,
        edge_index,
        distances,
        vectors,
        cell,
        shift,
        displacement,
    )
