"""ASE geometry and JIT boundary shared by the JAX calculators."""

import jax
import jax.numpy as jnp
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from ase.stress import full_3x3_to_voigt_6_stress
from matscipy.neighbours import neighbour_list

from alphanet.infer._checks import finite_results
from alphanet.models.graph_jax import process_positions_and_edges


class JaxCalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress"]

    def _initialize(self, energy_fn, params, device, precision):
        if str(precision) not in ("32", "64"):
            raise ValueError("precision must be '32' or '64'")
        if str(precision) == "64" and not jax.config.x64_enabled:
            raise ValueError("For 64-bit inference, set JAX_ENABLE_X64=1 before starting Python")
        self.precision = jnp.float64 if str(precision) == "64" else jnp.float32
        backend, _, index = str(device).partition(":")
        backend = {"cuda": "gpu"}.get(backend, backend)
        self.device = jax.devices(backend)[int(index or 0)]
        self.params = jax.device_put(
            jax.tree_util.tree_map(lambda a: jnp.asarray(a, dtype=self.precision), params), self.device
        )

        def evaluate(parameters, positions, strain, numbers, cell, edges, shifts):
            graph = process_positions_and_edges(
                pos=positions,
                z=numbers,
                natoms=jnp.asarray([numbers.shape[0]], dtype=jnp.int32),
                batch=jnp.zeros_like(numbers),
                cell=cell,
                edge_index=edges,
                shift=shifts,
                displacement=strain,
                dtype=positions.dtype,
            )
            return jnp.reshape(energy_fn(parameters, graph), ())

        # Cell, species, image shifts and edge indices are JIT inputs. A
        # topology change can leave the number of directed edges unchanged.
        self._evaluate = jax.jit(jax.value_and_grad(evaluate, argnums=(1, 2)))

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self.results = {}
        a = self.atoms
        if not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all():
            raise ValueError("Positions and cell must be finite")
        if not len(a) or np.any((a.numbers < 1) | (a.numbers > 94)):
            raise ValueError("Expected at least one atom with atomic numbers from 1 to 94")
        if not a.pbc.any():
            a = a.copy()
            width = np.ptp(a.positions, axis=0) + max(20.0, 2 * self.config.cutoff)
            a.set_cell(np.diag(width))
            a.center()
        cell = a.get_cell(complete=True).array
        i, j, shifts = neighbour_list("ijS", atoms=a, cutoff=self.config.cutoff)
        with jax.default_device(self.device):
            energy, (gradient, virial) = self._evaluate(
                self.params,
                jnp.asarray(a.positions, dtype=self.precision),
                jnp.zeros((1, 3, 3), dtype=self.precision),
                jnp.asarray(a.numbers, dtype=jnp.int32),
                jnp.asarray(cell, dtype=self.precision),
                jnp.asarray(np.stack((j, i)), dtype=jnp.int32),
                jnp.asarray(shifts, dtype=jnp.int32),
            )
        value = float(energy)
        self.results = finite_results(
            energy=value,
            free_energy=value,
            forces=-np.asarray(gradient),
            stress=full_3x3_to_voigt_6_stress(np.asarray(virial)[0] / abs(np.linalg.det(cell))),
        )
