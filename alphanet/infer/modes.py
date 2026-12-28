"""Real displacement patterns from mass-weighted, cell-periodic eigenvectors."""

import math
from fractions import Fraction

import numpy as np
from ase.build import make_supercell
from ase.geometry import minkowski_reduce


def _commensurate_basis(cell, q, max_cells):
    if not isinstance(max_cells, int) or max_cells < 1:
        raise ValueError("max_cells must be a positive integer")
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (3,) or not np.isfinite(q).all():
        raise ValueError("Expected a finite fractional wave vector of length three")
    q = q - np.rint(q)
    parts = [Fraction(float(x)).limit_denominator(max_cells) for x in q]
    period = math.lcm(*(x.denominator for x in parts))
    if period > max_cells:
        raise ValueError("Wave vector is not commensurate within max_cells")
    numerator = np.array([int(x * period) for x in parts], dtype=np.int64)
    if abs(q * period - numerator).max() > 1e-8:
        raise ValueError("Wave vector is not commensurate within max_cells")
    # A translation t is periodic if t dot numerator is zero modulo period.
    # Add one axis at a time. The first multiple returning to a previous
    # residue gives a triangular basis vector. All smaller multiples generate
    # new residues. The final lattice has index period, including composite
    # periods for which no single component generates all of the phases.
    representatives = {0: np.zeros(3, dtype=np.int64)}
    basis = np.zeros((3, 3), dtype=np.int64)
    for i, axis in enumerate(np.eye(3, dtype=np.int64)):
        ni = int(numerator[i])
        repeat = next(n for n in range(1, period + 1) if -n * ni % period in representatives)
        basis[i] = repeat * axis + representatives[-repeat * ni % period]
        representatives = {
            (k + j * ni) % period: r + j * axis
            for k, r in representatives.items()
            for j in range(repeat)
        }
    _, transform = minkowski_reduce(basis @ cell)
    basis = np.asarray(transform, dtype=np.int64) @ basis
    if np.linalg.det(basis) < 0:
        basis[0] *= -1
    if round(np.linalg.det(basis)) != period or np.any((basis @ numerator) % period):
        raise ArithmeticError("Failed to construct a commensurate supercell")
    return basis, numerator / period


def commensurate_mode(atoms, q, eigenvector, *, max_cells=256):
    """Return an ASE supercell with a real Cartesian `mode` array.

    `q` is fractional in the reciprocal basis of `atoms`. Pass one
    mass-weighted eigenvector of the matrix from `TorchBlochPhonons`
    or `BlochPhonons`. The largest atomic displacement is normalized
    to one. Multiply by an amplitude in angstroms to displace the atoms.
    The number of unit cells is the least common denominator of q.
    """
    if not len(atoms) or not atoms.pbc.all() or atoms.cell.rank != 3:
        raise ValueError("Supply a nonempty 3D periodic cell")
    cell = atoms.cell.array
    if not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) < 3:
        raise ValueError("Supply a finite, nonsingular lattice")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Supply finite positions")
    masses = atoms.get_masses()
    if not np.isfinite(masses).all() or np.any(masses <= 0):
        raise ValueError("Expected positive finite masses")
    n = len(atoms)
    v = np.asarray(eigenvector, dtype=np.complex128)
    if v.shape not in ((3 * n,), (n, 3)) or not np.isfinite(v).all() or not v.any():
        raise ValueError("Expected one nonzero finite eigenvector of length 3N")
    basis, q = _commensurate_basis(cell, q, max_cells)
    large = make_supercell(atoms, basis, wrap=False, order="cell-major")
    large.set_masses(np.tile(masses, len(large) // n))
    origins = large.positions[::n] - atoms.positions[0]
    translations = np.rint(np.linalg.solve(cell.T, origins.T).T)
    # The basis positions are already represented in the eigenvector.
    # Only the unit-cell translation enters the Bloch phase.
    phase = np.exp(2j * np.pi * (translations @ q))
    v = v.reshape(n, 3) / np.sqrt(masses[:, None])
    w = (phase[:, None, None] * v).reshape(-1, 3)
    pattern = w.real if np.linalg.norm(w.real) >= np.linalg.norm(w.imag) else w.imag
    pattern = pattern / np.linalg.norm(pattern, axis=1).max()
    large.set_array("mode", pattern)
    large.info["q_fractional"] = q.tolist()
    large.info["supercell_matrix"] = basis.tolist()
    return large
