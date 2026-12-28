"""Check elastic response at a fixed crystal geometry using energy derivatives.

Use a small fully periodic, relaxed primitive cell. The six strain coordinates
form an orthonormal basis for symmetric Green-Lagrange strains. The relaxed
response eliminates the internal optical displacements to harmonic order.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase.io import read
from ase.units import GPa

from alphanet._files import same_input
from alphanet.checkpoints import load_model

ORDER = ("xx", "yy", "zz", "yz", "xz", "xy")


def _coordinates(n):
    # Orthogonal to the three rigid translations, with no mass weighting.
    internal = np.zeros((n, n - 1))
    for k in range(1, n):
        internal[:k, k - 1] = 1.0
        internal[k, k - 1] = -k
        internal[:, k - 1] /= np.sqrt(k * (k + 1))
    strain = np.zeros((6, 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        strain[k, i, j] = strain[k, j, i] = 1.0 if i == j else 2**-0.5
    return strain, internal


def _response(energy, n, volume, internal=True):
    basis, modes = _coordinates(n)
    count = 6 + 3 * (n - 1) if internal else 6
    q = torch.zeros(count, dtype=torch.double, requires_grad=True)
    u = energy(q)
    # Isolated sites may give a constant energy.
    (g,) = torch.autograd.grad(u + 0.0 * q.square().sum(), q, create_graph=True)
    H = torch.stack(
        [torch.autograd.grad(v, q, retain_graph=i < count - 1)[0] for i, v in enumerate(g)]
    ).numpy()
    g = g.detach().numpy()
    e0 = float(u.detach())
    if not np.isfinite(e0) or not np.isfinite(g).all() or not np.isfinite(H).all():
        raise ArithmeticError("Nonfinite energy or strain derivatives")
    asymmetry = abs(H - H.T).max()
    if asymmetry > 1.0e-7 * max(1.0, abs(H).max()):
        raise ArithmeticError("Asymmetric energy Hessian")
    H = (H + H.T) * 0.5
    units = volume * GPa
    stress = np.einsum("i,ijk->jk", g[:6], basis) / units
    result = dict(energy_eV=e0, volume_A3=volume, order=ORDER, stress_GPa=stress.tolist())
    if internal:
        forces = -modes @ g[6:].reshape(n - 1, 3)
        result["max_force_eV_A"] = float(np.linalg.norm(forces, axis=1).max())

    def report(curvature, motion):
        M = curvature / units
        values, axes = np.linalg.eigh(M)
        d = axes[:, 0]
        direction = torch.from_numpy(np.r_[d, motion @ d])
        strain = np.einsum("i,ijk->jk", d, basis)
        # A finite difference on the tangent path checks the response.
        # There is no iterative ion relaxation at the displaced geometries.
        check = {}
        with torch.no_grad():
            for h in (3.0e-4, 1.0e-4):
                up = float(energy(direction * h))
                down = float(energy(-direction * h))
                check[str(h)] = ((up - e0) + (down - e0)) / (h * h * units)
        scale = np.array([1.0] * 3 + [2**-0.5] * 3)
        return dict(
            voigt_GPa=(scale[:, None] * M * scale[None, :]).tolist(),
            kelvin_eigenvalues_GPa=values.tolist(),
            softest_unit_strain=strain.tolist(),
            finite_difference_GPa=check,
        )

    result["clamped"] = report(H[:6, :6], np.zeros((count - 6, 6)))
    if internal:
        if n == 1:
            result["relaxed"] = result["clamped"].copy()
            return result
        K = H[6:, 6:]
        w = np.linalg.eigvalsh(K)
        result["internal_min_eV_A2"] = float(w[0])
        if w[0] <= 1.0e-9 * max(1.0, w[-1]):
            result["relaxed"] = None
            result["reason"] = "Unstable or unresolved internal coordinate at Gamma"
        else:
            motion = -np.linalg.solve(K, H[6:, :6])
            result["relaxed"] = report(H[:6, :6] + H[:6, 6:] @ motion, motion)
    return result


@torch.enable_grad()
def elastic_response(model, atoms, *, internal=True):
    """Clamped and relaxed energy curvatures at the supplied equilibrium."""
    if (
        not len(atoms)
        or not atoms.pbc.all()
        or atoms.cell.rank != 3
        or abs(np.linalg.det(atoms.cell)) == 0
    ):
        raise ValueError("Use a nonempty three-dimensional periodic cell")
    basis, modes = [torch.from_numpy(v) for v in _coordinates(len(atoms))]
    cell = torch.tensor(atoms.cell.array, dtype=torch.double)
    xyz = torch.tensor(atoms.positions, dtype=torch.double)
    z = torch.tensor(atoms.numbers, dtype=torch.long)
    natoms = torch.tensor([len(atoms)])
    batch = torch.zeros_like(z)
    eye = torch.eye(3, dtype=torch.double)

    def energy(q):
        eta = (q[:6, None, None] * basis).sum(0)
        # Taylor expansion of sqrt(I + 2 eta), exact for the first and
        # second derivatives at zero, including finite reference stress.
        F = eye + eta - 0.5 * (eta @ eta)
        u = xyz @ F
        if internal:
            u = u + modes @ q[6:].reshape(len(atoms) - 1, 3)
        return model(
            u,
            z,
            batch,
            natoms,
            (cell @ F)[None],
            prefix="train",
            compute_forces=False,
            compute_stress=False,
        )[0].squeeze()

    return _response(energy, len(atoms), atoms.get_volume(), internal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="First frame of an ASE-readable file")
    parser.add_argument("--clamped-only", action="store_true", help="Skip the internal Hessian")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if same_input(args.output, args.model, args.input):
        parser.error("Use an output file different from both inputs")
    model, cfg = load_model(args.model, device="cpu", precision="64")
    if not cfg.cinf or not cfg.use_pbc or cfg.use_sigmoid or cfg.num_targets != 1:
        parser.error("Elastic response requires a scalar C∞ periodic potential")
    model.eval().requires_grad_(False)
    model.model.use_fused_ops = False
    for layer in model.model.message_layers:
        layer.use_fused_ops = False
    atoms = read(args.input, index=0)
    result = elastic_response(model, atoms, internal=not args.clamped_only)
    result.update(
        formula=atoms.get_chemical_formula(),
        checkpoint_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
