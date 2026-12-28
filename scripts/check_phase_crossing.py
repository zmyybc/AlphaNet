"""Find an actual negative-real-axis crossing inside a pretrained model.

Report two-sided energy and force differences along a straight displacement.
The latent raw angles are diagnostic values. The model always evaluates its
embedded smooth continuation. Add --derivatives to compare derivatives through
order four to finite differences on the same path.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from validate_release import structure

from alphanet._files import same_input
from alphanet.checkpoints import load_model
from alphanet.models.phase import continued_phase
from alphanet.pretrained import MODELS, local_model


def _crossing(left, right):
    """Find a matched directed edge, image, layer and channel."""
    li, lv = left
    ri, rv = right
    keys = sorted(li.keys() & ri.keys())
    a = lv[[li[k] for k in keys]]
    b = rv[[ri[k] for k in keys]]
    valid = (a[..., 0] < 0) & (b[..., 0] < 0) & (a[..., 1] * b[..., 1] < 0)
    if not valid.any():
        return None
    # Prefer a crossing away from the origin and the ends of the interval.
    score = np.minimum(-a[..., 0], -b[..., 0]) * np.minimum(abs(a[..., 1]), abs(b[..., 1]))
    j, layer, channel = np.unravel_index(np.argmax(score * valid), score.shape)
    return keys[j], int(layer), int(channel)


def scan(model, atoms, seed=74):
    pos = torch.tensor(atoms.positions, dtype=torch.float64)
    z = torch.tensor(atoms.numbers, dtype=torch.long)
    cell = torch.tensor(atoms.cell.array, dtype=torch.float64)[None]
    batch = torch.zeros_like(z)
    count = torch.tensor([len(z)])
    rng = np.random.default_rng(seed)
    index = []
    channels = []

    def graph(module, args):
        g = args[0]
        keys = torch.cat((g.edge_index.T, g.cell_offsets.long()), dim=1)
        index.append({tuple(v): j for j, v in enumerate(keys.tolist())})

    def capture(module, args, output):
        channels.append(output.detach())

    hooks = [model.model.register_forward_pre_hook(graph)]
    for layer in model.model.message_layers:
        hooks.append(layer.fc_mps.register_forward_hook(capture))

    def evaluate(s, force=False):
        index.clear()
        channels.clear()
        xyz = (pos + s * dx).requires_grad_(force)
        with torch.set_grad_enabled(force):
            e = model(
                xyz, z, batch, count, cell, prefix="train", compute_forces=False, compute_stress=False
            )[0]
        f = -torch.autograd.grad(e, xyz)[0] if force else None
        # The two calls to fc_mps in a scalar message project real then imaginary parts.
        pairs = torch.stack(channels, dim=1).reshape(len(channels[0]), -1, 2, channels[0].shape[-1])
        return (index[0], pairs.permute(0, 1, 3, 2).numpy()), float(e.detach()), f

    try:
        for trial in range(8):
            dx = torch.tensor(rng.normal(size=pos.shape), dtype=pos.dtype)
            dx /= dx.norm(dim=1).max()
            lo, hi = -0.06, 0.06
            left = evaluate(lo)[0]
            candidate = _crossing(left, evaluate(hi)[0])
            if candidate is not None:
                break
        else:
            raise ArithmeticError("No angular crossing found along the sampled paths")
        key, layer, channel = candidate

        def coords(frame):
            locations, values = frame
            if key not in locations:
                raise ArithmeticError("Selected edge left the cutoff during refinement")
            x, y = values[locations[key], layer, channel]
            if not (x < 0 and np.isfinite(y)):
                raise ArithmeticError("Selected path leaves the negative half-plane")
            return x, y

        positive = coords(left)[1] > 0
        for _ in range(36):
            center = (lo + hi) * 0.5
            if (coords(evaluate(center)[0])[1] > 0) == positive:
                lo = center
            else:
                hi = center
        center = (lo + hi) * 0.5
        result = []
        for h in (1.0e-4, 1.0e-6, 1.0e-8):
            a, ea, fa = evaluate(center - h, True)
            b, eb, fb = evaluate(center + h, True)
            x, y = torch.tensor([coords(a), coords(b)], dtype=pos.dtype).T
            original = torch.atan2(y, x)
            continued = continued_phase(y, x, model.model.phase_width, torch, cinf=True)
            values = dict(
                offset_A=h,
                raw_angle_change_rad=float(abs(original[0] - original[1])),
                continued_angle_change_rad=float(abs(continued[0] - continued[1])),
                energy_difference_eV=abs(eb - ea),
                max_force_difference_eV_A=float(abs(fb - fa).max()),
                work_residual_eV=abs(eb - ea + h * float(((fa + fb) * dx).sum())),
            )
            result.append(values)
        if result[-1]["raw_angle_change_rad"] < 6.28:
            raise ArithmeticError("Failed to bracket a branch crossing")
        for k in ("continued_angle_change_rad", "max_force_difference_eV_A"):
            if result[-1][k] > 1.0e-8 + 0.005 * result[0][k]:
                raise ArithmeticError(f"Check convergence of {k}")
        return dict(
            formula=atoms.get_chemical_formula(),
            random_seed=seed,
            trial=trial,
            center_A=center,
            edge_image=key,
            layer=layer,
            channel=channel,
            measurements=result,
        )
    finally:
        for hook in hooks:
            hook.remove()


def directional_check(model, atoms, crossing):
    """Compare E through d⁴E/ds⁴ on the same path, with s in angstroms."""
    pos = torch.tensor(atoms.positions, dtype=torch.double)
    z = torch.tensor(atoms.numbers, dtype=torch.long)
    cell = pos.new_tensor(atoms.cell.array)[None]
    batch = torch.zeros_like(z)
    count = torch.tensor([len(z)])
    rng = np.random.default_rng(crossing["random_seed"])
    for _ in range(crossing["trial"] + 1):
        dx = pos.new_tensor(rng.normal(size=pos.shape))
        dx /= dx.norm(dim=1).max()

    def derivatives(offset):
        s = pos.new_tensor(crossing["center_A"] + offset, requires_grad=True)
        y = model(
            pos + s * dx,
            z,
            batch,
            count,
            cell,
            prefix="train",
            compute_forces=False,
            compute_stress=False,
        )[0].sum()
        values = [float(y.detach())]
        for order in range(1, 5):
            (y,) = torch.autograd.grad(y, s, create_graph=order < 4)
            values.append(float(y.detach()))
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite derivative at offset {offset}")
        return np.array(values)

    center = derivatives(0)
    rows = []
    for h in (1e-4, 1e-5, 1e-6):
        left, right = derivatives(-h), derivatives(h)
        # The difference of adjacent derivatives gives an independent
        # check on each differentiation step, including the last one.
        estimated = (right[:-1] - left[:-1]) / (2 * h)
        rows.append(
            dict(
                offset_A=h,
                left=left.tolist(),
                right=right.tolist(),
                absolute_difference=np.abs(right - left).tolist(),
                central_difference=estimated.tolist(),
                absolute_error=np.abs(estimated - center[1:]).tolist(),
            )
        )
    return dict(orders=[0, 1, 2, 3, 4], center=center.tolist(), measurements=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument(
        "--derivatives",
        action="store_true",
        help="Check through fourth order on CPU in FP64. Requires additional memory.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {}
    for name in args.models:
        path = local_model(name, args.directory)
        if same_input(args.output, path):
            parser.error("Use an output file different from the weights")
        model, cfg = load_model(path, device="cpu", precision="64")
        if not cfg.cinf:
            raise ValueError("Expected a local C∞ model")
        model.eval().requires_grad_(False)
        model.model.use_fused_ops = False
        for layer in model.model.message_layers:
            layer.use_fused_ops = False
        atoms = structure(name)
        row = scan(model, atoms)
        if args.derivatives:
            row["directional_derivatives"] = directional_check(model, atoms, row)
        row["checkpoint_sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        print(name, row["layer"], row["measurements"][-1], flush=True)
        result[name] = row
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
