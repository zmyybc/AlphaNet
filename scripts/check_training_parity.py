"""Check mixed derivatives used to train a smooth potential.

Run on a CUDA device with local model files. No optimizer steps
or checkpoint writes. Uses a fixed linear combination of energy, forces and
stress so every implementation receives the same output sensitivities.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from validate_release import structure

from alphanet import ops
from alphanet.checkpoints import load_model
from alphanet.pretrained import MODELS, _digest, local_model


def sample(name, dtype, device):
    atoms = structure(name)
    n = len(atoms)
    kwargs = {"dtype": dtype, "device": device}
    data = dict(
        pos=torch.tensor(atoms.positions, **kwargs),
        z=torch.tensor(atoms.numbers, device=device, dtype=torch.long),
        batch=torch.zeros(n, device=device, dtype=torch.long),
        natoms=torch.tensor([n], device=device),
        cell=torch.tensor(atoms.cell.array, **kwargs)[None],
        compute_forces=True,
        compute_stress=name != "aqcat25",
    )
    return data


def probe(outputs):
    energy, force, stress = outputs

    def project(values):
        x = values.flatten()
        v = torch.arange(x.numel(), device=x.device, dtype=x.dtype)
        return (x * ((v * 7) % 19 - 9)).mean()

    loss = energy.sum() / len(force) + project(force)
    if stress is not None:
        loss = loss + project(stress)
    return loss


def check(path, name, device):
    ref, cfg = load_model(path, device=device, precision="32")
    if (
        not cfg.cinf
        or not cfg.smooth_cutoff
        or not all(getattr(cfg, key) for key in ("moment_strength", "moment_l3", "moment_l4"))
    ):
        raise ValueError("Expected a C∞ checkpoint with moments of degrees 2, 3 and 4")
    ref.train()
    data = sample(name, torch.float32, device)

    def run(fused):
        ref.model.use_fused_ops = fused
        for layer in ref.model.message_layers:
            layer.use_fused_ops = fused
        ref.zero_grad(set_to_none=True)
        with ExitStack() as stack:
            calls = {}
            if fused:
                for op in ("fused_gather_product", "fused_scalarization_mlp"):
                    calls[op] = stack.enter_context(patch.object(ops, op, wraps=getattr(ops, op)))
            pred = ref(**data, prefix="train")
            loss = probe(pred)
            loss.backward()
            for op, func in calls.items():
                if not func.called:
                    raise RuntimeError(f"{op} did not run")
        grads = {k: p.grad.detach().clone() for k, p in ref.named_parameters() if p.grad is not None}
        if not grads or not torch.isfinite(loss):
            raise FloatingPointError("Invalid objective or missing gradients")
        return [x.detach().clone() for x in pred if x is not None], grads

    base, precise = run(False)
    fast, actual = run(True)
    if actual.keys() != precise.keys():
        raise AssertionError("Trainable tensor sets differ")
    errors = []
    for a, b in zip(base, fast, strict=True):
        torch.testing.assert_close(a, b, atol=2e-4, rtol=1e-5)
        errors.append(float((a - b).abs().amax()))

    def flatten(values):
        return torch.cat([values[key].flatten() for key in sorted(values)]).double()

    g0, g1 = flatten(precise), flatten(actual)
    if not torch.isfinite(g0).all() or not torch.isfinite(g1).all() or not g0.norm() > 0:
        raise FloatingPointError("Missing or nonfinite gradient")
    relative = float((g1 - g0).norm() / g0.norm())
    # Compare each tensor too. A global norm can hide a broken small layer.
    group_scale = torch.stack([precise[k].norm() for k in precise])
    group_delta = torch.stack([(actual[k] - v).norm() for k, v in precise.items()])
    worst = float((group_delta / (group_scale + 1.0e-6 * g0.norm())).amax())
    if relative > 2.0e-4 or worst > 5.0e-3:
        raise AssertionError(f"{name} relative gradient error {relative}, per-tensor {worst}")
    return dict(
        sha256=_digest(path),
        abs_max_e_f_s=errors,
        gradients=len(actual),
        relative_gradient_error=relative,
        max_scaled_tensor_error=worst,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not ops.is_available():
        parser.error("CUDA and Triton are required")
    if args.output.suffix != ".json" or args.output.exists():
        parser.error("Choose a new .json file")
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    print("AQCat25 is for noncommercial use under CC BY-NC-SA 4.0.")
    rows = {}
    for name in sorted(MODELS):
        path = local_model(name, args.directory)
        rows[name] = check(path, name, "cuda")
        print(name, rows[name], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
