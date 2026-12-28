"""Verify phase conversion and a force/stress backward pass on four local model files.

Run from a checkout with local inference files. The diagnostic
objective only exercises gradients. It contains no training labels and takes
no optimizer steps. Converted copies live in a temporary directory.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file
from validate_release import structure

from alphanet._files import same_input
from alphanet.checkpoints import export_model, load_model
from alphanet.pretrained import MODELS, _digest, local_model


def inputs(atoms, dtype):
    # Use the full periodic cell. The slab has vacuum beyond the 5 Å cutoff.
    return dict(
        pos=torch.tensor(atoms.positions, dtype=dtype),
        z=torch.tensor(atoms.numbers, dtype=torch.long),
        batch=torch.zeros(len(atoms), dtype=torch.long),
        natoms=torch.tensor([len(atoms)]),
        cell=torch.tensor(atoms.cell.array, dtype=dtype).unsqueeze(0),
        compute_forces=True,
        compute_stress=True,
    )


def check(name, directory, width, tmp):
    source = local_model(name, directory)
    dest = tmp / f"{name}.safetensors"
    # Exercise migration from a scalar source with identical tensors.
    raw = tmp / f"{name}-training-shape.safetensors"
    export_model(
        source, raw, phase_width=0.0, cinf=False, moment_strength=0.0, moment_l3=0.0, moment_l4=0.0
    )
    export_model(
        raw, dest, phase_width=width, cinf=True, moment_strength=0.02, moment_l3=0.02, moment_l4=0.02
    )
    original, converted = load_file(source), load_file(dest)
    if original.keys() != converted.keys() or len(original) != 176:
        raise ValueError(f"{name} state keys changed")
    for key, a in original.items():
        b = converted[key]
        if a.dtype != b.dtype or a.shape != b.shape or a.numpy().tobytes() != b.numpy().tobytes():
            raise ValueError(f"{name} tensor {key} changed")

    atoms = structure(name)
    inline, _ = load_model(source, phase_width=width, precision="64")
    loaded, cfg = load_model(dest, precision="64")
    if any(getattr(cfg, k) != 0.02 for k in ("moment_strength", "moment_l3", "moment_l4")):
        raise ValueError(f"{name} did not restore the angular moments")
    if not cfg.cinf or cfg.phase_width != width or cfg.smooth_angle or not cfg.smooth_cutoff:
        raise ValueError(f"{name} has unexpected settings after conversion")
    if any(not layer.cinf or layer.phase_width != width for layer in loaded.model.message_layers):
        raise ValueError(f"{name} did not enable the continuation in every layer")
    x = inline(**inputs(atoms, torch.float64))
    y = loaded(**inputs(atoms, torch.float64))
    for a, b in zip(x, y, strict=True):
        if not torch.isfinite(a).all():
            raise FloatingPointError(f"Nonfinite prediction for {name}")
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    model, _ = load_model(dest, precision="32")
    model.train()
    energy, force, stress = model(**inputs(atoms, torch.float32), prefix="train")
    probe = energy.mean() / len(atoms) + force.square().mean() + stress.square().mean()
    if not torch.isfinite(probe):
        raise FloatingPointError(f"Nonfinite diagnostic objective for {name}")
    probe.backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    if not gradients or not all(torch.isfinite(g).all() for g in gradients):
        raise FloatingPointError(f"Missing or nonfinite parameter gradients for {name}")
    largest = max(g.abs().max().item() for g in gradients)
    if largest == 0:
        raise ValueError(f"No nonzero parameter gradient for {name}")
    return dict(
        sha256=_digest(source),
        moments=[cfg.moment_strength, cfg.moment_l3, cfg.moment_l4],
        phase_width=width,
        cinf=cfg.cinf,
        tensors=len(original),
        state_elements=sum(v.numel() for v in original.values()),
        parameters=sum(p.numel() for p in model.parameters()),
        bit_identical=True,
        round_trip=True,
        formula=atoms.get_chemical_formula(),
        finite_gradient_tensors=len(gradients),
        max_abs_probe_gradient=largest,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory", type=Path, default=Path("weights"))
    p.add_argument("--phase-width", type=float, default=0.5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if same_input(args.output, *(args.directory / info["filename"] for info in MODELS.values())):
        p.error("Use a report path different from the local checkpoints")
    if not args.phase_width > 0:
        p.error("Use a positive phase width")
    torch.set_num_threads(1)
    print("AQCat25 is licensed for noncommercial use under CC BY-NC-SA 4.0.")
    rows = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        for name in sorted(MODELS):
            result = check(name, args.directory, args.phase_width, Path(tmp))
            rows[name] = result
            print(name, result, flush=True)
    args.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
