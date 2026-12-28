"""Create the local Python object consumed by LAMMPS ML-IAP Unified."""

import argparse
from pathlib import Path

import torch

from alphanet.checkpoints import load_model
from alphanet.infer.lammps_mliap_alphanet import LAMMPS_MLIAP_ALPHANET


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", help="Model JSON, required for a plain state dict")
    parser.add_argument("--checkpoint", "-m", required=True, type=Path)
    parser.add_argument("--output", "-o", required=True, type=Path)
    parser.add_argument("--phase-width", type=float, help="Optional scalar phase half-width in radians")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    parser.add_argument("--force", action="store_true", help="Replace an existing output")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        raise SystemExit("Refusing to replace the source checkpoint")
    if args.output.exists() and not args.force:
        raise SystemExit(f"{args.output} already exists. Pass --force to replace it.")
    if args.output.suffix != ".pt":
        raise SystemExit("Use .pt for the local ML-IAP object")
    model, _ = load_model(
        args.checkpoint,
        args.config,
        device=args.device,
        precision=args.dtype.removeprefix("float"),
        phase_width=args.phase_width,
    )
    obj = LAMMPS_MLIAP_ALPHANET(model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, args.output)
    print(f"Created {args.output}. Use this trusted local pickle with pair_style mliap unified.")


if __name__ == "__main__":
    main()
