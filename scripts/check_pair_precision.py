"""Measure conditioning of the CPU-initialized random smooth-angle fixture.

Reference is the same FP32 weights and geometry promoted to FP64. Also
report any pair components outside check_mliap_edges.py's FP32 envelope.
"""

import argparse
import copy
import json
from pathlib import Path

import torch
from bench_mliap_edges import build
from benchmark_ops import make_model

from alphanet.infer.fast_mliap import configure
from alphanet.infer.lammps_mliap_alphanet import AlphaNetEdgeForcesWrapper


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.manual_seed(0)
    data, _ = build("NaCl", 2, 12)
    order = torch.randperm(len(data["vectors"]), device="cuda")
    data["edge_index"] = data["edge_index"][:, order].T.contiguous().T
    data["vectors"] = data["vectors"].detach()[order].requires_grad_()
    double = {k: v.double() if v.is_floating_point() else v for k, v in data.items()}
    rows = []
    for angle, smooth in ((True, False), (False, True), (True, True)):
        model, _ = make_model(angle=angle, cutoff=smooth, device="cpu")
        base = AlphaNetEdgeForcesWrapper(model.model).eval().cuda()
        high = copy.deepcopy(base).double()
        high.complex_type = torch.complex128
        ref = high(double)[2].detach()
        native = base(data)[2].detach().double()
        for mode in (
            "native",
            "fused",
            "folded",
            "phase",
            "fp3+stream",
            "phase+gate+jac",
            "phase+gate+jac+seg",
            "phase+gate+jac+joint+seg",
        ):
            w = base if mode == "native" else configure(copy.deepcopy(base), mode, 257)
            pairs = w(data)[2].detach().double()
            delta = pairs - ref
            row = dict(
                smooth_angle=angle,
                smooth_cutoff=smooth,
                mode=mode,
                max_abs_fp64=delta.abs().max().item(),
                relative_l2_fp64=(delta.norm() / ref.norm()).item(),
                max_abs_native=(pairs - native).abs().max().item(),
                outside_native=int((~torch.isclose(pairs, native, rtol=5e-5, atol=2e-5)).sum()),
                components=pairs.numel(),
            )
            if not torch.isfinite(pairs).all():
                raise FloatingPointError(row)
            print(row, flush=True)
            rows.append(row)
    a.output.write_text(json.dumps(rows, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
