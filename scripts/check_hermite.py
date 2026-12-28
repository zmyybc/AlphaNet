"""Compare the actual FP32 table and VJP to FP64 analytic radial functions."""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_mliap_edges import wrapper

from alphanet.infer._accelerated.hermite import install_table, lookup
from alphanet.infer._accelerated.radial_rank import samples


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    w = wrapper("fp3+rank+lut")
    v = w._radial_basis.cpu().double()
    torch.manual_seed(77)
    r = torch.cat(
        [
            torch.rand(4099) * 5,
            torch.linspace(0.001, 5.0, 3213),
            torch.tensor([0.00001, 0.01, 0.1, 0.2, 1.0, 2.0, 4.99999, 5.0]),
            torch.arange(1, 1281).float() / 256,
        ]
    )
    y, dy = samples(w, r[:, None].double())
    y, dy = (torch.cat((q, q @ v.T), 1) for q in (y, dy))
    seed = torch.randn_like(y).float().cuda()
    gref = (dy * seed.cpu().double()).sum(1)
    x = r.cuda().requires_grad_()
    rows = []
    for density in (64, 128, 256, 512):
        install_table(w, density)
        parts = [lookup(w, x, k, h) for k, h in [(0, 176), (176, 8), (184, 32)]]
        got = torch.cat(parts, 1)
        (g,) = torch.autograd.grad(got, x, seed)
        # Evaluate all 216 analytic spline derivatives with rounded coefficients.
        t = w._radial_table.cpu().double()
        i = (r * density).long()
        frac = (r * density - i).double()[:, None]
        grad = (t[i, 1] + frac * (2 * t[i, 2] + 3 * frac * t[i, 3])) * density
        stepdiff = t[:-1].sum(dim=1) - t[1:, 0]
        dstep = (t[:-1, 1] + 2 * t[:-1, 2] + 3 * t[:-1, 3] - t[1:, 1]) * density
        row = dict(
            density=density,
            n=len(x),
            bytes=t.numel() * 4,
            max_abs_value=(got.cpu().double() - y).abs().max().item(),
            max_abs_derivative=(grad - dy).abs().max().item(),
            max_jump_value=stepdiff.abs().max().item(),
            max_jump_derivative=dstep.abs().max().item(),
            max_abs_vjp=(g.cpu().double() - gref).abs().max().item(),
            rel_l2_vjp=float((g.cpu().double() - gref).norm() / gref.norm()),
        )
        print(row, flush=True)
        rows.append(row)
        if density == 256:
            assert row["max_abs_value"] < 2e-6 and row["rel_l2_vjp"] < 2.0e-6
            assert row["max_abs_derivative"] < 1.0e-5
    a.output.write_text(json.dumps(dict(seed=77, rows=rows), indent=2, allow_nan=False) + "\n")
    print("PASS")


if __name__ == "__main__":
    main()
