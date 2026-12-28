"""Reproduce the AlphaNet radial and dense weight spectra on CPU without timing MD."""

import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from benchmark_ops import check_report, make_model

from alphanet.infer._accelerated.radial_rank import samples


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=pathlib.Path, required=True)
    args = p.parse_args()
    check_report(p, args.output)
    m, _ = make_model(device="cpu")
    model = m.model.eval()
    layers = model.message_layers
    dense = []
    for i, layer in enumerate(layers):
        for j in (0, 2):
            w = layer.dir_proj[j].weight.double()
            s = torch.linalg.svdvals(w)
            power = (s * s).cumsum(0) / s.square().sum()
            rank99 = int(torch.searchsorted(power, 0.99)) + 1
            dense.append(
                dict(
                    layer=i,
                    linear=j,
                    shape=list(w.shape),
                    rank99=rank99,
                    error256=float((1 - power[255]).sqrt()),
                    breakeven=w.numel() / sum(w.shape),
                )
            )
    grid = torch.linspace(1e-5, 5.0, 4097, dtype=torch.float64)[:, None]
    test = (grid[1::2] + grid[0:-1:2]) / 2
    h, dh = samples(model, grid)
    vals = samples(model, test)
    w = torch.cat([layer.dir_proj[0].weight[:, 352:].detach().double() for layer in layers])
    results = []
    for tangent in (False, True):
        x = torch.cat((h, dh)) if tangent else h
        basis = torch.linalg.svd(x, full_matrices=False).Vh
        for rank in (16, 24, 32, 40, 48):
            v = basis[:rank]
            errors = [float(((x - (x @ v.T) @ v) @ w.T).abs().max()) for x in vals]
            results.append(dict(tangent=tangent, rank=rank, value=errors[0], derivative=errors[1]))
            if tangent and rank == 32:
                assert errors[0] < 1e-6 and errors[1] < 1e-5
    # Check the analytic derivative independently using the original model.
    import copy

    r = test[::8, 0]
    emb = copy.deepcopy(model.radial_emb).double()
    lin = copy.deepcopy(model.radial_lin).double()

    def target(r):
        v = emb(r)
        h = 0.5 * (1.0 + torch.cos(torch.pi * r / 5.0))[:, None] * lin(v)
        return torch.cat((h, v), 1)

    y, dy = torch.autograd.functional.jvp(target, r, torch.ones_like(r))
    errs = [float((z - truth[::8]).abs().max()) for z, truth in zip((y, dy), vals)]
    assert max(errs) < 1.0e-9, errs
    report = dict(
        dtype="FP64",
        grid="4097 points, r=[1e-5,5] Angstrom, odd cell midpoints as 2048 tests",
        analytic_vs_jvp=errs,
        dense=dense,
        radial=results,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("PASS", results)


if __name__ == "__main__":
    main()
