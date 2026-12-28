"""Experimental reduced basis of the *radial inputs* of all dir_proj blocks.

Compute a single basis from the loaded potential, before capture. The original
state_dict and embedding path stay unchanged. Only frozen split-GEMM uses it.
"""

import math

import torch


def samples(model, r):
    """Evaluate [cutoff * radial_mlp, bessel] and its first derivative in FP64."""
    linear, act, out = model.radial_lin
    if not isinstance(act, torch.nn.SiLU):
        raise ValueError("Expected the AlphaNet radial SiLU")

    def read(x):
        return x.detach().cpu().double()

    w, b, v, c = map(read, (linear.weight, linear.bias, out.weight, out.bias))
    kernel = model.radial_emb
    omega = read(kernel.bessel_weights) / kernel.r_max
    x = kernel.prefactor * torch.sin(omega * r) / r
    dx = (kernel.prefactor * omega * torch.cos(omega * r) - x) / r
    z = x @ w.T + b
    sig = z.sigmoid()
    y = (z * sig) @ v.T + c
    dy = ((dx @ w.T) * sig * (1 + z * (1 - sig))) @ v.T
    if getattr(model, "cinf", False):
        from alphanet.models.phase import envelope

        with torch.enable_grad():
            distance = r.detach().requires_grad_(True)
            a = envelope(distance, model.cutoff, model.phase_width, torch, True)
            (da,) = torch.autograd.grad(a.sum(), distance)
            a = a.detach()
    else:
        k = math.pi / model.cutoff
        a, da = 0.5 * (1 + torch.cos(k * r)), -0.5 * k * torch.sin(k * r)
    return torch.cat((a * y, x), 1), torch.cat((a * dy + da * y, dx), 1)


@torch.no_grad()
def make_basis(model, rank=32):
    if model.hidden_channels != 176 or model.radial_emb.bessel_weights.numel() != 8:
        raise ValueError("This reduced basis is tuned for AlphaNet (176, 8)")
    if model.cutoff != 5 or model.radial_emb.r_max != 5:
        raise ValueError("Validate the reduced basis for this cutoff first")
    grid = torch.linspace(1.0e-5, model.cutoff, 4097, dtype=torch.float64, device="cpu")[:, None]
    # Angstrom units. A length of 1 angstrom weights the derivative samples.
    mat = torch.cat(samples(model, grid), dim=0)
    if getattr(model, "cinf", False):
        # Only 1% of the grid resolves the flat taper. Give those samples
        # more weight in the fit, leaving the independent error tests intact.
        importance = torch.where(grid >= 0.99 * model.cutoff, 4.0, 1.0)
        mat = mat * importance.repeat(2, 1)
    basis = torch.linalg.svd(mat, full_matrices=False).Vh[:rank].contiguous()
    # Midpoints are not in the training grid. Check the observable at each layer
    # before converting to FP32. These sample errors are NOT bounds for forces.
    checked = samples(model, (grid[1::2] + grid[0:-1:2]) * 0.5)
    W = torch.cat([l.dir_proj[0].weight[:, 352:].detach().cpu().double() for l in model.message_layers])
    errs = [float(((x - (x @ basis.T) @ basis) @ W.T).abs().max()) for x in checked]
    if not (errs[0] < 1.0e-6 and errs[1] < 1.0e-5):
        raise ValueError(f"Radial reduction failed the FP64 grid check {errs}")
    model._radial_errors = errs
    model._radial_basis = basis.to(model.a).contiguous()
    for l in model.message_layers:
        p = l.dir_proj
        w = p[0].weight
        projected = (w[:, 352:].detach().cpu().double() @ basis.T).to(w)
        p._packed_input = torch.cat([w[:, :352], projected], dim=1)
