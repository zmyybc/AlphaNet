"""Experimental AlphaNet phase folding for frozen, eager inference.

Install after loading weights, selecting the final dtype/device and calling
wrapper.eval().requires_grad_(False). Keep input autograd enabled for forces.
Use inference_only=False on each message layer so the full Triton message
kernel does not bypass _scalar_message. The vector kernel can stay enabled.

Reinstall after any change to model weights. Save the unmodified checkpoint,
never pickle the patched instance. Reassociation can affect atan2 near its cut.
"""

import math
from types import MethodType

import torch
from torch.nn import functional as F


def _folded_message(self, x, rbfh_ij):
    if self.training:
        raise RuntimeError("Folded phase requires frozen evaluation mode")
    conv = F.linear(x, self._phase_w, self._phase_b).unflatten(-1, (2, self.chi2))
    a = self.activation(self.diagonal(rbfh_ij)).unsqueeze(-2)
    f = (
        (conv * a).sum(-1, keepdim=True) * self._phase_u
        + conv.sum(-1, keepdim=True) * self._phase_v
        + self.fc_mps.bias
    )
    fr, fi = f.unbind(-2)
    if getattr(self, "smooth_angle", False):
        inv_r = torch.rsqrt(fr * fr + fi * fi + 1e-12)
        return torch.cat((fr * inv_r, fi * inv_r), dim=-1)
    if getattr(self, "phase_width", 0.0):
        from alphanet.models.phase import continued_phase

        return continued_phase(fi, fr, self.phase_width, torch, getattr(self, "cinf", False))
    return torch.atan2(fi, fr)


@torch.no_grad()
def install_folded_phase(wrapper):
    """Patch a frozen AlphaNetEdgeForcesWrapper in place and return it."""
    if any(m.training for m in wrapper.modules()) or any(p.requires_grad for p in wrapper.parameters()):
        raise ValueError("Call wrapper.eval().requires_grad_(False) first")
    if torch.is_inference_mode_enabled() or torch.is_autocast_enabled():
        raise ValueError("Install outside inference_mode and autocast for same-dtype input gradients")
    for layer in wrapper.message_layers:
        norm = math.sqrt(layer.hidden_channels // layer.head)
        kr, ki = layer.kernel_real / norm, layer.kernel_imag / norm
        # K[0] acts on the constant ones row. Remaining rows implement
        # [Re(qK), Im(qK)] with q = scale(x), without complex conjugation.
        bias = torch.cat((kr[0].sum(0), ki[0].sum(0)))
        r, i = kr[1:].flatten(0, 1).T, ki[1:].flatten(0, 1).T
        mix = torch.cat((torch.cat((r, -i), 1), torch.cat((i, r), 1)), 0)
        w = mix @ layer.scale.weight
        b = mix @ layer.scale.bias + bias
        # Only the linear part of fc_mps belongs inside u and v.
        u = layer.fc_mps.weight @ (layer.dia.weight @ layer.diachi1)
        v = layer.fc_mps.weight @ (layer.dia.weight.sum(1) + layer.dia.bias)
        for name, value in zip(("w", "b", "u", "v"), (w, b, u, v)):
            layer.register_buffer("_phase_" + name, value, persistent=False)
        layer._scalar_message = MethodType(_folded_message, layer)
    return wrapper
