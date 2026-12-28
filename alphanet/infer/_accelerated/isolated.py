"""Zero-neighbor energy and a host fallback for completely empty target tiles."""

import numpy as np
import torch

from alphanet.infer.fast_mliap import _node_update


@torch.no_grad()
def site_energy(m, z):
    # The message sums vanish, but the learned LayerNorm bias and all node
    # updates are active. Evaluate once per species. No synthetic bonds.
    keys, inverse = torch.unique(z, return_inverse=True)
    s = m.z_emb_ln(m.z_emb(keys))
    n, h = s.shape
    v = s.new_zeros(n, 3, h)
    qr, qi = (s @ m.kernel1).chunk(2, -1)
    for k, layer in enumerate(m.message_layers):
        if layer.has_norm_before_flag:
            width = layer.dx_layer_norm.normalized_shape[0]
            ds = layer.dx_layer_norm(s.new_zeros(n, width))[:, -h:]
            s = s + ds
        s, v, qr, qi = _node_update(
            m.FTEs[k], m.kernels_real[k], m.kernels_imag[k], m.eps, s, v, qr, qi
        )
    head = m.last_layer(s) + m.last_layer_quantum(torch.cat((qr, qi), -1)) / m.chi1
    energy = m.a[keys] * head.squeeze(-1) + m.b[keys]
    return energy[inverse]


def skip_empty(engine, m, z, edges, vectors):
    active = np.zeros(len(z), dtype=bool)
    active[edges] = True
    if active.all():
        raise ValueError("Empty incoming tile contains a sender, expected bilateral ML-IAP graph")
    result = np.empty(len(z), dtype=np.float64)
    lonely = torch.as_tensor(z[~active], device=m.a.device, dtype=torch.long)
    result[~active] = site_energy(m, lonely).cpu().numpy()
    if not active.any():
        engine.halo_ratio, engine.profile = 0.0, []
        return result, np.empty((0, 3), dtype=np.float64)
    owner = active.cumsum(dtype=np.int32) - 1
    result[active], grad = engine(m, z[active], owner[edges], vectors)
    return result, grad
