"""Optional one-scale FP16x2 hidden exchange for frozen AlphaNet on CUDA.

Use the same two activation halves and three products as gemm14. Divide
the descriptor scale by 16 and cap it for the affine bias. Divide the
upstream gradient scale by 8 for the inverse projection. Both consumers
can recover this directly from a single existing exponent, independently
of how many output tiles the producer used. Avoid the temporary maxima,
per-K scaling and 528-wide FP32 reload with repeated float-to-half casts.

The method assumes finite activations in the same dynamic range as the
original scaled FP16x3 path. A scaled input row has maximum <=2048, so
the forward high half before rounding is at most
2048*350/16 + .5*8192 = 48896, since |SiLU(t)|<=|t|. In reverse use
|SiLU'(t)|<1.1 to get 2048*190*1.1/8 = 53504. Allow headroom to 65504.
Subnormal residuals and FP32 rounding can still change a physical output.
"""

import torch


def bounds(proj):
    (a, ar), _, _, (b, br) = proj._split_weights
    if (
        a.shape != (528, 384)
        or b.shape != (528, 528)
        or any(w.dtype != torch.float16 for w in (a, ar, b, br))
    ):
        raise ValueError("Expected the frozen split FP16x3 projection")

    # Sum both absolute halves independently to account for cancellation.
    def norm(h, r):
        return (h.double().abs() + r.double().abs()).sum(1).max() / 1024.0

    checks = torch.stack([norm(a, ar), norm(b, br), proj[0].bias.double().abs().max()]).tolist()
    if not (checks[0] <= 350 and checks[1] <= 190 and checks[2] <= 0.5):
        raise ValueError(f"Projection out of pair59 scaling range: {checks}")
    return checks


@torch.no_grad()
def install(model, name):
    if name not in ("pair59a", "pair59b", "pair59c") or model._fast_mode != "fp3":
        raise ValueError("Use pair59a, pair59b or pair59c with fp3")
    projs = [layer.dir_proj for layer in model.message_layers]
    model._bounds59 = [bounds(p) for p in projs]
    for proj in projs:
        proj._pack35 = name
    return model
