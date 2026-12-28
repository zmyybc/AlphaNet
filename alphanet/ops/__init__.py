"""Same-dtype CUDA operators with a pure-PyTorch reference fallback.

Scalarization, gather products and vector messages support first and second derivatives.
Full phase and message fusion is available for inference.
"""

import torch

try:
    import triton  # noqa: F401

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def is_available() -> bool:
    return _HAS_TRITON and torch.cuda.is_available()


def supports(*tensors) -> bool:
    return bool(tensors) and all(
        t.is_cuda and t.dtype == torch.float32 and t.device == tensors[0].device for t in tensors
    )


__all__ = ["is_available", "supports"]

if _HAS_TRITON:
    __all__.extend(
        [
            "fused_scalarization_mlp",
            "fused_equi_message",
            "fused_gather_product",
            "fused_vector_message",
        ]
    )
    from alphanet.ops.message import fused_equi_message as fused_equi_message
    from alphanet.ops.message import fused_gather_product as fused_gather_product
    from alphanet.ops.message import fused_vector_message as fused_vector_message
    from alphanet.ops.scalarization import fused_scalarization_mlp as fused_scalarization_mlp
