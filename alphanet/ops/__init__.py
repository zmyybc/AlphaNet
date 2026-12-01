"""Same-dtype CUDA operators with a pure-PyTorch reference fallback.

Scalarization, gather products and vector messages support first and second derivatives.
The original full phase/message kernel remains inference-only.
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
    return bool(tensors) and all(t.is_cuda and t.dtype == torch.float32 and t.device == tensors[0].device for t in tensors)


if _HAS_TRITON:
    from alphanet.ops.scalarization import fused_scalarization_mlp
    from alphanet.ops.message import fused_equi_message, fused_gather_product, fused_vector_message
