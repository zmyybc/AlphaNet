"""Set a per-process PyTorch CUDA caching-allocator ceiling in binary GiB."""

import math

import torch


def configure(gib):
    if gib is None:
        return None
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory
    if not math.isfinite(gib) or not 0 < gib <= total / 2**30:
        raise ValueError("Choose a positive --torch-cap-gib no larger than device memory")
    amount = math.floor(gib * 2**30)
    ratio = amount / total
    torch.cuda.set_per_process_memory_fraction(ratio, device=device)
    return dict(
        limit_bytes=amount,
        total_bytes=total,
        fraction=ratio,
        allocator=torch.cuda.memory.get_allocator_backend(),
    )


def check(info):
    if info is not None:
        peak = torch.cuda.max_memory_reserved()
        if peak > info["limit_bytes"]:
            raise RuntimeError(f"PyTorch reserved {peak} bytes, over requested allocator cap")
        info["peak_reserved_bytes"] = max(info.get("peak_reserved_bytes", 0), peak)
