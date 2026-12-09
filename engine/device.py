"""Device and dtype helpers: the one place that knows about backend differences.

Everything else in the engine takes a torch.device and stays backend-agnostic, so a CUDA
backend later means touching this file (and the attention backend), not the scheduler.
"""

from __future__ import annotations

import torch

_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    return torch.device(name)


def resolve_dtype(name: str) -> torch.dtype:
    try:
        return _DTYPES[name]
    except KeyError:
        raise ValueError(f"unsupported dtype {name!r}; choose from {list(_DTYPES)}") from None


def synchronize(device: torch.device) -> None:
    """Wait until every kernel queued on `device` has finished.

    MPS and CUDA run asynchronously: a PyTorch call returns as soon as the GPU work is
    *queued*. Reading a timer without synchronizing measures queueing, not computing, so
    every timing measurement in this repo calls this first.
    """
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
