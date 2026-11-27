"""Hardware and device utilities: automatic CUDA detection with clean CPU fallback."""

from __future__ import annotations

import os
import platform
from typing import Any

import torch


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return CUDA device if available and preferred, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_info() -> dict[str, Any]:
    """Return a summary of local compute hardware and PyTorch environment."""
    device = get_device()
    info: dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count() or 1,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_count"] = torch.cuda.device_count()
    return info
