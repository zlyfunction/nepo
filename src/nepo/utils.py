"""Device, timing, random-seed, and MPS-safe tensor utilities for NePO."""

from __future__ import annotations

import random
import time
from contextlib import contextmanager
from typing import Iterator

import numpy as np
import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Select the best available compute device (cuda > mps > cpu) or validate preferred."""
    if preferred is not None and preferred != "auto":
        dev = torch.device(preferred)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        return dev
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device | str) -> None:
    """Synchronize asynchronous device execution for accurate wall-clock timing."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        torch.mps.synchronize()


@contextmanager
def device_timer(device: torch.device | str) -> Iterator[list[float]]:
    """Measure synchronized elapsed wall-clock seconds into a 1-element list."""
    elapsed = [0.0]
    sync_device(device)
    t0 = time.perf_counter()
    try:
        yield elapsed
    finally:
        sync_device(device)
        elapsed[0] = time.perf_counter() - t0


def seed_everything(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_2d_rotation_matrix(angle: float | torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Construct a 2x2 SO(2) rotation matrix."""
    if isinstance(angle, torch.Tensor):
        c = torch.cos(angle)
        s = torch.sin(angle)
    else:
        t = torch.tensor(angle, device=device, dtype=dtype)
        c = torch.cos(t)
        s = torch.sin(t)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=-2)
