"""Device selection utilities for PyTorch."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def get_device() -> "torch.device":
    """Return the best available PyTorch device (CUDA > MPS > CPU).

    Returns
    -------
    torch.device
        Selected device.

    Notes
    -----
    Import torch lazily so the module can be imported even when torch
    is not installed (e.g. during pure-ML workflows).
    """
    import torch

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        logger.info("Using CUDA device: %s", gpu_name)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using Apple MPS device")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")

    return device
