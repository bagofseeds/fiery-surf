"""Helpers shared by the tests."""

from __future__ import annotations

import torch


def meshgrid_ij(*tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """`torch.meshgrid` with matrix indexing, on every torch version."""
    try:
        return torch.meshgrid(*tensors, indexing="ij")
    except TypeError:  # torch < 1.10: 'ij' is the only behaviour
        return torch.meshgrid(*tensors)


def mps_available() -> bool:
    """Whether an Apple GPU can be used."""
    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def eigvalsh(matrix: torch.Tensor) -> torch.Tensor:
    """Eigenvalues of a symmetric matrix, on every torch version."""
    linalg = getattr(torch, "linalg", None)
    if linalg is not None and hasattr(linalg, "eigvalsh"):
        return linalg.eigvalsh(matrix)
    return torch.symeig(matrix)[0]  # torch < 1.8
