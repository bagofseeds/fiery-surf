"""
Fallbacks for older torch versions (the floor is torch 1.4).

Each helper uses the native function when torch has it, and an
equivalent built from older operations otherwise.
"""

from __future__ import annotations

import torch

__all__ = [
    "HAS",
    "TORCH_VERSION",
    "amax",
    "amin",
    "floor_divide",
    "hypot",
    "inv",
    "maximum",
    "minimum",
    "movedim",
    "searchsorted",
]


def _version() -> tuple[int, int]:
    numbers = []
    for part in torch.__version__.split("+")[0].split(".")[:2]:
        digits = "".join(c for c in part if c.isdigit())
        numbers.append(int(digits or 0))
    return tuple(numbers)  # type: ignore[return-value]


TORCH_VERSION = _version()
"""`(major, minor)` version of the installed torch."""

# Features that older versions lack (checked once; the tests turn them
# off to run the fallbacks)
_linalg = getattr(torch, "linalg", None)
HAS = {
    "minimum": hasattr(torch, "minimum"),
    "maximum": hasattr(torch, "maximum"),
    "hypot": hasattr(torch, "hypot"),
    "searchsorted": hasattr(torch, "searchsorted"),
    "movedim": hasattr(torch.Tensor, "movedim"),
    "amax": hasattr(torch.Tensor, "amax"),
    "amin": hasattr(torch.Tensor, "amin"),
    "rounding_mode": TORCH_VERSION >= (1, 8),
    "linalg.inv": _linalg is not None and hasattr(_linalg, "inv"),
}
del _linalg


def minimum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise minimum (`torch.minimum`, torch ≥ 1.7)."""
    if HAS["minimum"]:
        return torch.minimum(a, b)
    return torch.min(a, b)


def maximum(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise maximum (`torch.maximum`, torch ≥ 1.7)."""
    if HAS["maximum"]:
        return torch.maximum(a, b)
    return torch.max(a, b)


def amax(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Maximum along a dimension, values only (`amax`, torch ≥ 1.7)."""
    if HAS["amax"]:
        return x.amax(dim)
    return x.max(dim).values


def amin(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Minimum along a dimension, values only (`amin`, torch ≥ 1.7)."""
    if HAS["amin"]:
        return x.amin(dim)
    return x.min(dim).values


def movedim(x: torch.Tensor, source: int, destination: int) -> torch.Tensor:
    """Move one dimension (`Tensor.movedim`, torch ≥ 1.7)."""
    if HAS["movedim"]:
        return x.movedim(source, destination)
    order = list(range(x.dim()))
    source, destination = source % x.dim(), destination % x.dim()
    order.insert(destination, order.pop(source))
    return x.permute(order)


def floor_divide(a: torch.Tensor, b: int) -> torch.Tensor:
    """Floor division of non-negative integers (`rounding_mode`, torch ≥
    1.8; older `//` truncates, which is the same for non-negative
    values)."""
    if HAS["rounding_mode"]:
        return torch.div(a, b, rounding_mode="floor")
    return a // b


def hypot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """`sqrt(a² + b²)` (`torch.hypot`, torch ≥ 1.7)."""
    if HAS["hypot"]:
        return torch.hypot(a, b)
    scale = maximum(a.abs(), b.abs())
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    return scale * ((a / safe) ** 2 + (b / safe) ** 2).sqrt()


def inv(a: torch.Tensor) -> torch.Tensor:
    """Matrix inverse (`torch.linalg.inv`, torch ≥ 1.8)."""
    if HAS["linalg.inv"]:
        return torch.linalg.inv(a)
    return torch.inverse(a)


def searchsorted(
    sorted_keys: torch.Tensor, query: torch.Tensor
) -> torch.Tensor:
    """
    Index of the first key `>= query` (`torch.searchsorted` with
    `right=False`, torch ≥ 1.6), for 1D integer tensors.

    The fallback sorts keys and queries together, with each query placed
    before the keys equal to it: the number of keys before a query is its
    position in the merged order minus the number of queries before it.
    """
    if HAS["searchsorted"]:
        return torch.searchsorted(sorted_keys, query)
    keys = sorted_keys.reshape(-1)
    shape, query = query.shape, query.reshape(-1)
    merged = torch.cat([keys * 2 + 1, query * 2])
    order = torch.argsort(merged)
    position = torch.empty_like(order)
    position[order] = torch.arange(len(order), device=order.device)
    qpos = position[len(keys) :]
    # queries before each one: its rank among the queries
    qorder = torch.argsort(qpos)
    rank = torch.empty_like(qorder)
    rank[qorder] = torch.arange(len(qorder), device=qorder.device)
    return (qpos - rank).reshape(shape)
