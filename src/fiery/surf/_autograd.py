"""Jacobians of pointwise functions by automatic differentiation."""

from __future__ import annotations

from typing import Callable

import torch

__all__ = ["pointwise_jacobian"]


def pointwise_jacobian(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    create_graph: bool = False,
) -> torch.Tensor:
    """
    Jacobian of a function applied point by point (each output point
    depends only on the same input point), by automatic
    differentiation: one backward pass per output coordinate.

    Parameters
    ----------
    fn : callable
        `(..., N) → (..., M)`, point by point.
    x : (..., N) tensor
    create_graph : bool
        Keep the graph, to differentiate the Jacobian.

    Returns
    -------
    jacobian : (..., M, N) tensor
    """
    with torch.enable_grad():
        if create_graph and x.requires_grad:
            inputs = x
        else:
            inputs = x.detach().requires_grad_()
        out = fn(inputs)
        rows = []
        for i in range(out.shape[-1]):
            (grad,) = torch.autograd.grad(
                out[..., i].sum(),
                inputs,
                create_graph=create_graph,
                retain_graph=True,
            )
            rows.append(grad)
    return torch.stack(rows, -2)
