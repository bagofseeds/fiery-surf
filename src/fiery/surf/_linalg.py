"""
Linear algebra for the surface code: dot products, and solvers for the
large sparse systems of inflation and spherical maps.

- [`dot`][fiery.surf._linalg.dot]: dot product along a dimension;
- [`conjugate_gradient`][fiery.surf._linalg.conjugate_gradient]:
  preconditioned conjugate gradient for symmetric positive definite
  operators given as functions;
- [`splu_solver`][fiery.surf._linalg.splu_solver]: direct solver for
  sparse symmetric positive definite matrices (needs SciPy).
"""

from __future__ import annotations

import importlib.util
import sys
from typing import Callable

import torch

from ._compat import TORCH_VERSION, movedim

__all__ = ["conjugate_gradient", "dot", "has_splu", "splu_solver"]


def dot(a: torch.Tensor, b: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Dot product along a dimension, without the elementwise product in
    memory (as `(a * b).sum(dim)` would have).

    Parameters
    ----------
    a, b : tensor
        Broadcastable shapes.
    dim : int
        Dimension to reduce.

    Returns
    -------
    dot : tensor
        `a` and `b` without `dim`.
    """
    if a.shape != b.shape:  # older einsum does not broadcast `...`
        a, b = torch.broadcast_tensors(a, b)
    if dim not in (-1, a.dim() - 1):
        a, b = movedim(a, dim, -1), movedim(b, dim, -1)
    return torch.einsum("...i,...i->...", a, b)


#: Whether SuperLU is safe to call. With torch 1.8.1 on Linux, it crashed
#: the interpreter on some machines, for a reason we did not find; 2.0 is
#: the next version tested on Linux.
_SPLU_IS_SAFE = not sys.platform.startswith("linux") or TORCH_VERSION >= (2, 0)


def has_splu() -> bool:
    """Whether [`splu_solver`][] is available: SciPy is installed, and (on
    Linux) torch is 2.0 or later."""
    return _SPLU_IS_SAFE and importlib.util.find_spec("scipy") is not None


def splu_solver(
    matrix: torch.Tensor, order: torch.Tensor | None = None
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Direct solver for a sparse symmetric positive definite matrix, from
    its LU factorisation.

    Uses SciPy (SuperLU), on the CPU and in float64 whatever the device
    and data type of the inputs.

    Parameters
    ----------
    matrix : (N, N) sparse COO tensor
    order : (N,) int64 tensor, optional
        Order in which to eliminate the unknowns, on which the time and
        memory of the factorisation depend (for a mesh:
        [`nested_dissection`][fiery.surf.functional.operators.nested_dissection]).
        Default: SuperLU's (COLAMD).

    Returns
    -------
    solve : callable
        `b -> A⁻¹ b`, for `(N, C)` tensors (on the device and in the data
        type of `b`).

    Raises
    ------
    ImportError
        If SciPy is not installed.
    RuntimeError
        On Linux, if torch is older than 2.0 (see [`has_splu`][]).
    """
    if not _SPLU_IS_SAFE:
        raise RuntimeError("On Linux, direct solves need torch 2.0 or later")
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    matrix = matrix.detach().cpu().coalesce()
    indices = matrix.indices()
    if order is not None:
        order = order.cpu()
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order))
        indices = rank[indices]
    entries = matrix.values().double().numpy(), indices.numpy()
    # positive definite: no pivoting, which would add fill-in
    lu = splu(
        coo_matrix(entries, tuple(matrix.shape)).tocsc(),
        permc_spec="COLAMD" if order is None else "NATURAL",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )

    def solve(rhs: torch.Tensor) -> torch.Tensor:
        b = rhs.detach().cpu().double()
        if order is None:
            return torch.as_tensor(lu.solve(b.numpy())).to(rhs)
        out = torch.empty_like(b)
        out[order] = torch.as_tensor(lu.solve(b[order].numpy()))
        return out.to(rhs)

    return solve


def conjugate_gradient(
    matvec: Callable[[torch.Tensor], torch.Tensor],
    rhs: torch.Tensor,
    init: torch.Tensor | None = None,
    precond: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tol: float = 1e-6,
    max_iter: int = 100,
) -> torch.Tensor:
    """
    Solve `A x = b` for a symmetric positive definite `A` by the
    (preconditioned) conjugate gradient method.

    The columns of `b` (its last dimension) are solved for together, as
    independent systems that share `A`: each has its own step sizes, and
    the iterations stop when all have converged.

    Parameters
    ----------
    matvec : callable
        `x -> A x`, for `(N, C)` tensors.
    rhs : (N, C) tensor
        `b`.
    init : (N, C) tensor, optional
        Initial guess (default: 0), e.g. the previous solution of a
        sequence of close systems.
    precond : callable, optional
        `r -> P⁻¹ r`, an approximate inverse of `A` (e.g. the inverse of
        its diagonal: Jacobi).
    tol : float
        Stop when `‖b - A x‖ ≤ tol ‖b‖` for every column.
    max_iter : int
        Maximum number of iterations.

    Returns
    -------
    x : (N, C) tensor
    """
    if init is None:
        x = torch.zeros_like(rhs)
        residual = rhs.clone()
    else:
        x = init.clone()
        residual = matvec(x).neg_().add_(rhs)
    bound = dot(rhs, rhs, 0).mul_(tol**2)
    z = residual if precond is None else precond(residual)
    direction = z.clone()
    rz = dot(residual, z, 0)
    tiny = torch.finfo(rhs.dtype).tiny
    for _ in range(max_iter):
        if bool((dot(residual, residual, 0) <= bound).all()):
            break
        product = matvec(direction)
        step = rz / dot(direction, product, 0).clamp_min_(tiny)
        x.addcmul_(direction, step)
        residual.addcmul_(product, step, value=-1)
        del product
        z = residual if precond is None else precond(residual)
        rz, rz_prev = dot(residual, z, 0), rz
        direction.mul_(rz / rz_prev.clamp_min_(tiny)).add_(z)
    return x
