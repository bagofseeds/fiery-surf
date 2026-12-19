"""
Geometric multigrid on mesh pyramids: V-cycles and full multigrid for
symmetric positive definite operators on vertex fields, alone or as the
preconditioner of conjugate gradients.

Each level of a [`MeshPyramid`][fiery.surf.topology.MeshPyramid] has its
own operator (the same equation discretised on that level's mesh) and
its diagonal. A V-cycle smooths the error with damped Jacobi
iterations, moves the residual to the coarser level with the transpose
of the interpolation (`Pᵀ`: residuals of finite elements are integrated
quantities), solves there recursively, and corrects with the
interpolated coarse solution (`P`), then smooths again. With as many
smoothing iterations before and after, the cycle is a symmetric
operator, so that it can precondition conjugate gradients.

For tangent vector fields (velocities of spherical registration), pass
the tangent projection of each level: it is applied after each
smoothing step and each correction.

[`registration_multigrid`][] builds the multigrid of a Gauss–Newton
step of spherical registration, `(H + L) δ = g`, on icosphere levels,
with `L` a
[`FlowRegulariser`][fiery.surf.functional.regularisers.FlowRegulariser]
and `H` a field of `3 × 3` (or diagonal) curvatures of the data term.

References
----------
1. Briggs WL, Henson VE, McCormick SF. *A Multigrid Tutorial*, 2nd ed.
   SIAM (2000).
2. Ashburner J. "A fast diffeomorphic image registration algorithm."
   *NeuroImage* 38 (2007), 95–113 (full multigrid for the steps of
   DARTEL).
"""

from __future__ import annotations

from typing import Callable, Sequence

import torch

from ._compat import eigh
from ._linalg import conjugate_gradient, dot
from .functional.regularisers import FlowRegulariser, project_tangent
from .topology import MeshPyramid

__all__ = ["Multigrid", "registration_multigrid"]

Operator = Callable[[torch.Tensor], torch.Tensor]


class Multigrid:
    """
    Multigrid solver of `A x = b` on a mesh pyramid (see the
    [module][fiery.surf.multigrid]).

    Parameters
    ----------
    pyramid : MeshPyramid
    operators : sequence[callable]
        `x → A_l x` on each level (coarsest first), for `(V_l, C)` fields.
    diagonals : sequence[(V_l, C) or (V_l, C, C) tensor]
        Diagonal of each operator (positive), or its diagonal blocks
        (block-Jacobi smoothing, for coupled channels such as the
        components of tangent fields). Blocks may be singular along
        directions that the projections remove: they are made
        invertible by adding the mean of their eigenvalues in the null
        directions.
    projections : sequence[callable], optional
        Applied to the fields of each level after each smoothing step
        and correction (e.g. a tangent projection).
    smoothing : int
        Jacobi iterations before and after each coarse correction.
    damping : float
        Weight of the Jacobi updates.
    coarse_iterations : int
        Maximum number of conjugate-gradient iterations on the coarsest
        level (which should be solved accurately: an inexact coarse
        solve makes the cycle vary from one application to the next,
        which slows the conjugate gradients it preconditions).
    """

    def __init__(
        self,
        pyramid: MeshPyramid,
        operators: Sequence[Operator],
        diagonals: Sequence[torch.Tensor],
        projections: Sequence[Operator] | None = None,
        smoothing: int = 2,
        damping: float = 0.8,
        coarse_iterations: int = 200,
    ) -> None:
        if not (len(operators) == len(diagonals) == len(pyramid)):
            raise ValueError("Expected one operator and diagonal per level")
        self.pyramid = pyramid
        self.operators = list(operators)
        self.diagonals = list(diagonals)
        if projections is None:
            projections = [lambda x: x] * len(pyramid)
        self.projections = list(projections)
        self.smoothing = int(smoothing)
        self.damping = float(damping)
        self.coarse_iterations = int(coarse_iterations)
        self.inverses = [_inverse_diagonal(d) for d in self.diagonals]

    def _precondition(self, level: int, r: torch.Tensor) -> torch.Tensor:
        """`D⁻¹ r` (diagonal or blocks)."""
        inverse = self.inverses[level].to(r)
        if inverse.dim() == 3:
            return (inverse @ r[..., None])[..., 0]
        return r * inverse

    def _smooth(
        self, level: int, x: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        a, p = self.operators[level], self.projections[level]
        for _ in range(self.smoothing):
            x = p(x + self.damping * self._precondition(level, b - a(x)))
        return x

    def vcycle(
        self,
        rhs: torch.Tensor,
        level: int = -1,
        init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        One V-cycle from a level down to the coarsest and back.

        Parameters
        ----------
        rhs : (V_level, C) tensor
        level : int
            Default: the finest.
        init : (V_level, C) tensor, optional
            Starting point (default: 0).

        Returns
        -------
        x : (V_level, C) tensor
        """
        level = level % len(self.pyramid)
        project = self.projections[level]
        rhs = project(rhs)
        x = torch.zeros_like(rhs) if init is None else init
        if level == 0:
            # the channels may be coupled (tangent fields): one system
            shape = rhs.shape

            def matvec(y: torch.Tensor) -> torch.Tensor:
                y = project(y.reshape(shape))
                return project(self.operators[0](y)).reshape(-1, 1)

            out = conjugate_gradient(
                matvec,
                rhs.reshape(-1, 1),
                init=x.reshape(-1, 1),
                precond=lambda r: project(
                    self._precondition(0, r.reshape(shape))
                ).reshape(-1, 1),
                tol=1e-12,
                max_iter=self.coarse_iterations,
            )
            return out.reshape(shape)
        x = self._smooth(level, x, rhs)
        residual = rhs - self.operators[level](x)
        link = self.pyramid.map_to(level)
        coarse = self.vcycle(link.interpolate_transpose(residual), level - 1)
        x = project(x + link.upsample(coarse))
        return self._smooth(level, x, rhs)

    def solve(
        self,
        rhs: torch.Tensor,
        init: torch.Tensor | None = None,
        tol: float = 1e-6,
        max_iter: int = 50,
        method: str = "pcg",
        return_iterations: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, int]:
        """
        Solve `A x = b` on the finest level.

        Parameters
        ----------
        rhs : (V, C) tensor
        init : (V, C) tensor, optional
        tol : float
            Stop when `‖b - A x‖ ≤ tol ‖b‖`.
        max_iter : int
            Maximum number of iterations (preconditioned conjugate
            gradients) or cycles.
        method : {'pcg', 'vcycle', 'fmg'}
            Conjugate gradients preconditioned by a V-cycle (robust),
            repeated V-cycles, or full multigrid (the coarse solutions
            interpolated as starting points of the finer levels, then
            V-cycles).
        return_iterations : bool
            Also return the number of iterations.

        Returns
        -------
        x : (V, C) tensor
        iterations : int, if `return_iterations`
        """
        if method not in ("pcg", "vcycle", "fmg"):
            raise ValueError(f"Unknown method {method!r} (pcg, vcycle or fmg)")
        finest = len(self.pyramid) - 1
        a, project = self.operators[finest], self.projections[finest]
        rhs = project(rhs)
        norm = float(dot(rhs.reshape(-1), rhs.reshape(-1)).sqrt())
        if norm == 0:
            out = torch.zeros_like(rhs)
            return (out, 0) if return_iterations else out
        if method == "pcg":
            return self._pcg(rhs, init, tol, max_iter, norm, return_iterations)
        x = torch.zeros_like(rhs) if init is None else project(init)
        if method == "fmg" and init is None:
            x = self._fmg_start(rhs)
        iterations = 0
        for iterations in range(1, max_iter + 1):
            residual = rhs - a(x)
            if float(residual.norm()) <= tol * norm:
                iterations -= 1
                break
            x = project(x + self.vcycle(residual))
        return (x, iterations) if return_iterations else x

    def _fmg_start(self, rhs: torch.Tensor) -> torch.Tensor:
        """Full multigrid: solve on the coarsest level, interpolate, one
        V-cycle per level."""
        rhs_levels = [rhs]
        for level in range(len(self.pyramid) - 1, 0, -1):
            link = self.pyramid.map_to(level)
            rhs_levels.insert(0, link.interpolate_transpose(rhs_levels[0]))
        x = self.vcycle(rhs_levels[0], 0)
        for level in range(1, len(self.pyramid)):
            x = self.projections[level](self.pyramid.map_to(level).upsample(x))
            residual = rhs_levels[level] - self.operators[level](x)
            x = self.projections[level](x + self.vcycle(residual, level))
        return x

    def _pcg(
        self,
        rhs: torch.Tensor,
        init: torch.Tensor | None,
        tol: float,
        max_iter: int,
        norm: float,
        return_iterations: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, int]:
        finest = len(self.pyramid) - 1
        a, project = self.operators[finest], self.projections[finest]
        x = torch.zeros_like(rhs) if init is None else project(init)
        r = rhs - a(x)
        z = self.vcycle(r)
        p = z.clone()
        rz = float((r * z).sum())
        iterations = 0
        for iterations in range(1, max_iter + 1):
            if float(r.norm()) <= tol * norm:
                iterations -= 1
                break
            q = a(p)
            step = rz / float((p * q).sum())
            x = x + step * p
            r = r - step * q
            z = self.vcycle(r)
            rz, previous = float((r * z).sum()), rz
            p = z + (rz / previous) * p
        x = project(x)
        return (x, iterations) if return_iterations else x


def _inverse_diagonal(diagonal: torch.Tensor) -> torch.Tensor:
    """Reciprocal of a diagonal, or inverses of blocks made invertible
    along their null directions."""
    if diagonal.dim() < 3:
        return diagonal.reciprocal()
    values, vectors = eigh(diagonal)
    scale = values.clamp_min(0).mean(-1, keepdim=True)
    tiny = 1e-8 * scale
    values = torch.where(values > tiny, values, scale.expand_as(values))
    return (
        vectors
        @ torch.diag_embed(values.reciprocal())
        @ vectors.transpose(-1, -2)
    )


def registration_multigrid(
    pyramid: MeshPyramid,
    spheres: Sequence[torch.Tensor],
    hessian: torch.Tensor | None = None,
    **regulariser,
) -> Multigrid:
    """
    Multigrid of a Gauss–Newton step of spherical registration,
    `(H + L) δ = g`, on the levels of an icosphere pyramid.

    Parameters
    ----------
    pyramid : MeshPyramid
        E.g. `MeshPyramid.icosphere(level)`.
    spheres : sequence[(V_l, 3) tensor]
        Vertices of each level, on the sphere of the registration (the
        vertices returned with the pyramid, times the radius).
    hessian : (V, 3, 3) or (V, 3) tensor, optional
        Curvature of the data term at the vertices of the finest level
        (integrated: times the vertex areas), full `3 × 3` blocks or
        their diagonals. It is moved to the coarser levels with `Pᵀ`.
    **regulariser
        Weights of the
        [`FlowRegulariser`][fiery.surf.functional.regularisers.FlowRegulariser]
        (`absolute`, `membrane`, `bending`, `lame`).

    Returns
    -------
    multigrid : Multigrid
        `multigrid.solve(g)` gives the tangent step `δ` (`(V, 3)`).
    """
    levels = len(pyramid)
    hessians: list[torch.Tensor | None] = [None] * levels
    if hessian is not None:
        if hessian.dim() == 2:
            hessian = torch.diag_embed(hessian)
        hessians[-1] = hessian
        for level in range(levels - 1, 0, -1):
            flat = hessians[level].reshape(-1, 9)
            coarse = pyramid.map_to(level).interpolate_transpose(flat)
            hessians[level - 1] = coarse.reshape(-1, 3, 3)
    operators, diagonals, projections = [], [], []
    for level in range(levels):
        coords = spheres[level]
        reg = FlowRegulariser(coords, pyramid[level], **regulariser)
        h = hessians[level]
        blocks = reg.block_diagonal()
        if h is not None:
            h = h.to(coords)
            n = reg.normals
            eye = torch.eye(3, dtype=coords.dtype, device=coords.device)
            proj = eye - n[:, :, None] * n[:, None, :]
            blocks = blocks + proj @ h @ proj
        operators.append(_with_hessian(reg, h))
        diagonals.append(blocks)
        normals = reg.normals
        projections.append(lambda x, n=normals: project_tangent(x, n.to(x)))
    return Multigrid(pyramid, operators, diagonals, projections)


def _with_hessian(
    reg: FlowRegulariser, hessian: torch.Tensor | None
) -> Operator:
    if hessian is None:
        return reg

    def apply(x: torch.Tensor) -> torch.Tensor:
        return reg(x) + reg.project((hessian @ x[..., None])[..., 0])

    return apply
