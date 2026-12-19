"""
Spherical maps with low distortion (ported from easy-synth).

[`spherize`][fiery.surf.functional.inflation.spherize] maps a surface onto a
sphere without distorting angles, but it distorts areas.
[`unfold_sphere`][] starts from that map and moves the vertices on the
sphere to balance the two, by minimising the symmetric Dirichlet energy of
the map (Smith & Schaefer, 2015):
`E = Σ_f a_f (|J_f|² + |J_f⁻¹|²) / (4 Σ_f a_f)`, with `J_f` the Jacobian
of the map in each triangle and `a_f` its area on the surface. It is 1
for an isometry, treats stretching and shrinking alike, and is infinite
for a collapsed triangle, so a map that starts without folds ends
without them.

The energy is minimised by L-BFGS, preconditioned by the stiffness
matrix of the energy at the current map, updated every few iterations
(as Rabinovich et al., 2017, and Claici et al., 2017).

FreeSurfer's `mris_sphere` has the same aim: it minimises the distortion
of distances and removes folds.

References
----------
1. Smith J, Schaefer S. "Bijective Parameterization with Free
   Boundaries." *ACM Transactions on Graphics* 34(4) (2015).
2. Rabinovich M, Poranne R, Panozzo D, Sorkine-Hornung O. "Scalable
   Locally Injective Mappings." *ACM Transactions on Graphics* 36(2)
   (2017).
3. Claici S, Bessmeltsev M, Schaefer S, Solomon J. "Isometry-Aware
   Preconditioning for Mesh Parameterization." *Computer Graphics Forum*
   36(5) (2017).
"""

from __future__ import annotations

import logging
import math
from typing import Callable

import torch
from torch.nn import functional as F

from .._linalg import conjugate_gradient, dot, has_splu, splu_solver
from ..topology import (
    Topology,
    TopologyLike,
    as_faces,
    as_topology,
    gather_rows,
)
from .geometry import face_areas, vertex_areas
from .inflation import spherize
from .operators import (
    VertexOperator,
    _edge_weights,
    cotangents,
    nested_dissection,
)

__all__ = ["sphere_distortion", "unfold_sphere"]

logger = logging.getLogger(__name__)

#: Smallest ratio of the areas of a triangle on the sphere and on the
#: surface that is not repaired in the first map.
_COLLAPSED = 1e-3


class _SymmetricDirichlet:
    """Symmetric Dirichlet energy of maps of a surface onto a sphere
    centred on 0, with the same total area."""

    def __init__(self, coords: torch.Tensor, topology: TopologyLike) -> None:
        self.faces = as_faces(topology)
        self.area = face_areas(coords, topology)
        self.total = self.area.sum()
        self.radius = float((self.total / (4 * math.pi)).sqrt())
        self.cot = cotangents(coords, topology)

    def project(self, sphere: torch.Tensor) -> torch.Tensor:
        """Move vertices radially onto the sphere."""
        return F.normalize(sphere, dim=-1).mul_(self.radius)

    def _triangles(self, sphere: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Edges opposite to each corner, centre, and for each triangle
        `a |J|²` and the signed ratio of its areas, `det J`."""
        p0, p1, p2 = (gather_rows(sphere, self.faces[:, k]) for k in range(3))
        centre = p0 + p1 + p2
        edges = (p2 - p1, p0 - p2, p1 - p0)
        stretch = sum(dot(e, e) * self.cot[:, k] for k, e in enumerate(edges))
        outward = F.normalize(centre, dim=-1)
        normal = torch.cross(edges[1], edges[2], dim=-1)
        det = dot(normal, outward) / (2 * self.area)
        return edges, centre, normal, stretch / 2, det

    def ratios(self, sphere: torch.Tensor) -> torch.Tensor:
        """Signed ratio of the areas of each triangle on the sphere and
        on the surface (negative: turned over)."""
        return self._triangles(sphere)[-1]

    def __call__(self, sphere: torch.Tensor) -> float:
        """Energy of a map (infinite if a triangle is turned over)."""
        *_, stretch, det = self._triangles(sphere)
        if not bool((det > 0).all()):
            return math.inf
        return float(dot(stretch, 1 + det**-2) / (4 * self.total))

    def gradient(self, sphere: torch.Tensor) -> torch.Tensor:
        """Gradient of the energy along the sphere, `(V, 3)`."""
        edges, centre, normal, stretch, det = self._triangles(sphere)
        scale = 1 / (4 * float(self.total))
        # dE = Σ (1 + det⁻²) d stretch - 2 stretch det⁻³ d det
        pull = (1 + det**-2).mul_(scale)[:, None] * self.cot
        push = (stretch * det**-3).mul_(-scale).div_(self.area)
        # det = normal · outward / 2a: through the normal, then the centre
        norm = centre.norm(dim=-1, keepdim=True)
        outward = centre / norm
        turn = normal - dot(normal, outward)[:, None] * outward
        turn = turn.div_(norm).mul_(push[:, None])
        out = torch.zeros_like(sphere)
        for k in range(3):
            # edge k + 1 ends at corner k, edge k + 2 starts from it
            after, before = (k + 1) % 3, (k + 2) % 3
            corner = edges[after] * pull[:, after, None]
            corner.sub_(edges[before] * pull[:, before, None])
            side = torch.cross(outward, edges[k], dim=-1)
            corner.addcmul_(side, push[:, None]).add_(turn)
            out.index_add_(0, self.faces[:, k], corner)
        return self.tangent(out, sphere)

    def tangent(self, x: torch.Tensor, sphere: torch.Tensor) -> torch.Tensor:
        """Part of vectors along the sphere."""
        return x - sphere * (dot(x, sphere) / self.radius**2)[:, None]

    def solver(
        self, sphere: torch.Tensor, topology: Topology
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Approximate inverse of the Hessian at a map: that of the
        stiffness matrix of the sphere weighted like the energy, plus a
        small mass (rotations do not change the energy)."""
        weight = (1 + self.ratios(sphere) ** -2) / (4 * self.total)
        cot = cotangents(sphere, topology) * weight[:, None]
        edges = _edge_weights(-cot, topology)
        mass = vertex_areas(sphere, topology)
        mass = mass * (1e-3 / self.radius**2 / float(self.total))
        matrix = VertexOperator(mass - edges.sum(-1), edges, topology)
        if has_splu():
            order = nested_dissection(sphere, topology)
            return splu_solver(matrix.to_sparse(), order)
        inverse = 1 / matrix.diagonal[:, None]
        return lambda rhs: conjugate_gradient(
            matrix, rhs, precond=lambda r: r * inverse, tol=1e-3, max_iter=1000
        )


def _repair(
    sphere: torch.Tensor,
    energy: _SymmetricDirichlet,
    topology: Topology,
    max_iter: int = 1000,
) -> torch.Tensor | None:
    """Move the vertices around folded or collapsed triangles to the
    centre of their neighbours until none is left (`None` if some
    remain)."""
    for _ in range(max_iter):
        bad = energy.ratios(sphere) < _COLLAPSED
        if not bool(bad.any()):
            return sphere
        move = sphere.new_zeros(len(sphere), 1)
        move[energy.faces[bad].reshape(-1)] = 1
        move = (topology.neighbor_sum(move) + move) > 0
        mean = energy.project(topology.neighbor_mean(sphere))
        sphere = torch.where(move, mean, sphere)
    return None


def unfold_sphere(
    coords: torch.Tensor,
    topology: TopologyLike,
    sphere: torch.Tensor | None = None,
    radius: float = 100.0,
    max_iter: int = 100,
    rtol: float = 1e-4,
    refresh: int = 10,
) -> torch.Tensor:
    """
    Map a closed surface of genus 0 onto a sphere, with low distortion of
    both areas and angles, and without folds.

    Computed in float64, on the CPU for devices that do not have it.

    Parameters
    ----------
    coords : (V, 3) tensor
        Surface whose areas and angles are kept.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces, oriented counterclockwise seen from
        outside.
    sphere : (V, 3) tensor, optional
        First map, centred on 0 (default: the conformal map of
        [`spherize`][fiery.surf.functional.inflation.spherize]). Its folds, if
        any, are repaired first; if they cannot be, it is returned as it
        is, with a warning.
    radius : float
        Radius of the sphere (FreeSurfer: 100 mm).
    max_iter : int
        Maximum number of iterations.
    rtol : float
        Stop when the energy decreases, over `refresh` iterations, by
        less than this fraction of its value.
    refresh : int
        Iterations between two updates of the preconditioner.

    Returns
    -------
    sphere : (V, 3) tensor
        Vertices on the sphere of radius `radius` centred on 0.
    """
    given = coords
    topology = as_topology(topology, len(coords))
    if coords.device.type == "mps":
        coords, topology = (
            coords.cpu(),
            Topology(topology.faces.cpu(), topology.nb_vertices),
        )
    coords = coords.double()
    if sphere is None:
        sphere = spherize(coords, topology)
    energy = _SymmetricDirichlet(coords, topology)
    first = energy.project(sphere.to(coords))
    x = _repair(first, energy, topology)
    if x is None:
        logger.warning("Sphere: the folds of the first map were not repaired")
        return (first * (radius / energy.radius)).to(given)

    value, gradient = energy(x), energy.gradient(x)
    reference = value
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for step in range(max_iter):
        if step % refresh == 0:
            if step and reference - value < rtol * reference:
                break
            reference, pairs = value, []
            solve = energy.solver(x, topology)
        direction = energy.tangent(_lbfgs_direction(gradient, pairs, solve), x)
        moved = _line_search(energy, x, direction, value, gradient)
        if moved is None:
            break
        previous = gradient
        value, gradient = energy(moved), energy.gradient(moved)
        pairs.append((moved - x, gradient - previous))
        x = moved
        logger.debug("Unfolding: step %d, energy %.5f", step + 1, value)
    return (x * (radius / energy.radius)).to(given)


def _line_search(
    energy: _SymmetricDirichlet,
    x: torch.Tensor,
    direction: torch.Tensor,
    value: float,
    gradient: torch.Tensor,
) -> torch.Tensor | None:
    """Move along `-direction`, halving the step until the energy
    decreases enough (`None` if it does not)."""
    slope = float(dot(direction.reshape(-1), gradient.reshape(-1)))
    rate = 1.0
    while rate > 1e-8:
        moved = energy.project(torch.add(x, direction, alpha=-rate))
        if energy(moved) <= value - 1e-4 * rate * slope:
            return moved
        rate /= 2
    return None


def _lbfgs_direction(
    gradient: torch.Tensor,
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    solve: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Two-loop recursion of L-BFGS, from the last moves and changes of
    gradient and an initial inverse Hessian."""

    def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return dot(a.reshape(-1), b.reshape(-1))

    pairs = [(s, y, inner(s, y)) for s, y in pairs]
    pairs = [(s, y, sy) for s, y, sy in pairs if sy > 0]
    out, rates = gradient.clone(), []
    for s, y, sy in reversed(pairs):
        rates.append(inner(s, out) / sy)
        out.sub_(y * rates[-1])
    out = solve(out)
    for (s, y, sy), rate in zip(pairs, reversed(rates)):
        out.add_(s * (rate - inner(y, out) / sy))
    return out


def sphere_distortion(
    coords: torch.Tensor, topology: TopologyLike, sphere: torch.Tensor
) -> dict[str, torch.Tensor]:
    """
    Distortion of each triangle by a spherical map, after scaling the
    sphere to the area of the surface.

    Parameters
    ----------
    coords : (V, 3) tensor
        Surface.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces, oriented counterclockwise seen from
        outside.
    sphere : (V, 3) tensor
        Vertices on a sphere centred on 0.

    Returns
    -------
    measures : dict[str, (F,) tensor]
        With `s1 ≥ s2` the stretches of the map in a triangle: `'area'`
        is `log2(s1 s2)` and `'shape'` is `log2(s1 / s2)` (both 0 for an
        isometry); `'folded'` says whether the triangle is turned over.
    """
    energy = _SymmetricDirichlet(coords, topology)
    *_, normal, stretch, det = energy._triangles(energy.project(sphere))
    area = normal.norm(dim=-1) / 2
    # same total area, of the flat triangles
    scale = energy.total / area.sum()
    size = area * scale / energy.area
    size = size.clamp_min(torch.finfo(size.dtype).tiny)
    stretch = stretch * scale
    # |J|² / det = s1 / s2 + s2 / s1
    ratio = (stretch / energy.area / size).clamp_min(2)
    shape = (ratio + (ratio * ratio - 4).sqrt()) / 2
    return {"area": size.log2(), "shape": shape.log2(), "folded": det <= 0}
