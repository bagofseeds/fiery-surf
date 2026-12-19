"""
Flattening of surface patches: maps of meshes with the topology of a
disc onto the plane.

[`flatten_disc`][] fixes the boundary of the patch on a circle (by
arc length) and places each interior vertex at a weighted mean of its
neighbours, which is a linear system:

- `'uniform'` weights (Tutte's embedding): every triangle keeps its
  orientation (the map is bijective), whatever the geometry, but angles
  and areas are distorted;
- `'cotangent'` weights (a discrete harmonic map, Pinkall and Polthier):
  closer to a conformal map, but triangles with obtuse angles can flip;
  on the intrinsic Delaunay triangulation (`delaunay=True`), its weights
  are non-negative and it is bijective too.

The distortion of the result is measured by
[`distortion`][fiery.surf.functional.differential.distortion]. Closed
surfaces of genus 0 are flattened by mapping them to a sphere
([`spherize`][fiery.surf.functional.inflation.spherize]), then to the
plane with a [projection][fiery.surf.projections] (stereographic for a
conformal map, Lambert azimuthal for an equal-area one).

References
----------
1. Tutte WT. "How to Draw a Graph." *Proceedings of the London
   Mathematical Society* 13 (1963), 743–767.
2. Floater MS, Hormann K. "Surface Parameterization: a Tutorial and
   Survey." *Advances in Multiresolution for Geometric Modelling*
   (2005), 157–186.
"""

from __future__ import annotations

import math

import torch

from .._linalg import conjugate_gradient, has_splu, splu_solver
from ..topology import TopologyLike, as_topology
from .geometry import surface_area
from .operators import VertexOperator, nested_dissection, stiffness

__all__ = ["flatten_disc"]


def flatten_disc(
    coords: torch.Tensor,
    topology: TopologyLike,
    weights: str = "cotangent",
    solver: str = "auto",
    delaunay: bool = False,
    tol: float = 1e-10,
    max_iter: int = 10000,
) -> torch.Tensor:
    """
    Map a surface patch with the topology of a disc onto a disc of the
    plane (see the [module][fiery.surf.functional.parametrization]).

    The boundary goes to the circle of the same area as the patch,
    counterclockwise (so that triangles keep their orientation), with
    distances along it proportional to lengths along the boundary.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces: connected, of genus 0, with a single
        boundary.
    weights : {'cotangent', 'uniform'}
        Harmonic map, or Tutte's embedding.
    delaunay : bool
        For the harmonic map: cotangent weights of the intrinsic
        Delaunay triangulation, which are non-negative (the map is then
        bijective, as Tutte's, and close to conformal).
    solver : {'auto', 'direct', 'cg'}
        Factorise the matrix (needs SciPy and, on Linux, torch 2.0) or
        conjugate gradient. `'auto'`: direct if possible.
    tol, max_iter : float, int
        Of the conjugate gradient.

    Returns
    -------
    uv : (V, 2) tensor
    """
    if weights not in ("cotangent", "uniform"):
        raise ValueError(f"Unknown weights {weights!r} (cotangent or uniform)")
    if solver not in ("auto", "direct", "cg"):
        raise ValueError(f"Unknown solver {solver!r} (auto, direct or cg)")
    topology = as_topology(topology, len(coords))
    if topology.nb_components != 1 or topology.nb_boundaries != 1:
        raise ValueError(
            "Expected a mesh in one piece with one boundary, got "
            f"{topology.nb_components} components and "
            f"{topology.nb_boundaries} boundaries"
        )
    if topology.genus != 0:
        raise ValueError(
            f"Expected a disc (genus 0), got genus {topology.genus}"
        )
    nv = len(coords)
    loop = topology.boundary_loops[0].to(coords.device)

    # boundary on a circle, by arc length
    ends = coords[loop.roll(-1)]
    lengths = (ends - coords[loop]).norm(dim=-1)
    angle = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)[:-1]])
    angle = angle * (2 * math.pi / lengths.sum())
    radius = math.sqrt(float(surface_area(coords, topology)) / math.pi)
    uv = coords.new_zeros(nv, 2)
    uv[loop, 0] = radius * torch.cos(angle)
    uv[loop, 1] = radius * torch.sin(angle)

    # interior: weighted means of the neighbours (L uv = 0 inside)
    if weights == "cotangent":
        laplacian = stiffness(coords, topology, delaunay)
    else:
        used = (topology.neighbors < nv).to(coords)
        laplacian = VertexOperator(used.sum(-1), -used, topology)
    interior = torch.ones(nv, dtype=torch.bool, device=coords.device)
    interior[loop] = False
    rhs = -laplacian(uv)
    rhs[~interior] = 0
    mask = interior[:, None].to(coords)
    direct = has_splu() if solver == "auto" else solver == "direct"
    if direct:
        # boundary rows and columns replaced by the identity
        restricted = _restrict(laplacian, interior)
        order = nested_dissection(coords, topology)
        solution = splu_solver(restricted.to_sparse(), order)(rhs)
    else:
        diagonal = torch.where(
            interior, laplacian.diagonal, torch.ones_like(laplacian.diagonal)
        )
        inverse_diagonal = diagonal[:, None].reciprocal()
        solution = conjugate_gradient(
            lambda y: laplacian(y * mask) * mask + y * (1 - mask),
            rhs,
            precond=lambda r: r * inverse_diagonal,
            tol=tol,
            max_iter=max_iter,
        )
    return torch.where(interior[:, None], solution, uv)


def _restrict(
    operator: VertexOperator, interior: torch.Tensor
) -> VertexOperator:
    """The operator between interior vertices, and the identity on the
    others."""
    topology = operator.topology
    neighbors = topology.neighbors.to(interior.device)
    padded = torch.cat([interior, interior.new_zeros(1)])
    keep = interior[:, None] & padded[neighbors]
    weights = torch.where(
        keep, operator.weights, torch.zeros_like(operator.weights)
    )
    diagonal = torch.where(
        interior, operator.diagonal, torch.ones_like(operator.diagonal)
    )
    return VertexOperator(diagonal, weights, topology)
