"""
Differential geometry of triangle meshes: tangent frames, Jacobians and
metric tensors of maps between meshes, distortion, gradient and
divergence, and geodesic distances.

Maps between meshes
-------------------
Two embeddings of the same topology — a surface and its inflated,
spherical or flattened version, the plane coordinates `(u, v)` of a
chart and the surface they parametrise, two surfaces of a hemisphere —
define a piecewise-linear map from one to the other, linear on each
triangle. Its Jacobian `J` on a triangle maps the tangent plane of the
source triangle to the target:

- for a 3D source, tangent vectors are written in the orthonormal frame
  `(e1, e2)` of the source triangle (see [`face_frames`][]), or in
  ambient coordinates with `frame='ambient'`;
- for a 2D source (a chart), in its own coordinates `(u, v)`.

The metric tensor `g = Jᵀ J` (2 × 2) is the target's metric pulled back
onto the source: with a chart as source, it is the first fundamental
form of the surface in the chart's coordinates. Its eigenvalues are the
squared singular values `σ1 ≥ σ2` of `J`, from which the distortion of
the map follows (see [`distortion`][]): `σ1 σ2` is the ratio of areas,
`σ1 / σ2` the ratio of the axes of the ellipse that a small circle is
mapped to (1 for a conformal map), and `σ1 = σ2 = 1` for an isometry.

Fields
------
Scalar fields are piecewise linear (values at the vertices); their
gradients are constant on each triangle. [`divergence`][] is the adjoint
of [`gradient`][] (integrated over the dual cell of each vertex), so that
`divergence(gradient(f)) = -S f`, with `S` the stiffness matrix
(cotangent Laplacian) of
[`stiffness`][fiery.surf.functional.operators.stiffness].

References
----------
1. Crane K, Weischedel C, Wardetzky M. "Geodesics in Heat: A New
   Approach to Computing Distance Based on Heat Flow." *ACM Transactions
   on Graphics* 32 (2013), 152.
2. Hormann K, Lévy B, Sheffer A. "Mesh Parameterization: Theory and
   Practice." *SIGGRAPH Course Notes* (2007).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .._linalg import conjugate_gradient, has_splu, splu_solver
from ..topology import TopologyLike, as_faces, as_topology, gather_rows
from .geometry import _scatter_corners, face_areas
from .operators import VertexOperator, mass, nested_dissection, stiffness

__all__ = [
    "Distortion",
    "distortion",
    "divergence",
    "face_frames",
    "face_to_vertex",
    "geodesic_distance",
    "gradient",
    "jacobians",
    "metric_tensors",
    "singular_values",
    "vertex_to_face",
]


# ---------------------------------------------------------------------------
#   Frames and edges
# ---------------------------------------------------------------------------


def face_frames(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Orthonormal tangent frame of each triangle: `e1` along its first
    edge `v1 - v0`, and `e2 = n × e1`, with `n` its unit normal (so that
    `(e1, e2, n)` is right-handed).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    frames : (..., F, 3, 2) tensor
        `e1` and `e2` as columns.
    """
    a, b = _edges(coords, topology)
    e1 = F.normalize(a, dim=-1)
    normal = F.normalize(torch.cross(a, b, dim=-1), dim=-1)
    e2 = torch.cross(normal, e1, dim=-1)
    return torch.stack([e1, e2], -1)


def _edges(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor]:
    faces = as_faces(topology)
    v0 = gather_rows(coords, faces[:, 0])
    return (
        gather_rows(coords, faces[:, 1]) - v0,
        gather_rows(coords, faces[:, 2]) - v0,
    )


def _edge_matrix(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """`[v1 - v0, v2 - v0]` as columns: `(..., F, D, 2)`."""
    a, b = _edges(coords, topology)
    return torch.stack([a, b], -1)


def _local_edges(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Edges of each triangle in 2D: in its tangent frame (3D coords,
    frames returned) or as they are (2D coords, no frames)."""
    edges = _edge_matrix(coords, topology)
    if coords.shape[-1] == 2:
        return edges, None
    if coords.shape[-1] != 3:
        raise ValueError(
            f"Expected 2D or 3D coordinates, got {coords.shape[-1]}D"
        )
    frames = face_frames(coords, topology)
    return frames.transpose(-1, -2) @ edges, frames


def _inverse2(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse and determinant of `(..., 2, 2)` matrices (closed form)."""
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    adjugate = torch.stack(
        [
            torch.stack([a[..., 1, 1], -a[..., 0, 1]], -1),
            torch.stack([-a[..., 1, 0], a[..., 0, 0]], -1),
        ],
        -2,
    )
    return adjugate / det[..., None, None], det


# ---------------------------------------------------------------------------
#   Jacobians, metrics, distortion
# ---------------------------------------------------------------------------


def jacobians(
    source: torch.Tensor,
    target: torch.Tensor,
    topology: TopologyLike,
    frame: str = "local",
) -> torch.Tensor:
    """
    Jacobian, on each triangle, of the piecewise-linear map from one
    embedding of a mesh to another (see the
    [module][fiery.surf.functional.differential]).

    Parameters
    ----------
    source : (..., V, 2 or 3) tensor
        Coordinates the map starts from: a surface, or a chart `(u, v)`.
    target : (..., V, 2 or 3) tensor
        Coordinates it goes to.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    frame : {'local', 'ambient'}
        For a 3D source, write source tangent vectors in the frame of
        each source triangle (`'local'`: `J` is `(Dt, 2)`, see
        [`face_frames`][]) or in ambient coordinates (`'ambient'`: `J`
        is `(Dt, 3)`, zero along the normal of the source triangle).

    Returns
    -------
    jacobians : (..., F, Dt, 2) or (..., F, Dt, 3) tensor
    """
    if frame not in ("local", "ambient"):
        raise ValueError(f"Unknown frame {frame!r} (local or ambient)")
    local, frames = _local_edges(source, topology)
    inverse, _ = _inverse2(local)
    jac = _edge_matrix(target, topology) @ inverse
    if frame == "ambient" and frames is not None:
        jac = jac @ frames.transpose(-1, -2)
    return jac


def metric_tensors(
    source: torch.Tensor, target: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Metric of the target pulled back onto the source, on each triangle:
    `g = Jᵀ J`, in the frame of the source triangle (3D source) or in
    the source's coordinates (2D source).

    With a chart `(u, v)` as source and a surface as target, it is the
    first fundamental form `[[E, F], [F, G]]` of the surface in the
    chart; with a surface as source, `g = I` where the map is an
    isometry.

    Parameters
    ----------
    source : (..., V, 2 or 3) tensor
    target : (..., V, 2 or 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    metrics : (..., F, 2, 2) tensor
    """
    jac = jacobians(source, target, topology)
    return jac.transpose(-1, -2) @ jac


def singular_values(metrics: torch.Tensor) -> torch.Tensor:
    """
    Singular values `σ1 ≥ σ2 ≥ 0` of Jacobians, from their metric
    tensors `g = Jᵀ J` (closed form for 2 × 2 symmetric matrices).

    Parameters
    ----------
    metrics : (..., 2, 2) tensor

    Returns
    -------
    sigma : (..., 2) tensor
    """
    a, b, d = metrics[..., 0, 0], metrics[..., 0, 1], metrics[..., 1, 1]
    half_trace = (a + d) / 2
    gap = (((a - d) / 2) ** 2 + b * b).sqrt()
    large = half_trace + gap
    small = (half_trace - gap).clamp_min(0)
    return torch.stack([large, small], -1).sqrt()


class Distortion(NamedTuple):
    """Distortion of a map on each triangle (see [`distortion`][])."""

    singular_values: torch.Tensor
    """`(..., F, 2)` singular values `σ1 ≥ σ2` of the Jacobian."""

    area: torch.Tensor
    """`(..., F)` ratio of areas `σ1 σ2` (target / source). For maps
    between 2D embeddings, negative where the triangle is flipped."""

    conformal: torch.Tensor
    """`(..., F)` angle distortion `σ1 / σ2 ≥ 1` (1: conformal)."""

    isometric: torch.Tensor
    """`(..., F)` symmetric Dirichlet energy `(σ1² + σ2² + σ1⁻² + σ2⁻²)
    / 4 ≥ 1` (1: isometric)."""


def distortion(
    source: torch.Tensor, target: torch.Tensor, topology: TopologyLike
) -> Distortion:
    """
    Area, angle and length distortion of the map from one embedding of
    a mesh to another, on each triangle.

    Use [`face_to_vertex`][] for values at the vertices.

    Parameters
    ----------
    source : (..., V, 2 or 3) tensor
    target : (..., V, 2 or 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    distortion : Distortion
    """
    jac = jacobians(source, target, topology)
    sigma = singular_values(jac.transpose(-1, -2) @ jac)
    area = sigma[..., 0] * sigma[..., 1]
    if jac.shape[-2] == 2:  # signed: flips are negative
        _, det = _inverse2(jac)
        area = det
    conformal = sigma[..., 0] / sigma[..., 1]
    square = sigma**2
    isometric = (square + square.reciprocal()).sum(-1) / 4
    return Distortion(sigma, area, conformal, isometric)


# ---------------------------------------------------------------------------
#   Face <-> vertex
# ---------------------------------------------------------------------------


def face_to_vertex(
    values: torch.Tensor, coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Values at the vertices from values on the triangles: the mean over
    the triangles that contain each vertex, weighted by their areas.

    Parameters
    ----------
    values : (..., F) or (..., F, C) tensor
    coords : (..., V, D) tensor
        Coordinates whose areas weight the mean.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    values : (..., V) or (..., V, C) tensor
    """
    nv = coords.shape[-2]
    area = face_areas(_as_3d(coords), topology)
    norm = _scatter_corners(_corners(area), topology, nv).clamp_min(1e-30)
    if values.dim() >= 2 and values.shape[-2] == area.shape[-1]:
        # channels: (..., F, C) -> (..., C, F) -> (..., C, V) -> (..., V, C)
        weighted = (values * area[..., None]).transpose(-1, -2)
        total = _scatter_corners(_corners(weighted), topology, nv)
        return total.transpose(-1, -2) / norm[..., None]
    total = _scatter_corners(_corners(values * area), topology, nv)
    return total / norm


def _corners(values: torch.Tensor) -> torch.Tensor:
    """The value of each triangle at its three corners: `(..., F, 3)`."""
    return values[..., None].expand(*values.shape, 3)


def vertex_to_face(
    values: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Values on the triangles from values at the vertices: the mean over
    the three vertices of each triangle.

    Parameters
    ----------
    values : (..., V) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    values : (..., F) tensor
    """
    faces = as_faces(topology)
    return values[..., faces].mean(-1)


def _as_3d(coords: torch.Tensor) -> torch.Tensor:
    """2D coordinates in the plane `z = 0` (for areas and normals)."""
    if coords.shape[-1] == 3:
        return coords
    return torch.cat([coords, coords.new_zeros(coords.shape[:-1] + (1,))], -1)


# ---------------------------------------------------------------------------
#   Gradient, divergence
# ---------------------------------------------------------------------------


def _basis_gradients(
    coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """Gradients of the three hat functions of each triangle, in ambient
    coordinates: `(..., F, 3, D)` (corner, coordinate)."""
    local, frames = _local_edges(coords, topology)
    inverse, _ = _inverse2(local)
    # grad φ1, grad φ2: rows of inv(A), i.e. columns of inv(A)ᵀ
    g12 = inverse
    if frames is not None:
        g12 = g12 @ frames.transpose(-1, -2)
    g0 = -(g12[..., 0, :] + g12[..., 1, :])
    return torch.cat([g0[..., None, :], g12], -2)


def gradient(
    values: torch.Tensor, coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Gradient of a piecewise-linear scalar field, on each triangle.

    Parameters
    ----------
    values : (..., V) tensor
        Values at the vertices.
    coords : (..., V, D) tensor
        2D or 3D coordinates of the vertices.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    gradient : (..., F, D) tensor
        In ambient coordinates (tangent to each triangle).
    """
    faces = as_faces(topology)
    corners = values[..., faces]  # (..., F, 3)
    basis = _basis_gradients(coords, topology)
    return (corners[..., None] * basis).sum(-2)


def divergence(
    field: torch.Tensor, coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Divergence of a vector field constant on each triangle, integrated
    over the dual cell of each vertex: the adjoint of [`gradient`][]
    with respect to the area-weighted inner product of the triangles,
    with a minus sign (`div X_i = -Σ_t area_t ∇φ_i · X_t`).

    Parameters
    ----------
    field : (..., F, D) tensor
    coords : (..., V, D) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    divergence : (..., V) tensor
    """
    basis = _basis_gradients(coords, topology)
    area = face_areas(_as_3d(coords), topology)
    corners = (basis * field[..., None, :]).sum(-1) * area[..., None]
    return -_scatter_corners(corners, topology, coords.shape[-2])


# ---------------------------------------------------------------------------
#   Geodesic distance (heat method)
# ---------------------------------------------------------------------------


def geodesic_distance(
    coords: torch.Tensor,
    topology: TopologyLike,
    sources: torch.Tensor,
    time: float | None = None,
    solver: str = "auto",
    tol: float = 1e-8,
    max_iter: int = 10000,
) -> torch.Tensor:
    """
    Geodesic distance from a set of vertices, by the heat method
    (Crane et al., 2013): diffuse heat from the sources for a short
    time, normalise its gradient into a unit field pointing away from
    them, and find the function whose gradient is closest to that
    field (a Poisson equation).

    Accuracy depends on the regularity of the mesh: on icospheres, the
    mean error is about 1% of the largest distance, and the distance is
    smoother than the exact (polyhedral) one.

    Heat decays fast away from the sources. A direct solve resolves it
    everywhere; conjugate gradients do not (it drowns in the error of
    the solve beyond a few rings), so the direction of each triangle is
    then taken from the shortest of the diffusion times `t, 4t, 16t, ...`
    at which its heat is resolved.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    sources : (N,) integer tensor
        Vertices at distance 0.
    time : float, optional
        (Shortest) diffusion time (default: the squared mean edge
        length, as in the paper).
    solver : {'auto', 'direct', 'cg'}
        Factorise the matrices (needs SciPy and, on Linux, torch 2.0),
        or conjugate gradient. `'auto'`: direct if possible. The
        direct solver works on the CPU and in float64, whatever the
        device and data type of the coordinates.
    tol, max_iter : float, int
        Of the conjugate gradients.

    Returns
    -------
    distance : (V,) tensor
    """
    if solver not in ("auto", "direct", "cg"):
        raise ValueError(f"Unknown solver {solver!r} (auto, direct or cg)")
    topology = as_topology(topology, len(coords))
    direct = has_splu() if solver == "auto" else solver == "direct"
    like = coords
    if direct:
        # the matrices are assembled in float64 too: the Poisson equation
        # is singular but for a tiny shift, which float32 rounds away (and
        # some devices do not have float64)
        coords = coords.detach().cpu().double()
        topology = topology.to(coords.device)
    sources = torch.as_tensor(sources, device=coords.device).long().reshape(-1)
    stiff = stiffness(coords, topology)
    lumped = mass(coords, topology, lumped=True).diagonal
    if time is None:
        edges = topology.edges
        lengths = (coords[edges[:, 0]] - coords[edges[:, 1]]).norm(dim=-1)
        time = float(lengths.mean()) ** 2

    # heat: (M + t S) u = δ, and the unit field away from the sources.
    # Heat decays fast away from the sources: with conjugate gradients,
    # it drowns in the error of the solve beyond a few rings, so the
    # direction of each triangle is taken from the shortest of the times
    # t, 4t, 16t, ... at which its heat is resolved (larger times give
    # smoother, slightly less accurate distances)
    heat = coords.new_zeros(len(coords), 1)
    heat[sources] = 1
    faces = topology.faces
    field = coords.new_zeros(topology.nb_faces, 3)
    missing = torch.ones(
        topology.nb_faces, dtype=torch.bool, device=coords.device
    )
    for scale in range(1 if direct else 12):
        step = time * 4**scale
        system = VertexOperator(
            stiff.diagonal * step + lumped, stiff.weights * step, topology
        )
        u = _solve(system, heat, coords, topology, direct, tol, max_iter)[:, 0]
        grad = gradient(u, coords, topology)
        # not F.normalize, whose eps would leave tiny gradients as they are
        norm = grad.norm(dim=-1, keepdim=True)
        unit = -grad / norm.clamp_min(torch.finfo(grad.dtype).tiny)
        if direct:
            field = unit
            break
        resolved = u[faces].min(-1).values > 1e3 * tol * float(u.max())
        use = missing & resolved
        field[use] = unit[use]
        missing &= ~use
        if not bool(missing.any()):
            break
    else:
        field[missing] = unit[missing]

    # Poisson: S φ = -div X (S is singular: regularise with ε M, with ε
    # a fraction of the first eigenvalue of a sphere of the same area)
    rhs = -divergence(field, coords, topology)[:, None]
    rhs = rhs - rhs.mean()
    eps = 1e-6 * 8 * math.pi / float(lumped.sum())
    poisson = VertexOperator(
        stiff.diagonal + eps * lumped, stiff.weights, topology
    )
    phi = _solve(poisson, rhs, coords, topology, direct, tol, max_iter)[:, 0]
    return (phi - phi[sources].mean()).to(like)


def _solve(
    system: VertexOperator,
    rhs: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    direct: bool,
    tol: float,
    max_iter: int,
) -> torch.Tensor:
    if direct:
        order = nested_dissection(coords, topology)
        return splu_solver(system.to_sparse(), order)(rhs)
    inverse_diagonal = system.diagonal[:, None].reciprocal()
    return conjugate_gradient(
        system,
        rhs,
        precond=lambda r: r * inverse_diagonal,
        tol=tol,
        max_iter=max_iter,
    )
