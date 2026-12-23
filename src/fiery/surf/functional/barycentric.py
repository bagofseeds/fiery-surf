"""
Points on triangle meshes: barycentric coordinates, location of points
on a mesh, interpolation of vertex values at them, resampling between
meshes, and random points on a surface.

A point of a mesh is a triangle and its barycentric coordinates
`(λ0, λ1, λ2)`, `λ ≥ 0`, `Σ λ = 1`: the point `Σ λk vk`, at which a
piecewise-linear field takes the value `Σ λk f(vk)`.

Location (see [`locate`][]) finds the point of a mesh that corresponds
to each query point:

- `'closest'`: the closest point of the surface;
- `'radial'`: the point of the surface on the ray from the origin
  through the query point, for meshes that are star-shaped around the
  origin, such as spheres (e.g. to resample values between two
  spherical maps, as FreeSurfer's `mri_surf2surf`).

The search starts from the nearest vertex (found exactly, with a
spatial grid: see
[`nearest_vertex`][fiery.surf.functional.nearest.nearest_vertex]), and
examines the triangles around it and its neighbours: the closest
point of the surface is found unless it lies on a triangle none of whose
vertices is within one edge of the nearest vertex (very elongated
triangles). With a first guess `init`, the nearest vertex is found by
descent along the edges from it instead (faster when the guess is
close, e.g. the corresponding vertex of another surface).
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .._linalg import dot
from ..topology import TopologyLike, as_faces, as_topology, pad_with_self
from .geometry import face_areas
from .metrics import nearest_vertices
from .nearest import nearest_vertex

__all__ = [
    "Location",
    "barycentric_coordinates",
    "closest_points_on_triangles",
    "interpolate",
    "locate",
    "resample",
    "sample_points",
]

#: Number of points located at once.
_BLOCK = 1 << 12


def barycentric_coordinates(
    points: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """
    Barycentric coordinates of the orthogonal projection of points on
    the planes of triangles (negative outside the triangle).

    Parameters
    ----------
    points, a, b, c : (..., 3) tensors

    Returns
    -------
    barycentric : (..., 3) tensor
        Coordinates with respect to `(a, b, c)`.
    """
    ab, ac, ap = b - a, c - a, points - a
    d00, d01, d11 = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    d20, d21 = dot(ap, ab), dot(ap, ac)
    denominator = d00 * d11 - d01 * d01
    tiny = torch.finfo(denominator.dtype).tiny
    denominator = torch.where(
        denominator.abs() > tiny,
        denominator,
        torch.full_like(denominator, tiny),
    )
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return torch.stack([1 - v - w, v, w], -1)


def _segment(
    points: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fraction `t` of the closest point of segments `[a, b]`, and the
    squared distance to it."""
    ab = b - a
    length = dot(ab, ab).clamp_min(torch.finfo(ab.dtype).tiny)
    t = (dot(points - a, ab) / length).clamp(0, 1)
    offset = a + t[..., None] * ab - points
    return t, dot(offset, offset)


def closest_points_on_triangles(
    points: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Closest point of triangles to points.

    Parameters
    ----------
    points, a, b, c : (..., 3) tensors

    Returns
    -------
    barycentric : (..., 3) tensor
        Barycentric coordinates of the closest points (non-negative).
    distance : (...) tensor
        Distance to them.
    """
    inside = barycentric_coordinates(points, a, b, c)
    projected = (
        inside[..., :1] * a + inside[..., 1:2] * b + inside[..., 2:] * c
    )
    offset = projected - points
    best = dot(offset, offset)
    valid = (inside >= 0).all(-1)
    best = torch.where(valid, best, torch.full_like(best, float("inf")))
    bary = inside
    zero = torch.zeros_like(best)
    for (p, q), make in (
        ((a, b), lambda t: torch.stack([1 - t, t, zero], -1)),
        ((b, c), lambda t: torch.stack([zero, 1 - t, t], -1)),
        ((c, a), lambda t: torch.stack([t, zero, 1 - t], -1)),
    ):
        t, dist = _segment(points, p, q)
        closer = dist < best
        best = torch.where(closer, dist, best)
        bary = torch.where(closer[..., None], make(t), bary)
    return bary, best.sqrt()


def _radial(
    points: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Barycentric coordinates of the intersection of the rays from the
    origin through points with the planes of triangles, and how far
    outside the triangle it is (`-min λ`; `inf` if the ray goes the
    other way)."""
    normal = torch.cross(b - a, c - a, dim=-1)
    num, den = dot(normal, a), dot(normal, points)
    tiny = torch.finfo(den.dtype).tiny
    scale = num / torch.where(
        den.abs() > tiny, den, torch.full_like(den, tiny)
    )
    bary = barycentric_coordinates(points * scale[..., None], a, b, c)
    outside = -bary.min(-1).values
    wrong_side = ~(scale > 0)
    outside = torch.where(
        wrong_side, torch.full_like(outside, float("inf")), outside
    )
    return bary, outside


class Location(NamedTuple):
    """Points of a mesh (see [`locate`][])."""

    faces: torch.Tensor
    """`(N,)` triangle of each point."""

    barycentric: torch.Tensor
    """`(N, 3)` barycentric coordinates in it (non-negative, sum 1)."""

    points: torch.Tensor
    """`(N, 3)` coordinates of the points of the mesh."""

    distance: torch.Tensor
    """`(N,)` distance from each query point to its point of the mesh."""


def locate(
    points: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    mode: str = "closest",
    init: torch.Tensor | None = None,
    max_iter: int = 1000,
) -> Location:
    """
    Point of a mesh that corresponds to each query point (see the
    [module][fiery.surf.functional.barycentric]).

    Parameters
    ----------
    points : (N, 3) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    mode : {'closest', 'radial'}
        Closest point, or intersection with the ray from the origin
        (star-shaped meshes, e.g. spheres centred on 0).
    init : (N,) integer tensor, optional
        Vertices to start a descent towards the nearest vertex from
        (default: an exact search of the nearest vertex).
    max_iter : int
        Maximum number of moves of that search.

    Returns
    -------
    location : Location
    """
    if mode not in ("closest", "radial"):
        raise ValueError(f"Unknown mode {mode!r} (closest or radial)")
    topology = as_topology(topology, len(coords))
    points = points.to(coords)
    # nearest vertex (in direction, for radial location)
    if mode == "radial":
        search_points = points / points.norm(dim=-1, keepdim=True)
        search_coords = coords / coords.norm(dim=-1, keepdim=True)
    else:
        search_points, search_coords = points, coords
    if init is None:
        init, _ = nearest_vertex(search_points, search_coords)
    nearest, _ = nearest_vertices(
        search_points, search_coords, topology, init, max_iter
    )

    # triangles around the nearest vertex and its neighbours
    nv, nf = topology.nb_vertices, topology.nb_faces
    ring = pad_with_self(topology.neighbors.to(coords.device), nv)
    vertex_faces = topology.vertex_faces.to(coords.device)
    vertex_faces = torch.where(
        vertex_faces < nf, vertex_faces, vertex_faces[:, :1]
    )
    faces = topology.faces.to(coords.device)

    def best_of(block, candidates):
        """The best of candidate triangles `(B, K)` for each point."""
        a, b, c = coords[faces[candidates]].unbind(-2)  # (B, K, 3)
        query = block[:, None, :].expand_as(a)
        if mode == "closest":
            bary, cost = closest_points_on_triangles(query, a, b, c)
        else:
            bary, cost = _radial(query, a, b, c)
        best = cost.argmin(-1)
        rows = torch.arange(len(block), device=coords.device)
        return candidates[rows, best], bary[rows, best], cost[rows, best]

    out_faces, out_bary = [], []
    for start in range(0, len(points), _BLOCK):
        block = points[start : start + _BLOCK]
        center = nearest[start : start + _BLOCK]
        rest = slice(None)
        if mode == "radial":
            # a ray crosses a star-shaped mesh once: a triangle of the
            # nearest vertex that contains the point is the one (the
            # ring of triangles around its neighbours, ~deg times more,
            # only for the points it misses)
            face, bary, cost = best_of(block, vertex_faces[center])
            rest = (~(cost <= 0)).nonzero().squeeze(-1)  # (NaN: rest)
            block, center = block[rest], center[rest]
        if len(block):
            vertices = torch.cat([center[:, None], ring[center]], -1)
            candidates = vertex_faces[vertices].reshape(len(block), -1)
            found = best_of(block, candidates)
            if mode == "radial":
                face[rest], bary[rest] = found[0], found[1]
            else:
                face, bary = found[0], found[1]
        out_faces.append(face)
        out_bary.append(bary)
    face = torch.cat(out_faces) if out_faces else nearest[:0]
    bary = torch.cat(out_bary) if out_bary else points.new_zeros(0, 3)
    if mode == "radial":
        # outside every candidate (a gap between them): nearest edge
        bary = bary.clamp_min(0)
        bary = bary / bary.sum(-1, keepdim=True)
    located = interpolate(coords, topology, face, bary)
    return Location(face, bary, located, (located - points).norm(dim=-1))


def interpolate(
    values: torch.Tensor,
    topology: TopologyLike,
    faces: torch.Tensor,
    barycentric: torch.Tensor,
) -> torch.Tensor:
    """
    Values of piecewise-linear fields at points of a mesh.

    Parameters
    ----------
    values : (V,) or (..., V, C) tensor
        Values at the vertices: one per vertex, or channels (vertices
        second-to-last, as everywhere in this package).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    faces : (N,) integer tensor
        Triangle of each point.
    barycentric : (N, 3) tensor
        Its barycentric coordinates.

    Returns
    -------
    values : (N,) or (..., N, C) tensor
    """
    corners = as_faces(topology).to(faces.device)[faces]
    weights = barycentric.to(values.dtype)
    if values.dim() == 1:
        return (values[corners] * weights).sum(-1)
    out = values.index_select(-2, corners[:, 0]) * weights[:, :1]
    for k in (1, 2):
        out = (
            out
            + values.index_select(-2, corners[:, k]) * weights[:, k : k + 1]
        )
    return out


def resample(
    values: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    points: torch.Tensor,
    mode: str = "closest",
) -> torch.Tensor:
    """
    Values of a field of a mesh at other points: [`locate`][] them, then
    [`interpolate`][]. To move an overlay from one subject to another
    through their spherical registrations, give the source sphere and
    the target sphere's vertices, with `mode='radial'`.

    Parameters
    ----------
    values : (V,) or (V, C) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    points : (N, 3) tensor
    mode : {'closest', 'radial'}

    Returns
    -------
    values : (N,) or (N, C) tensor
    """
    location = locate(points, coords, topology, mode)
    return interpolate(values, topology, location.faces, location.barycentric)


def sample_points(
    coords: torch.Tensor,
    topology: TopologyLike,
    nb_points: int,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Random points uniformly distributed on a surface: triangles drawn
    with probabilities proportional to their areas, and uniform
    barycentric coordinates in them.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    nb_points : int
    generator : torch.Generator, optional

    Returns
    -------
    faces : (N,) int64 tensor
    barycentric : (N, 3) tensor
        Use [`interpolate`][] for their coordinates, or any other field.
    """
    areas = face_areas(coords, topology)
    # old versions do not take `generator=None`
    options = {} if generator is None else {"generator": generator}
    faces = torch.multinomial(areas, nb_points, replacement=True, **options)
    r = torch.rand(
        nb_points, 2, dtype=coords.dtype, device=coords.device, **options
    )
    root = r[:, 0].sqrt()
    bary = torch.stack([1 - root, root * (1 - r[:, 1]), root * r[:, 1]], -1)
    return faces, bary
