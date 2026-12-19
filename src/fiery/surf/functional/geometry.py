"""
Geometry of triangle meshes: normals, angles, areas, centroid and
size.

Vertex arrays are `(..., V, 3)` tensors (leading batch dimensions
allowed). Meshes are given as a
[`Topology`][fiery.surf.topology.Topology] or as their faces:
`(F, 3)` integer tensors of vertex indices, oriented counterclockwise
seen from outside (FreeSurfer's convention), so that normals point
outwards.

Every quantity of a triangle comes from two of its edge vectors: their
cross product (normal, twice the area) and the squared lengths of the
three edges (angles and cotangents, by the law of cosines). No function
holds more than a few `(..., F, 3)` arrays at a time.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .._linalg import dot
from ..topology import TopologyLike, as_faces, gather_rows

__all__ = [
    "centroid",
    "corner_angles",
    "face_areas",
    "face_normals",
    "normalize_area",
    "surface_area",
    "vertex_areas",
    "vertex_normals",
]


def _edge_vectors(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor]:
    """`v1 - v0` and `v2 - v0` of each triangle: two `(..., F, 3)`."""
    faces = as_faces(topology)
    v0 = gather_rows(coords, faces[:, 0])
    a = gather_rows(coords, faces[:, 1]).sub_(v0)
    b = gather_rows(coords, faces[:, 2]).sub_(v0)
    return a, b


def _triangle_shape(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor]:
    """Squared length of the edge opposite to each corner `(..., F, 3)`,
    and twice the area of each triangle `(..., F)`."""
    a, b = _edge_vectors(coords, topology)
    twice_area = torch.cross(a, b, dim=-1).norm(dim=-1)
    opposite_0 = b - a
    sqlen = torch.stack(
        [dot(opposite_0, opposite_0), dot(b, b), dot(a, a)], -1
    )
    return sqlen, twice_area


def _corner_dots(sqlen: torch.Tensor) -> torch.Tensor:
    """Dot product of the two edges at each corner, from the squared
    lengths of the opposite edges (law of cosines):
    `(l1 + l2 - l0) / 2 = sum(l) / 2 - l0` at corner 0."""
    return sqlen.sum(-1, keepdim=True).div_(2) - sqlen


def _scatter_corners(
    values: torch.Tensor, topology: TopologyLike, nb_vertices: int
) -> torch.Tensor:
    """Sum the values of the corners of the triangles `(..., F, 3)` onto
    their vertices: `(..., V)`."""
    faces = as_faces(topology)
    out = values.new_zeros(values.shape[:-2] + (nb_vertices,))
    for k in range(3):
        out.index_add_(-1, faces[:, k], values[..., k])
    return out


def face_normals(
    coords: torch.Tensor, topology: TopologyLike, normalize: bool = False
) -> torch.Tensor:
    """
    Normal vector of each triangle: `cross(v1 - v0, v2 - v0)`.

    Its norm is twice the area of the triangle unless `normalize`. It
    points to the side from which `(v0, v1, v2)` turns counterclockwise,
    in a right-handed coordinate system.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    normalize : bool
        Return unit vectors.

    Returns
    -------
    normals : (..., F, 3) tensor
    """
    a, b = _edge_vectors(coords, topology)
    normals = torch.cross(a, b, dim=-1)
    del a, b
    if normalize:
        normals = F.normalize(normals, dim=-1)
    return normals


def vertex_normals(
    coords: torch.Tensor,
    topology: TopologyLike,
    area_weighted: bool = True,
    eps: float = 0.0,
) -> torch.Tensor:
    """
    Unit normal of each vertex: the normalised sum of the normals of the
    triangles that contain it (see [`face_normals`][]).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    area_weighted : bool
        Weight each triangle by its area (sum unnormalised face normals);
        otherwise, sum unit face normals.
    eps : float
        Added to the norm before dividing (0: a vertex whose normals
        cancel out gets NaNs).

    Returns
    -------
    normals : (..., V, 3) tensor
    """
    normals = face_normals(coords, topology, normalize=not area_weighted)
    faces = as_faces(topology)
    out = torch.zeros_like(coords)
    for k in range(3):
        out.index_add_(-2, faces[:, k], normals)
    del normals

    norm = out.norm(dim=-1, keepdim=True)
    if torch.is_grad_enabled() and out.requires_grad:
        # `norm` saves `out`: no in-place division
        return out / (norm + eps if eps else norm)
    return out.div_(norm.add_(eps) if eps else norm)


def face_areas(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Area of each triangle.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    areas : (..., F) tensor
    """
    return face_normals(coords, topology).mul_(0.5).norm(dim=-1)


def corner_angles(
    coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Interior angle of each triangle at each of its corners.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    angles : (..., F, 3) tensor
        Angle (radians) at `faces[:, k]`, for `k = 0, 1, 2`.
    """
    # at each corner, |e1 x e2| is twice the area and e1 · e2 the dot
    sqlen, twice_area = _triangle_shape(coords, topology)
    return torch.atan2(twice_area[..., None], _corner_dots(sqlen))


def vertex_areas(
    coords: torch.Tensor,
    topology: TopologyLike,
    kind: str = "barycentric",
) -> torch.Tensor:
    """
    Area attached to each vertex. Over all vertices, they sum to the
    area of the surface.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    kind : {'barycentric', 'mixed'}
        - `'barycentric'`: a third of the area of each triangle that
          contains the vertex, as FreeSurfer's `?h.area`;
        - `'mixed'`: the Voronoi area of the vertex within each
          non-obtuse triangle; half the triangle at its obtuse corner,
          and a quarter at its other corners, otherwise (Meyer et al.,
          2003). The area that discrete curvatures are normalised by.

    Returns
    -------
    areas : (..., V) tensor

    References
    ----------
    1. Meyer M, Desbrun M, Schröder P, Barr AH. "Discrete
       Differential-Geometry Operators for Triangulated 2-Manifolds."
       *Visualization and Mathematics III* (2003), 35–57.
    """
    if kind == "barycentric":
        third = face_areas(coords, topology) / 3
        corners = third[..., None].expand(third.shape + (3,))
    elif kind == "mixed":
        corners = _mixed_corner_areas(coords, topology)
    else:
        raise ValueError(f"Unknown kind {kind!r} (barycentric or mixed)")
    return _scatter_corners(corners, topology, coords.shape[-2])


def _mixed_corner_areas(
    coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """Meyer's mixed area of each corner of each triangle (..., F, 3)."""
    sqlen, twice_area = _triangle_shape(coords, topology)
    dots = _corner_dots(sqlen)
    tiny = torch.finfo(twice_area.dtype).tiny

    # Voronoi area of corner k: (l_k+1 cot_k+1 + l_k+2 cot_k+2) / 8, with
    # l_j the squared length of the edge opposite to corner j
    weighted = sqlen.mul_(dots).div_(twice_area.clamp_min(tiny)[..., None])
    voronoi = (weighted.sum(-1, keepdim=True) - weighted).div_(8)
    del weighted

    # obtuse triangles: half the area at the obtuse corner, a quarter at
    # the others
    obtuse = dots < 0
    fallback = (twice_area / 8)[..., None] * (1 + obtuse.to(dots.dtype))
    return torch.where(obtuse.any(-1, keepdim=True), fallback, voronoi)


def surface_area(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Total area of a mesh.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    area : (...) tensor
    """
    return face_areas(coords, topology).sum(-1)


def _centroid_and_area(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centroid `(..., 3)` and total area `(...)`: the mean of the face
    centres weighted by their areas is that of the vertices weighted by
    their barycentric areas."""
    weights = vertex_areas(coords, topology)
    area = weights.sum(-1)
    center = torch.matmul(weights[..., None, :], coords)[..., 0, :]
    return center.div_(area[..., None]), area


def centroid(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Centre of mass of the surface (the centres of its triangles weighted
    by their areas).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    centroid : (..., 3) tensor
    """
    return _centroid_and_area(coords, topology)[0]


def normalize_area(
    coords: torch.Tensor, topology: TopologyLike
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Move the centroid of a surface to the origin and scale it to the area
    of the unit sphere (`4π`).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    normalized : (..., V, 3) tensor
        `(coords - center) / scale`.
    center : (..., 3) tensor
        Centroid of the input (see [`centroid`][]).
    scale : (...) tensor
        `sqrt(area / 4π)`.
    """
    center, area = _centroid_and_area(coords, topology)
    scale = (area / (4 * math.pi)).sqrt_()
    normalized = (coords - center[..., None, :]).div_(scale[..., None, None])
    return normalized, center, scale
