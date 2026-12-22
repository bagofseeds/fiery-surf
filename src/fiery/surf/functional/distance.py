"""
Signed distances to closed surfaces: at points near the surface, and on
the voxels of a volume (an approximate signed distance function).

Signs
-----
The sign of a point is that of `(p - c) · n`, with `c` its closest point
on the surface and `n` the pseudo-normal of the feature it lies on: the
normal of a triangle, the sum of the normals of the two triangles of an
edge, or the angle-weighted sum of the normals around a vertex
(Bærentzen and Aanæs, 2005). It is exact for closed, consistently
oriented meshes (counterclockwise seen from outside: positive outside,
negative inside); on open meshes it is that of the side of the surface.

Volumes
-------
[`distance_volume`][] computes exact distances in a narrow band around
the surface: every triangle lists the voxels of its bounding box
dilated by `band` voxels, the point-triangle distances of these pairs
are computed (in chunks), and each voxel keeps its nearest triangle.
Voxels farther than `band` voxels (times the smallest voxel size) from
the surface may have missed their nearest triangle, and are left to the
far field:

- signs are carried along the lines of the grid from the nearest voxel
  of the band (a line cannot cross the surface without crossing the
  band);
- magnitudes are the band width, or (`far='edt'`, with
  [`fiery-distmap`](https://github.com/bagofseeds/fiery-distmap)) the
  Euclidean distance to the band plus its width: an upper bound, within
  about a voxel of the true distance.

Memory: a few arrays of the size of the volume, and chunks of a few
million triangle-voxel pairs.

References
----------
1. Bærentzen JA, Aanæs H. "Signed Distance Computation Using the Angle
   Weighted Pseudonormal." *IEEE Transactions on Visualization and
   Computer Graphics* 11 (2005), 243–253.
"""

from __future__ import annotations

import importlib.util
import math
from typing import NamedTuple, Sequence

import torch

from .._compat import (
    eigh,
    floor_divide,
    inv,
    maximum,
    minimum,
    searchsorted,
)
from .._linalg import dot
from ..topology import TopologyLike, as_topology
from .barycentric import closest_points_on_triangles, locate
from .geometry import corner_angles, face_normals

__all__ = [
    "Pseudonormals",
    "distance_volume",
    "pseudonormals",
    "signed_distance",
]

#: Triangle-voxel pairs processed at once.
_CHUNK = 1 << 22


class Pseudonormals(NamedTuple):
    """Normals of the features of a mesh (see [`pseudonormals`][])."""

    faces: torch.Tensor
    """`(F, 3)` unit normals of the triangles."""

    edges: torch.Tensor
    """`(E, 3)` sums of the normals of the triangles of each edge, in the
    order of `Topology.edges`."""

    vertices: torch.Tensor
    """`(V, 3)` angle-weighted sums of the normals around each vertex."""

    face_edges: torch.Tensor
    """`(F, 3)` edge opposite to each corner of each triangle."""


def pseudonormals(
    coords: torch.Tensor, topology: TopologyLike
) -> Pseudonormals:
    """
    Pseudo-normals of the triangles, edges and vertices of a mesh, which
    give the side of a point from its closest feature (see the
    [module][fiery.surf.functional.distance]).

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    normals : Pseudonormals
    """
    topology = as_topology(topology, len(coords))
    faces = topology.faces.to(coords.device)
    normals = face_normals(coords, topology, normalize=True)
    nv = max(len(coords), 1)
    edges = topology.edges.to(coords.device)
    keys = edges[:, 0] * nv + edges[:, 1]
    # edge opposite to corner k: (k + 1, k + 2)
    ends = (faces.roll(-1, 1), faces.roll(-2, 1))
    face_keys = minimum(*ends) * nv + maximum(*ends)
    face_edges = searchsorted(keys, face_keys.reshape(-1)).reshape(-1, 3)
    edge_normals = torch.zeros(
        len(edges), 3, dtype=coords.dtype, device=coords.device
    )
    for k in range(3):
        edge_normals.index_add_(0, face_edges[:, k], normals)
    angles = corner_angles(coords, topology)
    vertex_normals = torch.zeros_like(coords)
    for k in range(3):
        vertex_normals.index_add_(
            0, faces[:, k], normals * angles[:, k : k + 1]
        )
    return Pseudonormals(normals, edge_normals, vertex_normals, face_edges)


def _feature_normals(
    normals: Pseudonormals,
    faces: torch.Tensor,
    which: torch.Tensor,
    barycentric: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Pseudo-normal of the feature of each closest point: its triangle,
    an edge (one barycentric coordinate zero) or a vertex (two)."""
    zero = barycentric <= eps
    count = zero.sum(-1)
    out = normals.faces[which]
    # edges: opposite to the zero coordinate
    corner = zero.long().argmax(-1)
    edge = normals.face_edges[which].gather(-1, corner[:, None])[:, 0]
    out = torch.where((count == 1)[:, None], normals.edges[edge], out)
    # vertices: the non-zero coordinate
    corner = barycentric.argmax(-1)
    vertex = faces[which].gather(-1, corner[:, None])[:, 0]
    return torch.where((count >= 2)[:, None], normals.vertices[vertex], out)


def signed_distance(
    points: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    init: torch.Tensor | None = None,
    max_iter: int = 1000,
) -> torch.Tensor:
    """
    Signed distance from points to a closed surface (positive outside):
    the distance to its closest point (see
    [`locate`][fiery.surf.functional.barycentric.locate]) and the side
    given by the pseudo-normal there.

    Exact for points whose closest point the search finds: points near
    the surface, or with a good first guess `init`. For a whole volume,
    see [`distance_volume`][].

    Parameters
    ----------
    points : (N, 3) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    init : (N,) integer tensor, optional
        Vertices to start the search for the closest vertex from.
    max_iter : int

    Returns
    -------
    distance : (N,) tensor
    """
    topology = as_topology(topology, len(coords))
    location = locate(points, coords, topology, "closest", init, max_iter)
    normals = pseudonormals(coords, topology)
    faces = topology.faces.to(coords.device)
    n = _feature_normals(normals, faces, location.faces, location.barycentric)
    side = dot(points.to(coords) - location.points, n)
    sign = torch.where(side < 0, -torch.ones_like(side), torch.ones_like(side))
    return sign * location.distance


def _has_distmap() -> bool:
    return importlib.util.find_spec("fiery.distmap") is not None


def distance_volume(
    coords: torch.Tensor,
    topology: TopologyLike,
    shape: Sequence[int],
    affine: torch.Tensor | None = None,
    band: float = 2.0,
    far: str = "auto",
    signed: bool = True,
) -> torch.Tensor:
    """
    Approximate signed distance from the voxels of a volume to a closed
    surface: exact in a band around it, extended beyond (see the
    [module][fiery.surf.functional.distance]).

    Parameters
    ----------
    coords : (V, 3) tensor
        Vertices, in world coordinates.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    shape : (3,) sequence[int]
        Shape of the volume.
    affine : (4, 4) tensor, optional
        Its voxel-to-world matrix (default: identity). For FreeSurfer
        surfaces, the tkr affine of the volume.
    band : float
        Half-width of the band of exact distances, in voxels.
    far : {'auto', 'edt', 'truncate'}
        Far field: distance transform of the band (needs fiery-distmap),
        or the band width. `'auto'`: the former if installed.
    signed : bool
        Signed distances (positive outside), or unsigned ones.

    Returns
    -------
    distance : (X, Y, Z) tensor
        In world units.
    """
    if far not in ("auto", "edt", "truncate"):
        raise ValueError(f"Unknown far field {far!r} (auto, edt or truncate)")
    if far == "auto":
        far = "edt" if _has_distmap() else "truncate"
    if far == "edt" and not _has_distmap():
        raise ImportError(
            "far='edt' needs fiery-distmap: "
            "pip install git+https://github.com/bagofseeds/fiery-distmap"
        )
    topology = as_topology(topology, len(coords))
    device, dtype = coords.device, coords.dtype
    shape = tuple(int(s) for s in shape)
    if affine is None:
        affine = torch.eye(4, dtype=dtype, device=device)
    affine = torch.as_tensor(affine).to(coords)
    linear, offset = affine[:3, :3], affine[:3, 3]
    voxels = (coords - offset) @ inv(linear).T
    # distances up to `band` voxels of the smallest size are complete
    # smallest singular value of the linear part
    smallest = math.sqrt(float(eigh((linear.T @ linear).cpu())[0][0]))
    reach = band * smallest

    faces = topology.faces.to(device)
    corners = coords[faces]
    vox_corners = voxels[faces]
    lo = torch.floor(vox_corners.min(1).values - band).long()
    hi = torch.ceil(vox_corners.max(1).values + band).long()
    size = torch.as_tensor(shape, device=device)
    lo = lo.clamp_min(0)
    hi = minimum(hi, size - 1)
    extent = (hi - lo + 1).clamp_min(0)
    counts = extent.prod(-1)

    total = shape[0] * shape[1] * shape[2]
    best = torch.full((total,), float("inf"), dtype=dtype, device=device)
    value = torch.zeros(total, dtype=dtype, device=device)
    normals = pseudonormals(coords, topology) if signed else None

    # chunks of triangles with about _CHUNK pairs each
    cumulative = torch.cumsum(counts, 0)
    start = 0
    nf = len(faces)
    while start < nf:
        base = int(cumulative[start - 1]) if start else 0
        stop = int(
            searchsorted(cumulative, cumulative.new_tensor([base + _CHUNK]))[0]
        )
        stop = min(max(stop, start + 1), nf)
        chunk = torch.arange(start, stop, device=device)
        start = stop
        n = counts[chunk]
        if int(n.sum()) == 0:
            continue
        which = chunk.repeat_interleave(n)
        first = torch.cumsum(n, 0) - n
        rank = torch.arange(
            len(which), device=device
        ) - first.repeat_interleave(n)
        ext = extent[which]
        dz = rank % ext[:, 2]
        dy = floor_divide(rank, ext[:, 2]) % ext[:, 1]
        dx = floor_divide(rank, ext[:, 2] * ext[:, 1])
        index = lo[which] + torch.stack([dx, dy, dz], -1)
        flat = (index[:, 0] * shape[1] + index[:, 1]) * shape[2] + index[:, 2]
        world = index.to(dtype) @ linear.T + offset
        a, b, c = corners[which].unbind(1)
        bary, dist = closest_points_on_triangles(world, a, b, c)
        if signed:
            n_feat = _feature_normals(normals, faces, which, bary)
            closest = bary[:, :1] * a + bary[:, 1:2] * b + bary[:, 2:] * c
            side = dot(world - closest, n_feat)
            signs = torch.where(
                side < 0, -torch.ones_like(side), torch.ones_like(side)
            )
        else:
            signs = torch.ones_like(dist)
        # nearest pair of each voxel: sort by (voxel, distance)
        order = torch.argsort(dist)
        rank_of = torch.empty_like(order)
        rank_of[order] = torch.arange(len(order), device=device)
        key = flat * len(order) + rank_of
        key_order = torch.argsort(key)
        sorted_flat = flat[key_order]
        head = torch.ones_like(sorted_flat, dtype=torch.bool)
        head[1:] = sorted_flat[1:] != sorted_flat[:-1]
        winners = key_order[head]
        vox = flat[winners]
        closer = dist[winners] < best[vox]
        vox = vox[closer]
        best[vox] = dist[winners][closer]
        value[vox] = (signs * dist)[winners][closer]

    in_band = best <= reach
    out = torch.where(in_band, value, torch.zeros_like(value)).reshape(shape)
    in_band = in_band.reshape(shape)
    if far == "edt":
        from fiery.distmap import euclidean_distance_transform

        sizes = linear.norm(dim=0).tolist()
        mask = (~in_band).to(dtype)
        magnitude = euclidean_distance_transform(mask, 3, vx=sizes) + reach
    else:
        magnitude = torch.full(shape, reach, dtype=dtype, device=device)
    if not signed:
        return torch.where(in_band, out, magnitude)
    sign = _fill_signs(torch.sign(out) * in_band.to(dtype))
    return torch.where(in_band, out, sign * magnitude)


def _fill_signs(signs: torch.Tensor) -> torch.Tensor:
    """Signs of the voxels outside the band (0): those of the nearest
    voxel of the band along the first axis, before or after (outside,
    `+1`, if the line has none)."""
    nx = signs.shape[0]
    lines = signs.reshape(nx, -1)
    index = torch.arange(nx, device=signs.device)[:, None].expand_as(lines)
    known = lines != 0
    forward = _fill(lines, index, known)
    flipped = lines.flip(0)  # (old torch cannot flip booleans)
    backward = _fill(flipped, index, flipped != 0).flip(0)
    out = torch.where(forward != 0, forward, backward)
    out = torch.where(out != 0, out, torch.ones_like(out))
    return torch.where(known, lines, out).reshape(signs.shape)


def _fill(
    lines: torch.Tensor, index: torch.Tensor, known: torch.Tensor
) -> torch.Tensor:
    """Forward fill of the known values along the first axis."""
    marks = torch.where(known, index, torch.full_like(index, -1))
    if hasattr(torch, "cummax"):
        last = torch.cummax(marks, 0).values
    else:  # torch < 1.5
        last = marks.clone()
        for i in range(1, len(last)):
            last[i] = torch.max(last[i], last[i - 1])
    values = lines.gather(0, last.clamp_min(0))
    return torch.where(last >= 0, values, torch.zeros_like(values))
