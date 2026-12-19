"""
Self-intersections of triangle meshes.

Candidate pairs of triangles come from a spatial hash: a uniform grid of
cells about the size of the edges, each triangle registered in the cells
that its bounding box overlaps, and every two triangles that share a
cell paired. Pairs of triangles that share a vertex (neighbours, which
touch without crossing) and pairs whose bounding boxes do not overlap
are discarded; the others are tested exactly: two triangles intersect
when an edge of one meets the other (Möller–Trumbore segment-triangle
tests, both ways). Triangles that only touch (at an edge or a vertex,
without sharing it) count; coplanar overlaps are not detected.

Everything is sorting and elementwise arithmetic: the cost is linear in
the number of triangles (for meshes whose triangles have similar sizes),
on the CPU or the GPU.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .._compat import amax, amin, floor_divide
from .._linalg import dot
from ..topology import TopologyLike, as_topology

__all__ = ["Intersections", "self_intersections"]


class Intersections(NamedTuple):
    """Self-intersections of a mesh (see [`self_intersections`][])."""

    pairs: torch.Tensor
    """`(P, 2)` pairs of intersecting triangles (`i < j`)."""

    faces: torch.Tensor
    """`(F,)` boolean mask of the triangles that cross another one."""


def _candidates(
    lower: torch.Tensor, upper: torch.Tensor, cell: float
) -> torch.Tensor:
    """Pairs of triangles whose bounding boxes share a cell of the grid
    (unique, `i < j`)."""
    device = lower.device
    lo = torch.floor(lower / cell).long()
    hi = torch.floor(upper / cell).long()
    origin = amin(lo, 0)
    lo, hi = lo - origin, hi - origin
    extent = hi - lo + 1  # (F, 3)
    sizes = amax(hi, 0) + 1
    counts = extent.prod(-1)
    nf = len(lower)
    owner = torch.arange(nf, device=device).repeat_interleave(counts)
    # position of each entry among its triangle's cells
    starts = torch.cumsum(counts, 0) - counts
    rank = torch.arange(len(owner), device=device) - starts[owner]
    ex = extent[owner]
    dz = rank % ex[:, 2]
    dy = floor_divide(rank, ex[:, 2]) % ex[:, 1]
    dx = floor_divide(rank, ex[:, 2] * ex[:, 1])
    cells = lo[owner] + torch.stack([dx, dy, dz], -1)
    key = (cells[:, 0] * sizes[1] + cells[:, 1]) * sizes[2] + cells[:, 2]
    key, order = key.sort()
    owner = owner[order]
    # groups of entries in the same cell; pair each entry with the next
    # ones of its group
    new = torch.ones_like(key, dtype=torch.bool)
    new[1:] = key[1:] != key[:-1]
    group_start = torch.arange(len(key), device=device)[new]
    group = torch.cumsum(new.long(), 0) - 1
    group_size = torch.bincount(group)
    position = torch.arange(len(key), device=device) - group_start[group]
    later = group_size[group] - 1 - position
    first = torch.arange(len(key), device=device).repeat_interleave(later)
    offset = torch.arange(len(first), device=device) - (
        torch.cumsum(later, 0) - later
    ).repeat_interleave(later)
    second = first + 1 + offset
    a, b = owner[first], owner[second]
    a, b = torch.min(a, b), torch.max(a, b)
    keep = a != b
    pair_key = torch.unique(a[keep] * nf + b[keep])
    return torch.stack([floor_divide(pair_key, nf), pair_key % nf], -1)


def _segment_crosses(
    p: torch.Tensor,
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Whether segments `[p, q]` meet triangles `(a, b, c)`
    (Möller–Trumbore; edges and ends included, up to `eps`, so that
    segments through an edge or a vertex of the triangle count)."""
    direction = q - p
    e1, e2 = b - a, c - a
    h = torch.cross(direction, e2, dim=-1)
    det = dot(e1, h)
    ok = det.abs() > eps
    inverse = 1 / torch.where(ok, det, torch.ones_like(det))
    s = p - a
    u = dot(s, h) * inverse
    qv = torch.cross(s, e1, dim=-1)
    v = dot(direction, qv) * inverse
    t = dot(e2, qv) * inverse
    inside = (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
    return ok & inside & (t >= -eps) & (t <= 1 + eps)


def self_intersections(
    coords: torch.Tensor,
    topology: TopologyLike,
    cell: float | None = None,
    eps: float = 1e-9,
) -> Intersections:
    """
    Pairs of triangles of a mesh that cross each other (see the
    [module][fiery.surf.functional.intersections]).

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    cell : float, optional
        Size of the cells of the spatial hash (default: twice the mean
        edge length).
    eps : float
        Tolerance of the tests, on barycentric coordinates and segment
        fractions.

    Returns
    -------
    intersections : Intersections
    """
    topology = as_topology(topology, len(coords))
    faces = topology.faces.to(coords.device)
    corners = coords[faces]  # (F, 3, 3)
    lower = corners.min(1).values
    upper = corners.max(1).values
    if cell is None:
        edges = topology.edges.to(coords.device)
        lengths = (coords[edges[:, 0]] - coords[edges[:, 1]]).norm(dim=-1)
        cell = 2 * float(lengths.mean())
    pairs = _candidates(lower.detach(), upper.detach(), cell)
    nf = len(faces)
    mask = torch.zeros(nf, dtype=torch.bool, device=coords.device)
    if len(pairs) == 0:
        return Intersections(pairs, mask)
    i, j = pairs.unbind(-1)
    # neighbours (a shared vertex) and disjoint boxes
    shared = (faces[i][:, :, None] == faces[j][:, None, :]).any(-1).any(-1)
    overlap = ((lower[i] <= upper[j]) & (lower[j] <= upper[i])).all(-1)
    keep = ~shared & overlap
    pairs, i, j = pairs[keep], i[keep], j[keep]
    ti, tj = corners[i], corners[j]
    crossing = torch.zeros(len(pairs), dtype=torch.bool, device=coords.device)
    for first, second in ((ti, tj), (tj, ti)):
        a, b, c = second.unbind(1)
        for k in range(3):
            p, q = first[:, k], first[:, (k + 1) % 3]
            crossing |= _segment_crosses(p, q, a, b, c, eps)
    pairs = pairs[crossing]
    mask[pairs.reshape(-1)] = True
    return Intersections(pairs, mask)
