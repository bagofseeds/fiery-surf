"""
Decimation of triangle meshes by quadric-error edge collapses
(Garland and Heckbert, 1997), in parallel passes.

Each vertex carries a quadric: the sum, over the planes of the triangles
around it (weighted by their areas), of the squared distance to the
plane, `xᵀ Q x` in homogeneous coordinates. Collapsing an edge `(i, j)`
merges its two vertices into one, at the position that minimises
`xᵀ (Qi + Qj) x` (or the best of the two ends and the midpoint, when
that problem is ill-conditioned); its cost is that minimum, and the new
vertex carries `Qi + Qj`.

Instead of one collapse at a time from a priority queue, each pass
collapses a set of edges at once: those that are the cheapest of all the
edges around both of their ends, up to their neighbours' edges, which
keeps any two collapses of a pass at least two rings apart (no triangle
is touched by two of them). A collapse is refused if it would change the
topology (the two ends must have exactly two common neighbours — the
link condition — or one, on a boundary) or flip a triangle; the
remaining edges are then tried again within the pass. Passes go on
until the target number of vertices is reached, or nothing more can be
collapsed.

The quadrics are those of the centred coordinates: far from the origin,
the squared distances to the planes would be small differences of large
numbers.

Boundary vertices are kept (with `keep_boundary`), so that open
surfaces keep their outline.

References
----------
1. Garland M, Heckbert PS. "Surface Simplification Using Quadric Error
   Metrics." *SIGGRAPH* (1997), 209–216.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .._compat import amax
from .._linalg import dot
from ..topology import Topology, TopologyLike, as_topology, pad_with_self
from .geometry import face_areas, face_normals

__all__ = ["Decimation", "decimate"]


class Decimation(NamedTuple):
    """A decimated mesh (see [`decimate`][])."""

    coords: torch.Tensor
    """`(V', 3)` vertices."""

    faces: torch.Tensor
    """`(F', 3)` triangles (orientation kept)."""

    vertex_map: torch.Tensor
    """`(V,)` vertex of the decimated mesh that each original vertex was
    merged into."""


def _face_quadrics(coords: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """Area-weighted plane quadrics of the triangles `(F, 4, 4)`."""
    normals = face_normals(coords, faces, normalize=True)
    offset = -dot(normals, coords[faces[:, 0]])
    plane = torch.cat([normals, offset[:, None]], -1)
    area = face_areas(coords, faces)
    return area[:, None, None] * plane[:, :, None] * plane[:, None, :]


def _vertex_quadrics(
    coords: torch.Tensor, faces: torch.Tensor
) -> torch.Tensor:
    quadrics = _face_quadrics(coords, faces)
    out = coords.new_zeros(len(coords), 4, 4)
    for k in range(3):
        out.index_add_(0, faces[:, k], quadrics)
    return out


def _evaluate(quadric: torch.Tensor, point: torch.Tensor) -> torch.Tensor:
    homogeneous = torch.cat([point, torch.ones_like(point[..., :1])], -1)
    return (
        homogeneous[..., :, None] * quadric * homogeneous[..., None, :]
    ).sum((-1, -2))


def _solve3(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Solutions of `(..., 3, 3)` systems by cofactors, and their
    determinants."""
    c00 = a[..., 1, 1] * a[..., 2, 2] - a[..., 1, 2] * a[..., 2, 1]
    c01 = a[..., 1, 2] * a[..., 2, 0] - a[..., 1, 0] * a[..., 2, 2]
    c02 = a[..., 1, 0] * a[..., 2, 1] - a[..., 1, 1] * a[..., 2, 0]
    c10 = a[..., 0, 2] * a[..., 2, 1] - a[..., 0, 1] * a[..., 2, 2]
    c11 = a[..., 0, 0] * a[..., 2, 2] - a[..., 0, 2] * a[..., 2, 0]
    c12 = a[..., 0, 1] * a[..., 2, 0] - a[..., 0, 0] * a[..., 2, 1]
    c20 = a[..., 0, 1] * a[..., 1, 2] - a[..., 0, 2] * a[..., 1, 1]
    c21 = a[..., 0, 2] * a[..., 1, 0] - a[..., 0, 0] * a[..., 1, 2]
    c22 = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    det = a[..., 0, 0] * c00 + a[..., 0, 1] * c01 + a[..., 0, 2] * c02
    adjugate = torch.stack(
        [
            torch.stack([c00, c10, c20], -1),
            torch.stack([c01, c11, c21], -1),
            torch.stack([c02, c12, c22], -1),
        ],
        -2,
    )
    safe = torch.where(det.abs() > 0, det, torch.ones_like(det))
    return (adjugate @ b[..., None])[..., 0] / safe[..., None], det


def _edge_costs(
    coords: torch.Tensor, quadrics: torch.Tensor, edges: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Best position and cost of collapsing each edge."""
    i, j = edges.unbind(-1)
    q = quadrics[i] + quadrics[j]
    optimum, det = _solve3(q[:, :3, :3], -q[:, :3, 3])
    # well-conditioned: |det| large against the scale of the quadric
    scale = amax(q[:, :3, :3].abs().reshape(len(q), -1), -1)
    good = det.abs() > 1e-10 * scale**3
    candidates = [coords[i], coords[j], (coords[i] + coords[j]) / 2]
    best = candidates[0]
    cost = _evaluate(q, best)
    for candidate in candidates[1:]:
        c = _evaluate(q, candidate)
        better = c < cost
        best = torch.where(better[:, None], candidate, best)
        cost = torch.where(better, c, cost)
    c = _evaluate(q, optimum)
    better = good & (c < cost)
    best = torch.where(better[:, None], optimum, best)
    cost = torch.where(better, c, cost)
    return best, cost.clamp_min(0)


def _first_of_groups(
    group: torch.Tensor, key: torch.Tensor, size: int
) -> torch.Tensor:
    """Smallest key of each group (`size` groups; large where empty)."""
    big = key.new_full((size,), torch.iinfo(key.dtype).max)
    if len(group) == 0:
        return big
    order = torch.argsort(group * (int(key.max()) + 1) + key)
    sorted_group = group[order]
    head = torch.ones_like(sorted_group, dtype=torch.bool)
    head[1:] = sorted_group[1:] != sorted_group[:-1]
    big[sorted_group[head]] = key[order][head]
    return big


def _select(
    edges: torch.Tensor,
    rank: torch.Tensor,
    candidate: torch.Tensor,
    neighbors: torch.Tensor,
    nv: int,
) -> torch.Tensor:
    """Edges whose rank is the smallest among the candidate edges of
    the 1-rings of both of their ends."""
    i, j = edges[candidate].unbind(-1)
    key = rank[candidate]
    group = torch.cat([i, j])
    own = _first_of_groups(group, torch.cat([key, key]), nv)
    padded = torch.cat([own, own.new_full((1,), torch.iinfo(own.dtype).max)])
    ring = torch.min(padded[neighbors].min(-1).values, own)
    chosen = (key == ring[i]) & (key == ring[j])
    out = torch.zeros_like(candidate)
    out[candidate.nonzero()[:, 0][chosen]] = True
    return out


def _valid(
    coords: torch.Tensor,
    faces: torch.Tensor,
    topology: Topology,
    edges: torch.Tensor,
    position: torch.Tensor,
    boundary: torch.Tensor,
) -> torch.Tensor:
    """Link condition and no flipped triangles, for each edge."""
    nv, nf = topology.nb_vertices, topology.nb_faces
    i, j = edges.unbind(-1)
    neighbors = topology.neighbors.to(coords.device)
    ni, nj = neighbors[i], neighbors[j]
    common = (ni[:, :, None] == nj[:, None, :]) & (ni < nv)[:, :, None]
    count = common.sum((-1, -2))
    on_boundary = boundary[i] & boundary[j]
    # (no torch.where on booleans in old versions)
    link = (on_boundary & (count == 1)) | (~on_boundary & (count == 2))
    # triangles around both ends, with the collapsed vertex moved
    vf = topology.vertex_faces.to(coords.device)
    around = torch.cat([vf[i], vf[j]], -1)  # (S, 2K), padded with nf
    used = around < nf
    tri = faces[around.clamp_max(nf - 1)]  # (S, 2K, 3)
    has_i = (tri == i[:, None, None]).any(-1)
    has_j = (tri == j[:, None, None]).any(-1)
    keep = used & ~(has_i & has_j)
    old = coords[tri]
    moved = (tri == i[:, None, None]) | (tri == j[:, None, None])
    new = torch.where(moved[..., None], position[:, None, None, :], old)

    def normal(t: torch.Tensor) -> torch.Tensor:
        return torch.cross(
            t[..., 1, :] - t[..., 0, :], t[..., 2, :] - t[..., 0, :], dim=-1
        )

    n_old, n_new = normal(old), normal(new)
    area_old = n_old.norm(dim=-1)
    ok = (dot(n_old, n_new) > 1e-3 * area_old * n_new.norm(dim=-1)) & (
        n_new.norm(dim=-1) > 1e-6 * area_old
    )
    flips = (keep & ~ok).any(-1)
    return link & ~flips


def decimate(
    coords: torch.Tensor,
    topology: TopologyLike,
    target: int | float = 0.25,
    keep_boundary: bool = True,
    max_passes: int = 1000,
) -> Decimation:
    """
    Simplify a mesh by quadric-error edge collapses (see the
    [module][fiery.surf.functional.decimation]).

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces (consistently oriented, edge-manifold).
    target : int or float
        Number of vertices to reach (int), or fraction of the vertices
        to keep (float).
    keep_boundary : bool
        Do not move or remove boundary vertices.
    max_passes : int

    Returns
    -------
    decimation : Decimation
        It can have more vertices than the target if no more edges
        could be collapsed without changing the topology or flipping a
        triangle.
    """
    topology = as_topology(topology, len(coords))
    device = coords.device
    nv0 = len(coords)
    if isinstance(target, float):
        target = int(round(target * nv0))
    target = max(int(target), 4)
    faces = topology.faces.to(device)
    original = coords
    center = coords.mean(0)
    coords = coords - center
    quadrics = _vertex_quadrics(coords, faces)
    vertex_map = torch.arange(nv0, device=device)
    for _ in range(max_passes):
        nv = len(coords)
        if nv <= target:
            break
        topology = Topology(faces, nv)
        edges = topology.edges.to(device)
        boundary = topology.boundary_vertices.to(device)
        position, cost = _edge_costs(coords, quadrics, edges)
        candidate = torch.ones(len(edges), dtype=torch.bool, device=device)
        if keep_boundary:
            candidate &= ~(boundary[edges[:, 0]] | boundary[edges[:, 1]])
        rank = torch.empty(len(edges), dtype=torch.long, device=device)
        rank[torch.argsort(cost)] = torch.arange(len(edges), device=device)
        neighbors = pad_with_self(topology.neighbors.to(device), nv)
        accepted = torch.zeros_like(candidate)
        blocked = torch.zeros(nv, dtype=torch.bool, device=device)
        for _round in range(4):
            free = candidate & ~blocked[edges[:, 0]] & ~blocked[edges[:, 1]]
            if not bool(free.any()):
                break
            chosen = _select(edges, rank, free, neighbors, nv)
            index = chosen.nonzero()[:, 0]
            valid = _valid(
                coords,
                faces,
                topology,
                edges[index],
                position[index],
                boundary,
            )
            candidate[index[~valid]] = False
            good = index[valid]
            accepted[good] = True
            ends = edges[good].reshape(-1)
            blocked[ends] = True
            blocked[neighbors[ends].reshape(-1)] = True
        index = accepted.nonzero()[:, 0]
        if len(index) == 0:
            break
        excess = nv - target
        if len(index) > excess:
            index = index[torch.argsort(rank[index])[:excess]]
        keep, gone = edges[index].unbind(-1)
        coords[keep] = position[index]
        quadrics[keep] = quadrics[keep] + quadrics[gone]
        merge = torch.arange(nv, device=device)
        merge[gone] = keep
        faces = merge[faces]
        degenerate = (
            (faces[:, 0] == faces[:, 1])
            | (faces[:, 1] == faces[:, 2])
            | (faces[:, 2] == faces[:, 0])
        )
        faces = faces[~degenerate]
        alive = torch.ones(nv, dtype=torch.bool, device=device)
        alive[gone] = False
        compact = torch.cumsum(alive.long(), 0) - 1
        faces = compact[faces]
        coords, quadrics = coords[alive], quadrics[alive]
        vertex_map = compact[merge[vertex_map]]
    coords = coords + center
    # vertices that did not move keep their exact coordinates
    alone = torch.bincount(vertex_map, minlength=len(coords)) == 1
    kept = alone[vertex_map]
    coords[vertex_map[kept]] = original[kept]
    return Decimation(coords, faces, vertex_map)
