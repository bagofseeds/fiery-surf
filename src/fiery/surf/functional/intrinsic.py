"""
Intrinsic Delaunay triangulations, and the cotangent Laplacian on them.

The cotangent Laplacian of a mesh has negative weights on its
non-Delaunay edges (those whose two opposite angles sum to more than
π), common on obtuse triangles (e.g. on the steep walls of sulci). With
them, it no longer places each vertex at a convex combination of its
neighbours: harmonic and conformal maps (inflation, spherical maps,
flattening) can then fold triangles.

An intrinsic triangulation describes the same surface by different
edges: it keeps the vertices (their number, order and positions) and
the geometry (the surface is unchanged), but connects the vertices by
geodesics drawn on the surface, known only through their lengths.
Flipping the non-Delaunay edges until there are none (Bobenko and
Springborn, 2007) gives the
intrinsic Delaunay triangulation, whose cotangent Laplacian has no
negative weights and is still the Laplacian of the same surface (with
the same linear precision, and the same conformal flows).

Each pass flips at once the worst non-Delaunay edge of every pair of
triangles (no triangle takes part in two flips), with lengths computed
by unfolding the two triangles of the edge in the plane. A flip that
would join two vertices that an edge already joins is skipped (meshes
here have at most one edge between two vertices): the few edges left
are counted in `remaining`.

The intrinsic triangulation is only used to build operators: functions
that use it (e.g. `stiffness(..., delaunay=True)`, inflation, spherical
maps, flattening) return values at the same vertices, to use with the
original faces. Guarantees hold for the intrinsic triangles, not
necessarily for the original ones. On a synthetic cortex with deep,
cusped sulci (many near-degenerate triangles), maps built with it fold
half as many original triangles; on a real white surface (246k
vertices), the plain cotangent Laplacian folds none either, and the
intrinsic one is slower (it is therefore an option, not the default).
See also the fold barrier
[`folding_energy`][fiery.surf.functional.inflation.folding_energy].

References
----------
1. Bobenko AI, Springborn BA. "A Discrete Laplace–Beltrami Operator for
   Simplicial Surfaces." *Discrete & Computational Geometry* 38 (2007),
   740–756.
2. Sharp N, Soliman Y, Crane K. "Navigating Intrinsic Triangulations."
   *ACM Transactions on Graphics* 38 (2019), 55.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from .._compat import floor_divide, maximum, minimum, searchsorted
from ..topology import Topology, TopologyLike, as_topology

__all__ = [
    "IntrinsicTriangulation",
    "cotangents_from_lengths",
    "intrinsic_delaunay",
    "intrinsic_stiffness",
]


class IntrinsicTriangulation(NamedTuple):
    """An intrinsic triangulation (see [`intrinsic_delaunay`][])."""

    faces: torch.Tensor
    """`(F, 3)` triangles (same vertices, other edges; orientation
    kept)."""

    lengths: torch.Tensor
    """`(F, 3)` length of the edge opposite to each corner."""

    flips: int
    """Number of edges flipped."""

    remaining: int
    """Number of non-Delaunay edges left (whose flip would duplicate an
    edge)."""


def _face_lengths(coords: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    corners = coords[faces]
    return torch.stack(
        [
            (corners[:, 2] - corners[:, 1]).norm(dim=-1),
            (corners[:, 0] - corners[:, 2]).norm(dim=-1),
            (corners[:, 1] - corners[:, 0]).norm(dim=-1),
        ],
        -1,
    )


def _areas(lengths: torch.Tensor) -> torch.Tensor:
    """Areas from the three lengths (Heron, in a stable form)."""
    a, b, c = lengths.sort(-1, descending=True).values.unbind(-1)
    product = (a + (b + c)) * (c - (a - b)) * (c + (a - b)) * (a + (b - c))
    return product.clamp_min(0).sqrt() / 4


def cotangents_from_lengths(lengths: torch.Tensor) -> torch.Tensor:
    """
    Cotangent of the angle at each corner of triangles given by the
    lengths of their edges: `(b² + c² - a²) / 4A` at the corner opposite
    to `a`.

    Parameters
    ----------
    lengths : (..., F, 3) tensor
        Length of the edge opposite to each corner.

    Returns
    -------
    cot : (..., F, 3) tensor
        Degenerate triangles count as having an area of at least `1e-4`
        times the mean area (as in
        [`cotangents`][fiery.surf.functional.operators.cotangents]).
    """
    square = lengths * lengths
    area = _areas(lengths)
    area = maximum(area, 1e-4 * area.mean(-1, keepdim=True))
    return (square.sum(-1, keepdim=True) - 2 * square) / (4 * area[..., None])


def _half_edges(faces: torch.Tensor, nb_vertices: int):
    """Interior edges as pairs of half-edges (`3 face + corner`, the
    corner opposite to the edge), and the sorted keys of all edges."""
    start = faces.roll(-1, 1).reshape(-1)  # corner c: edge (c+1, c+2)
    end = faces.roll(-2, 1).reshape(-1)
    key = minimum(start, end) * nb_vertices + maximum(start, end)
    order = torch.argsort(key)
    sorted_key = key[order]
    n = len(sorted_key)
    # p starts a group of exactly two equal keys (an interior edge)
    pair = sorted_key[1:] == sorted_key[:-1]
    before = torch.ones_like(pair)
    before[1:] = sorted_key[1:-1] != sorted_key[:-2]
    after = torch.ones_like(pair)
    after[:-1] = sorted_key[2:] != sorted_key[1:-1]
    start_of_pair = pair & before & after
    position = torch.arange(n - 1, device=faces.device)[start_of_pair]
    return order[position], order[position + 1], torch.unique(key)


def intrinsic_delaunay(
    coords: torch.Tensor,
    topology: TopologyLike,
    max_passes: int = 1000,
    eps: float | None = None,
) -> IntrinsicTriangulation:
    """
    Intrinsic Delaunay triangulation of a mesh, by parallel edge flips
    (see the [module][fiery.surf.functional.intrinsic]).

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    max_passes : int
    eps : float, optional
        Edges with `cot α + cot β ≥ -eps c` count as Delaunay, where `c`
        is the sum of the cotangents of the six angles of their two
        triangles (the scale of the rounding errors). Default: 32 times
        the precision of the data type, and at least `1e-10`. Without a
        margin above the rounding errors, the diagonals of quads whose
        corners are on a circle (e.g. on a regular grid) would be flipped
        back and forth.

    Returns
    -------
    triangulation : IntrinsicTriangulation
    """
    topology = as_topology(topology, len(coords))
    nv = len(coords)
    faces = topology.faces.to(coords.device).clone()
    lengths = _face_lengths(coords, faces)
    if eps is None:
        eps = max(1e-10, 32 * torch.finfo(coords.dtype).eps)
    flips = 0
    remaining = 0
    for _ in range(max_passes):
        h1, h2, keys = _half_edges(faces, nv)
        f1, c1 = floor_divide(h1, 3), h1 % 3
        f2, c2 = floor_divide(h2, 3), h2 % 3
        cot = cotangents_from_lengths(lengths)
        violation = cot[f1, c1] + cot[f2, c2]
        scale = cot.sum(-1)
        bad = violation < -eps * (scale[f1] + scale[f2])
        k, m = faces[f1, c1], faces[f2, c2]
        new_key = minimum(k, m) * nv + maximum(k, m)
        position = searchsorted(keys, new_key).clamp_max(len(keys) - 1)
        exists = keys[position] == new_key
        flippable = bad & ~exists & (k != m)
        remaining = int((bad & ~flippable).sum())
        if not bool(flippable.any()):
            break
        # the worst edge of each of its two triangles
        index = flippable.nonzero()[:, 0]
        rank = torch.empty_like(index)
        rank[torch.argsort(violation[index])] = torch.arange(
            len(index), device=index.device
        )
        best = torch.full(
            (len(faces),), len(index), dtype=torch.long, device=faces.device
        )
        for f in (f1[index], f2[index]):
            best = minimum(best, _scatter_min(f, rank, len(faces)))
        chosen = (rank == best[f1[index]]) & (rank == best[f2[index]])
        index = index[chosen]
        # two flips of a pass must not create the same edge
        _, first = _unique_first(new_key[index])
        index = index[first]
        a1, b1, a2, b2 = f1[index], c1[index], f2[index], c2[index]
        # face 1 = (i, j, k) from its corner k; face 2 = (j, i, m)
        i = faces[a1, (b1 + 1) % 3]
        j = faces[a1, (b1 + 2) % 3]
        k = faces[a1, b1]
        m = faces[a2, b2]
        ij = lengths[a1, b1]
        jk = lengths[a1, (b1 + 1) % 3]
        ki = lengths[a1, (b1 + 2) % 3]
        im = lengths[a2, (b2 + 1) % 3]
        mj = lengths[a2, (b2 + 2) % 3]
        # unfold: i at 0, j on the x axis, k above, m below
        xk = (ij * ij + ki * ki - jk * jk) / (2 * ij)
        yk = (ki * ki - xk * xk).clamp_min(0).sqrt()
        xm = (ij * ij + im * im - mj * mj) / (2 * ij)
        ym = -(im * im - xm * xm).clamp_min(0).sqrt()
        km = ((xk - xm) ** 2 + (yk - ym) ** 2).sqrt()
        faces[a1] = torch.stack([i, m, k], -1)
        lengths[a1] = torch.stack([km, ki, im], -1)
        faces[a2] = torch.stack([m, j, k], -1)
        lengths[a2] = torch.stack([jk, km, mj], -1)
        flips += len(index)
    return IntrinsicTriangulation(faces, lengths, flips, remaining)


def _unique_first(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique values and the position of the first occurrence of each."""
    order = torch.argsort(values)
    sorted_values = values[order]
    head = torch.ones_like(sorted_values, dtype=torch.bool)
    head[1:] = sorted_values[1:] != sorted_values[:-1]
    return sorted_values[head], order[head]


def _scatter_min(
    group: torch.Tensor, value: torch.Tensor, size: int
) -> torch.Tensor:
    """Smallest value of each group (`size` groups; large if empty)."""
    out = torch.full(
        (size,),
        int(value.max()) + 1 if len(value) else 0,
        dtype=value.dtype,
        device=value.device,
    )
    if len(group) == 0:
        return out
    order = torch.argsort(group * (int(value.max()) + 1) + value)
    sorted_group = group[order]
    head = torch.ones_like(sorted_group, dtype=torch.bool)
    head[1:] = sorted_group[1:] != sorted_group[:-1]
    out[sorted_group[head]] = value[order][head]
    return out


def intrinsic_stiffness(coords: torch.Tensor, topology: TopologyLike):
    """
    Stiffness matrix (cotangent Laplacian) on the intrinsic Delaunay
    triangulation of a mesh: no negative weights, same surface (see the
    [module][fiery.surf.functional.intrinsic]).

    Its sparsity is that of the intrinsic triangulation, whose topology
    it carries (`operator.topology`): use it with fields on the same
    vertices.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor

    Returns
    -------
    stiffness : VertexOperator
    """
    from .operators import VertexOperator, _edge_weights

    intrinsic = intrinsic_delaunay(coords, topology)
    triangulation = Topology(intrinsic.faces, len(coords))
    half_cot = cotangents_from_lengths(intrinsic.lengths) * -0.5
    weights = _edge_weights(half_cot, triangulation).to(coords.device)
    return VertexOperator(-weights.sum(-1), weights, triangulation)
