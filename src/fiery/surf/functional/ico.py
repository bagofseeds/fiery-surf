"""
Icospheres: the icosahedron and its edge-midpoint subdivisions, projected
on the unit sphere.

Level `L` has `10·4^L + 2` vertices and `20·4^L` triangles; its vertices
are those of level `L - 1` followed by the midpoints of its edges (see
[`subdivide`][fiery.surf.topology.subdivide]). Triangles are
oriented counterclockwise seen from outside (outward normals in a
right-handed system).
"""

from __future__ import annotations

import collections
import math
from typing import Iterator

import torch

from ..topology import MeshMap, Topology, subdivide

__all__ = ["icosahedron", "icosphere", "iter_icospheres"]


def icosahedron(
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Regular icosahedron inscribed in the unit sphere.

    Returns
    -------
    vertices : (12, 3) tensor
    faces : (20, 3) int64 tensor
    """
    t = (1 + math.sqrt(5)) / 2
    vertices = torch.tensor(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=torch.float64,
    )  # fmt: skip
    faces = torch.tensor(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ],
        dtype=torch.int64,
    )  # fmt: skip
    vertices.div_(vertices.norm(dim=-1, keepdim=True))
    return vertices.to(dtype), faces


def iter_icospheres(
    level: int, dtype: torch.dtype = torch.float32
) -> Iterator[tuple[torch.Tensor, Topology, MeshMap | None]]:
    """
    Icospheres of levels `0..level`, built as they are yielded: only the
    current level is held.

    Parameters
    ----------
    level : int
    dtype : torch.dtype
        Data type of the vertices.

    Yields
    ------
    vertices : (V_l, 3) tensor
        Vertices of the level, on the unit sphere.
    topology : Topology
        Its connectivity.
    map : MeshMap or None
        Map from the previous level (`None` at level 0).
    """
    vertices, faces = icosahedron(torch.float64)
    topology = Topology(faces, len(vertices))
    yield vertices.to(dtype), topology, None
    for _ in range(level):
        topology, link = subdivide(topology)
        nb_coarse = len(vertices)
        vertices = link.upsample(vertices)
        # the new vertices (edge midpoints) are projected on the sphere
        new = vertices[nb_coarse:]
        new.div_(new.norm(dim=-1, keepdim=True))
        yield vertices.to(dtype), topology, link


def icosphere(
    level: int, dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Icosphere of a given level (without keeping the coarser levels).

    Parameters
    ----------
    level : int
    dtype : torch.dtype

    Returns
    -------
    vertices : (10·4^level + 2, 3) tensor
    faces : (20·4^level, 3) int64 tensor
    """
    # run through the levels, keeping only the last
    last = collections.deque(iter_icospheres(level, dtype), maxlen=1)
    vertices, topology, _ = last[0]
    return vertices, topology.faces
