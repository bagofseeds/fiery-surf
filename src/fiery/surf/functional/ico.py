"""
Icospheres: the icosahedron and its edge-midpoint subdivisions, projected
on the unit sphere.

Level `L` has `10·4^L + 2` vertices and `20·4^L` triangles; its vertices
are those of level `L - 1` followed by the midpoints of its edges (see
[`subdivide`][fiery.surf.topology.subdivide]). Triangles are
oriented counterclockwise seen from outside (outward normals in a
right-handed system).

The triangles of level `L` are those of level `L - 1` cut in four: the
corner triangles of the coarse triangles `t` (rows `t`), followed by
their three other children (rows `F + 3t`, `F + 3t + 1`, `F + 3t + 2`,
with `F` the number of coarse triangles). [`IcosphereLocator`][] uses
this to locate points by descending the levels, four candidates at a
time, instead of searching a mesh.

Levels 5, 6 and 7 are the spheres of FreeSurfer's `fsaverage5`,
`fsaverage6` and `fsaverage`: same vertices and same triangles, in the
same order (fields on those meshes can be used as they are). This is not
so for `fsaverage3` and `fsaverage4`, which start from another
icosahedron.
"""

from __future__ import annotations

import collections
import math
from typing import Iterator

import torch

from .._compat import amin
from ..topology import MeshMap, Topology, subdivide
from .barycentric import Location, interpolate

__all__ = ["IcosphereLocator", "icosahedron", "icosphere", "iter_icospheres"]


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
    # two poles, and two rings of five vertices (FreeSurfer's order)
    longitude = torch.tensor(
        [-2, 0, 2, 4, -4, -3, -1, 1, 3, 5], dtype=torch.float64
    )
    longitude = longitude * (math.pi / 5)
    vertices = torch.zeros(12, 3, dtype=torch.float64)
    vertices[1:11, 0] = 2 * longitude.cos()
    vertices[1:11, 1] = 2 * longitude.sin()
    vertices[1:6, 2], vertices[6:11, 2] = 1, -1
    vertices[0, 2], vertices[11, 2] = 1, -1
    faces = torch.tensor(
        [
            [0, 3, 4], [0, 4, 5], [0, 5, 1], [0, 1, 2], [0, 2, 3],
            [3, 2, 8], [3, 8, 9], [3, 9, 4], [4, 9, 10], [4, 10, 5],
            [5, 10, 6], [5, 6, 1], [1, 6, 7], [1, 7, 2], [2, 7, 8],
            [8, 11, 9], [9, 11, 10], [10, 11, 6], [6, 11, 7], [7, 11, 8],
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


def _triple(a: torch.Tensor, b: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """`det(a, b, p) = (a × b) · p`."""
    return (torch.cross(a, b, dim=-1) * p).sum(-1)


class IcosphereLocator:
    """
    Location of points of the sphere on an icosphere, by descending its
    levels: the triangle of the icosahedron whose cone (from the centre)
    holds the point, then that of its four children which holds it, and
    so on. It costs `4 L` cone tests per point, without any search, and
    needs no starting guess: it suits points that move far (deformations
    of the sphere, rotations), where
    [`locate`][fiery.surf.functional.barycentric.locate] would walk.

    The children of a triangle tile its cone exactly (the edge midpoints
    are on the sphere, hence on the great circles of the coarse edges),
    so that the descent is exact up to rounding, for points on the
    boundaries of cones.

    Parameters
    ----------
    level : int
        Level of the icosphere.
    dtype : torch.dtype
    device : torch.device, optional

    Attributes
    ----------
    vertices : (V, 3) tensor
        The icosphere (unit sphere).
    faces : (F, 3) int64 tensor
    topology : Topology
    """

    def __init__(
        self,
        level: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        self.level = int(level)
        faces = []
        for vertices, topology, _ in iter_icospheres(level, torch.float64):
            faces.append(topology.faces)
        self.topology = topology
        self.vertices = vertices.to(dtype=dtype, device=device)
        self.faces = topology.faces.to(self.vertices.device)
        # normals of the planes through the centre that bound the cones:
        # the edges of the icosahedron, then, at each level, the edges of
        # the central child of each coarse triangle, which separate it
        # from the corner children (a, b, c)
        a, b, c = vertices[faces[0]].unbind(-2)
        edges = torch.stack(
            [torch.cross(x, y, dim=-1) for x, y in ((a, b), (b, c), (c, a))],
            -2,
        )
        self._edges = [edges.to(self.vertices)]
        for fine in faces[1:]:
            nb_coarse = len(fine) // 4
            ab, bc, ca = vertices[fine[nb_coarse + 1 :: 3]].unbind(-2)
            edges = torch.stack(
                [
                    torch.cross(ca, ab, dim=-1),  # corner a beyond
                    torch.cross(ab, bc, dim=-1),  # corner b beyond
                    torch.cross(bc, ca, dim=-1),  # corner c beyond
                ],
                -2,
            )
            self._edges.append(edges.to(self.vertices))

    def __repr__(self) -> str:
        return f"{type(self).__name__}(level={self.level})"

    def locate(self, points: torch.Tensor) -> Location:
        """
        Triangle and barycentric coordinates of the point where the ray
        from the centre through each point meets the icosphere.

        Parameters
        ----------
        points : (..., 3) tensor
            Points (any non-zero norm).

        Returns
        -------
        location : Location
            `faces` and `barycentric` of shape `(...,)` and `(..., 3)`;
            `points`, the points of the icosphere, and `distance`.
        """
        shape = points.shape[:-1]
        p = points.reshape(-1, 3).to(self.vertices)
        # level 0: the cone of each of the 20 triangles
        score = amin(torch.einsum("fej,nj->nfe", self._edges[0], p), -1)
        face = score.argmax(-1)
        # child of t beyond corner a, b, c, or the central one
        child = torch.tensor([0, 3, 1, 2], device=p.device)
        for level in range(1, self.level + 1):
            nb_coarse = len(self._edges[level])
            side = (self._edges[level][face] * p[:, None]).sum(-1)
            low, corner = side.min(-1)
            which = torch.where(low < 0, corner, torch.full_like(corner, 3))
            rank = child[which]  # 0: corner a (row t), k: row F + 3t + k - 1
            face = torch.where(
                rank == 0, face, nb_coarse + 3 * face + rank - 1
            )
        a, b, c = self.vertices[self.faces[face]].unbind(-2)
        # the ray meets the plane of (a, b, c) at barycentric coordinates
        # proportional to det(b, c, p), det(c, a, p), det(a, b, p)
        bary = torch.stack(
            [_triple(b, c, p), _triple(c, a, p), _triple(a, b, p)], -1
        ).clamp_min(0)
        bary = bary / bary.sum(-1, keepdim=True).clamp_min(1e-30)
        located = interpolate(self.vertices, self.topology, face, bary)
        distance = (located - p).norm(dim=-1)
        return Location(
            face.reshape(shape),
            bary.reshape(*shape, 3),
            located.reshape(*shape, 3),
            distance.reshape(shape),
        )

    def interpolate(
        self, values: torch.Tensor, points: torch.Tensor
    ) -> torch.Tensor:
        """
        Piecewise-linear fields of the icosphere at points of the sphere.

        Parameters
        ----------
        values : (..., V) or (..., V, C) tensor
            With `channels_last`-style vectors (`C`), give `(..., V, C)`.
        points : (N, 3) tensor

        Returns
        -------
        values : (..., N) or (..., N, C) tensor
        """
        location = self.locate(points)
        corners = self.faces[location.faces]  # (N, 3)
        w = location.barycentric.to(values.dtype)
        if values.shape[-1] == len(self.vertices):
            return (values[..., corners] * w).sum(-1)
        return (values[..., corners, :] * w[..., None]).sum(-2)
