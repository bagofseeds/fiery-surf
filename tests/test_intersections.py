"""Self-intersections, against a brute-force search."""

from __future__ import annotations

import torch

from fiery.surf.functional import icosphere
from fiery.surf.functional.intersections import (
    _segment_crosses,
    self_intersections,
)
from fiery.surf.functional.sphere import _axis_angle

F64 = torch.float64


def _brute_force(coords: torch.Tensor, faces: torch.Tensor) -> int:
    nf = len(faces)
    i, j = torch.triu_indices(nf, nf, 1)
    corners = coords[faces]
    shared = (faces[i][:, :, None] == faces[j][:, None, :]).any(-1).any(-1)
    crossing = torch.zeros(len(i), dtype=torch.bool)
    for first, second in ((corners[i], corners[j]), (corners[j], corners[i])):
        a, b, c = second.unbind(1)
        for k in range(3):
            p, q = first[:, k], first[:, (k + 1) % 3]
            crossing |= _segment_crosses(p, q, a, b, c, 1e-9)
    return int((crossing & ~shared).sum())


def test_clean_sphere() -> None:
    x, faces = icosphere(4, F64)
    found = self_intersections(x, faces)
    assert len(found.pairs) == 0 and not bool(found.faces.any())


def test_two_spheres_match_brute_force() -> None:
    x, faces = icosphere(2, F64)
    axis = torch.tensor([0.36, 0.48, 0.8], dtype=F64)
    rotation = _axis_angle(axis, torch.tensor(0.7, dtype=F64))
    other = x @ rotation.T + torch.tensor([0.7, 0.0, 0.0], dtype=F64)
    coords = torch.cat([x, other])
    both = torch.cat([faces, faces + len(x)])
    found = self_intersections(coords, both)
    assert len(found.pairs) == _brute_force(coords, both) > 0
    # every pair links the two spheres
    nf = len(faces)
    assert bool(((found.pairs[:, 0] < nf) & (found.pairs[:, 1] >= nf)).all())


def test_vertex_pushed_through() -> None:
    x, faces = icosphere(3, F64)
    folded = x.clone()
    folded[0] = -1.5 * folded[0]
    found = self_intersections(folded, faces)
    assert len(found.pairs) > 0
    # the triangles of the moved vertex are among the intersecting ones
    moved = (faces == 0).any(-1)
    assert bool((found.faces & moved).any())
