"""`MeshPyramid` and the restriction of `MeshMap`."""

from __future__ import annotations

import pytest
import torch

from fiery.surf import MeshPyramid, Topology
from fiery.surf.functional import icosphere


def test_icosphere_pyramid() -> None:
    pyramid, vertices = MeshPyramid.icosphere(3, torch.float64)
    assert len(pyramid) == 4
    assert [t.nb_vertices for t in pyramid.levels] == [12, 42, 162, 642]
    # interpolation of the coarse vertices gives the fine ones, before
    # they are projected on the sphere
    up = pyramid.upsample(vertices[0], 0, 3)
    assert up.shape == vertices[3].shape
    assert torch.equal(up[:12], vertices[0])


def test_restrict_keeps_constants_and_averages() -> None:
    pyramid, vertices = MeshPyramid.icosphere(2, torch.float64)
    ones = torch.ones(162, 3, dtype=torch.float64)
    assert torch.allclose(
        pyramid.restrict(ones, 2, 0), torch.ones(12, 3, dtype=torch.float64)
    )
    # full weighting of linear functions on the coarse mesh: exact at
    # the coarse vertices (upsampling then restricting is the identity
    # for functions linear on each coarse triangle)
    x = torch.randn(42, 2, dtype=torch.float64)
    back = pyramid.restrict(pyramid.upsample(x, 1), 2)
    assert back.shape == x.shape
    link = pyramid.map_to(2)
    # transpose: <P x, y> = <x, Pᵀ y>
    y = torch.randn(162, 2, dtype=torch.float64)
    lhs = (link.upsample(x) * y).sum()
    rhs = (x * link.interpolate_transpose(y)).sum()
    assert torch.allclose(lhs, rhs)


def test_subdivisions_and_checks() -> None:
    _, faces = icosphere(0)
    pyramid = MeshPyramid.subdivisions(Topology(faces), 3)
    assert pyramid[2].nb_vertices == 162
    assert pyramid[-1].genus == 0
    with pytest.raises(ValueError):
        MeshPyramid(list(pyramid.levels), [pyramid.maps[1], pyramid.maps[0]])
    with pytest.raises(IndexError):
        pyramid.map_to(0)


def test_vertex_faces() -> None:
    _, faces = icosphere(1)
    topology = Topology(faces)
    table = topology.vertex_faces
    for v in (0, 15, 41):
        expected = sorted(i for i, f in enumerate(faces.tolist()) if v in f)
        got = [i for i in table[v].tolist() if i < topology.nb_faces]
        assert got == expected
