"""Signed distances: pseudo-normals, points, and distance volumes."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from fiery.surf.functional import icosphere
from fiery.surf.functional.barycentric import closest_points_on_triangles
from fiery.surf.functional.distance import (
    distance_volume,
    pseudonormals,
    signed_distance,
)

from .helpers import meshgrid_ij

F64 = torch.float64
CENTER = torch.tensor([0.3, -0.2, 0.1], dtype=F64)
HAS_DISTMAP = importlib.util.find_spec("fiery.distmap") is not None


def _sphere(level: int = 3, radius: float = 10.0):
    x, faces = icosphere(level, F64)
    return radius * x + CENTER, faces


def _grid(shape, affine):
    index = torch.stack(
        meshgrid_ij(*[torch.arange(n, dtype=F64) for n in shape]), -1
    )
    return index @ affine[:3, :3].T + affine[:3, 3]


def test_pseudonormals_point_outwards() -> None:
    coords, faces = _sphere()
    normals = pseudonormals(coords, faces)
    radial = coords - CENTER
    assert bool(((normals.vertices * radial).sum(-1) > 0).all())
    centres = coords[faces].mean(1) - CENTER
    assert bool(((normals.faces * centres).sum(-1) > 0).all())
    assert bool(((normals.edges.norm(dim=-1) - 2).abs() < 0.1).all())


def test_signed_distance_of_points() -> None:
    coords, faces = _sphere(4)
    torch.manual_seed(0)
    direction = torch.randn(300, 3, dtype=F64)
    direction = direction / direction.norm(dim=-1, keepdim=True)
    radius = 10 + 2 * torch.randn(300, 1, dtype=F64)
    points = CENTER + direction * radius
    distance = signed_distance(points, coords, faces)
    # exact for the polyhedron: within its sag below the sphere
    assert float((distance - (radius[:, 0] - 10)).abs().max()) < 0.05
    assert bool((torch.sign(distance) == torch.sign(radius[:, 0] - 10)).all())


def test_distance_volume_band_is_exact() -> None:
    coords, faces = _sphere(3)
    shape = (24, 26, 22)
    affine = torch.tensor(
        [
            [1.0, 0, 0, -12.0],
            [0, 1.0, 0, -13.0],
            [0, 0, 1.1, -11.5],
            [0, 0, 0, 1],
        ],
        dtype=F64,
    )
    d = distance_volume(coords, faces, shape, affine, band=2.0, far="truncate")
    world = _grid(shape, affine)
    exact = (world - CENTER).norm(dim=-1) - 10
    # signs everywhere (away from the surface)
    away = exact.abs() > 0.5
    assert bool((torch.sign(d) == torch.sign(exact))[away].all())
    # in the band: the exact distance to the polyhedron (brute force)
    band = d.abs() < 2.0 - 1e-6
    points = world[band]
    a, b, c = coords[faces].unbind(1)
    _, dist = closest_points_on_triangles(
        points[:, None].expand(-1, len(faces), 3), a, b, c
    )
    assert torch.allclose(d[band].abs(), dist.min(-1).values, atol=1e-10)
    # truncated far field
    assert torch.allclose(d[~band].abs(), torch.full_like(d[~band], 2.0))
    unsigned = distance_volume(
        coords, faces, shape, affine, far="truncate", signed=False
    )
    assert torch.allclose(unsigned, d.abs())


@pytest.mark.skipif(not HAS_DISTMAP, reason="needs fiery-distmap")
def test_distance_volume_far_field() -> None:
    coords, faces = _sphere(3)
    shape = (32, 32, 32)
    affine = torch.eye(4, dtype=F64)
    affine[:3, 3] = -15.5
    d = distance_volume(coords, faces, shape, affine, far="edt")
    exact = (_grid(shape, affine) - CENTER).norm(dim=-1) - 10
    assert float((d - exact).abs().max()) < 1.1  # about a voxel


def test_distance_volume_arguments() -> None:
    coords, faces = _sphere(1)
    with pytest.raises(ValueError):
        distance_volume(coords, faces, (8, 8, 8), far="other")
    if not HAS_DISTMAP:
        with pytest.raises(ImportError):
            distance_volume(coords, faces, (8, 8, 8), far="edt")
