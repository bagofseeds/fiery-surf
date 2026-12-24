"""Barycentric coordinates, location, interpolation, resampling and
random points on meshes."""

from __future__ import annotations

import pytest
import torch

from fiery.surf import Topology
from fiery.surf.functional import barycentric as B
from fiery.surf.functional import icosphere

F64 = torch.float64


def _sphere(level: int = 3) -> tuple[torch.Tensor, Topology]:
    coords, faces = icosphere(level, F64)
    return coords, Topology(faces)


def test_barycentric_coordinates() -> None:
    a = torch.tensor([0.0, 0.0, 0.0], dtype=F64)
    b = torch.tensor([1.0, 0.0, 0.0], dtype=F64)
    c = torch.tensor([0.0, 1.0, 0.0], dtype=F64)
    p = torch.tensor([[0.25, 0.25, 3.0], [1.0, 1.0, -1.0]], dtype=F64)
    bary = B.barycentric_coordinates(p, a, b, c)
    assert torch.allclose(
        bary, torch.tensor([[0.5, 0.25, 0.25], [-1.0, 1.0, 1.0]], dtype=F64)
    )
    closest, distance = B.closest_points_on_triangles(p, a, b, c)
    assert torch.allclose(
        closest, torch.tensor([[0.5, 0.25, 0.25], [0.0, 0.5, 0.5]], dtype=F64)
    )
    assert torch.allclose(
        distance, torch.tensor([3.0, (0.5 + 1.0) ** 0.5], dtype=F64)
    )


@pytest.mark.parametrize("mode", ["closest", "radial"])
def test_locate_on_sphere(mode: str) -> None:
    x, t = _sphere(3)
    torch.manual_seed(0)
    q = torch.randn(300, 3, dtype=F64)
    q = q / q.norm(dim=-1, keepdim=True) * 1.1
    loc = B.locate(q, x, t, mode)
    assert bool((loc.barycentric >= -1e-12).all())
    assert torch.allclose(loc.barycentric.sum(-1), torch.ones(300, dtype=F64))
    a, b, c = x[t.faces].unbind(-2)
    if mode == "closest":
        _, dist = B.closest_points_on_triangles(
            q[:, None].expand(-1, len(a), 3), a, b, c
        )
        assert torch.allclose(loc.distance, dist.min(-1).values)
    else:
        unit = loc.points / loc.points.norm(dim=-1, keepdim=True)
        assert torch.allclose(unit, q / q.norm(dim=-1, keepdim=True))
    with pytest.raises(ValueError):
        B.locate(q, x, t, "other")


def test_radial_locate_on_an_irregular_sphere() -> None:
    """Radially, every point is in the one triangle its ray crosses
    (exhaustive search), with the nearest vertex's own triangles tried
    first: on a jittered sphere some points fall in the ring beyond."""
    x, t = _sphere(3)
    torch.manual_seed(0)
    jitter = x + 0.3 * x.new_tensor(0.1) * torch.randn_like(x)
    jitter = jitter / jitter.norm(dim=-1, keepdim=True)
    q = torch.randn(2000, 3, dtype=F64)
    loc = B.locate(q, jitter, t, "radial")
    a, b, c = jitter[t.faces].unbind(-2)
    _, outside = B._radial(q[:, None].expand(-1, len(a), 3), a, b, c)
    exhaustive = outside.argmin(-1)
    rows = torch.arange(len(q))
    assert bool((outside[rows, exhaustive] <= 1e-12).all())
    assert bool((outside[rows, loc.faces] <= 1e-12).all())
    # (points on an edge are in either triangle)
    assert float((loc.faces == exhaustive).double().mean()) > 0.999


def test_interpolate_and_resample() -> None:
    x, t = _sphere(4)
    coef = torch.tensor([1.0, 2.0, -1.0], dtype=F64)
    values = x @ coef
    torch.manual_seed(0)
    faces, bary = B.sample_points(x, t, 500)
    points = B.interpolate(x, t, faces, bary)
    assert torch.allclose(B.interpolate(values, t, faces, bary), points @ coef)
    channels = B.interpolate(
        torch.stack([values, 2 * values], -1), t, faces, bary
    )
    assert channels.shape == (500, 2)
    # resampling onto a coarser sphere: its vertices are vertices of the
    # finer one, where linear interpolation is exact
    y, _ = icosphere(2, F64)
    for mode in ("closest", "radial"):
        assert torch.allclose(B.resample(values, x, t, y, mode), y @ coef)


def test_sample_points_is_uniform() -> None:
    """Two triangles of areas 1/2 and 1: a third of the points in the
    first; uniform within each (mean barycentric coordinates 1/3)."""
    coords = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0]], dtype=F64
    )
    faces = torch.tensor([[0, 1, 2], [1, 3, 2]])
    generator = torch.Generator().manual_seed(0)
    which, bary = B.sample_points(coords, faces, 40000, generator)
    assert bool((bary >= 0).all())
    assert torch.allclose(bary.sum(-1), torch.ones(40000, dtype=F64))
    first = float((which == 0).double().mean())
    assert first == pytest.approx(1 / 3, abs=0.01)
    third = torch.full((3,), 1 / 3, dtype=F64)
    assert torch.allclose(bary.mean(0), third, atol=0.01)
    # uniform: a quarter of the points are in the corner triangle λ0 > ½
    assert float((bary[:, 0] > 0.5).double().mean()) == pytest.approx(
        0.25, abs=0.01
    )


def test_icosphere_locator():
    from fiery.surf.functional import IcosphereLocator

    locator = IcosphereLocator(4, torch.float64)
    g = torch.Generator().manual_seed(0)
    points = torch.randn(3000, 3, generator=g, dtype=torch.float64)
    found = locator.locate(points)
    # the same triangles as a search of the mesh
    ref = B.locate(points, locator.vertices, locator.topology, "radial")
    assert (found.faces == ref.faces).all()
    assert torch.allclose(found.barycentric, ref.barycentric, atol=1e-10)
    # the located points are on the rays of the queries
    unit = points / points.norm(dim=-1, keepdim=True)
    located = found.points / found.points.norm(dim=-1, keepdim=True)
    assert (located - unit).norm(dim=-1).max() < 1e-12
    # vertices are found where they are; values are interpolated
    at_vertices = locator.locate(locator.vertices * 3)
    assert (at_vertices.points - locator.vertices).abs().max() < 1e-12
    values = locator.vertices[:, 2] ** 2
    assert torch.allclose(
        locator.interpolate(values, locator.vertices), values, atol=1e-12
    )
    vectors = locator.interpolate(locator.vertices, points)
    assert torch.allclose(vectors, found.points, atol=1e-12)
