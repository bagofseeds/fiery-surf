"""Exact nearest vertices, and distances between surfaces."""

from __future__ import annotations

import pytest
import torch

import fiery.surf as fs
from fiery.surf.functional import icosphere
from fiery.surf.functional.barycentric import closest_points_on_triangles
from fiery.surf.functional.comparison import compare_surfaces, point_to_surface
from fiery.surf.functional.nearest import nearest_vertex

F64 = torch.float64


def _folded(level: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    x, faces = icosphere(level, F64)
    wave = torch.sin(9 * x[:, :1]) * torch.cos(8 * x[:, 1:2])
    return 50 * x * (1 + 0.2 * wave), faces


@pytest.mark.parametrize("noise", [0.1, 3.0])
def test_nearest_vertex_is_exact(noise: float) -> None:
    coords, _ = _folded()
    generator = torch.Generator().manual_seed(0)
    index = torch.randint(0, len(coords), (3000,), generator=generator)
    points = coords[index] + noise * torch.randn(
        3000, 3, dtype=F64, generator=generator
    )
    far = 300 * torch.randn(20, 3, dtype=F64, generator=generator)
    points = torch.cat([points, far])
    found, distance = nearest_vertex(points, coords)
    exact = torch.cdist(points, coords).min(-1).values
    assert torch.allclose(distance, exact)
    assert torch.allclose((coords[found] - points).norm(dim=-1), exact)


def test_point_to_surface_is_exact_on_folds() -> None:
    coords, faces = _folded(3)
    generator = torch.Generator().manual_seed(1)
    points = coords[torch.randint(0, len(coords), (300,), generator=generator)]
    points = points + 2 * torch.randn(300, 3, dtype=F64, generator=generator)
    distance = point_to_surface(points, coords, faces)
    a, b, c = coords[faces].unbind(1)
    _, brute = closest_points_on_triangles(
        points[:, None].expand(-1, len(faces), 3), a, b, c
    )
    assert torch.allclose(distance, brute.min(-1).values)


def test_compare_surfaces() -> None:
    x, faces = icosphere(4, F64)
    same = compare_surfaces(x, faces, x, faces)
    assert float(same.hausdorff) < 1e-10 and float(same.chamfer) < 1e-20
    # concentric spheres: 0.1 apart, up to the sag of the triangles
    result = compare_surfaces(x, faces, 1.1 * x, faces)
    for value in (result.hausdorff, result.percentile, result.assd):
        assert float(value) == pytest.approx(0.1, abs=0.01)
    assert float(result.chamfer) == pytest.approx(0.02, abs=0.003)
    assert float(result.percentile) <= float(result.hausdorff)
    # a bump on one side: the robust distance ignores it
    bumped = x.clone()
    bumped[0] = 1.5 * bumped[0]
    result = compare_surfaces(x, faces, bumped, faces)
    assert float(result.hausdorff) > 0.4
    assert float(result.percentile) < 1e-10
    unweighted = compare_surfaces(x, faces, bumped, faces, weighted=False)
    assert unweighted.forward.shape == (len(x),)


def test_mesh_compare() -> None:
    a = fs.Mesh.icosphere(3, F64)
    b = a.with_coords(1.05 * a.coords)
    result = a.compare(b)
    assert float(result.assd) == pytest.approx(0.05, abs=0.01)
    assert torch.allclose(a.distance_to(b.coords), result.backward)
    assert torch.allclose(b.distance_to(a.coords), result.forward)
