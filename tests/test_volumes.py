"""Sampling volumes at points of surfaces."""

from __future__ import annotations

import pytest
import torch

from fiery.surf.functional import icosphere
from fiery.surf.functional.volumes import sample_volume, volume_gradient

F64 = torch.float64


def _linear_volume(shape=(20, 22, 24)) -> tuple[torch.Tensor, torch.Tensor]:
    """A volume linear in world coordinates, and its affine."""
    affine = torch.tensor(
        [[0, -1.2, 0, 10], [0.9, 0, 0, -8], [0, 0, 1.1, 3], [0, 0, 0, 1]],
        dtype=F64,
    )
    grids = [torch.arange(n, dtype=F64) for n in shape]
    i = grids[0][:, None, None].expand(shape)
    j = grids[1][None, :, None].expand(shape)
    k = grids[2][None, None, :].expand(shape)
    voxels = torch.stack([i, j, k], -1)
    world = voxels @ affine[:3, :3].T + affine[:3, 3]
    coef = torch.tensor([0.5, -1.0, 2.0], dtype=F64)
    return world @ coef + 3, affine


def test_linear_volume_is_exact() -> None:
    volume, affine = _linear_volume()
    coef = torch.tensor([0.5, -1.0, 2.0], dtype=F64)
    x, _ = icosphere(2, F64)
    centre = (
        affine[:3, :3] @ torch.tensor([10.0, 11, 12], dtype=F64)
        + affine[:3, 3]
    )
    points = centre + 5 * x
    values = sample_volume(volume, points, affine)
    assert torch.allclose(values, points @ coef + 3)
    grad = volume_gradient(volume, points, affine)
    assert torch.allclose(grad, coef.expand_as(grad))
    # channels and batches
    two = torch.stack([volume, 2 * volume])
    both = sample_volume(two, points[None].expand(3, -1, -1), affine)
    assert both.shape == (3, len(points), 2)
    assert torch.allclose(both[1, :, 1], 2 * values)
    assert volume_gradient(two, points, affine).shape == (len(points), 2, 3)


def test_nearest_and_bounds() -> None:
    volume = torch.arange(27, dtype=F64).reshape(3, 3, 3)
    points = torch.tensor([[1.2, 0.9, 2.1], [5.0, 1.0, 1.0]], dtype=F64)
    nearest = sample_volume(volume, points, order=0)
    assert float(nearest[0]) == float(volume[1, 1, 2])
    assert float(nearest[1]) == 0  # zero outside
    border = sample_volume(volume, points, order=1, bound="border")
    assert float(border[1]) == float(volume[2, 1, 1])


def test_high_order_needs_interpol() -> None:
    volume, affine = _linear_volume()
    points = torch.zeros(1, 3, dtype=F64)
    try:
        import fiery.interpol  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError):
            sample_volume(volume, points, affine, order=3)
    else:
        sample_volume(volume, points, affine, order=3)
