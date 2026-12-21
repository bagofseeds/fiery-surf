"""Latitude–longitude grids: quadrature, frames, interpolation across
the poles and the seam, gradients, resampling to and from meshes."""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf.functional import icosphere
from fiery.surf.functional.harmonics import spherical_harmonics
from fiery.surf.functional.latlon import (
    components_to_tangent,
    latlon_frames,
    latlon_from_mesh,
    latlon_gradient,
    latlon_grid,
    latlon_integrate,
    latlon_points,
    latlon_sample,
    latlon_to_mesh,
    tangent_to_components,
)


def _random_points(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.randn(n, 3, generator=g, dtype=torch.float64)
    return p / p.norm(dim=-1, keepdim=True)


def _smooth(points):
    """A smooth (degree 3) function in Cartesian coordinates."""
    x, y, z = points.unbind(-1)
    return x * y * z + 0.3 * x - 0.5 * z * z + 0.2 * y * x * x


@pytest.mark.parametrize("kind", ["gauss", "equiangular"])
def test_quadrature(kind):
    theta, phi, w = latlon_grid(16, kind=kind)
    assert torch.allclose(w.sum(), torch.tensor(4 * math.pi).double())
    assert (theta[1:] > theta[:-1]).all()
    pts = latlon_points(theta, phi)
    # ∫ z² = 4π/3 ; ∫ x² y² = 4π/15
    x, y, z = pts.unbind(-1)
    tol = 1e-12 if kind == "gauss" else 1e-6
    assert abs(latlon_integrate(z * z, w) - 4 * math.pi / 3) < tol
    assert abs(latlon_integrate(x * x * y * y, w) - 4 * math.pi / 15) < tol


def test_gauss_harmonics_orthonormal():
    theta, phi, w = latlon_grid(10)
    basis = spherical_harmonics(latlon_points(theta, phi).reshape(-1, 3), 8)
    gram = basis.T @ (w.reshape(-1, 1) * basis)
    assert torch.allclose(gram, torch.eye(len(gram)).double(), atol=1e-12)


def test_frames_and_components():
    theta, phi, _ = latlon_grid(8)
    e_t, e_p = latlon_frames(theta, phi)
    x = latlon_points(theta, phi)
    assert torch.allclose(torch.cross(e_t, e_p, dim=-1), x, atol=1e-12)
    v = torch.randn(3, 8, 16, 3, dtype=torch.float64)
    v = v - (v * x).sum(-1, keepdim=True) * x
    c = tangent_to_components(v, theta, phi)
    assert c.shape == (3, 2, 8, 16)
    assert torch.allclose(components_to_tangent(c, theta, phi), v)


@pytest.mark.parametrize("order,tol", [(1, 5e-3), (3, 1e-4)])
def test_sample_across_poles(order, tol):
    theta, phi, _ = latlon_grid(48)
    values = _smooth(latlon_points(theta, phi))
    pts = _random_points(500)
    # also points very close to the poles and on the seam
    extra = torch.tensor(
        [[1e-4, 2e-4, 1.0], [-1e-3, 0.0, -1.0], [1.0, -1e-9, 0.0]]
    ).double()
    pts = torch.cat([pts, extra / extra.norm(dim=-1, keepdim=True)])
    out = latlon_sample(values, theta, pts, order=order)
    assert (out - _smooth(pts)).abs().max() < tol


def test_sample_nodes_exact_and_batched():
    theta, phi, _ = latlon_grid(8)
    values = torch.randn(2, 8, 16, dtype=torch.float64)
    pts = latlon_points(theta, phi)
    for order in (1, 3):
        out = latlon_sample(values, theta, pts, order=order)
        assert out.shape == (2, 8, 16)
        assert torch.allclose(out, values, atol=1e-10)


def test_sample_differentiable():
    theta, phi, _ = latlon_grid(32)
    values = _smooth(latlon_points(theta, phi))
    pts = _random_points(10).requires_grad_()
    latlon_sample(values, theta, pts, order=3).sum().backward()
    assert torch.isfinite(pts.grad).all()


def test_gradient():
    theta, phi, _ = latlon_grid(64)
    x = latlon_points(theta, phi).requires_grad_()
    # tangential gradient of f(x/|x|) is the autograd gradient
    f = _smooth(x / x.norm(dim=-1, keepdim=True))
    (true,) = torch.autograd.grad(f.sum(), x)
    approx = latlon_gradient(f.detach(), theta, phi)
    assert (approx - true).abs().max() < 2e-3


def test_mesh_roundtrip():
    ico = icosphere(5, dtype=torch.float64)
    coords, faces = ico[0], ico[1]
    theta, phi, _ = latlon_grid(64)
    grid = latlon_from_mesh(_smooth(coords), coords * 100, faces, theta, phi)
    assert (grid - _smooth(latlon_points(theta, phi))).abs().max() < 5e-3
    back = latlon_to_mesh(grid, theta, coords * 100, order=3)
    assert (back - _smooth(coords)).abs().max() < 5e-3
    # channels
    stacked = torch.stack([_smooth(coords), coords[:, 0]], -1)
    grid = latlon_from_mesh(stacked, coords, faces, theta, phi)
    assert grid.shape == (2, 64, 128)


def test_sample_batched():
    """Each element of a batch at its own points, as one by one; any
    number of batch dimensions, which broadcast."""
    from fiery.surf.functional.latlon import latlon_grid, latlon_sample

    theta, _, _ = latlon_grid(16, 32, "gauss", torch.float64)
    gen = torch.Generator().manual_seed(0)
    values = torch.randn(3, 2, 16, 32, generator=gen, dtype=torch.float64)
    points = torch.randn(3, 5, 4, 3, generator=gen, dtype=torch.float64)
    for order in (1, 3):
        loop = torch.stack(
            [latlon_sample(values[b], theta, points[b], order)
             for b in range(3)]
        )
        for batch in (True, 1):
            out = latlon_sample(values, theta, points, order, batch)
            assert out.shape == (3, 2, 5, 4)
            assert torch.allclose(out, loop)
        # two batch dimensions
        out = latlon_sample(
            values.reshape(3, 1, 2, 16, 32), theta,
            points.reshape(3, 1, 5, 4, 3), order, batch=2,
        )
        assert out.shape == (3, 1, 2, 5, 4)
        assert torch.allclose(out[:, 0], loop)
        # broadcast: one set of fields at each element's points ...
        out = latlon_sample(values[:1], theta, points, order, batch=1)
        expect = torch.stack(
            [latlon_sample(values[0], theta, points[b], order)
             for b in range(3)]
        )
        assert out.shape == (3, 2, 5, 4)
        assert torch.allclose(out, expect)
        # ... and each element's fields at one set of points
        out = latlon_sample(values, theta, points[:1], order, batch=1)
        expect = torch.stack(
            [latlon_sample(values[b], theta, points[0], order)
             for b in range(3)]
        )
        assert torch.allclose(out, expect)
        # batch=0 (False) is the plain call
        assert torch.allclose(
            latlon_sample(values, theta, points, order, batch=0),
            latlon_sample(values, theta, points, order),
        )
    with pytest.raises(ValueError):
        latlon_sample(values, theta, points[:2], 1, batch=1)
