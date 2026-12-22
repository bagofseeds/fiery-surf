"""Differential geometry: Jacobians, metrics, distortion, gradient,
divergence and geodesic distances."""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf import Topology
from fiery.surf._linalg import has_splu
from fiery.surf.functional import differential as D
from fiery.surf.functional import icosphere, stiffness

from .helpers import meshgrid_ij

F64 = torch.float64


def _sphere(level: int = 3) -> tuple[torch.Tensor, Topology]:
    coords, faces = icosphere(level, F64)
    return coords, Topology(faces)


def _rotation(seed: int = 0) -> torch.Tensor:
    """A random rotation (Rodrigues' formula)."""
    torch.manual_seed(seed)
    axis = torch.randn(3, dtype=F64)
    axis = axis / axis.norm()
    angle = float(torch.rand(()) * 3)
    k = torch.tensor(
        [
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0],
        ],
        dtype=F64,
    )
    eye = torch.eye(3, dtype=F64)
    return eye + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def test_frames_are_orthonormal_and_tangent() -> None:
    x, t = _sphere(2)
    frames = D.face_frames(x, t)
    gram = frames.transpose(-1, -2) @ frames
    assert torch.allclose(gram, torch.eye(2, dtype=F64).expand_as(gram))
    a, b = D._edges(x, t)
    normal = torch.cross(a, b, dim=-1)
    assert (frames * normal[..., None]).sum(-2).abs().max() < 1e-12


def test_jacobians_of_linear_maps() -> None:
    x, t = _sphere(2)
    linear = torch.tensor(
        [[2.0, 0.5, 0.0], [0.0, 1.0, -1.0], [0.3, 0.0, 1.5]], dtype=F64
    )
    ambient = D.jacobians(x, x @ linear.T, t, frame="ambient")
    frames = D.face_frames(x, t)
    # J = L on tangent vectors
    expected = linear @ frames
    assert torch.allclose(ambient @ frames, expected)
    local = D.jacobians(x, x @ linear.T, t)
    assert torch.allclose(local, expected)
    with pytest.raises(ValueError):
        D.jacobians(x, x, t, frame="other")


def test_distortion_of_similarities() -> None:
    x, t = _sphere(2)
    rotated = 3 * x @ _rotation().T
    d = D.distortion(x, rotated, t)
    assert torch.allclose(
        d.singular_values, torch.full_like(d.singular_values, 3.0)
    )
    assert torch.allclose(d.area, torch.full_like(d.area, 9.0))
    assert torch.allclose(d.conformal, torch.ones_like(d.conformal))
    iso = D.distortion(x, x @ _rotation(1).T, t)
    assert torch.allclose(iso.isometric, torch.ones_like(iso.isometric))


def test_chart_metric_is_first_fundamental_form() -> None:
    """A tilted plane over a chart: g = I + s sᵀ, with s its slopes."""
    n = 20
    u, v = meshgrid_ij(*[torch.linspace(0, 1, n, dtype=F64)] * 2)
    uv = torch.stack([u.reshape(-1), v.reshape(-1)], -1)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = (
                i * n + j,
                (i + 1) * n + j,
                (i + 1) * n + j + 1,
                i * n + j + 1,
            )
            faces += [[a, b, c], [a, c, d]]
    faces = torch.tensor(faces)
    slope = torch.tensor([0.5, -0.25], dtype=F64)
    surface = torch.cat([uv, (uv @ slope)[:, None]], -1)  # a tilted plane
    g = D.metric_tensors(uv, surface, faces)
    expected = torch.eye(2, dtype=F64) + slope[:, None] * slope[None, :]
    assert torch.allclose(g, expected.expand_as(g))
    flipped = uv.clone()
    flipped[:, 0] = -flipped[:, 0]
    assert bool((D.distortion(uv, flipped, faces).area < 0).all())


def test_gradient_divergence_laplacian() -> None:
    x, t = _sphere(3)
    torch.manual_seed(0)
    u = torch.randn(len(x), dtype=F64)
    lhs = D.divergence(D.gradient(u, x, t), x, t)
    rhs = -stiffness(x, t)(u[:, None])[:, 0]
    assert torch.allclose(lhs, rhs, atol=1e-12)
    # gradients are tangent, and exact for linear functions in 2D
    grad = D.gradient(u, x, t)
    a, b = D._edges(x, t)
    assert (grad * torch.cross(a, b, dim=-1)).sum(-1).abs().max() < 1e-10
    uv = torch.randn(len(x), 2, dtype=F64)
    coef = torch.tensor([2.0, -3.0], dtype=F64)
    assert torch.allclose(
        D.gradient(uv @ coef, uv, t), coef.expand(t.nb_faces, 2)
    )


def test_face_vertex_transfer() -> None:
    x, t = _sphere(2)
    ones = torch.ones(t.nb_faces, dtype=F64)
    assert torch.allclose(
        D.face_to_vertex(ones, x, t), torch.ones(len(x), dtype=F64)
    )
    channels = D.face_to_vertex(torch.ones(t.nb_faces, 4, dtype=F64), x, t)
    assert channels.shape == (len(x), 4)
    values = torch.randn(len(x), dtype=F64)
    assert torch.allclose(
        D.vertex_to_face(values, t), values[t.faces].mean(-1)
    )


@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_geodesic_distance_on_sphere(solver: str) -> None:
    if solver == "direct" and not has_splu():
        pytest.skip("needs SciPy and, on Linux, torch 2.0")
    x, t = _sphere(4)
    source = int(torch.argmax(x[:, 2]))
    distance = D.geodesic_distance(x, t, torch.tensor([source]), solver=solver)
    exact = torch.acos((x @ x[source]).clamp(-1, 1))
    assert float(distance[source]) == pytest.approx(0, abs=1e-6)
    assert float((distance - exact).abs().mean()) < 0.02
    assert float((distance - exact).abs().max()) < 0.06
    assert float(distance.max()) == pytest.approx(math.pi, rel=0.03)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("radius", [0.01, 1.0, 100.0])
def test_direct_geodesic_distance_precision(
    dtype: torch.dtype, radius: float
) -> None:
    """The Poisson equation is singular: single precision and the units
    must not matter."""
    if not has_splu():
        pytest.skip("needs SciPy and, on Linux, torch 2.0")
    x, t = _sphere(4)
    source = torch.tensor([0])
    exact = radius * torch.acos((x @ x[0]).clamp(-1, 1))
    distance = D.geodesic_distance(
        (radius * x).to(dtype), t, source, solver="direct"
    )
    assert distance.dtype == dtype
    assert float((distance.double() - exact).abs().max()) < 0.06 * radius
