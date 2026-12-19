"""Sphere utilities and sphere ↔ plane projections."""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf import projections as P
from fiery.surf.functional import icosphere
from fiery.surf.functional import sphere as S

F64 = torch.float64
CENTER = torch.tensor([0.3, -0.5, 0.8], dtype=F64)


def _points(projection: P.Projection) -> torch.Tensor:
    """Points of a sphere of radius 2 where the projection is regular."""
    x, _ = icosphere(3, F64)
    z = (x @ projection.rotation.T)[:, 2]
    if isinstance(projection, (P.Gnomonic, P.Orthographic)):
        keep = z > 0.2
    elif projection.kind == "cylindrical":
        keep = z.abs() < 0.95
    else:
        keep = z > -0.9
    return 2 * x[keep]


def _make(cls: type) -> P.Projection:
    if cls.kind == "azimuthal":
        return cls(radius=2.0, center=CENTER)
    return cls(radius=2.0, pole=CENTER)


@pytest.mark.parametrize("name", sorted(P.PROJECTIONS))
def test_round_trip_and_jacobians(name: str) -> None:
    projection = _make(P.PROJECTIONS[name])
    points = _points(projection)
    uv = projection.forward(points)
    assert torch.allclose(projection.inverse(uv), points, atol=1e-12)
    # inverse Jacobian: tangent columns; forward Jacobian: its
    # pseudo-inverse on the tangent plane
    jac = projection.jacobian(uv)
    assert (jac * points[..., None]).sum(-2).abs().max() < 1e-10
    forward = projection.forward_jacobian(points)
    eye = torch.eye(2, dtype=F64).expand(len(uv), 2, 2)
    assert torch.allclose(forward @ jac, eye, atol=1e-8)
    # the metric agrees with the scale factors
    scales = projection.scale_factors(uv)
    area = projection.area_element(uv)
    assert torch.allclose(area * scales.prod(-1), torch.ones_like(area))
    if projection.conformal:
        assert torch.allclose(scales[:, 0], scales[:, 1])
    if projection.equal_area:
        assert torch.allclose(area, torch.ones_like(area))


def test_azimuthal_properties() -> None:
    for cls in (
        P.Stereographic,
        P.LambertAzimuthal,
        P.AzimuthalEquidistant,
        P.Gnomonic,
        P.Orthographic,
    ):
        projection = cls(radius=2.0, center=CENTER)
        origin = projection.forward(2 * CENTER[None] / CENTER.norm())
        assert origin.abs().max() < 1e-12
        # scale 1 at the centre
        scales = projection.scale_factors(origin + 1e-9)
        assert torch.allclose(scales, torch.ones_like(scales), atol=1e-6)
    equidistant = P.AzimuthalEquidistant(center=CENTER)
    x, _ = icosphere(2, F64)
    distance = S.great_circle_distance(x, CENTER)
    assert torch.allclose(
        equidistant.forward(x).norm(dim=-1)[distance < 3],
        distance[distance < 3],
    )


def test_cylindrical_metrics() -> None:
    lat = torch.linspace(-1.2, 1.2, 7, dtype=F64)
    uv = torch.stack([torch.zeros_like(lat), lat], -1)
    g = P.Equirectangular().metric(uv)
    assert torch.allclose(g[:, 0, 0], torch.cos(lat) ** 2)
    assert torch.allclose(g[:, 1, 1], torch.ones_like(lat))
    v = torch.linspace(-2, 2, 7, dtype=F64)
    g = P.Mercator().metric(torch.stack([torch.zeros_like(v), v], -1))
    assert torch.allclose(g[:, 0, 0], 1 / torch.cosh(v) ** 2)
    assert torch.allclose(g[:, 0, 0], g[:, 1, 1])


def test_projection_arguments() -> None:
    with pytest.raises(ValueError):
        P.Stereographic(center=CENTER, rotation=torch.eye(3))
    with pytest.raises(ValueError):
        P.Mercator(rotation=torch.eye(2))
    uv = torch.randn(5, 2, dtype=F64, requires_grad=True)
    g = P.Stereographic().metric(uv, create_graph=True)
    g.sum().backward()
    assert uv.grad is not None


def test_spherical_coordinates_and_maps() -> None:
    x, _ = icosphere(2, F64)
    r, theta, phi = S.spherical(3 * x)
    assert torch.allclose(S.cartesian(theta, phi, r), 3 * x)
    torch.manual_seed(0)
    tangent = S.tangent_projection(x, torch.randn_like(x)) * 0.5
    moved = S.exp_map(x, tangent)
    assert torch.allclose(moved.norm(dim=-1), torch.ones(len(x), dtype=F64))
    assert torch.allclose(
        S.great_circle_distance(x, moved), tangent.norm(dim=-1)
    )
    assert torch.allclose(S.log_map(x, moved), tangent, atol=1e-10)
    assert torch.allclose(S.exp_map(x, torch.zeros_like(x)), x)
    half = S.slerp(x, moved, 0.5)
    assert torch.allclose(
        S.great_circle_distance(x, half), tangent.norm(dim=-1) / 2
    )


def test_rotations_and_triangles() -> None:
    torch.manual_seed(0)
    a = torch.randn(20, 3, dtype=F64)
    b = torch.randn(20, 3, dtype=F64)
    rotation = S.rotation_between(a, b)
    eye = torch.eye(3, dtype=F64).expand(20, 3, 3)
    assert torch.allclose(rotation @ rotation.transpose(-1, -2), eye)
    got = (rotation @ (a / a.norm(dim=-1, keepdim=True))[..., None])[..., 0]
    assert torch.allclose(got, b / b.norm(dim=-1, keepdim=True))
    # antipodal and identical directions
    for target in (-a[0], a[0]):
        r = S.rotation_between(a[0], target)
        assert torch.allclose(r @ (a[0] / a[0].norm()), target / target.norm())
    # an octant: area π / 2; the icosphere's triangles cover 4π
    e = torch.eye(3, dtype=F64)
    assert float(
        S.spherical_triangle_areas(e[0], e[1], e[2])
    ) == pytest.approx(math.pi / 2)
    x, faces = icosphere(2, F64)
    areas = S.spherical_triangle_areas(*x[faces].unbind(-2))
    assert float(areas.sum()) == pytest.approx(4 * math.pi)
    assert bool((areas > 0).all())


def test_mobius_translation_and_centring() -> None:
    from fiery.surf.functional import differential as D
    from fiery.surf.functional import spherize, vertex_areas

    x, faces = icosphere(4, F64)
    centre = torch.tensor([0.5, -0.3, 0.2], dtype=F64)
    skewed = S.mobius_translation(3 * x, centre)
    # on the sphere, conformal, and moving the centre to the origin
    assert torch.allclose(
        skewed.norm(dim=-1), torch.full((len(x),), 3.0, dtype=F64)
    )
    assert float(D.distortion(x, skewed, faces).conformal.mean()) < 1.1
    # centring with the original areas undoes the crowding
    weights = vertex_areas(x, faces)
    centred = S.mobius_centre(skewed, weights)
    assert torch.allclose(
        centred.norm(dim=-1), torch.full((len(x),), 3.0, dtype=F64)
    )
    mass = (weights[:, None] * centred).sum(0) / weights.sum()
    assert float(mass.norm()) < 1e-8
    before = (vertex_areas(skewed, faces) / weights).log().std()
    after = (vertex_areas(centred, faces) / (9 * weights)).log().std()
    assert float(before) > 1.0 and float(after) < 1e-6
    # spherize(..., mobius=True): centred for the input's areas
    pear = x * (1 + 0.8 * (x[:, 2:] + 1) ** 2)
    sphere = spherize(pear, faces, radius=1.0, mobius=True, solver="cg")
    w = vertex_areas(pear, faces)
    assert float(((w[:, None] * sphere).sum(0) / w.sum()).norm()) < 1e-8
