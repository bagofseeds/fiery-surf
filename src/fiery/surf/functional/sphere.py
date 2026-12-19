"""
Geometry of the sphere: spherical coordinates, great-circle distances,
exponential and logarithmic maps, tangent projections, rotations, and
spherical triangles.

Points are `(..., 3)` tensors on the sphere of radius `radius` centred on
0 (default: the unit sphere). Functions that take points project them on
the sphere first where they say so; others assume it.
"""

from __future__ import annotations

import math

import torch

from .._compat import maximum
from .._linalg import dot

__all__ = [
    "angle",
    "axis_angle_rotation",
    "cartesian",
    "exp_map",
    "great_circle_distance",
    "log_map",
    "mobius_centre",
    "mobius_translation",
    "project_on_sphere",
    "rotation_between",
    "slerp",
    "spherical",
    "spherical_triangle_areas",
    "tangent_projection",
]


def project_on_sphere(
    points: torch.Tensor, radius: float = 1.0
) -> torch.Tensor:
    """
    Radial projection on the sphere: `radius * x / |x|`.

    Parameters
    ----------
    points : (..., 3) tensor
    radius : float

    Returns
    -------
    points : (..., 3) tensor
    """
    return points * (radius / points.norm(dim=-1, keepdim=True))


def spherical(
    points: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Spherical coordinates: radius, polar angle (colatitude, from `+z`)
    and azimuth (longitude, from `+x` towards `+y`).

    Parameters
    ----------
    points : (..., 3) tensor

    Returns
    -------
    radius : (...) tensor
    theta : (...) tensor
        Polar angle in `[0, π]`.
    phi : (...) tensor
        Azimuth in `(-π, π]`.
    """
    x, y, z = points.unbind(-1)
    horizontal = (x * x + y * y).sqrt()
    return points.norm(dim=-1), torch.atan2(horizontal, z), torch.atan2(y, x)


def cartesian(
    theta: torch.Tensor, phi: torch.Tensor, radius: float | torch.Tensor = 1.0
) -> torch.Tensor:
    """
    Cartesian coordinates from spherical ones (see [`spherical`][]).

    Parameters
    ----------
    theta : (...) tensor
        Polar angle (from `+z`).
    phi : (...) tensor
        Azimuth (from `+x` towards `+y`).
    radius : float or (...) tensor

    Returns
    -------
    points : (..., 3) tensor
    """
    sin_theta = torch.sin(theta)
    points = torch.stack(
        [
            sin_theta * torch.cos(phi),
            sin_theta * torch.sin(phi),
            torch.cos(theta),
        ],
        -1,
    )
    if torch.is_tensor(radius):
        return points * radius[..., None]
    return points * radius


def angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Angle between vectors (accurate for small and large angles:
    `atan2(|a × b|, a · b)`).

    Parameters
    ----------
    a, b : (..., 3) tensors

    Returns
    -------
    angle : (...) tensor
        In `[0, π]`.
    """
    a, b = torch.broadcast_tensors(a, b)
    return torch.atan2(torch.cross(a, b, dim=-1).norm(dim=-1), dot(a, b))


def great_circle_distance(
    a: torch.Tensor, b: torch.Tensor, radius: float = 1.0
) -> torch.Tensor:
    """
    Geodesic distance on the sphere between the directions of `a` and
    `b`.

    Parameters
    ----------
    a, b : (..., 3) tensors
    radius : float

    Returns
    -------
    distance : (...) tensor
    """
    return radius * angle(a, b)


def tangent_projection(
    points: torch.Tensor, vectors: torch.Tensor
) -> torch.Tensor:
    """
    Tangent part of vectors at points of the sphere: `v - (v · p̂) p̂`.

    Parameters
    ----------
    points : (..., 3) tensor
    vectors : (..., 3) tensor

    Returns
    -------
    tangent : (..., 3) tensor
    """
    unit = points / points.norm(dim=-1, keepdim=True)
    return vectors - dot(vectors, unit)[..., None] * unit


def _sinc(x: torch.Tensor) -> torch.Tensor:
    """`sin(x) / x`, smooth at 0 (and its gradients)."""
    small = x.abs() < 1e-4
    safe = torch.where(small, torch.ones_like(x), x)
    return torch.where(small, 1 - x * x / 6, torch.sin(safe) / safe)


def exp_map(
    points: torch.Tensor, tangents: torch.Tensor, radius: float = 1.0
) -> torch.Tensor:
    """
    Exponential map of the sphere: follow the great circle that leaves
    each point along a tangent vector, for the length of the vector.

    Parameters
    ----------
    points : (..., 3) tensor
        On the sphere.
    tangents : (..., 3) tensor
        Tangent at the points.
    radius : float

    Returns
    -------
    points : (..., 3) tensor
    """
    length = tangents.norm(dim=-1, keepdim=True) / radius
    return points * torch.cos(length) + tangents * _sinc(length)


def log_map(
    points: torch.Tensor, targets: torch.Tensor, radius: float = 1.0
) -> torch.Tensor:
    """
    Logarithmic map of the sphere (inverse of [`exp_map`][]): the
    tangent vector at each point towards a target, of length their
    geodesic distance. Undefined for antipodal points.

    Parameters
    ----------
    points : (..., 3) tensor
    targets : (..., 3) tensor
    radius : float

    Returns
    -------
    tangents : (..., 3) tensor
    """
    theta = angle(points, targets)[..., None]
    unit = points / points.norm(dim=-1, keepdim=True)
    other = targets / targets.norm(dim=-1, keepdim=True)
    direction = other - torch.cos(theta) * unit  # = sin θ · tangent unit
    return direction * (radius / _sinc(theta))


def slerp(
    a: torch.Tensor, b: torch.Tensor, t: float | torch.Tensor
) -> torch.Tensor:
    """
    Spherical linear interpolation: the point at fraction `t` of the
    great-circle arc from `a` to `b` (points on the same sphere).

    Parameters
    ----------
    a, b : (..., 3) tensors
    t : float or (...) tensor

    Returns
    -------
    points : (..., 3) tensor
    """
    radius = a.norm(dim=-1, keepdim=True)
    if torch.is_tensor(t):
        t = t[..., None]
    unit = a / radius
    return exp_map(unit, t * log_map(unit, b), 1.0) * radius


def rotation_between(
    source: torch.Tensor, target: torch.Tensor | None = None
) -> torch.Tensor:
    """
    The rotation of smallest angle that turns one direction into
    another (about their common perpendicular).

    Parameters
    ----------
    source : (..., 3) tensor
    target : (..., 3) tensor, optional
        Default: `+z`.

    Returns
    -------
    rotation : (..., 3, 3) tensor
        `rotation @ sourcê = target̂`.
    """
    if target is None:
        target = source.new_tensor([0.0, 0.0, 1.0])
    source, target = torch.broadcast_tensors(source, target)
    a = source / source.norm(dim=-1, keepdim=True)
    b = target / target.norm(dim=-1, keepdim=True)
    axis = torch.cross(a, b, dim=-1)
    sin = axis.norm(dim=-1)
    cos = dot(a, b)
    # antipodal directions: any perpendicular axis
    helper = torch.zeros_like(a)
    index = a.abs().argmin(-1, keepdim=True)
    helper.scatter_(-1, index, 1.0)
    perpendicular = torch.cross(a, helper, dim=-1)
    degenerate = (sin < 1e-12)[..., None]
    axis = torch.where(degenerate, perpendicular, axis)
    axis = axis / maximum(
        axis.norm(dim=-1, keepdim=True), torch.full_like(sin[..., None], 1e-30)
    )
    theta = torch.atan2(sin, cos)
    return _axis_angle(axis, theta)


def _axis_angle(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Rotation matrices from unit axes and angles (Rodrigues)."""
    x, y, z = axis.unbind(-1)
    zero = torch.zeros_like(x)
    cross = torch.stack(
        [
            torch.stack([zero, -z, y], -1),
            torch.stack([z, zero, -x], -1),
            torch.stack([-y, x, zero], -1),
        ],
        -2,
    )
    eye = torch.eye(3, dtype=axis.dtype, device=axis.device)
    sin, cos = (
        torch.sin(theta)[..., None, None],
        torch.cos(theta)[..., None, None],
    )
    return eye + sin * cross + (1 - cos) * (cross @ cross)


def spherical_triangle_areas(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """
    Area of spherical triangles on the unit sphere (their spherical
    excess), by the formula of Van Oosterom and Strackee: `tan(E / 2) =
    a · (b × c) / (1 + a · b + b · c + c · a)` for unit vectors.
    Negative for clockwise triangles.

    Parameters
    ----------
    a, b, c : (..., 3) tensors
        Vertices (normalised here).

    Returns
    -------
    area : (...) tensor
        Times `r²` for a sphere of radius `r`.
    """
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    c = c / c.norm(dim=-1, keepdim=True)
    numerator = dot(a, torch.cross(b, c, dim=-1))
    denominator = 1 + dot(a, b) + dot(b, c) + dot(c, a)
    return 2 * torch.atan2(numerator, denominator)


#: Area of the unit sphere.
SPHERE_AREA = 4 * math.pi


def mobius_translation(
    points: torch.Tensor, centre: torch.Tensor
) -> torch.Tensor:
    """
    The Möbius transformation of the unit ball that moves `centre` to
    the origin (a hyperbolic translation), applied to points of a sphere
    centred on 0: `φ(x) = ((1 - |c|²)(x - c) - |x - c|² c) / |x - c|²` on
    the unit sphere. It is conformal, keeps the axis of `c`, and spreads
    out the points near `c / |c|` (it contracts the opposite side).

    Parameters
    ----------
    points : (..., 3) tensor
        On a sphere centred on 0 (any radius: kept).
    centre : (3,) tensor
        In the unit ball (`|c| < 1`).

    Returns
    -------
    points : (..., 3) tensor
    """
    radius = points.norm(dim=-1, keepdim=True)
    unit = points / radius
    centre = centre.to(points)
    offset = unit - centre
    squared = dot(offset, offset)[..., None]
    moved = ((1 - dot(centre, centre)) * offset - squared * centre) / squared
    return moved * radius


def mobius_centre(
    points: torch.Tensor,
    weights: torch.Tensor | None = None,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> torch.Tensor:
    """
    Möbius centring of a spherical map: the conformal transformation of
    the sphere that moves the (weighted) centre of mass of its points to
    the origin.

    Conformal maps of a surface onto the sphere are defined up to
    Möbius transformations, which keep angles but can crowd most of the
    surface into a small region of the sphere. With the vertex areas of
    the original surface as weights, the centred map spreads that
    surface over the sphere as evenly as a conformal map can (Kazhdan
    et al., 2012; Baden et al., 2018). It is unique up to a rotation.

    Each iteration applies the [`mobius_translation`][] that sends the
    current centre of mass to the origin.

    Parameters
    ----------
    points : (V, 3) tensor
        On a sphere centred on 0.
    weights : (V,) tensor, optional
        Mass of each point (default: equal masses), e.g. the vertex
        areas of the surface that the sphere maps.
    max_iter : int
    tol : float
        Stop when the centre of mass is closer than this to the origin
        (on the unit sphere).

    Returns
    -------
    points : (V, 3) tensor
        On the same sphere.

    References
    ----------
    1. Kazhdan M, Solomon J, Ben-Chen M. "Can Mean-Curvature Flow be
       Modified to be Non-singular?" *Computer Graphics Forum* 31
       (2012), 1745–1754.
    2. Baden A, Crane K, Kazhdan M. "Möbius Registration." *Computer
       Graphics Forum* 37 (2018), 211–220.
    """
    if weights is None:
        weights = torch.ones_like(points[:, 0])
    weights = weights.to(points)
    weights = weights / weights.sum()
    radius = points.norm(dim=-1, keepdim=True)
    out = points / radius
    for _ in range(max_iter):
        centre = (weights[:, None] * out).sum(0)
        if float(centre.norm()) < tol:
            break
        out = mobius_translation(out, centre)
    return out * radius


def axis_angle_rotation(
    axis: torch.Tensor, angle: float | torch.Tensor
) -> torch.Tensor:
    """
    Rotation by an angle about an axis (right-handed; Rodrigues'
    formula).

    Parameters
    ----------
    axis : (..., 3) tensor
        Normalised here.
    angle : float or (...) tensor
        In radians.

    Returns
    -------
    rotation : (..., 3, 3) tensor
    """
    axis = torch.as_tensor(axis)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    angle = torch.as_tensor(angle, dtype=axis.dtype, device=axis.device)
    return _axis_angle(axis, angle)
