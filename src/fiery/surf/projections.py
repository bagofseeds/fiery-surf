"""
Maps between the sphere and the plane (map projections), with their
Jacobians and the metric of the sphere in plane coordinates.

Each projection is an object with:

- [`forward`][fiery.surf.projections.Projection.forward]: sphere →
  plane, `(..., 3) → (..., 2)`;
- [`inverse`][fiery.surf.projections.Projection.inverse]: plane →
  sphere, `(..., 2) → (..., 3)`;
- [`jacobian`][fiery.surf.projections.Projection.jacobian]: `∂x/∂(u, v)`
  of the inverse map, `(..., 3, 2)`, whose columns are the tangent
  vectors of the coordinate lines;
- [`forward_jacobian`][fiery.surf.projections.Projection.forward_jacobian]:
  `∂(u, v)/∂x` of the forward map, `(..., 2, 3)`;
- [`metric`][fiery.surf.projections.Projection.metric]: the metric of
  the sphere in plane coordinates, `g = Jᵀ J` (the first fundamental
  form, `(..., 2, 2)`);
- [`area_element`][fiery.surf.projections.Projection.area_element]:
  `sqrt(det g)`, the area on the sphere of a unit area of the plane;
- [`scale_factors`][fiery.surf.projections.Projection.scale_factors]:
  the largest and smallest scale of the forward map at a point (the
  axes of Tissot's indicatrix): equal for conformal maps, of product 1
  for equal-area maps.

Jacobians are computed by automatic differentiation of the closed-form
maps (exact, and batched over points); pass `create_graph=True` to
differentiate them in turn.

Projections are defined in a local frame, which a `rotation` (world →
local) or a `center` places on the sphere:

- azimuthal projections (`Stereographic`, `LambertAzimuthal`,
  `AzimuthalEquidistant`, `Gnomonic`, `Orthographic`) are centred on the
  local `+z` (the origin of the plane), with `u, v` along the local
  `x, y`; they preserve directions from the centre, and their scale is 1
  at the centre;
- cylindrical projections (`Equirectangular`, `Mercator`,
  `LambertCylindrical`) have their poles at the local `±z`, `u` the
  longitude from the local `+x` and `v` increasing northwards; their
  scale is 1 along the equator.

Lengths in the plane are in the units of the sphere (`radius`).

To map a spherical mesh to the plane, project its vertices: the
distortion of the resulting piecewise-linear map is measured by
[`distortion`][fiery.surf.functional.differential.distortion].
"""

from __future__ import annotations

from typing import Callable

import torch

from ._compat import asinh
from .functional.sphere import rotation_between

__all__ = [
    "PROJECTIONS",
    "AzimuthalEquidistant",
    "Equirectangular",
    "Gnomonic",
    "LambertAzimuthal",
    "LambertCylindrical",
    "Mercator",
    "Orthographic",
    "Projection",
    "Stereographic",
    "pointwise_jacobian",
]


def pointwise_jacobian(
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    create_graph: bool = False,
) -> torch.Tensor:
    """
    Jacobian of a function applied point by point (each output point
    depends only on the same input point), by automatic
    differentiation: one backward pass per output coordinate.

    Parameters
    ----------
    fn : callable
        `(..., N) → (..., M)`, point by point.
    x : (..., N) tensor
    create_graph : bool
        Keep the graph, to differentiate the Jacobian.

    Returns
    -------
    jacobian : (..., M, N) tensor
    """
    with torch.enable_grad():
        if create_graph and x.requires_grad:
            inputs = x
        else:
            inputs = x.detach().requires_grad_()
        out = fn(inputs)
        rows = []
        for i in range(out.shape[-1]):
            (grad,) = torch.autograd.grad(
                out[..., i].sum(),
                inputs,
                create_graph=create_graph,
                retain_graph=True,
            )
            rows.append(grad)
    return torch.stack(rows, -2)


def _safe_where(
    condition: torch.Tensor, value: torch.Tensor, default: float
) -> torch.Tensor:
    """`value` where `condition`, else a harmless default (so that
    gradients through the unused branch of a `where` stay finite)."""
    return torch.where(condition, value, torch.full_like(value, default))


class Projection:
    """
    A map between a sphere (of radius `radius`, centred on 0) and the
    plane.

    Parameters
    ----------
    radius : float
        Radius of the sphere.
    rotation : (3, 3) tensor, optional
        World → local rotation that places the projection on the sphere
        (see the [module][fiery.surf.projections]).
    """

    #: Kind of projection: 'azimuthal' or 'cylindrical'.
    kind = ""
    #: Whether the projection preserves angles.
    conformal = False
    #: Whether the projection preserves areas.
    equal_area = False

    def __init__(
        self, radius: float = 1.0, rotation: torch.Tensor | None = None
    ) -> None:
        self.radius = float(radius)
        if rotation is not None:
            rotation = torch.as_tensor(rotation)
            if rotation.shape != (3, 3):
                raise ValueError("Expected a (3, 3) rotation")
        self.rotation = rotation

    def __repr__(self) -> str:
        return f"{type(self).__name__}(radius={self.radius})"

    # -- local maps on the unit sphere (to implement) -------------------

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    # -- public maps -----------------------------------------------------

    def _to_local(self, points: torch.Tensor) -> torch.Tensor:
        if self.rotation is not None:
            points = points @ self.rotation.to(points).T
        return points

    def _to_world(self, points: torch.Tensor) -> torch.Tensor:
        if self.rotation is not None:
            points = points @ self.rotation.to(points)
        return points

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        """
        Sphere → plane. Points are projected radially on the sphere
        first.

        Parameters
        ----------
        points : (..., 3) tensor

        Returns
        -------
        uv : (..., 2) tensor
        """
        local = self._to_local(points)
        local = local / local.norm(dim=-1, keepdim=True)
        return self._forward(local) * self.radius

    def inverse(self, uv: torch.Tensor) -> torch.Tensor:
        """
        Plane → sphere.

        Parameters
        ----------
        uv : (..., 2) tensor

        Returns
        -------
        points : (..., 3) tensor
            On the sphere of radius `radius`.
        """
        return self._to_world(self._inverse(uv / self.radius)) * self.radius

    __call__ = forward

    def jacobian(
        self, uv: torch.Tensor, create_graph: bool = False
    ) -> torch.Tensor:
        """
        Jacobian of the inverse map (plane → sphere): its columns
        `∂x/∂u` and `∂x/∂v` are tangent to the sphere.

        Parameters
        ----------
        uv : (..., 2) tensor
        create_graph : bool
            Keep the graph, to differentiate the result.

        Returns
        -------
        jacobian : (..., 3, 2) tensor
        """
        return pointwise_jacobian(self.inverse, uv, create_graph)

    def forward_jacobian(
        self, points: torch.Tensor, create_graph: bool = False
    ) -> torch.Tensor:
        """
        Jacobian of the forward map (sphere → plane), with respect to
        ambient coordinates: zero along the radius (the map projects
        radially first), the pseudo-inverse of [`jacobian`][] on the
        tangent plane.

        Parameters
        ----------
        points : (..., 3) tensor
        create_graph : bool

        Returns
        -------
        jacobian : (..., 2, 3) tensor
        """
        return pointwise_jacobian(self.forward, points, create_graph)

    def metric(
        self, uv: torch.Tensor, create_graph: bool = False
    ) -> torch.Tensor:
        """
        Metric tensor of the sphere in plane coordinates (first
        fundamental form): `g = Jᵀ J`, with `J` the [`jacobian`][].

        Parameters
        ----------
        uv : (..., 2) tensor
        create_graph : bool

        Returns
        -------
        metric : (..., 2, 2) tensor
        """
        jac = self.jacobian(uv, create_graph)
        return jac.transpose(-1, -2) @ jac

    def area_element(
        self, uv: torch.Tensor, create_graph: bool = False
    ) -> torch.Tensor:
        """
        `sqrt(det g)`: area on the sphere of a unit area of the plane at
        each point (1 everywhere for equal-area projections).

        Parameters
        ----------
        uv : (..., 2) tensor
        create_graph : bool

        Returns
        -------
        area : (...) tensor
        """
        g = self.metric(uv, create_graph)
        det = g[..., 0, 0] * g[..., 1, 1] - g[..., 0, 1] * g[..., 1, 0]
        return det.clamp_min(0).sqrt()

    def scale_factors(
        self, uv: torch.Tensor, create_graph: bool = False
    ) -> torch.Tensor:
        """
        Largest and smallest scale of the forward map (sphere → plane)
        at each point: the axes of Tissot's indicatrix, the inverse
        square roots of the eigenvalues of the [`metric`][].

        Parameters
        ----------
        uv : (..., 2) tensor
        create_graph : bool

        Returns
        -------
        scales : (..., 2) tensor
            `(h, k)`, `h ≥ k`. Conformal projections have `h = k`,
            equal-area ones `h k = 1`.
        """
        from .functional.differential import singular_values

        sigma = singular_values(self.metric(uv, create_graph))
        return sigma.flip(-1).reciprocal()


class _Azimuthal(Projection):
    """
    Base of azimuthal projections, centred on the local `+z`.

    Parameters
    ----------
    radius : float
    rotation : (3, 3) tensor, optional
        World → local rotation.
    center : (3,) tensor, optional
        Point of the sphere at the origin of the plane (instead of
        `rotation`).
    """

    kind = "azimuthal"

    def __init__(
        self,
        radius: float = 1.0,
        rotation: torch.Tensor | None = None,
        center: torch.Tensor | None = None,
    ) -> None:
        if center is not None:
            if rotation is not None:
                raise ValueError("Give a rotation or a center, not both")
            center = torch.as_tensor(center, dtype=torch.float64)
            rotation = rotation_between(center)
        super().__init__(radius, rotation)


class Stereographic(_Azimuthal):
    """
    Stereographic projection from the point opposite to the centre:
    conformal, maps circles to circles. The antipode of the centre goes
    to infinity.

    `(u, v) = 2 r (x, y) / (1 + z)`.
    """

    conformal = True

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return 2 * x[..., :2] / (1 + x[..., 2:])

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        rho2 = (uv * uv).sum(-1, keepdim=True)
        return torch.cat([4 * uv, 4 - rho2], -1) / (4 + rho2)


class LambertAzimuthal(_Azimuthal):
    """
    Lambert azimuthal equal-area projection: preserves areas. The
    whole sphere maps to the disc of radius `2 r`, its boundary to the
    antipode of the centre.

    `(u, v) = r sqrt(2 / (1 + z)) (x, y)`.
    """

    equal_area = True

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., :2] * (2 / (1 + x[..., 2:])).sqrt()

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        rho2 = (uv * uv).sum(-1, keepdim=True)
        scale = (1 - rho2 / 4).clamp_min(0).sqrt()
        return torch.cat([uv * scale, 1 - rho2 / 2], -1)


class AzimuthalEquidistant(_Azimuthal):
    """
    Azimuthal equidistant projection: distances from the centre are
    preserved (the geodesic polar coordinates of the centre, as the
    logarithmic map of the sphere). The whole sphere maps to the disc of
    radius `π r`.
    """

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        horizontal = x[..., :2].norm(dim=-1, keepdim=True)
        theta = torch.atan2(horizontal, x[..., 2:])
        small = horizontal < 1e-6
        ratio = theta / _safe_where(~small, horizontal, 1.0)
        # θ / sin θ ≈ 1 + θ² / 6 near the centre
        ratio = torch.where(small, 1 + theta * theta / 6, ratio)
        return x[..., :2] * ratio

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        rho2 = (uv * uv).sum(-1, keepdim=True)
        small = rho2 < 1e-12
        rho = _safe_where(~small, rho2, 1.0).sqrt()
        sinc = torch.where(small, 1 - rho2 / 6, torch.sin(rho) / rho)
        cos = torch.where(small, 1 - rho2 / 2, torch.cos(rho))
        return torch.cat([uv * sinc, cos], -1)


class Gnomonic(_Azimuthal):
    """
    Gnomonic (central) projection of the hemisphere around the centre:
    maps great circles to straight lines.

    `(u, v) = r (x, y) / z`.
    """

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., :2] / x[..., 2:]

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        point = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
        return point / point.norm(dim=-1, keepdim=True)


class Orthographic(_Azimuthal):
    """
    Orthographic projection of the hemisphere around the centre (the
    view from infinitely far): `(u, v) = r (x, y)`.
    """

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., :2]

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        rho2 = (uv * uv).sum(-1, keepdim=True)
        return torch.cat([uv, (1 - rho2).clamp_min(0).sqrt()], -1)


class _Cylindrical(Projection):
    """
    Base of cylindrical projections, with poles at the local `±z`.

    Parameters
    ----------
    radius : float
    rotation : (3, 3) tensor, optional
        World → local rotation.
    pole : (3,) tensor, optional
        North pole (instead of `rotation`).
    """

    kind = "cylindrical"

    def __init__(
        self,
        radius: float = 1.0,
        rotation: torch.Tensor | None = None,
        pole: torch.Tensor | None = None,
    ) -> None:
        if pole is not None:
            if rotation is not None:
                raise ValueError("Give a rotation or a pole, not both")
            pole = torch.as_tensor(pole, dtype=torch.float64)
            rotation = rotation_between(pole)
        super().__init__(radius, rotation)

    @staticmethod
    def _angles(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Longitude and latitude of unit vectors."""
        horizontal = x[..., :2].norm(dim=-1)
        return torch.atan2(x[..., 1], x[..., 0]), torch.atan2(
            x[..., 2], horizontal
        )

    @staticmethod
    def _point(
        lon: torch.Tensor, cos_lat: torch.Tensor, sin_lat: torch.Tensor
    ) -> torch.Tensor:
        return torch.stack(
            [cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), sin_lat], -1
        )


class Equirectangular(_Cylindrical):
    """
    Equirectangular projection (plate carrée): longitude and latitude
    as plane coordinates, `(u, v) = r (λ, φ)`. Distances along meridians
    are preserved.
    """

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack(self._angles(x), -1)

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        lat = uv[..., 1]
        return self._point(uv[..., 0], torch.cos(lat), torch.sin(lat))


class Mercator(_Cylindrical):
    """
    Mercator projection: conformal; the poles go to infinity.

    `(u, v) = r (λ, asinh(tan φ))`.
    """

    conformal = True

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        horizontal = x[..., :2].norm(dim=-1)
        lon = torch.atan2(x[..., 1], x[..., 0])
        return torch.stack([lon, asinh(x[..., 2] / horizontal)], -1)

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        # φ = atan(sinh v): cos φ = 1 / cosh v, sin φ = tanh v
        v = uv[..., 1]
        return self._point(uv[..., 0], 1 / torch.cosh(v), torch.tanh(v))


class LambertCylindrical(_Cylindrical):
    """
    Lambert cylindrical equal-area projection: preserves areas.

    `(u, v) = r (λ, sin φ)`.
    """

    equal_area = True

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        lon = torch.atan2(x[..., 1], x[..., 0])
        return torch.stack([lon, x[..., 2]], -1)

    def _inverse(self, uv: torch.Tensor) -> torch.Tensor:
        sin = uv[..., 1].clamp(-1, 1)
        return self._point(
            uv[..., 0], (1 - sin * sin).clamp_min(0).sqrt(), sin
        )


#: Projections by name.
PROJECTIONS = {
    "stereographic": Stereographic,
    "lambert_azimuthal": LambertAzimuthal,
    "azimuthal_equidistant": AzimuthalEquidistant,
    "gnomonic": Gnomonic,
    "orthographic": Orthographic,
    "equirectangular": Equirectangular,
    "mercator": Mercator,
    "lambert_cylindrical": LambertCylindrical,
}
