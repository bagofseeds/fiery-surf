"""
Latitude–longitude grids of the unit sphere: nodes and quadrature
weights, local frames, conversion of tangent vectors between ambient and
`(θ, φ)` components, interpolation (across the poles and the seam),
surface gradients by finite differences, and resampling between grids
and spherical meshes.

Layout
------
A grid has `nb_lat` rows of colatitudes `0 < θ_0 < … < θ_{n-1} < π`
(north to south; no sample on the poles) and `nb_lon` equispaced
longitudes `φ_j = 2π j / nb_lon` (an even number). A scalar field is a
`(..., nb_lat, nb_lon)` tensor. A tangent field is stored as ambient
3-vectors, `(..., nb_lat, nb_lon, 3)`, which are smooth everywhere,
poles included: the `(θ, φ)` components are only for the routines that
need them (e.g. vector spherical-harmonic transforms), see
[`tangent_to_components`][] and [`components_to_tangent`][].

Grids
-----
- `'gauss'`: Gauss–Legendre nodes in `cos θ`. With `n` rows and at
  least `2 n` longitudes, the quadrature is exact for spherical
  harmonics of degree up to `2 n - 1`, and the transforms of fields of
  degree up to `n - 1` are exact.
- `'equiangular'`: `θ_i = (i + ½) π / n`, with Fejér's first-rule
  weights (exact for polynomials in `cos θ` of degree up to `n - 1`).

Interpolation
-------------
Values between nodes are interpolated in `(θ, φ)`, linearly or by cubic
Lagrange polynomials (on the irregular rows too). Longitudes wrap
around. Across a pole, the grid is extended by its first (or last) rows
seen from the other side: the row `-1 - i` is the row `i` at longitude
`φ + π`, at colatitude `-θ_i` (or `2π - θ_i`). This is exact for scalars
and for the ambient components of vectors, which is why vectors are
stored that way (their `(θ, φ)` components would change sign).
"""

from __future__ import annotations

import math

import torch

from .._compat import searchsorted
from ..topology import TopologyLike
from .barycentric import resample
from .harmonics import gauss_legendre

__all__ = [
    "components_to_tangent",
    "latlon_frames",
    "latlon_from_mesh",
    "latlon_gradient",
    "latlon_grid",
    "latlon_integrate",
    "latlon_points",
    "latlon_sample",
    "latlon_to_mesh",
    "tangent_to_components",
]


def latlon_grid(
    nb_lat: int,
    nb_lon: int | None = None,
    kind: str = "gauss",
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Nodes and quadrature weights of a latitude–longitude grid (see the
    [module][fiery.surf.functional.latlon]).

    Parameters
    ----------
    nb_lat : int
        Number of rows (colatitudes).
    nb_lon : int, optional
        Number of longitudes (even; default: `2 nb_lat`).
    kind : {'gauss', 'equiangular'}
    dtype : torch.dtype
    device : torch.device, optional

    Returns
    -------
    theta : (nb_lat,) tensor
        Colatitudes, increasing (north to south).
    phi : (nb_lon,) tensor
        Longitudes `2π j / nb_lon`.
    weights : (nb_lat, nb_lon) tensor
        Area of each sample (they sum to `4π`).
    """
    nb_lon = 2 * nb_lat if nb_lon is None else nb_lon
    if nb_lon % 2:
        raise ValueError(f"nb_lon must be even, got {nb_lon}")
    if kind == "gauss":
        z, wz = gauss_legendre(nb_lat)
        # nodes increase in z: flip to have θ increase
        theta = torch.flip(torch.acos(z), (0,))
        wz = torch.flip(wz, (0,))
    elif kind == "equiangular":
        i = torch.arange(nb_lat, dtype=torch.float64)
        theta = (i + 0.5) * (math.pi / nb_lat)
        k = torch.arange(1, nb_lat // 2 + 1, dtype=torch.float64)
        series = torch.cos(2 * k[None] * theta[:, None]) / (4 * k * k - 1)
        wz = (2 / nb_lat) * (1 - 2 * series.sum(-1))
    else:
        raise ValueError(f"Unknown grid {kind!r} (gauss or equiangular)")
    phi = torch.arange(nb_lon, dtype=torch.float64) * (2 * math.pi / nb_lon)
    weights = (wz[:, None] * (2 * math.pi / nb_lon)).expand(-1, nb_lon)
    out = (theta, phi, weights.contiguous())
    return tuple(x.to(device=device, dtype=dtype) for x in out)


def latlon_points(theta: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
    """
    Points of a latitude–longitude grid on the unit sphere.

    Parameters
    ----------
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    points : (nb_lat, nb_lon, 3) tensor
    """
    st, ct = torch.sin(theta)[:, None], torch.cos(theta)[:, None]
    sp, cp = torch.sin(phi)[None], torch.cos(phi)[None]
    return torch.stack([st * cp, st * sp, ct.expand_as(st * cp)], -1)


def latlon_frames(
    theta: torch.Tensor, phi: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Orthonormal tangent frames of a grid: `e_θ` (southwards) and `e_φ`
    (eastwards), with `e_θ × e_φ = x` (outward normal).

    Parameters
    ----------
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    e_theta, e_phi : (nb_lat, nb_lon, 3) tensors
    """
    st, ct = torch.sin(theta)[:, None], torch.cos(theta)[:, None]
    sp, cp = torch.sin(phi)[None], torch.cos(phi)[None]
    e_theta = torch.stack([ct * cp, ct * sp, (-st).expand_as(ct * cp)], -1)
    zero = torch.zeros_like(cp)
    e_phi = torch.stack([-sp, cp, zero], -1).expand_as(e_theta)
    return e_theta, e_phi


def tangent_to_components(
    vectors: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """
    `(θ, φ)` components of ambient vectors on a grid (their normal part
    is dropped).

    Parameters
    ----------
    vectors : (..., nb_lat, nb_lon, 3) tensor
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    components : (..., 2, nb_lat, nb_lon) tensor
        `v · e_θ` and `v · e_φ`.
    """
    e_theta, e_phi = latlon_frames(theta, phi)
    e_theta, e_phi = e_theta.to(vectors), e_phi.to(vectors)
    return torch.stack(
        [(vectors * e_theta).sum(-1), (vectors * e_phi).sum(-1)], -3
    )


def components_to_tangent(
    components: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """
    Ambient tangent vectors from their `(θ, φ)` components (inverse of
    [`tangent_to_components`][]).

    Parameters
    ----------
    components : (..., 2, nb_lat, nb_lon) tensor
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    vectors : (..., nb_lat, nb_lon, 3) tensor
    """
    e_theta, e_phi = latlon_frames(theta, phi)
    e_theta, e_phi = e_theta.to(components), e_phi.to(components)
    return (
        components[..., 0, :, :, None] * e_theta
        + components[..., 1, :, :, None] * e_phi
    )


def latlon_integrate(
    values: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """
    Integral over the sphere of fields on a grid (by its quadrature).

    Parameters
    ----------
    values : (..., nb_lat, nb_lon) tensor
    weights : (nb_lat, nb_lon) tensor
        From [`latlon_grid`][].

    Returns
    -------
    integral : (...) tensor
    """
    return (values * weights.to(values)).sum((-1, -2))


def _pad_poles(values: torch.Tensor, theta: torch.Tensor, pad: int):
    """Extend a grid by `pad` rows beyond each pole (seen from the
    other side: longitude + π)."""
    nb_lat, nb_lon = values.shape[-2:]
    half = nb_lon // 2
    top = values[..., :pad, :].flip(-2).roll(half, -1)
    bottom = values[..., nb_lat - pad :, :].flip(-2).roll(half, -1)
    values = torch.cat([top, values, bottom], -2)
    theta_top = -theta[:pad].flip(0)
    theta_bottom = 2 * math.pi - theta[nb_lat - pad :].flip(0)
    theta = torch.cat([theta_top, theta, theta_bottom])
    return values, theta


def _lagrange_weights(nodes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Weights of the Lagrange polynomial through `nodes` (..., K) at
    `x` (...)."""
    k = nodes.shape[-1]
    nodes = nodes.unbind(-1)
    delta = [x - node for node in nodes]
    out = []
    for i in range(k):
        others = [j for j in range(k) if j != i]
        top, bottom = delta[others[0]], nodes[i] - nodes[others[0]]
        for j in others[1:]:
            top, bottom = top * delta[j], bottom * (nodes[i] - nodes[j])
        out.append(top / bottom)
    return torch.stack(out, -1)


def _prod(shape) -> int:
    """Product of the sizes (`math.prod` needs Python 3.8)."""
    out = 1
    for size in shape:
        out *= size
    return out


def latlon_sample(
    values: torch.Tensor,
    theta: torch.Tensor,
    points: torch.Tensor,
    order: int = 1,
    batch: bool | int = False,
) -> torch.Tensor:
    """
    Values of fields on a grid at points of the sphere (see the
    [module][fiery.surf.functional.latlon] for the treatment of the
    poles). Differentiable with respect to the values and the points.

    Parameters
    ----------
    values : (*batch, *channels, nb_lat, nb_lon) tensor
        Scalar fields on the grid (rows: colatitudes, columns:
        longitudes), or the ambient components of vector fields moved
        in front (`v.movedim(-1, -3)`).
    theta : (nb_lat,) tensor
        Colatitudes of the rows (the longitudes are equispaced).
    points : (*batch, *shape, 3) tensor
        Query points (their direction is used).
    order : {1, 3}
        Linear or cubic interpolation.
    batch : bool or int
        Number of leading batch dimensions, shared by `values` and
        `points` (`True` is 1, `False` 0): the fields of each batch
        element are sampled at that element's points. They broadcast
        (e.g. one set of fields at the points of each element). Every
        channel is sampled at every point of its batch element.

    Returns
    -------
    values : (*batch, *channels, *shape) tensor
    """
    if order not in (1, 3):
        raise ValueError(f"order must be 1 or 3, got {order}")
    nb_lat, nb_lon = values.shape[-2:]
    k = int(batch)
    if k < 0 or values.dim() < k + 2 or points.dim() < k + 1:
        raise ValueError(
            f"batch={batch}: values {tuple(values.shape)} and points "
            f"{tuple(points.shape)} need {k} leading batch dimensions"
        )
    batch_values, batch_points = values.shape[:k], points.shape[:k]
    pairs = list(zip(batch_values, batch_points))
    if any(a != b and 1 not in (a, b) for a, b in pairs):
        raise ValueError(
            f"batch dimensions {tuple(batch_values)} of the values and "
            f"{tuple(batch_points)} of the points do not broadcast"
        )
    batch_shape = torch.Size(
        [b if a == 1 else a for a, b in pairs]
    )
    channels = values.shape[k:-2]
    shape = points.shape[k:-1]
    nb_batch, nb_points = _prod(batch_shape), _prod(shape)
    points = points.expand(*batch_shape, *shape, 3).reshape(-1, 3).to(values)
    theta = theta.to(values)
    pad = 2 if order == 3 else 1
    ext, ext_theta = _pad_poles(values, theta, pad)

    x, y, z = points.unbind(-1)
    q_theta = torch.atan2((x * x + y * y).sqrt(), z)
    q_phi = torch.atan2(y, x) % (2 * math.pi)

    # rows: first node at or below the query
    row = searchsorted(ext_theta.detach(), q_theta.detach()) - 1
    row = row.clamp(pad - 1, nb_lat + pad - 1)
    # columns: uniform
    u = q_phi * (nb_lon / (2 * math.pi))
    col = torch.floor(u.detach()).long()
    frac = u - col

    if order == 1:
        rows = torch.stack([row, row + 1], -1)
        cols = torch.stack([col, col + 1], -1)
        w_phi = torch.stack([1 - frac, frac], -1)
    else:
        rows = torch.stack([row - 1, row, row + 1, row + 2], -1)
        cols = torch.stack([col - 1, col, col + 1, col + 2], -1)
        offsets = torch.tensor([-1.0, 0.0, 1.0, 2.0]).to(frac)
        w_phi = _lagrange_weights(offsets.expand(len(frac), 4), frac)
    w_theta = _lagrange_weights(ext_theta[rows], q_theta)
    cols = cols % nb_lon

    # all the nodes of a point at once, with its channels side by side in
    # memory: one read and one small product per point, instead of one
    # pass over the points per node
    size = ext.shape[-2] * nb_lon  # nodes of a padded grid
    nb_grids = _prod(batch_values)
    flat = ext.reshape(nb_grids, -1, size).transpose(1, 2)
    flat = flat.reshape(nb_grids * size, -1)  # (grids x nodes, channels)
    index = (rows * nb_lon)[:, :, None] + cols[:, None, :]  # (N, K, K)
    if nb_grids > 1:  # each point reads the grid of its batch element
        owner = torch.arange(nb_grids, device=index.device)
        owner = owner.reshape(batch_values).expand(batch_shape).reshape(-1)
        owner = owner.repeat_interleave(nb_points)
        index = index + (owner * size)[:, None, None]
    nodes = index.shape[-1] ** 2
    corners = flat.index_select(0, index.reshape(-1))
    corners = corners.reshape(len(index), nodes, flat.shape[1])
    weight = (w_theta[:, :, None] * w_phi[:, None, :]).reshape(-1, 1, nodes)
    out = torch.bmm(weight, corners)[:, 0]  # (N, channels)
    out = out.reshape(nb_batch, nb_points, -1).transpose(1, 2)
    return out.reshape(*batch_shape, *channels, *shape)


def latlon_gradient(
    values: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor
) -> torch.Tensor:
    """
    Surface gradient of scalar fields on a grid, by central finite
    differences (second order, on the irregular rows too, across the
    poles and the seam), as ambient vectors.

    Parameters
    ----------
    values : (..., nb_lat, nb_lon) tensor
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    gradient : (..., nb_lat, nb_lon, 3) tensor
    """
    nb_lat, nb_lon = values.shape[-2:]
    theta = theta.to(values)
    ext, ext_theta = _pad_poles(values, theta, 1)
    prev, here, nxt = ext[..., :-2, :], ext[..., 1:-1, :], ext[..., 2:, :]
    h1 = (ext_theta[1:-1] - ext_theta[:-2])[:, None]
    h2 = (ext_theta[2:] - ext_theta[1:-1])[:, None]
    d_theta = (h1 * h1 * nxt - h2 * h2 * prev + (h2 * h2 - h1 * h1) * here) / (
        h1 * h2 * (h1 + h2)
    )
    step = 2 * math.pi / nb_lon
    d_phi = (values.roll(-1, -1) - values.roll(1, -1)) / (2 * step)
    d_phi = d_phi / torch.sin(theta)[:, None]
    e_theta, e_phi = latlon_frames(theta, phi.to(values))
    return d_theta[..., None] * e_theta + d_phi[..., None] * e_phi


def latlon_from_mesh(
    values: torch.Tensor,
    sphere: torch.Tensor,
    topology: TopologyLike,
    theta: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """
    Sample a field of a spherical mesh on a grid (linear interpolation
    in the triangle that contains each node, found radially).

    Parameters
    ----------
    values : (V,) or (V, C) tensor
    sphere : (V, 3) tensor
        Vertices of the spherical mesh (any radius, centred on 0).
    topology : Topology or (F, 3) integer tensor
    theta : (nb_lat,) tensor
    phi : (nb_lon,) tensor

    Returns
    -------
    values : (nb_lat, nb_lon) or (C, nb_lat, nb_lon) tensor
    """
    points = latlon_points(theta, phi).to(sphere)
    nodes = points.reshape(-1, 3) * sphere.norm(dim=-1).mean()
    out = resample(values, sphere, topology, nodes, mode="radial")
    if values.dim() == 1:
        return out.reshape(len(theta), len(phi))
    return out.T.reshape(-1, len(theta), len(phi))


def latlon_to_mesh(
    values: torch.Tensor,
    theta: torch.Tensor,
    sphere: torch.Tensor,
    order: int = 1,
) -> torch.Tensor:
    """
    Sample fields on a grid at the vertices of a spherical mesh.

    Parameters
    ----------
    values : (..., nb_lat, nb_lon) tensor
    theta : (nb_lat,) tensor
    sphere : (V, 3) tensor
        Vertices (any radius, centred on 0).
    order : {1, 3}

    Returns
    -------
    values : (..., V) tensor
    """
    return latlon_sample(values, theta, sphere, order)
