"""
Real spherical harmonics: evaluation, analysis of fields on spherical
meshes, synthesis, power spectra and smoothing.

Basis
-----
Real spherical harmonics `Y_lm`, `0 ≤ l ≤ L`, `-l ≤ m ≤ l`, orthonormal
on the unit sphere (`∫ Y_lm Y_l'm' dΩ = δ`), without the Condon–Shortley
phase:

- `m > 0`: `√2 N_lm P_l^m(cos θ) cos(m φ)`;
- `m = 0`: `N_l0 P_l(cos θ)`;
- `m < 0`: `√2 N_l|m| P_l^|m|(cos θ) sin(|m| φ)`;

with `θ` the polar angle (from `+z`), `φ` the azimuth (from `+x`) and
`N_lm = sqrt((2l + 1) / 4π · (l - m)! / (l + m)!)`. They are stored in
the order `k = l² + l + m`: `(L + 1)²` functions up to degree `L`.

They are eigenfunctions of the Laplace–Beltrami operator of the unit
sphere, of eigenvalue `-l (l + 1)`. On other surfaces, the
eigenfunctions of
[`laplacian_eigenmodes`][fiery.surf.functional.spectral.laplacian_eigenmodes]
play the same role.

They are computed from Cartesian coordinates: `cos(m φ) sinᵐ θ` and
`sin(m φ) sinᵐ θ` are the real and imaginary parts of `(x + i y)ᵐ`, and
the normalised associated Legendre functions divided by `sinᵐ θ` are
polynomials in `z`, by the usual stable recurrences. There is no
`atan2`: the basis is smooth (and differentiable) everywhere, including
at the poles.

Rotations
---------
Rotating a field mixes the coefficients of each degree among themselves:
[`sh_rotation`][] gives the (block-diagonal, orthogonal) matrix, and
[`sh_rotate`][] applies it.

Analysis
--------
The coefficients of a field sampled at the vertices of a spherical mesh
are fitted by weighted least squares (weights: the areas of the
vertices), optionally with a penalty on the roughness `Σ (l (l + 1))² c²`
(the squared Laplacian), or computed by quadrature (`c = Σ w f Y`),
which is faster but not exact for band-limited fields on irregular
meshes.

References
----------
1. Holmes SA, Featherstone WE. "A unified approach to the Clenshaw
   summation and the recursive computation of very high degree and order
   normalised associated Legendre functions." *Journal of Geodesy* 76
   (2002), 279–299.
2. Chung MK, Dalton KM, Shen L, Evans AC, Davidson RJ. "Weighted Fourier
   Series Representation and Its Application to Quantifying the Amount
   of Gray Matter." *IEEE Transactions on Medical Imaging* 26 (2007),
   566–581.
"""

from __future__ import annotations

import math

import torch

from .._compat import eigh, solve
from ..topology import TopologyLike
from .geometry import vertex_areas

__all__ = [
    "gauss_legendre",
    "sh_analysis",
    "sh_degrees",
    "sh_eigenvalues",
    "sh_power",
    "sh_rotate",
    "sh_rotation",
    "sh_smooth",
    "sh_synthesis",
    "spherical_harmonics",
]


def sh_degrees(
    degree: int, device: torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Degree `l` and order `m` of each function of the basis up to degree
    `L`, in the order `k = l² + l + m`.

    Parameters
    ----------
    degree : int
    device : torch.device, optional

    Returns
    -------
    l, m : ((L + 1)²,) int64 tensors
    """
    k = torch.arange((degree + 1) ** 2, device=device)
    ell = k.to(torch.float32).sqrt().floor().long()
    # exact integer square roots (float32 is at most one off)
    ell = ell - (ell * ell > k).long() + ((ell + 1) * (ell + 1) <= k).long()
    return ell, k - ell * ell - ell


def sh_eigenvalues(
    degree: int, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """
    `l (l + 1)` for each function of the basis: minus its eigenvalue for
    the Laplace–Beltrami operator of the unit sphere.

    Parameters
    ----------
    degree : int
    dtype : torch.dtype

    Returns
    -------
    eigenvalues : ((L + 1)²,) tensor
    """
    ell, _ = sh_degrees(degree)
    return (ell * (ell + 1)).to(dtype)


def spherical_harmonics(points: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Real spherical harmonics up to degree `L` at points of the sphere
    (see the [module][fiery.surf.functional.harmonics]).

    Parameters
    ----------
    points : (..., 3) tensor
        Directions (normalised here).
    degree : int

    Returns
    -------
    basis : (..., (L + 1)²) tensor
    """
    if degree < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    unit = points / points.norm(dim=-1, keepdim=True)
    x, y, z = unit.unbind(-1)
    out: list[torch.Tensor | None] = [None] * (degree + 1) ** 2

    # (x + iy)^m = cos(mφ) sin^m θ + i sin(mφ) sin^m θ
    cos_m, sin_m = [torch.ones_like(x)], [torch.zeros_like(x)]
    for _ in range(degree):
        c, s = cos_m[-1], sin_m[-1]
        cos_m.append(x * c - y * s)
        sin_m.append(x * s + y * c)

    # Q_l^m = P̄_l^m / sin^m θ (normalised, polynomial in z)
    diagonal = 1 / math.sqrt(4 * math.pi)
    sqrt2 = math.sqrt(2)
    for m in range(degree + 1):
        if m > 0:
            diagonal *= math.sqrt((2 * m + 1) / (2 * m))
        previous = None
        current = torch.full_like(z, diagonal)
        for ell in range(m, degree + 1):
            if ell == m + 1:
                previous, current = current, math.sqrt(2 * m + 3) * z * current
            elif ell > m + 1:
                a = math.sqrt((4 * ell * ell - 1) / (ell * ell - m * m))
                b = math.sqrt(
                    ((ell - 1) ** 2 - m * m) / (4 * (ell - 1) ** 2 - 1)
                )
                previous, current = current, a * (z * current - b * previous)
            base = ell * ell + ell
            if m == 0:
                out[base] = current
            else:
                out[base + m] = sqrt2 * current * cos_m[m]
                out[base - m] = sqrt2 * current * sin_m[m]
    return torch.stack(out, -1)  # type: ignore[arg-type]


def sh_synthesis(
    coefficients: torch.Tensor, points: torch.Tensor
) -> torch.Tensor:
    """
    Field with the given coefficients at points of the sphere.

    Parameters
    ----------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    points : (N, 3) tensor

    Returns
    -------
    values : (N,) or (N, C) tensor
    """
    degree = _degree_of(coefficients)
    basis = spherical_harmonics(points, degree).to(coefficients)
    return basis @ coefficients


def sh_analysis(
    values: torch.Tensor,
    points: torch.Tensor,
    topology: TopologyLike,
    degree: int,
    method: str = "lstsq",
    regularization: float = 0.0,
) -> torch.Tensor:
    """
    Spherical-harmonic coefficients of a field sampled at the vertices
    of a spherical mesh (see the [module][fiery.surf.functional.harmonics]).

    Parameters
    ----------
    values : (V,) or (V, C) tensor
        Values at the vertices (e.g. the coordinates of the surface that
        the sphere maps, for a SPHARM description of its shape).
    points : (V, 3) tensor
        Vertices of the spherical mesh (projected on the unit sphere).
    topology : Topology or (F, 3) integer tensor
        Faces of the spherical mesh (for the vertex areas).
    degree : int
    method : {'lstsq', 'quadrature'}
        Weighted least squares, or quadrature with the vertex areas.
    regularization : float
        Weight of the roughness penalty `Σ (l (l + 1))² c²` (least
        squares only), relative to the area of the sphere.

    Returns
    -------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    """
    if method not in ("lstsq", "quadrature"):
        raise ValueError(f"Unknown method {method!r} (lstsq or quadrature)")
    unit = points / points.norm(dim=-1, keepdim=True)
    basis = spherical_harmonics(unit, degree).to(values.dtype)
    weights = vertex_areas(unit, topology).to(values.dtype)
    weights = weights * (4 * math.pi / weights.sum())
    rhs = basis.T @ (
        weights[:, None] * values if values.dim() > 1 else weights * values
    )
    if method == "quadrature":
        return rhs
    gram = basis.T @ (weights[:, None] * basis)
    if regularization:
        penalty = sh_eigenvalues(degree, values.dtype).to(values.device) ** 2
        gram = gram + regularization * torch.diag(penalty)
    if values.dim() == 1:
        return solve(gram, rhs[:, None])[:, 0]
    return solve(gram, rhs)


def sh_power(coefficients: torch.Tensor) -> torch.Tensor:
    """
    Power spectrum: the sum of the squared coefficients of each degree
    (the squared norm, over the sphere, of the part of the field of that
    degree).

    Parameters
    ----------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor

    Returns
    -------
    power : (L + 1,) or (L + 1, C) tensor
    """
    degree = _degree_of(coefficients)
    ell, _ = sh_degrees(degree, coefficients.device)
    squares = coefficients**2
    out = squares.new_zeros((degree + 1,) + squares.shape[1:])
    return out.index_add(0, ell, squares)


def sh_smooth(
    coefficients: torch.Tensor,
    time: float | None = None,
    fwhm: float | None = None,
) -> torch.Tensor:
    """
    Heat-kernel smoothing: coefficients of degree `l` times
    `exp(-l (l + 1) t)` (the heat equation on the unit sphere, run for a
    time `t`).

    Parameters
    ----------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    time : float, optional
        Diffusion time on the unit sphere.
    fwhm : float, optional
        Instead of `time`: full width at half maximum of the kernel, in
        radians (for small widths, the kernel is close to a Gaussian of
        variance `2 t`: `t = fwhm² / (16 ln 2)`).

    Returns
    -------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    """
    if (time is None) == (fwhm is None):
        raise ValueError("Give one of time and fwhm")
    if time is None:
        from .spectral import fwhm_to_time

        time = fwhm_to_time(fwhm)
    degree = _degree_of(coefficients)
    factor = torch.exp(-time * sh_eigenvalues(degree, coefficients.dtype))
    factor = factor.to(coefficients.device)
    if coefficients.dim() > 1:
        factor = factor[:, None]
    return coefficients * factor


def _degree_of(coefficients: torch.Tensor) -> int:
    count = coefficients.shape[0]
    degree = int(round(math.sqrt(count))) - 1
    if (degree + 1) ** 2 != count:
        raise ValueError(f"Expected (L + 1)² coefficients, got {count}")
    return degree


def gauss_legendre(
    nb_nodes: int, dtype: torch.dtype = torch.float64
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Gauss–Legendre quadrature on `[-1, 1]` (Golub–Welsch: eigenvalues of
    the Jacobi matrix of the Legendre polynomials): exact for
    polynomials of degree up to `2 n - 1`.

    Parameters
    ----------
    nb_nodes : int
    dtype : torch.dtype

    Returns
    -------
    nodes : (n,) tensor
        In increasing order.
    weights : (n,) tensor
        They sum to 2.
    """
    k = torch.arange(1, nb_nodes, dtype=torch.float64)
    beta = k / (4 * k * k - 1).sqrt()
    jacobi = torch.diag(beta, 1) + torch.diag(beta, -1)
    nodes, vectors = eigh(jacobi)
    weights = 2 * vectors[0] ** 2
    return nodes.to(dtype), weights.to(dtype)


def _sphere_quadrature(degree: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Points and weights that integrate exactly, over the unit sphere,
    the polynomials of degree up to `2 L` (products of two harmonics of
    degree up to `L`): Gauss–Legendre in `z` and equispaced longitudes."""
    z, wz = gauss_legendre(degree + 1)
    nb_phi = 2 * degree + 2
    phi = torch.arange(nb_phi, dtype=torch.float64) * (2 * math.pi / nb_phi)
    radial = (1 - z * z).clamp_min(0).sqrt()
    points = torch.stack(
        [
            radial[:, None] * torch.cos(phi)[None],
            radial[:, None] * torch.sin(phi)[None],
            z[:, None].expand(-1, nb_phi),
        ],
        -1,
    ).reshape(-1, 3)
    weights = (wz[:, None] * (2 * math.pi / nb_phi)).expand(-1, nb_phi)
    return points, weights.reshape(-1)


def sh_rotation(rotation: torch.Tensor, degree: int) -> torch.Tensor:
    """
    Matrix that rotates spherical-harmonic coefficients: if `c` are the
    coefficients of a field `f`, `D c` are those of the rotated field
    `x ↦ f(Rᵀ x)` (`f` carried by the rotation `R`).

    It is block-diagonal (each degree is mixed with itself only) and
    orthogonal. Its entries `D_jk = ∫ Y_j(x) Y_k(Rᵀ x) dx` are computed by
    a quadrature that is exact for these integrands (see
    [`gauss_legendre`][]), in float64.

    Parameters
    ----------
    rotation : (3, 3) tensor
    degree : int

    Returns
    -------
    matrix : ((L + 1)², (L + 1)²) tensor
        In the dtype and on the device of `rotation`.
    """
    rotation = torch.as_tensor(rotation)
    r = rotation.detach().to("cpu", torch.float64)
    points, weights = _sphere_quadrature(degree)
    basis = spherical_harmonics(points, degree)
    rotated = spherical_harmonics(points @ r, degree)  # rows: (Rᵀ x)ᵀ
    matrix = basis.T @ (weights[:, None] * rotated)
    ell, _ = sh_degrees(degree)
    matrix = matrix * (ell[:, None] == ell[None, :]).to(matrix)
    dtype = (
        rotation.dtype if rotation.dtype.is_floating_point else torch.float64
    )
    return matrix.to(rotation.device, dtype)


def sh_rotate(
    coefficients: torch.Tensor, rotation: torch.Tensor
) -> torch.Tensor:
    """
    Coefficients of a field rotated by `R` (see [`sh_rotation`][]).

    Parameters
    ----------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    rotation : (3, 3) tensor

    Returns
    -------
    coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
    """
    degree = _degree_of(coefficients)
    matrix = sh_rotation(rotation, degree).to(coefficients)
    return matrix @ coefficients
