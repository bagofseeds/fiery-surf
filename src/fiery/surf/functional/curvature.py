"""
Curvature of triangle meshes.

Two estimators of the principal curvatures `k1 ≥ k2` at each vertex:

- `'quadric'`: least-squares fit of a quadric `z = a u² + b uv + c v²`
  to the neighbours of the vertex (its 1- or 2-ring), in the tangent
  frame `(u, v, z)` of its normal, as FreeSurfer's
  `MRIScomputeSecondFundamentalForm`;
- `'cotangent'`: discrete operators of Meyer et al. (2003): the mean
  curvature from the cotangent Laplacian (`H n = S x / (2 a)`, with the
  stiffness matrix `S` and the mixed vertex areas `a`) and the Gaussian
  curvature from the angle deficit (`K = (2π - Σ θ) / a`).

Curvatures are positive where the surface bulges outwards (a sphere of
radius `r` with outward normals has `k1 = k2 = 1/r`): on a white or pial
surface, positive on gyral crowns and negative in the fundi of sulci.
FreeSurfer's `?h.curv` files have the opposite sign (see
[`curvature`][]).

Surfaces are assumed closed (vertices on a boundary get meaningless
values) with faces oriented counterclockwise seen from outside.

References
----------
1. Meyer M, Desbrun M, Schröder P, Barr AH. "Discrete
   Differential-Geometry Operators for Triangulated 2-Manifolds."
   *Visualization and Mathematics III* (2003), 35–57.
2. Fischl B, Sereno MI, Dale AM. "Cortical Surface-Based Analysis II:
   Inflation, Flattening, and a Surface-Based Coordinate System."
   *NeuroImage* 9(2) (1999), 195–207.
"""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .._compat import hypot
from .._linalg import dot
from ..topology import TopologyLike, as_topology
from .geometry import (
    _scatter_corners,
    corner_angles,
    gather_rows,
    vertex_areas,
    vertex_normals,
)
from .operators import stiffness

__all__ = [
    "MODES",
    "curvature",
    "curvature_mode",
    "gaussian_curvature",
    "mean_curvature",
    "principal_curvatures",
    "quadric_fit",
]

#: Weight of the ridge (Tikhonov) term of the quadric fit, relative to
#: the trace of its normal equations.
RIDGE = 1e-4

#: Curvatures that [`curvature`][] computes.
MODES = ("mean", "gaussian", "k1", "k2")


# ----------------------------------------------------------------------
# Quadric fit
# ----------------------------------------------------------------------


def quadric_fit(
    coords: torch.Tensor,
    topology: TopologyLike,
    rings: int = 2,
    normals: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fit a quadric `z = a u² + b uv + c v²` to the neighbourhood of each
    vertex, in the tangent frame of its normal.

    `(u, v, z)` are the coordinates of the offsets `p_j - p_i` from the
    vertex `i` to its neighbours `j`, in the basis `(e1, e2, n_i)`. The
    fit is an unweighted least-squares fit, as in FreeSurfer's
    `MRIScomputeSecondFundamentalForm`, with a small ridge term (`1e-4`
    of the trace of the normal equations) that pulls towards zero the
    coefficients of degenerate neighbourhoods (nearly collinear
    neighbours), where an unregularised fit gives outliers. With it, the
    raw curvatures of a white surface correlate at 0.96 with
    FreeSurfer's (0.73 without).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    rings : int
        Neighbourhood: vertices up to `rings` edges away (FreeSurfer's
        `nbrs`; 2 for `?h.curv`).
    normals : (..., V, 3) tensor, optional
        Unit outward normals (default: area-weighted vertex normals).

    Returns
    -------
    coeffs : (V, 3) tensor
        `(a, b, c)`.
    basis : (V, 2, 3) tensor
        Tangent vectors `(e1, e2)`.
    """
    topology = as_topology(topology, coords.shape[-2])
    if normals is None:
        normals = vertex_normals(coords, topology)
    table, _ = topology.neighborhood(rings, pad_self=True)
    basis = _tangent_basis(normals)
    frame = torch.cat([basis, normals[..., None, :]], -2)  # (..., V, 3, 3)

    gram, rhs = _quadric_normal_equations(
        coords, table.to(coords.device), frame
    )

    # ridge: regularises fits whose neighbours barely span the quadrics
    diagonal = gram.diagonal(0, -1, -2)
    diagonal.add_(diagonal.sum(-1, keepdim=True).mul_(RIDGE))
    return _solve_sym3(gram, rhs), basis


def _tangent_basis(normals: torch.Tensor) -> torch.Tensor:
    """Two unit vectors orthogonal to each normal and to each other,
    such that `(e1, e2, n)` is right-handed: `(V, 2, 3)`."""
    # cross with the coordinate axis least aligned with the normal
    axis = normals.abs().argmin(-1)
    helper = F.one_hot(axis, 3).to(normals)
    e = normals.new_empty(normals.shape[:-1] + (2, 3))
    e1, e2 = e.unbind(-2)
    F.normalize(torch.cross(helper, normals, dim=-1), dim=-1, out=e1)
    torch.cross(normals, e1, dim=-1, out=e2)
    return e


def _quadric_normal_equations(
    coords: torch.Tensor, table: torch.Tensor, frame: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Normal equations `(D'D, D'z)` of the quadric fit of each vertex,
    with `D` the rows `(u², uv, v²)` of its neighbours: `(V, 3, 3)` and
    `(V, 3)`.

    They are accumulated one column of the neighbour table at a time,
    so that memory does not grow with the size of the neighbourhood.
    Padding entries are the vertex itself: a zero offset, which adds
    nothing.
    """
    gram = coords.new_zeros(coords.shape[:-1] + (3, 3))
    rhs = coords.new_zeros(coords.shape[:-1] + (3,))
    for k in range(table.shape[1]):
        offset = gather_rows(coords, table[:, k]).sub_(coords)
        u, v, z = (frame @ offset[..., None])[..., 0].unbind(-1)
        design = torch.stack([u * u, u * v, v * v], -1)
        gram.add_(design[..., :, None] * design[..., None, :])
        rhs.addcmul_(design, z[..., None])
    return gram, rhs


def _solve_sym3(g: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve batched symmetric 3x3 systems `g x = b` by their adjugate
    (closed form, on every device): `g (..., 3, 3)`, `b (..., 3)`.
    Singular systems give 0."""
    tiny = torch.finfo(g.dtype).tiny

    g00, g01, g02 = g[..., 0, 0], g[..., 0, 1], g[..., 0, 2]
    g11, g12, g22 = g[..., 1, 1], g[..., 1, 2], g[..., 2, 2]

    # cofactors (the adjugate is symmetric) and determinant
    c00 = (g11 * g22).addcmul_(g12, g12, value=-1)
    c01 = (g02 * g12).addcmul_(g01, g22, value=-1)
    c02 = (g01 * g12).addcmul_(g02, g11, value=-1)
    c11 = (g00 * g22).addcmul_(g02, g02, value=-1)
    c12 = (g01 * g02).addcmul_(g00, g12, value=-1)
    c22 = (g00 * g11).addcmul_(g01, g01, value=-1)
    det = (g00 * c00).addcmul_(g01, c01).addcmul_(g02, c02)
    det.masked_fill_(det.abs() < tiny, math.inf)

    b0, b1, b2 = b.unbind(-1)
    solution = torch.stack(
        [
            (c00 * b0).addcmul_(c01, b1).addcmul_(c02, b2),
            (c01 * b0).addcmul_(c11, b1).addcmul_(c12, b2),
            (c02 * b0).addcmul_(c12, b1).addcmul_(c22, b2),
        ],
        -1,
    )
    return solution.div_(det[..., None])


# ----------------------------------------------------------------------
# Discrete operators
# ----------------------------------------------------------------------


def mean_curvature(
    coords: torch.Tensor,
    topology: TopologyLike,
    normals: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Mean curvature `H = (k1 + k2) / 2` from the cotangent Laplacian:
    `H = <S x, n> / (2 a)`, with the stiffness matrix `S` (see
    [`stiffness`][fiery.surf.functional.operators.stiffness]) and the mixed
    vertex areas `a` (Meyer et al., 2003).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    normals : (..., V, 3) tensor, optional
        Unit outward normals, which give the sign (default:
        area-weighted vertex normals).

    Returns
    -------
    mean : (V,) tensor
    """
    if normals is None:
        normals = vertex_normals(coords, topology)
    laplacian = stiffness(coords, topology)(coords)
    twice_area = vertex_areas(coords, topology, "mixed").mul_(2)
    return dot(laplacian, normals).div_(twice_area)


def gaussian_curvature(
    coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Gaussian curvature `K = k1 k2` from the angle deficit:
    `K = (2π - Σ θ) / a`, with the angles `θ` of the triangles at the
    vertex and its mixed area `a` (Meyer et al., 2003).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    gaussian : (V,) tensor
    """
    angles = _scatter_corners(
        corner_angles(coords, topology), topology, coords.shape[-2]
    )
    deficit = angles.neg_().add_(2 * math.pi)
    return deficit.div_(vertex_areas(coords, topology, "mixed"))


# ----------------------------------------------------------------------
# Principal curvatures
# ----------------------------------------------------------------------


def principal_curvatures(
    coords: torch.Tensor,
    topology: TopologyLike,
    method: str = "quadric",
    rings: int = 2,
    normals: torch.Tensor | None = None,
    return_directions: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Principal curvatures `k1 ≥ k2` at each vertex.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    method : {'quadric', 'cotangent'}
        Estimator (see the [module][fiery.surf.functional.curvature]).
    rings : int
        Neighbourhood of the quadric fit (see [`quadric_fit`][]).
    normals : (..., V, 3) tensor, optional
        Unit outward normals (default: area-weighted vertex normals).
    return_directions : bool
        Also return the principal directions (`'quadric'` only).

    Returns
    -------
    curvatures : (..., V, 2) tensor
        `(k1, k2)`, positive where the surface is convex.
    directions : (..., V, 2, 3) tensor
        Unit principal directions of `k1` and `k2`, if
        `return_directions`.
    """
    topology = as_topology(topology, coords.shape[-2])
    if normals is None:
        normals = vertex_normals(coords, topology)
    if method == "quadric":
        return _quadric_principal_curvatures(
            coords, topology, rings, normals, return_directions
        )
    if method == "cotangent":
        if return_directions:
            raise ValueError("Principal directions need method='quadric'")
        return _cotangent_principal_curvatures(coords, topology, normals)
    raise ValueError(f"Unknown method {method!r} (quadric or cotangent)")


def _quadric_principal_curvatures(
    coords: torch.Tensor,
    topology: TopologyLike,
    rings: int,
    normals: torch.Tensor,
    return_directions: bool,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues (and eigenvectors) of the Hessian of the quadric."""
    coeffs, basis = quadric_fit(coords, topology, rings, normals)
    # Hessian of z = a u² + b uv + c v², negated: z (along the outward
    # normal) curves down on convex surfaces
    a, b, c = coeffs.unbind(-1)
    p, q, r = a.mul(-2), b.neg(), c.mul(-2)
    k1, k2 = _sym2_eigenvalues(p, q, r)
    curvatures = torch.stack([k1, k2], -1)
    if not return_directions:
        return curvatures

    vec = _sym2_eigenvector(p, q, r, k1)
    d1 = (vec[..., None, :] @ basis)[..., 0, :]
    d2 = torch.cross(normals, d1, dim=-1)
    return curvatures, torch.stack([d1, d2], -2)


def _cotangent_principal_curvatures(
    coords: torch.Tensor,
    topology: TopologyLike,
    normals: torch.Tensor,
) -> torch.Tensor:
    """`H ± sqrt(H² - K)` from the discrete mean and Gaussian curvatures."""
    mean = mean_curvature(coords, topology, normals)
    gauss = gaussian_curvature(coords, topology)
    radius = (mean * mean).sub_(gauss).clamp_min_(0).sqrt_()
    return torch.stack([mean + radius, mean - radius], -1)


def _sym2_eigenvalues(
    p: torch.Tensor, q: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigenvalues `l1 ≥ l2` of `[[p, q], [q, r]]` (closed form)."""
    mean = (p + r).div_(2)
    radius = hypot((p - r).div_(2), q)
    return mean + radius, mean - radius


def _sym2_eigenvector(
    p: torch.Tensor, q: torch.Tensor, r: torch.Tensor, l1: torch.Tensor
) -> torch.Tensor:
    """Unit eigenvector `(x, y)` of `[[p, q], [q, r]]` for `l1`."""
    # (q, l1 - p) and (l1 - r, q) are both eigenvectors: keep the longer
    a = torch.stack([q, l1 - p], -1)
    b = torch.stack([l1 - r, q], -1)
    vec = torch.where((a.norm(dim=-1) >= b.norm(dim=-1))[..., None], a, b)
    del a, b
    # umbilic points (zero vector): any direction, e.g. (1, 0)
    vec[..., 0].add_((vec.norm(dim=-1) == 0).to(vec))
    return F.normalize(vec, dim=-1)


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def curvature_mode(curvatures: torch.Tensor, mode: str) -> torch.Tensor:
    """
    A curvature from the principal curvatures.

    Parameters
    ----------
    curvatures : (..., 2) tensor
        `(k1, k2)`, with `k1 ≥ k2`.
    mode : {'mean', 'gaussian', 'k1', 'k2'}
        `(k1 + k2) / 2`, `k1 k2`, `k1` or `k2`.

    Returns
    -------
    curvature : (...) tensor
    """
    k1, k2 = curvatures.unbind(-1)
    if mode == "mean":
        return (k1 + k2).div_(2)
    if mode == "gaussian":
        return k1 * k2
    if mode == "k1":
        return k1
    if mode == "k2":
        return k2
    raise ValueError(f"Unknown mode {mode!r} ({', '.join(MODES)})")


def curvature(
    coords: torch.Tensor,
    topology: TopologyLike,
    mode: str = "mean",
    method: str = "quadric",
    rings: int = 2,
    smooth: int = 0,
) -> torch.Tensor:
    """
    Curvature at each vertex.

    With the defaults and `smooth=10`, this is the mean curvature that
    FreeSurfer writes to `?h.curv` (`mris_place_surface --curv-map
    lh.white 2 10`: 2-ring quadric fit, then 10 averages over the
    1-ring), of the opposite sign: FreeSurfer's curvatures are positive
    in sulci, ours on gyri.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    mode : {'mean', 'gaussian', 'k1', 'k2'}
        Which curvature (see [`curvature_mode`][]).
    method : {'quadric', 'cotangent'}
        Estimator (see [`principal_curvatures`][]).
    rings : int
        Neighbourhood of the quadric fit.
    smooth : int
        Number of averages over the vertex and its 1-ring neighbours
        (see [`Topology.smooth`][]).

    Returns
    -------
    curvature : (..., V) tensor
    """
    topology = as_topology(topology, coords.shape[-2])
    angle_deficit = method == "cotangent" and mode == "gaussian"

    if angle_deficit:
        out = gaussian_curvature(coords, topology)
    elif method == "cotangent" and mode == "mean":
        out = mean_curvature(coords, topology)
    else:
        principal = principal_curvatures(coords, topology, method, rings)
        out = curvature_mode(principal, mode)

    if smooth:
        inplace = not out.requires_grad
        out = topology.smooth(out[..., None], smooth, inplace)[..., 0]
    return out
