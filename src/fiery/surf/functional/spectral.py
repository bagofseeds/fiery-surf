"""
Spectral geometry: eigenmodes of the Laplace–Beltrami operator, fields
in their basis, heat diffusion, and spectral shape descriptors.

The eigenmodes solve the generalised problem `S φ = λ M φ` of linear
finite elements (stiffness `S`, mass `M`; see
[`operators`][fiery.surf.functional.operators]), with `0 = λ0 ≤ λ1 ≤
...`. They are orthonormal for the mass matrix (`Φᵀ M Φ = I`). On the
unit sphere they span the spherical harmonics (`λ = l (l + 1)`); on any
surface they are its "harmonics": Fourier analysis, smoothing and shape
descriptors (the ShapeDNA of Reuter et al. is the list of eigenvalues,
heat kernel signatures are made of the modes).

Three solvers: SciPy's sparse shift-invert Lanczos (as LaPy), the
fastest; a dense eigendecomposition, for small meshes (its memory grows
as `V²` and its time as `V³`); and, without SciPy, a shift-invert
subspace iteration in torch (`O(V K)` memory, on any device): each
iteration solves `(S + σ M) Y = M X` for the `K + p` columns of the
subspace by conjugate gradients, then extracts the modes from it
(Rayleigh–Ritz). It converges as `((λk + σ) / (λ(k+p) + σ))ⁱ`, slower
than Lanczos but without factorising anything.

References
----------
1. Reuter M, Wolter FE, Peinecke N. "Laplace–Beltrami spectra as
   'Shape-DNA' of surfaces and solids." *Computer-Aided Design* 38
   (2006), 342–366.
2. Sun J, Ovsjanikov M, Guibas L. "A Concise and Provably Informative
   Multi-Scale Signature Based on Heat Diffusion." *Computer Graphics
   Forum* 28 (2009), 1383–1392.
"""

from __future__ import annotations

import importlib.util
import math
from typing import NamedTuple

import torch

from .._compat import eigh
from .._linalg import conjugate_gradient, has_splu, splu_solver
from ..topology import TopologyLike, as_topology
from .operators import VertexOperator, mass, nested_dissection, stiffness

__all__ = [
    "Eigenmodes",
    "diffuse",
    "fwhm_to_time",
    "smooth_fwhm",
    "heat_kernel_signature",
    "laplacian_eigenmodes",
    "spectral_analysis",
    "spectral_synthesis",
]

#: Largest mesh solved densely when SciPy is not installed.
DENSE_LIMIT = 4000


class Eigenmodes(NamedTuple):
    """Eigenmodes of the Laplace–Beltrami operator."""

    values: torch.Tensor
    """`(K,)` eigenvalues, in increasing order."""

    vectors: torch.Tensor
    """`(V, K)` eigenvectors, orthonormal for the mass matrix."""

    mass: torch.Tensor | VertexOperator
    """Mass matrix they are orthonormal for: the `(V,)` diagonal if it
    is lumped, or the consistent matrix, as a sparse
    [`VertexOperator`][fiery.surf.functional.operators.VertexOperator]
    (`mass @ x` is its product with `(V,)` or `(V, C)` tensors)."""


def laplacian_eigenmodes(
    coords: torch.Tensor,
    topology: TopologyLike,
    nb_modes: int,
    lumped: bool = False,
    method: str = "auto",
    tol: float = 1e-8,
    max_iter: int = 200,
) -> Eigenmodes:
    """
    The `nb_modes` eigenmodes of the Laplace–Beltrami operator of
    smallest eigenvalues (see the [module][fiery.surf.functional.spectral]).

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    nb_modes : int
    lumped : bool
        Use the lumped (diagonal) mass matrix instead of the consistent
        one (slightly less accurate eigenvalues).
    method : {'auto', 'scipy', 'dense', 'subspace'}
        SciPy's shift-invert Lanczos (`eigsh`), a dense
        eigendecomposition, or shift-invert subspace iteration in torch
        (see the [module][fiery.surf.functional.spectral]). `'auto'`:
        SciPy if installed, else dense up to `DENSE_LIMIT` vertices,
        else subspace iteration.
    tol : float
        Relative change of the eigenvalues at which the subspace
        iteration stops.
    max_iter : int
        Maximum number of subspace iterations.

    Returns
    -------
    modes : Eigenmodes
    """
    methods = ("auto", "scipy", "dense", "subspace")
    if method not in methods:
        raise ValueError(f"Unknown method {method!r} ({', '.join(methods)})")
    topology = as_topology(topology, len(coords))
    has_scipy = importlib.util.find_spec("scipy") is not None
    nv = len(coords)
    if method == "auto":
        if has_scipy:
            method = "scipy"
        else:
            method = "dense" if nv <= DENSE_LIMIT else "subspace"
    if method == "subspace":
        return _subspace_modes(
            coords, topology, nb_modes, lumped, tol, max_iter
        )
    stiff = stiffness(coords, topology).to_sparse()
    mass_op = mass(coords, topology, lumped=lumped)
    if method == "scipy":
        return _scipy_modes(stiff, mass_op, nb_modes, coords)
    return _dense_modes(stiff, mass_op, nb_modes, coords)


def _scipy_modes(
    stiff: torch.Tensor,
    mass_op: VertexOperator,
    nb_modes: int,
    coords: torch.Tensor,
) -> Eigenmodes:
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import eigsh

    def scipy_matrix(matrix: torch.Tensor):  # noqa: ANN202
        matrix = matrix.detach().cpu().coalesce()
        indices = matrix.indices().numpy()
        values = matrix.values().double().numpy()
        return coo_matrix(
            (values, (indices[0], indices[1])), matrix.shape
        ).tocsc()

    a = scipy_matrix(stiff)
    b = scipy_matrix(mass_op.to_sparse())
    # shift-invert around a small negative shift: the smallest
    # eigenvalues, with a factorisable (positive definite) shifted matrix
    values, vectors = eigsh(a, k=nb_modes, M=b, sigma=-0.01, which="LM")
    order = values.argsort()
    values = torch.as_tensor(values[order]).to(coords)
    vectors = torch.as_tensor(vectors[:, order]).to(coords)
    return Eigenmodes(values, vectors, _mass_values(mass_op, coords))


def _dense_modes(
    stiff: torch.Tensor,
    mass_op: VertexOperator,
    nb_modes: int,
    coords: torch.Tensor,
) -> Eigenmodes:
    # (on the CPU: some devices do not have float64)
    a = stiff.cpu().to_dense().double()
    b = mass_op.to_sparse().cpu().to_dense().double()
    # B = L Lᵀ: L⁻¹ A L⁻ᵀ y = λ y, φ = L⁻ᵀ y
    chol = _cholesky(b)
    inverse = torch.inverse(chol)
    values, vectors = eigh(inverse @ a @ inverse.T)
    vectors = inverse.T @ vectors[:, :nb_modes]
    mass_out = _mass_values(mass_op, coords)
    return Eigenmodes(
        values[:nb_modes].to(coords), vectors.to(coords), mass_out
    )


def _subspace_modes(
    coords: torch.Tensor,
    topology: TopologyLike,
    nb_modes: int,
    lumped: bool,
    tol: float,
    max_iter: int,
) -> Eigenmodes:
    """Shift-invert subspace iteration (see the module)."""
    stiff = stiffness(coords, topology)
    mass_op = mass(coords, topology, lumped=lumped)
    area = (
        float(mass_op.diagonal.sum())
        if lumped
        else float(mass(coords, topology, lumped=True).diagonal.sum())
    )
    # a shift of about a tenth of the first eigenvalue of a sphere of the
    # same area: makes S + σ M definite on closed surfaces
    shift = 0.2 * 4 * math.pi / area
    system = VertexOperator(
        stiff.diagonal + shift * _diagonal_of(mass_op),
        stiff.weights + shift * _weights_of(mass_op, stiff.weights),
        topology,
    )
    inverse_diagonal = system.diagonal[:, None].reciprocal()
    size = nb_modes + max(8, nb_modes // 2)
    generator = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(len(coords), size, generator=generator, dtype=coords.dtype)
    x = x.to(coords.device)
    values = None
    for _ in range(max_iter):
        y = conjugate_gradient(
            system,
            mass_op(x),
            init=None if values is None else x / (values + shift),
            precond=lambda r: r * inverse_diagonal,
            tol=min(1e-6, tol),
            max_iter=10000,
        )
        # Rayleigh-Ritz: (Yᵀ S Y) z = λ (Yᵀ M Y) z
        # (small matrices: on the CPU and in float64, whatever the device)
        projected_s = (y.T @ stiff(y)).cpu().double()
        projected_m = (y.T @ mass_op(y)).cpu().double()
        projected_s = (projected_s + projected_s.T) / 2
        projected_m = (projected_m + projected_m.T) / 2
        chol = _cholesky(projected_m)
        inverse = torch.inverse(chol)
        new_values, vectors = eigh(inverse @ projected_s @ inverse.T)
        new_values = new_values.to(x)
        x = y @ (inverse.T @ vectors).to(x)
        converged = values is not None and bool(
            (
                (new_values[:nb_modes] - values[:nb_modes]).abs()
                <= tol * new_values[:nb_modes].abs().clamp_min(shift)
            ).all()
        )
        values = new_values
        if converged:
            break
    return Eigenmodes(
        values[:nb_modes], x[:, :nb_modes], _mass_values(mass_op, coords)
    )


def _diagonal_of(operator: VertexOperator) -> torch.Tensor:
    return operator.diagonal


def _weights_of(operator: VertexOperator, like: torch.Tensor) -> torch.Tensor:
    if operator.weights is None:
        return torch.zeros_like(like)
    return operator.weights


def _cholesky(a: torch.Tensor) -> torch.Tensor:
    linalg = getattr(torch, "linalg", None)
    if linalg is not None and hasattr(linalg, "cholesky"):
        return linalg.cholesky(a)
    return torch.cholesky(a)  # torch < 1.8


def _mass_values(
    mass_op: VertexOperator, coords: torch.Tensor
) -> torch.Tensor | VertexOperator:
    if mass_op.weights is None:
        return mass_op.diagonal.to(coords)
    return mass_op


def _apply_mass(
    mass_matrix: torch.Tensor | VertexOperator, values: torch.Tensor
) -> torch.Tensor:
    if isinstance(mass_matrix, VertexOperator):
        return mass_matrix @ values
    mass_matrix = mass_matrix.to(values)
    return (
        mass_matrix[:, None] * values
        if values.dim() > 1
        else mass_matrix * values
    )


def spectral_analysis(values: torch.Tensor, modes: Eigenmodes) -> torch.Tensor:
    """
    Coefficients of a field in the basis of eigenmodes: `Φᵀ M f`.

    Parameters
    ----------
    values : (V,) or (V, C) tensor
    modes : Eigenmodes

    Returns
    -------
    coefficients : (K,) or (K, C) tensor
    """
    return modes.vectors.T @ _apply_mass(modes.mass, values)


def spectral_synthesis(
    coefficients: torch.Tensor, modes: Eigenmodes
) -> torch.Tensor:
    """
    Field with the given coefficients: `Φ c` (its projection on the
    modes, if the coefficients come from [`spectral_analysis`][]).

    Parameters
    ----------
    coefficients : (K,) or (K, C) tensor
    modes : Eigenmodes

    Returns
    -------
    values : (V,) or (V, C) tensor
    """
    return modes.vectors.to(coefficients) @ coefficients


def heat_kernel_signature(
    modes: Eigenmodes, times: torch.Tensor
) -> torch.Tensor:
    """
    Heat kernel signature of each vertex (Sun et al., 2009): the heat
    that stays at a vertex after a time `t`, `Σ_k exp(-λk t) φk(x)²`.

    Parameters
    ----------
    modes : Eigenmodes
    times : (T,) tensor

    Returns
    -------
    signature : (V, T) tensor
    """
    times = torch.as_tensor(times).to(modes.values)
    decay = torch.exp(-modes.values[:, None] * times[None, :])  # (K, T)
    return (modes.vectors**2) @ decay


def diffuse(
    values: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    time: float,
    steps: int = 1,
    solver: str = "auto",
    tol: float = 1e-8,
    max_iter: int = 1000,
) -> torch.Tensor:
    """
    Heat diffusion of a field on the surface, by implicit (backward
    Euler) steps: `(M + (t / n) S) f' = M f`, `n` times. Unlike
    neighbour averaging, it depends on the geometry of the mesh, not on
    its connectivity alone, and on a time in squared units of length
    (a Gaussian of variance `2 t` on a plane).

    Parameters
    ----------
    values : (V,) or (V, C) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    time : float
        Diffusion time (squared units of the coordinates).
    steps : int
        Number of implicit steps (more: closer to the exact diffusion).
    solver : {'auto', 'direct', 'cg'}
        Factorise the matrix (needs SciPy and, on Linux, torch 2.0) or
        conjugate gradient. `'auto'`: direct if possible.
    tol, max_iter : float, int
        Of the conjugate gradient.

    Returns
    -------
    values : (V,) or (V, C) tensor
    """
    if solver not in ("auto", "direct", "cg"):
        raise ValueError(f"Unknown solver {solver!r} (auto, direct or cg)")
    direct = has_splu() if solver == "auto" else solver == "direct"
    topology = as_topology(topology, len(coords))
    squeeze = values.dim() == 1
    f = values[:, None] if squeeze else values
    f = f.to(coords)
    step = time / steps
    stiff = stiffness(coords, topology)
    lumped = mass(coords, topology, lumped=True).diagonal
    system = VertexOperator(
        stiff.diagonal * step + lumped, stiff.weights * step, topology
    )
    if direct:
        order = nested_dissection(coords, topology)
        solve = splu_solver(system.to_sparse(), order)
    inverse_diagonal = system.diagonal[:, None].reciprocal()
    for _ in range(steps):
        rhs = f * lumped[:, None]
        if direct:
            f = solve(rhs)
        else:
            f = conjugate_gradient(
                system,
                rhs,
                init=f,
                precond=lambda r: r * inverse_diagonal,
                tol=tol,
                max_iter=max_iter,
            )
    return f[:, 0] if squeeze else f


def fwhm_to_time(fwhm: float) -> float:
    """
    Diffusion time whose heat kernel (a Gaussian of variance `2 t` on a
    plane) has a given full width at half maximum: `t = FWHM² /
    (16 ln 2)`.

    Parameters
    ----------
    fwhm : float
        In the units of the coordinates (e.g. mm).

    Returns
    -------
    time : float
    """
    return fwhm**2 / (16 * math.log(2))


def smooth_fwhm(
    values: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    fwhm: float,
    steps: int = 16,
    **kwargs,
) -> torch.Tensor:
    """
    Smooth a field on the surface with a Gaussian-like kernel of given
    full width at half maximum, along the surface (as
    `mri_surf2surf --fwhm`, but by heat diffusion: see [`diffuse`][]).

    The kernel is that of the heat equation, run for
    [`fwhm_to_time`][]`(fwhm)` in `steps` implicit steps. One step gives
    a narrower kernel with heavier tails; with 16 steps, the measured
    width of the kernel is within a few percent of `fwhm` (for widths of
    a few edge lengths or more).

    Parameters
    ----------
    values : (V,) or (V, C) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    fwhm : float
        Full width at half maximum, in the units of the coordinates.
    steps : int
        Number of implicit steps of the diffusion.
    **kwargs
        Options of [`diffuse`][] (`solver`, `tol`, `max_iter`).

    Returns
    -------
    values : (V,) or (V, C) tensor
    """
    return diffuse(
        values, coords, topology, fwhm_to_time(fwhm), steps, **kwargs
    )
