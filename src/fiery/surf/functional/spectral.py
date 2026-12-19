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

Eigenmodes need SciPy (sparse shift-invert Lanczos, as LaPy does) on
large meshes; small meshes (up to a few thousand vertices) are solved
densely without it.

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
from typing import NamedTuple

import torch

from .._compat import eigh
from .._linalg import conjugate_gradient, has_splu, splu_solver
from ..topology import TopologyLike, as_topology
from .operators import VertexOperator, mass, nested_dissection, stiffness

__all__ = [
    "Eigenmodes",
    "diffuse",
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

    mass: torch.Tensor
    """`(V,)` or `(V, V)` mass matrix they are orthonormal for: the
    lumped diagonal, or the dense consistent matrix (dense solves)."""


def laplacian_eigenmodes(
    coords: torch.Tensor,
    topology: TopologyLike,
    nb_modes: int,
    lumped: bool = False,
    method: str = "auto",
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
    method : {'auto', 'scipy', 'dense'}
        SciPy's shift-invert Lanczos (`eigsh`), or a dense
        eigendecomposition. `'auto'`: SciPy if installed, else dense
        (up to `DENSE_LIMIT` vertices).

    Returns
    -------
    modes : Eigenmodes
    """
    if method not in ("auto", "scipy", "dense"):
        raise ValueError(f"Unknown method {method!r} (auto, scipy or dense)")
    topology = as_topology(topology, len(coords))
    has_scipy = importlib.util.find_spec("scipy") is not None
    if method == "auto":
        method = "scipy" if has_scipy else "dense"
    nv = len(coords)
    if method == "dense" and nv > DENSE_LIMIT:
        raise ValueError(
            f"A dense eigendecomposition of {nv} vertices would be slow: "
            "install SciPy, or pass method='dense' on a smaller mesh"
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
    dtype = torch.float64
    a = stiff.to_dense().to(dtype)
    b = mass_op.to_sparse().to_dense().to(dtype)
    # B = L Lᵀ: L⁻¹ A L⁻ᵀ y = λ y, φ = L⁻ᵀ y
    chol = _cholesky(b)
    inverse = torch.inverse(chol)
    values, vectors = eigh(inverse @ a @ inverse.T)
    vectors = inverse.T @ vectors[:, :nb_modes]
    mass_out = _mass_values(mass_op, coords)
    return Eigenmodes(
        values[:nb_modes].to(coords), vectors.to(coords), mass_out
    )


def _cholesky(a: torch.Tensor) -> torch.Tensor:
    linalg = getattr(torch, "linalg", None)
    if linalg is not None and hasattr(linalg, "cholesky"):
        return linalg.cholesky(a)
    return torch.cholesky(a)  # torch < 1.8


def _mass_values(
    mass_op: VertexOperator, coords: torch.Tensor
) -> torch.Tensor:
    if mass_op.weights is None:
        return mass_op.diagonal.to(coords)
    return mass_op.to_sparse().to_dense().to(coords)


def _apply_mass(
    mass_matrix: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    if mass_matrix.dim() == 1:
        return (
            mass_matrix[:, None] * values
            if values.dim() > 1
            else mass_matrix * values
        )
    return mass_matrix @ values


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
    return modes.vectors.T @ _apply_mass(modes.mass.to(values), values)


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
