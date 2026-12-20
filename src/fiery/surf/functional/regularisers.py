"""
Regularisers of tangent vector fields on surfaces (velocity fields of
spherical registration), the surface equivalents of DARTEL's.

A [`FlowRegulariser`][] is the quadratic energy

`E(v) = ½ ∫ [λ0 |v|² + λ1 |∇v|² + λ2 |Δv|² + 2μ |ε(v)|² + λ (div v)²] dA`

of a tangent field `v` (stored as `(V, 3)` ambient vectors, projected on
the tangent planes), with

- `absolute` (`λ0`): its magnitude;
- `membrane` (`λ1`): its first derivatives;
- `bending` (`λ2`): its second derivatives (the Laplacian);
- `lame = (μ, λ)`: linear elasticity, with `ε(v)` the symmetric part of
  `∇v` (shears) and `div v` its trace.

Derivatives are covariant: the ambient derivative of the field projected
on the tangent plane, which is the Levi-Civita connection of a surface
embedded in space. The elastic energy is therefore intrinsic: the
rotations of a sphere (its Killing fields, `v = ω × x`) cost nothing,
like the rigid motions of the plane under DARTEL's linear elasticity.

Discretisation: linear finite elements, with the field interpolated
linearly on each triangle, its derivative projected on the plane of the
triangle, and the lumped mass matrix for the magnitude and for the
Laplacian of the bending energy (`L_bend = L1 M⁻¹ L1`, with `L1` the
membrane operator). The operator `L` (`E = ½ vᵀ L v`) is applied without
being formed; [`FlowRegulariser.diagonal`][] gives its diagonal
(approximated for bending) for Jacobi smoothing and preconditioning.

Weights are those of a continuous energy: they scale with the units of
the surface (on a sphere of radius `r`, membrane energies are
independent of `r`, absolute energies scale with `r²` and bending
energies with `r⁻²`).

References
----------
1. Ashburner J. "A fast diffeomorphic image registration algorithm."
   *NeuroImage* 38 (2007), 95–113.
2. Yeo BTT, Sabuncu MR, Vercauteren T, Ayache N, Fischl B, Golland P.
   "Spherical Demons: Fast Diffeomorphic Landmark-Free Surface
   Registration." *IEEE Transactions on Medical Imaging* 29 (2010),
   650–668.
"""

from __future__ import annotations

import warnings
from typing import NamedTuple, Sequence

import torch

from .._compat import floor_divide
from .._linalg import dot
from ..topology import TopologyLike, as_topology
from .differential import _basis_gradients
from .geometry import face_areas, face_normals, vertex_areas, vertex_normals

__all__ = ["BlockMatrix", "FlowRegulariser", "project_tangent"]


def project_tangent(
    field: torch.Tensor, normals: torch.Tensor
) -> torch.Tensor:
    """
    Tangent part of vectors: `v - (v · n) n`.

    Parameters
    ----------
    field : (..., V, 3) tensor
    normals : (V, 3) tensor
        Unit normals.

    Returns
    -------
    field : (..., V, 3) tensor
    """
    return field - dot(field, normals)[..., None] * normals


class BlockMatrix(NamedTuple):
    """
    A sparse matrix of `3 × 3` blocks (operators on fields of 3-vectors
    at the vertices), with one block per pair of vertices that share a
    triangle (and per vertex), sorted by row then column.
    """

    rows: torch.Tensor
    """`(B,)` vertex of the row of each block."""

    cols: torch.Tensor
    """`(B,)` vertex of its column."""

    blocks: torch.Tensor
    """`(B, 3, 3)` the blocks."""

    nb_vertices: int

    def diagonal(self) -> torch.Tensor:
        """`(V, 3, 3)` diagonal blocks."""
        out = self.blocks.new_zeros(self.nb_vertices, 3, 3)
        own = self.rows == self.cols
        return out.index_add_(0, self.rows[own], self.blocks[own])

    def to_sparse(self, layout: str = "csr") -> torch.Tensor:
        """
        The `(3V, 3V)` matrix (entry `(3a + i, 3b + j)` is component `(i,
        j)` of block `(a, b)`), to apply with `matrix @ v.reshape(-1, 1)`.

        Parameters
        ----------
        layout : {'csr', 'coo'}
            CSR (fast products on the CPU; COO with versions of torch
            that do not have CSR tensors) or COO.

        Returns
        -------
        matrix : (3V, 3V) sparse tensor
        """
        if layout not in ("csr", "coo"):
            raise ValueError(f"Unknown layout {layout!r} (csr or coo)")
        k = torch.arange(3, device=self.rows.device)
        rows = (3 * self.rows[:, None, None] + k[:, None]).expand(-1, 3, 3)
        cols = (3 * self.cols[:, None, None] + k[None, :]).expand(-1, 3, 3)
        size = 3 * self.nb_vertices
        with warnings.catch_warnings():  # "invariant checks", "beta"
            warnings.simplefilter("ignore", UserWarning)
            matrix = torch.sparse_coo_tensor(
                torch.stack([rows.reshape(-1), cols.reshape(-1)]),
                self.blocks.reshape(-1),
                (size, size),
            ).coalesce()
            if layout == "coo" or not hasattr(matrix, "to_sparse_csr"):
                return matrix
            return matrix.to_sparse_csr()


class FlowRegulariser:
    """
    Quadratic regulariser of tangent vector fields on a surface (see the
    [module][fiery.surf.functional.regularisers]).

    Parameters
    ----------
    coords : (V, 3) tensor
        The surface (e.g. a sphere).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    absolute : float
        Weight of `|v|²`.
    membrane : float
        Weight of `|∇v|²`.
    bending : float
        Weight of `|Δv|²`.
    lame : (float, float)
        `(μ, λ)`: weights of `2 |ε(v)|²` (shears) and `(div v)²`.
    """

    def __init__(
        self,
        coords: torch.Tensor,
        topology: TopologyLike,
        absolute: float = 0.0,
        membrane: float = 0.0,
        bending: float = 0.0,
        lame: Sequence[float] = (0.0, 0.0),
    ) -> None:
        self.topology = as_topology(topology, len(coords))
        self.coords = coords
        self.absolute = float(absolute)
        self.membrane = float(membrane)
        self.bending = float(bending)
        self.mu, self.lam = (float(x) for x in lame)
        self.normals = vertex_normals(coords, self.topology)
        self.mass = vertex_areas(coords, self.topology)
        self.faces = self.topology.faces.to(coords.device)
        # gradients of the hat functions (F, 3 corners, 3), face areas
        # and the projections on the planes of the triangles
        self.basis = _basis_gradients(coords, self.topology)
        self.area = face_areas(coords, self.topology)
        n = face_normals(coords, self.topology, normalize=True)
        eye = torch.eye(3, dtype=coords.dtype, device=coords.device)
        self.face_normal = n
        self.projector = eye - n[:, :, None] * n[:, None, :]

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(absolute={self.absolute}, "
            f"membrane={self.membrane}, bending={self.bending}, "
            f"lame=({self.mu}, {self.lam}))"
        )

    def project(self, field: torch.Tensor) -> torch.Tensor:
        """Tangent part of a `(V, 3)` field."""
        return project_tangent(field, self.normals.to(field))

    def _first_order(
        self, v: torch.Tensor, membrane: float, mu: float, lam: float
    ) -> torch.Tensor:
        """Gradient of `½ ∫ λ1 |∇v|² + 2μ |ε|² + λ (div v)²` (`(V, 3)`).

        On each triangle, `G = Σ_c v_c ⊗ ∇φ_c` is the ambient derivative
        of the field; its covariant part is `K = P G` (`G P = G`: the
        `∇φ_c` lie in the plane of the triangle). The stress
        `T = λ1 K + μ (K + Kᵀ) + λ tr(K) P` is tangent on both sides
        (`P T P = T`), and the gradient at corner `c` is `area T ∇φ_c`.
        Everything is elementwise (no batched 3 × 3 products, which are
        slow).
        """
        corners = v[self.faces]  # (F, 3 corners, 3 components)
        basis = self.basis.to(v)
        normal = self.face_normal.to(v)
        g = (corners[..., :, None] * basis[..., None, :]).sum(1)  # (F, 3, 3)
        k = g - normal[:, :, None] * (normal[:, :, None] * g).sum(
            1, keepdim=True
        )
        stress = membrane * k
        if mu:
            stress = stress + mu * (k + k.transpose(-1, -2))
        if lam:
            trace = (corners * basis).sum((-1, -2))
            proj = self.projector.to(v)
            stress = stress + lam * trace[:, None, None] * proj
        stress = stress * self.area.to(v)[:, None, None]
        per_corner = (stress[:, None, :, :] * basis[:, :, None, :]).sum(-1)
        out = torch.zeros_like(v)
        for c in range(3):
            out.index_add_(0, self.faces[:, c], per_corner[:, c])
        return out

    def __call__(self, field: torch.Tensor) -> torch.Tensor:
        """
        Apply the operator: `L v` (the gradient of the energy).

        Parameters
        ----------
        field : (V, 3) tensor
            Projected on the tangent planes first.

        Returns
        -------
        out : (V, 3) tensor
            Tangent.
        """
        v = self.project(field)
        out = (self.absolute * self.mass.to(v))[:, None] * v
        if self.membrane or self.mu or self.lam:
            out = out + self._first_order(v, self.membrane, self.mu, self.lam)
        if self.bending:
            laplacian = self.project(self._first_order(v, 1.0, 0.0, 0.0))
            laplacian = laplacian / self.mass.to(v)[:, None]
            out = out + self.bending * self._first_order(
                laplacian, 1.0, 0.0, 0.0
            )
        return self.project(out)

    def energy(self, field: torch.Tensor) -> torch.Tensor:
        """
        `E(v) = ½ vᵀ L v`.

        Parameters
        ----------
        field : (V, 3) tensor

        Returns
        -------
        energy : () tensor
        """
        v = self.project(field)
        return 0.5 * (v * self(v)).sum()

    def blocks(self, normals: torch.Tensor | None = None) -> BlockMatrix:
        """
        The operator as a sparse matrix of `3 × 3` blocks, without its
        bending term (which is `L1 M⁻¹ L1`, a product of such matrices:
        see the [module][fiery.surf.functional.regularisers]), for fast
        repeated products and for solvers (exact diagonal blocks).

        On each triangle, with `g_c` the gradient of the hat function of
        corner `c`, `P` the projection on its plane and `A` its area,
        the block that couples corners `c` and `d` is

        `A [(λ1 + μ) (g_c · g_d) P + μ g_d g_cᵀ + λ g_c g_dᵀ]`

        and the absolute term adds `λ0 m_a I` to the diagonal (lumped
        mass). Each block `(a, b)` is then projected on the tangent
        planes: `P_a B P_b`, so that the matrix maps fields to tangent
        fields and ignores normal components, as the operator does.

        Parameters
        ----------
        normals : (V, 3) tensor, optional
            Unit normals of the tangent planes (default: the vertex
            normals of the surface; on a sphere, its points can be given
            instead).

        Returns
        -------
        matrix : BlockMatrix
        """
        n = self.normals if normals is None else normals
        nv = len(self.coords)
        g = self.basis  # (F, 3 corners, 3)
        area = self.area[:, None, None, None, None]
        dots = (g[:, :, None, :] * g[:, None, :, :]).sum(-1)  # (F, c, d)
        proj = self.projector[:, None, None]  # (F, 1, 1, 3, 3)
        outer = g[:, :, None, :, None] * g[:, None, :, None, :]  # g_c g_dᵀ
        block = (self.membrane + self.mu) * dots[..., None, None] * proj
        if self.mu:
            block = block + self.mu * outer.transpose(-1, -2)
        if self.lam:
            block = block + self.lam * outer
        block = block * area  # (F, c, d, 3, 3)
        faces = self.faces
        rows = faces[:, :, None].expand(-1, 3, 3).reshape(-1)
        cols = faces[:, None, :].expand(-1, 3, 3).reshape(-1)
        block = block.reshape(-1, 3, 3)
        # the diagonal (absolute term), then sum the blocks of each pair
        own = torch.arange(nv, device=faces.device)
        eye = torch.eye(3, dtype=block.dtype, device=block.device)
        mass = (self.absolute * self.mass)[:, None, None] * eye
        rows = torch.cat([rows, own])
        cols = torch.cat([cols, own])
        block = torch.cat([block, mass])
        keys, inverse = torch.unique(rows * nv + cols, return_inverse=True)
        summed = block.new_zeros(len(keys), 3, 3)
        summed.index_add_(0, inverse, block)
        rows, cols = floor_divide(keys, nv), keys % nv
        eye = torch.eye(3, dtype=n.dtype, device=n.device)
        tangent = eye - n[:, :, None] * n[:, None, :]
        summed = tangent[rows] @ summed @ tangent[cols]
        return BlockMatrix(rows, cols, summed, nv)

    def block_diagonal(self) -> torch.Tensor:
        """
        The `3 × 3` diagonal block of the operator at each vertex (exact
        for all terms but bending, approximated by the diagonal of the
        scalar bending operator), restricted to the tangent plane: for
        block-Jacobi smoothing, which suits the coupled components of
        tangent fields better than the diagonal.

        On each triangle, a field `u` at corner `c` has `K = P u ∇φ_cᵀ`,
        so that the block is
        `area [(λ1 + μ) |∇φ_c|² P + (μ + λ) ∇φ_c ∇φ_cᵀ]`.

        Returns
        -------
        blocks : (V, 3, 3) tensor
            Zero along the normal.
        """
        nv = len(self.coords)
        dtype, device = self.coords.dtype, self.coords.device
        squared = (self.basis**2).sum(-1)  # (F, 3 corners)
        outer = self.basis[..., :, None] * self.basis[..., None, :]
        area = self.area[:, None, None, None]
        proj = self.projector[:, None]
        membrane = area * squared[..., None, None] * proj  # (F, 3, 3, 3)
        blocks = (self.membrane + self.mu) * membrane
        blocks = blocks + (self.mu + self.lam) * area * outer
        out = torch.zeros(nv, 3, 3, dtype=dtype, device=device)
        for c in range(3):
            out.index_add_(0, self.faces[:, c], blocks[:, c])
        n = self.normals
        eye = torch.eye(3, dtype=dtype, device=device)
        tangent = eye - n[:, :, None] * n[:, None, :]
        extra = self.absolute * self.mass
        if self.bending:
            extra = extra + self.bending * self._bending_diagonal()
        out = out + extra[:, None, None] * tangent
        return tangent @ out @ tangent

    def diagonal(self) -> torch.Tensor:
        """
        Diagonal of the operator for each vertex and component (exact
        for all terms but bending, approximated by the diagonal of the
        scalar bending operator), for Jacobi smoothing and
        preconditioning.

        Returns
        -------
        diagonal : (V, 3) tensor
        """
        nv = len(self.coords)
        n = self.normals
        # |P_f e_i|² and the components of ∇φ_c, per triangle and corner
        tangent = torch.diagonal(self.projector, dim1=-2, dim2=-1)  # (F, 3)
        squared = (self.basis**2).sum(-1)  # (F, 3 corners)
        components = self.basis**2  # (F, 3 corners, 3)
        area = self.area[:, None, None]
        first = (tangent[:, None, :] * squared[..., None]) * area
        membrane = torch.zeros(nv, 3, dtype=n.dtype, device=n.device)
        rest = torch.zeros_like(membrane)
        elastic = (
            self.mu * (tangent[:, None, :] * squared[..., None] + components)
            + self.lam * components
        ) * area
        for c in range(3):
            membrane.index_add_(0, self.faces[:, c], first[:, c])
            rest.index_add_(0, self.faces[:, c], elastic[:, c])
        mass = self.mass[:, None]
        out = self.absolute * mass + self.membrane * membrane + rest
        if self.bending:
            out = out + self.bending * self._bending_diagonal()[:, None]
        return out

    def _bending_diagonal(self) -> torch.Tensor:
        """Diagonal of `S M⁻¹ S` for the scalar cotangent Laplacian `S`:
        `S_ii² / m_i + Σ_j S_ij² / m_j` (the bending operator acts on
        each tangent direction about as on a scalar field)."""
        from ..topology import pad_with_self
        from .operators import stiffness

        stiff = stiffness(self.coords, self.topology)
        neighbors = pad_with_self(self.topology.neighbors, len(self.coords))
        weights = stiff.weights.to(self.coords)
        own = stiff.diagonal**2 / self.mass
        return own + (weights**2 / self.mass[neighbors]).sum(-1)
