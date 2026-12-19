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

from typing import Sequence

import torch

from .._linalg import dot
from ..topology import TopologyLike, as_topology
from .differential import _basis_gradients
from .geometry import face_areas, face_normals, vertex_areas, vertex_normals

__all__ = ["FlowRegulariser", "project_tangent"]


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
