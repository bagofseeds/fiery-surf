"""
Finite-element operators on triangle meshes: the stiffness (cotangent
Laplacian) and mass matrices of linear elements (Reuter et al., 2009).

Both are sparse and symmetric, with the sparsity of the mesh's edges,
and are returned as a [`VertexOperator`][]: a diagonal and one weight
per edge, in the neighbour table of a
[`Topology`][fiery.surf.topology.Topology]. Applying it is
a CSR matrix product on the CPU (where torch has them) and a gather
per neighbour slot elsewhere (CUDA, MPS), so that it runs on every device;
[`VertexOperator.to_sparse`][] gives the matrix itself.

With the stiffness matrix `S` and the mass matrix `M`, the
Laplace-Beltrami operator is `-M⁻¹ S`, and `S x / (2 a)` (with `x` the
vertex coordinates and `a` the mixed vertex areas) is the
mean-curvature normal `H n`.

References
----------
1. Reuter M, Biasotti S, Giorgi D, Patanè G, Spagnuolo M. "Discrete
   Laplace-Beltrami Operators for Shape Analysis and Segmentation."
   *Computers & Graphics* 33(3) (2009), 381–390.
2. Meyer M, Desbrun M, Schröder P, Barr AH. "Discrete
   Differential-Geometry Operators for Triangulated 2-Manifolds."
   *Visualization and Mathematics III* (2003), 35–57.
"""

from __future__ import annotations

import dataclasses
import math
import warnings

import torch

from .._compat import maximum
from ..topology import Topology, as_topology, pad_with_self
from .geometry import (
    TopologyLike,
    _corner_dots,
    _triangle_shape,
    as_faces,
    face_areas,
)

__all__ = [
    "VertexOperator",
    "cotangents",
    "mass",
    "nested_dissection",
    "stiffness",
]


@dataclasses.dataclass
class VertexOperator:
    """
    A symmetric sparse matrix with the sparsity of a mesh:
    `(A x)[i] = diagonal[i] x[i] + sum_k weights[i, k] x[neighbors[i, k]]`.

    On the CPU, the CSR matrix of the weights is kept after the first
    product: do not modify the weights in place after that.
    """

    diagonal: torch.Tensor
    """`(..., V)` diagonal (leading dimensions: a batch of matrices with
    the same sparsity, e.g. of several meshes with the same faces)."""

    weights: torch.Tensor | None = None
    """`(..., V, K)` off-diagonal entries, aligned with
    `topology.neighbors` (`None`: a diagonal matrix)."""

    topology: Topology | None = None
    """Connectivity of the mesh (needed with `weights`)."""

    _csr: torch.Tensor | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Matrix-vector product.

        Parameters
        ----------
        x : (..., V, C) tensor

        Returns
        -------
        y : (..., V, C) tensor
        """
        diagonal = self.diagonal[..., None].to(x)
        if self.weights is None:
            return x * diagonal
        if self.topology.uses_csr(x, self.weights):
            if self._csr is None or self._csr.dtype != x.dtype:
                self._csr = self.topology.csr_matrix(self.weights, x.dtype)
            out = self.topology.csr_sum(self._csr, x)
        else:
            out = self.topology.neighbor_sum(x, self.weights)
        return out.addcmul_(x, diagonal)

    def __matmul__(self, x: torch.Tensor) -> torch.Tensor:
        """`A @ x`, for a vector `(V,)` or the columns of `(..., V, C)`."""
        return self(x[:, None])[:, 0] if x.dim() == 1 else self(x)

    def to_sparse(self) -> torch.Tensor:
        """
        The matrix, as a sparse COO tensor.

        Returns
        -------
        matrix : (V, V) sparse tensor
        """
        if self.diagonal.dim() != 1:
            raise ValueError("Only a single matrix can be made sparse")
        nv = len(self.diagonal)
        device = self.diagonal.device
        if self.weights is None:
            used, size = None, nv
        else:
            neighbors = self.topology.neighbors.to(device)
            used = neighbors < nv
            size = nv + int(used.sum())
        # diagonal, then the edges
        indices = torch.empty(2, size, dtype=torch.int64, device=device)
        values = self.diagonal.new_empty(size)
        torch.arange(nv, out=indices[0, :nv])
        indices[1, :nv] = indices[0, :nv]
        values[:nv] = self.diagonal
        if used is not None:
            rows = torch.arange(nv, device=device)[:, None]
            indices[0, nv:] = rows.expand_as(neighbors)[used]
            indices[1, nv:] = neighbors[used]
            values[nv:] = self.weights[used]
        with warnings.catch_warnings():  # "invariant checks disabled"
            warnings.simplefilter("ignore", UserWarning)
            matrix = torch.sparse_coo_tensor(indices, values, (nv, nv))
        return matrix.coalesce()


def cotangents(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Cotangent of the angle of each triangle at each of its corners.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    cot : (..., F, 3) tensor
        Cotangent at `faces[:, k]`, for `k = 0, 1, 2`. Degenerate
        triangles count as having an area of at least `1e-4` times the
        mean area (as in LaPy).
    """
    # cot = (e1 · e2) / |e1 x e2|, with |e1 x e2| twice the area
    sqlen, twice_area = _triangle_shape(coords, topology)
    floor = 1e-4 * twice_area.mean(-1, keepdim=True)
    twice_area = maximum(twice_area, floor)
    return _corner_dots(sqlen).div_(twice_area[..., None])


def _edge_weights(values: torch.Tensor, topology: Topology) -> torch.Tensor:
    """Accumulate one value per corner of each triangle `(..., F, 3)`
    onto the edge opposite to that corner, in both directions: a
    `(..., V, K)` table aligned with `topology.neighbors`."""
    device = topology.neighbors.device
    faces = topology.faces.to(device)
    batch = values.shape[:-2]
    values = values.to(device).reshape(batch + (-1,))
    # the edge opposite to corner k joins corners k + 1 and k + 2
    ends = faces[:, [1, 2, 0]].reshape(-1)
    starts = faces[:, [2, 0, 1]].reshape(-1)
    out = values.new_zeros(batch + (topology.neighbors.numel(),))
    out.index_add_(-1, topology.slots(ends, starts), values)
    out.index_add_(-1, topology.slots(starts, ends), values)
    return out.reshape(batch + tuple(topology.neighbors.shape))


def stiffness(
    coords: torch.Tensor,
    topology: TopologyLike,
    delaunay: bool = False,
) -> VertexOperator:
    """
    Stiffness matrix of linear finite elements (the cotangent Laplacian).

    `S[i, j] = -(cot α_ij + cot β_ij) / 2` for each edge `(i, j)`, where
    `α_ij` and `β_ij` are the angles opposite to the edge, and
    `S[i, i] = -sum_j S[i, j]`: symmetric, positive semi-definite, with
    the constant vectors as null space (for a connected mesh).

    With `delaunay`, the matrix is built on the intrinsic Delaunay
    triangulation of the mesh (see
    [`intrinsic`][fiery.surf.functional.intrinsic]): same surface, no
    negative weights (which can fold the maps that the matrix defines),
    and the sparsity of that triangulation (`operator.topology`).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    delaunay : bool
        Use the intrinsic Delaunay triangulation (a single mesh only).

    Returns
    -------
    stiffness : VertexOperator
    """
    if delaunay:
        from .intrinsic import intrinsic_stiffness

        if coords.dim() != 2:
            raise ValueError("Intrinsic Delaunay needs a single mesh")
        return intrinsic_stiffness(coords, topology)
    topology = as_topology(topology, coords.shape[-2])
    half_cot = cotangents(coords, topology).mul_(-0.5)
    weights = _edge_weights(half_cot, topology).to(coords.device)
    return VertexOperator(weights.sum(-1).neg_(), weights, topology)


def mass(
    coords: torch.Tensor,
    topology: TopologyLike,
    lumped: bool = False,
) -> VertexOperator:
    """
    Mass matrix of linear finite elements.

    `M[i, j]` is the sum of `area / 12` over the triangles that contain
    the edge `(i, j)`, and `M[i, i]` the sum of `area / 6` over the
    triangles that contain the vertex. Lumped, it is diagonal, with the
    sums of its rows (a third of the area of the triangles that contain
    each vertex).

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    lumped : bool
        Return the diagonal (lumped) mass matrix.

    Returns
    -------
    mass : VertexOperator
    """
    area = face_areas(coords, topology)
    if lumped:
        return _lumped_mass(area, topology, coords.shape[-2])
    return _consistent_mass(area, as_topology(topology, coords.shape[-2]))


def _lumped_mass(
    area: torch.Tensor, topology: TopologyLike, nb_vertices: int
) -> VertexOperator:
    """Diagonal mass matrix: a third of each triangle to its vertices."""
    diagonal = area.new_zeros(area.shape[:-1] + (nb_vertices,))
    third = area / 3
    for k in range(3):
        diagonal.index_add_(-1, as_faces(topology)[:, k], third)
    return VertexOperator(diagonal)


def _consistent_mass(area: torch.Tensor, topology: Topology) -> VertexOperator:
    """Full mass matrix: `area / 6` on the diagonal, `area / 12` on each
    edge of each triangle."""
    diagonal = area.new_zeros(area.shape[:-1] + (topology.nb_vertices,))
    sixth = area / 6
    for k in range(3):
        diagonal.index_add_(-1, topology.faces[:, k], sixth)
    # each edge is opposite to one corner of the triangle
    twelfth = (sixth / 2)[..., None].expand(*sixth.shape, 3)
    weights = _edge_weights(twelfth, topology).to(area.device)
    return VertexOperator(diagonal, weights, topology)


def nested_dissection(
    coords: torch.Tensor, topology: TopologyLike, leaf: int = 64
) -> torch.Tensor:
    """
    Order of elimination of the vertices of a mesh that keeps the factors
    of its [`VertexOperator`][]s sparse (George, 1973).

    The mesh is cut in two halves by a plane, recursively; the vertices
    along each cut come after those of both halves, which are then
    independent of each other. Cuts of a surface are short, however regular
    its mesh is; general-purpose orderings can fail on regular meshes.

    Parameters
    ----------
    coords : (V, 3) tensor
        Vertices (the smoother the surface, the shorter the cuts).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    leaf : int
        Stop cutting once pieces have about this many vertices.

    Returns
    -------
    order : (V,) int64 CPU tensor

    References
    ----------
    1. George A. "Nested Dissection of a Regular Finite Element Mesh."
       *SIAM Journal on Numerical Analysis* 10(2) (1973), 345–363.
    """
    coords, nv = coords.detach().cpu(), len(coords)
    topology = as_topology(topology, nv)
    neighbors = pad_with_self(topology.neighbors.cpu(), nv)
    index = torch.arange(nv)
    # base-3 digits, one per level: 0 and 1 for the halves, 2 for the cut
    key = torch.zeros(nv, dtype=torch.int64)
    free = torch.ones(nv, dtype=torch.bool)
    for level in range(math.ceil(math.log2(max(nv / leaf, 1)))):
        # split each piece at the median of one coordinate
        _, piece, size = key.unique(return_inverse=True, return_counts=True)
        rank, position = torch.empty_like(key), torch.empty_like(key)
        rank[coords[:, level % 3].argsort()] = index
        position[(piece * nv + rank).argsort()] = index
        position -= (size.cumsum(0) - size)[piece]
        upper = 2 * position >= size[piece]
        # cut: lower vertices with a neighbour in the upper half
        facing = upper[neighbors] & free[neighbors]
        facing &= piece[neighbors] == piece[:, None]
        cut = free & ~upper & facing.any(1)
        key.mul_(3).add_(upper.long() * free).add_(cut.long(), alpha=2)
        free &= ~cut
    return key.argsort()
