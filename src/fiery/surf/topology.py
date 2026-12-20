"""
Mesh connectivity: topologies, and maps between resolutions.

- [`Topology`][]: faces of a triangle mesh, its edges, the 1-ring
  neighbourhood of each vertex (weighted sums, means and smoothing over
  neighbours), larger neighbourhoods (k-rings), and its topological
  invariants (boundary, connected components, Euler characteristic,
  genus);
- [`MeshMap`][]: links a coarse topology to a finer one: pooling
  (fine → coarse), unpooling (coarse → fine) and interpolation of
  vertex values (e.g. coordinates) onto the fine vertices;
- [`MeshPyramid`][]: topologies of increasing resolution and the maps
  between them (coarse-to-fine methods);
- [`subdivide`][]: split each triangle in four (edge midpoints), with
  the corresponding map;
- [`mesh_edges`][] and [`neighbor_table`][]: the edges and 1-ring table
  that a `Topology` holds, for code that needs only them.

`Topology` and `MeshMap` are `nn.Module`s, so that a network that holds
them moves their index tables with its own `.to(device)`. The tables
are plain attributes, not buffers: they are not part of the network's
`state_dict`. Called directly, `.to()`, `.cuda()` and `.cpu()` behave
like those of tensors: they return a new object (or `self`, if nothing
changes) and leave the original where it was, so that a topology shared
by several meshes is never moved under their feet.

Index tables are built on the device of the faces, except on MPS, which
sorts and deduplicates large int64 values wrongly: there, they are built
on the CPU and moved to MPS.

Neighbourhoods are stored as padded `(V, K)` index tables, so that every
reduction is a few `index_select` calls (no `scatter_reduce`, which
needs torch ≥ 1.12 and is slow on some backends). On the CPU, 1-ring
sums use a sparse (CSR) matrix instead, when torch has CSR products.
"""

from __future__ import annotations

import copy
import warnings
from typing import Callable, Union

import torch
from torch import nn

from ._compat import (
    HAS,
    floor_divide,
    maximum,
    minimum,
    movedim,
    searchsorted,
)

__all__ = [
    "MeshMap",
    "MeshPyramid",
    "Topology",
    "TopologyLike",
    "as_faces",
    "as_topology",
    "gather_rows",
    "mesh_edges",
    "neighbor_table",
    "pad_with_self",
    "padded_table",
    "subdivide",
]


TopologyLike = Union["Topology", torch.Tensor]
"""The mesh that a function works on: a [`Topology`][], or its faces, a
`(F, 3)` integer tensor."""


def as_faces(topology: TopologyLike) -> torch.Tensor:
    """
    Faces of a mesh given as a topology or as its faces.

    Parameters
    ----------
    topology : Topology or (F, 3) integer tensor

    Returns
    -------
    faces : (F, 3) integer tensor
    """
    return topology if torch.is_tensor(topology) else topology.faces


def gather_rows(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    Rows of `x` along its vertex dimension (`-2`).

    Parameters
    ----------
    x : (..., V, C) tensor
    index : (N,) integer tensor

    Returns
    -------
    rows : (..., N, C) tensor
    """
    return x.index_select(-2, index)


# dtypes of the CPU sparse-matrix product
_SPARSE_DTYPES = (torch.float32, torch.float64)


def _as_index(x: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(x).to(torch.int64)


def _index_device(device: torch.device) -> torch.device:
    """
    Device on which to build index tables for tensors on `device`.

    MPS sorts and deduplicates large int64 values wrongly (torch 2.6:
    `sort` from about 2³¹, `unique` further up), and the keys of vertex
    pairs, `i V + j`, exceed 2³¹ from 46k vertices. Index tables of MPS
    tensors are therefore built on the CPU.
    """
    return torch.device("cpu") if device.type == "mps" else device


def padded_table(
    rows: torch.Tensor,
    cols: torch.Tensor,
    nb_rows: int,
    fill: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pack `(row, col)` pairs into a `(nb_rows, K)` table of columns.

    Parameters
    ----------
    rows, cols : (N,) integer tensors
        Pairs (without duplicates).
    nb_rows : int
    fill : int, optional
        Value of the unused entries. Default: the first column of the
        row (so that a max or min over the row is unchanged), or 0 for
        empty rows.

    Returns
    -------
    table : (nb_rows, K) int64 tensor
        Columns of each row, in increasing order. `K` is the largest
        number of pairs in a row.
    counts : (nb_rows,) int64 tensor
        Number of pairs in each row.
    """
    device = torch.as_tensor(rows).device
    work = _index_device(device)
    rows, cols = _as_index(rows).to(work), _as_index(cols).to(work)
    counts = torch.bincount(rows, minlength=nb_rows)
    width = int(counts.max()) if len(counts) else 0
    ncols = int(cols.max()) + 1 if len(cols) else 1
    order = torch.argsort(rows * ncols + cols)
    rows, cols = rows[order], cols[order]
    starts = torch.cumsum(counts, 0).sub_(counts)
    position = torch.arange(len(rows), device=rows.device).sub_(starts[rows])
    table = rows.new_full([nb_rows, width], 0 if fill is None else fill)
    table[rows, position] = cols
    if fill is None:
        unused = torch.arange(width, device=rows.device) >= counts[:, None]
        table = torch.where(unused, table[:, :1], table)
    return table.to(device), counts.to(device)


def mesh_edges(
    faces: torch.Tensor, nb_vertices: int | None = None
) -> torch.Tensor:
    """
    Unique edges of a triangle mesh.

    Parameters
    ----------
    faces : (F, 3) integer tensor
    nb_vertices : int, optional
        Number of vertices (default: largest index + 1).

    Returns
    -------
    edges : (E, 2) int64 tensor
        `(i, j)` with `i < j`, sorted lexicographically, on the device of
        `faces`.
    """
    faces = _as_index(faces)
    device = faces.device
    faces = faces.to(_index_device(device))
    if nb_vertices is None:
        nb_vertices = int(faces.max()) + 1 if len(faces) else 1
    nv = max(int(nb_vertices), 1)
    first = minimum(faces, faces.roll(-1, 1)).reshape(-1)
    second = maximum(faces, faces.roll(-1, 1)).reshape(-1)
    # unique scalar keys: much faster than `unique(dim=0)`
    keys = torch.unique(first.mul_(nv).add_(second))
    edges = torch.stack([floor_divide(keys, nv), keys % nv], -1)
    return edges.to(device)


def neighbor_table(
    faces: torch.Tensor, nb_vertices: int | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    1-ring neighbours of each vertex of a triangle mesh.

    Parameters
    ----------
    faces : (F, 3) integer tensor
    nb_vertices : int, optional
        Number of vertices (default: largest index + 1).

    Returns
    -------
    neighbors : (V, K) int64 tensor
        Neighbours of each vertex in increasing order, padded with `V`,
        on the device of `faces`.
    degree : (V,) int64 tensor
        Number of neighbours of each vertex.
    """
    faces = _as_index(faces)
    device = faces.device
    faces = faces.to(_index_device(device))
    if nb_vertices is None:
        nb_vertices = int(faces.max()) + 1 if len(faces) else 0
    edges = mesh_edges(faces, nb_vertices)
    rows = torch.cat([edges[:, 0], edges[:, 1]])
    cols = torch.cat([edges[:, 1], edges[:, 0]])
    del edges
    table, counts = padded_table(rows, cols, nb_vertices, fill=nb_vertices)
    return table.to(device), counts.to(device)


def pad_with_self(table: torch.Tensor, nb_vertices: int) -> torch.Tensor:
    """
    Replace the padding entries (`>= nb_vertices`) of a neighbour table
    by the vertex of their row, so that the offsets `x[j] - x[i]` of
    padding entries are zero.

    Parameters
    ----------
    table : (V, K) integer tensor
    nb_vertices : int

    Returns
    -------
    table : (V, K) int64 tensor
    """
    rows = torch.arange(len(table), device=table.device)[:, None]
    return torch.where(table < nb_vertices, table, rows)


def as_topology(
    topology: TopologyLike, nb_vertices: int | None = None
) -> Topology:
    """
    Make a [`Topology`][] from what the functions of
    [`fiery.surf.functional`][fiery.surf.functional] accept as one.

    Parameters
    ----------
    topology : Topology or (F, 3) integer tensor
        A topology (returned as is), or the faces of a mesh. Functions
        called with faces build their own topology: pass a
        `Topology` to share its neighbour tables between calls.
    nb_vertices : int, optional
        Number of vertices of the mesh (default, for faces: largest
        index + 1).

    Returns
    -------
    topology : Topology

    Raises
    ------
    ValueError
        If a topology does not have `nb_vertices` vertices.
    """
    if not isinstance(topology, Topology):
        return Topology(topology, nb_vertices)
    if nb_vertices is not None and topology.nb_vertices != nb_vertices:
        raise ValueError(
            f"Expected a topology of {nb_vertices} vertices, got "
            f"{topology.nb_vertices}"
        )
    return topology


def _connected_roots(edges: torch.Tensor, nb_vertices: int) -> torch.Tensor:
    """
    Smallest vertex of the connected component of each vertex, for a
    graph given by its edges.

    Each pass links the components at the two ends of each edge (the
    larger root points to the smaller one), then compresses the paths to
    the roots. Every pass strictly lowers the root of a component that
    has an edge to another one, so the loop ends; it takes a few passes
    on meshes (fewer with the scatter-min of torch ≥ 1.12).
    """
    device = edges.device
    work = _index_device(device)
    i, j = _as_index(edges).to(work).unbind(-1)
    parent = torch.arange(nb_vertices, device=work)
    while True:
        # compress: point every vertex to its root
        while True:
            grand = parent[parent]
            if bool((grand == parent).all()):
                break
            parent = grand
        pi, pj = parent[i], parent[j]
        apart = pi != pj
        if not bool(apart.any()):
            return parent.to(device)
        high = maximum(pi[apart], pj[apart])
        low = minimum(pi[apart], pj[apart])
        if HAS["scatter_reduce"]:
            # roots point to the smallest root linked to them
            parent.scatter_reduce_(0, high, low, "amin")
        else:
            # with duplicates, any of them: all are valid links
            parent[high] = minimum(parent[high], low)


#: Number of vertices whose k-ring is built at once.
_RING_BLOCK = 1 << 12


def _unique_rows(
    table: torch.Tensor, rows: torch.Tensor, nb_vertices: int
) -> torch.Tensor:
    """Sort each row of a neighbour table, remove duplicates and the
    vertex of the row, and pad with `nb_vertices` to the widest row."""
    table = table.sort(1).values
    repeated = table[:, 1:] == table[:, :-1]
    table[:, 1:].masked_fill_(repeated, nb_vertices)
    table.masked_fill_(table == rows[:, None], nb_vertices)
    table = table.sort(1).values
    width = int((table < nb_vertices).sum(1).max()) if len(table) else 0
    # a copy, not a view that would keep the whole table alive
    return table[:, :width].clone()


class _TableModule(nn.Module):
    """
    An `nn.Module` whose index tables are plain tensor attributes (named
    in `_TABLES`), not buffers: they follow the `.to(device)` of a
    network that holds the module, but are not part of its `state_dict`
    (and need no `persistent=False`, which is torch ≥ 1.6).

    Called on the module itself, `.to()`, `.cuda()` and `.cpu()` return
    a moved copy (or `self`, if nothing moves), like those of tensors.
    """

    _TABLES: tuple[str, ...] = ()

    def _apply(self, fn: Callable, *args, **kwargs) -> _TableModule:
        # called by `.to()`, `.cuda()`, ... of the module and its parents
        super()._apply(fn, *args, **kwargs)
        for name in self._TABLES:
            value = self.__dict__.get(name)
            if torch.is_tensor(value):
                self.__dict__[name] = fn(value)
        return self

    def _copy(self) -> _TableModule:
        """A shallow copy that shares the tables (until they are moved)
        but not the module's own dictionaries."""
        new = copy.copy(self)
        for key, value in self.__dict__.items():
            if isinstance(value, dict):
                new.__dict__[key] = type(value)(value)
        return new

    def _moved(self, method: Callable, *args, **kwargs) -> _TableModule:
        new = self._copy()
        method(new, *args, **kwargs)
        same = all(
            new.__dict__.get(name) is self.__dict__.get(name)
            for name in self._TABLES
        )
        return self if same else new

    def to(self, *args, **kwargs) -> _TableModule:
        """
        A copy on another device (or `self`, if it is already there).

        Takes the arguments of `torch.Tensor.to`. Unlike
        `nn.Module.to`, the module itself is not moved.
        """
        return self._moved(nn.Module.to, *args, **kwargs)

    def cuda(self, device: int | torch.device | None = None) -> _TableModule:
        """A copy on a CUDA device (or `self`, if it is already there)."""
        return self._moved(nn.Module.cuda, device)

    def cpu(self) -> _TableModule:
        """A copy on the CPU (or `self`, if it is already there)."""
        return self._moved(nn.Module.cpu)


class Topology(_TableModule):
    """
    Connectivity of a triangle mesh.

    Parameters
    ----------
    faces : (F, 3) integer tensor
        Vertex indices of each triangle.
    nb_vertices : int, optional
        Number of vertices (default: largest index + 1).

    Attributes
    ----------
    faces : (F, 3) int64 tensor
    neighbors : (V, K) int64 tensor
        1-ring neighbours of each vertex, padded with `V` (the index of
        the zero row that [`neighbor_sum`][] appends); see
        [`neighbor_table`][].
    degree : (V, 1) tensor
        Number of neighbours of each vertex (float32).
    edges : (E, 2) int64 tensor
        Unique edges `(i, j)`, `i < j`, sorted lexicographically (see
        [`mesh_edges`][]).
    csr_indices : tuple[tensor, tensor, tensor]
        CPU row offsets and columns of the 1-ring as a CSR matrix, and
        the mask of the used entries of `neighbors` (for
        [`neighbor_sum`][] on the CPU).

    edge_counts : (E,) int64 tensor
        Number of triangles that share each edge.
    components : (V,) int64 tensor
        Connected component of each vertex.

    Only `faces` is stored at construction. The other attributes are
    computed on first access and kept (they follow `.to(device)`); set
    one to `None` to free it, and it is computed again when next needed.
    The faces must not be modified in place: the attributes computed
    from them would be wrong.

    The faces should be oriented consistently (counterclockwise seen
    from outside, as FreeSurfer's), for normals to point outwards; see
    [`is_oriented`][].
    """

    _TABLES = (
        "faces",
        "_neighbors",
        "_degree",
        "_edges",
        "_edge_counts",
        "_components",
        "_vertex_faces",
    )
    faces: torch.Tensor

    def __init__(
        self, faces: torch.Tensor, nb_vertices: int | None = None
    ) -> None:
        super().__init__()
        faces = _as_index(faces)
        if faces.dim() != 2 or faces.shape[-1] != 3:
            raise ValueError(
                f"Expected (F, 3) faces, got {tuple(faces.shape)}"
            )
        if nb_vertices is None:
            nb_vertices = int(faces.max()) + 1 if len(faces) else 0
        self.nb_vertices = int(nb_vertices)
        self.faces = faces
        for name in self._TABLES[1:]:
            setattr(self, name, None)
        self._csr_indices: tuple[torch.Tensor, ...] | None = None
        # whether CSR products work, checked once per dtype
        self._csr_works: dict[torch.dtype, bool] = {}

    def extra_repr(self) -> str:
        return f"nb_vertices={self.nb_vertices}, nb_faces={len(self.faces)}"

    @property
    def nb_faces(self) -> int:
        """Number of triangles."""
        return len(self.faces)

    @property
    def neighbors(self) -> torch.Tensor:
        """`(V, K)` 1-ring neighbours, padded with `V` (lazy)."""
        if self._neighbors is None:
            neighbors, degree = neighbor_table(self.faces, self.nb_vertices)
            self._neighbors = neighbors
            if self._degree is None:
                self._degree = degree.to(torch.float32)[:, None]
        return self._neighbors

    @neighbors.setter
    def neighbors(self, value: torch.Tensor | None) -> None:
        self._neighbors = value

    @property
    def degree(self) -> torch.Tensor:
        """`(V, 1)` number of neighbours, float32 (lazy)."""
        if self._degree is None:
            used = self.neighbors < self.nb_vertices
            self._degree = used.sum(1, keepdim=True).to(torch.float32)
        return self._degree

    @degree.setter
    def degree(self, value: torch.Tensor | None) -> None:
        self._degree = value

    @property
    def edges(self) -> torch.Tensor:
        """`(E, 2)` unique edges (lazy)."""
        if self._edges is None:
            self._edges = mesh_edges(self.faces, self.nb_vertices)
        return self._edges

    @edges.setter
    def edges(self, value: torch.Tensor | None) -> None:
        self._edges = value

    @property
    def csr_indices(self) -> tuple[torch.Tensor, ...]:
        """CPU CSR row offsets and columns of the 1-ring, and the mask of
        the used entries of `neighbors` (lazy)."""
        if self._csr_indices is None:
            neighbors = self.neighbors.cpu()
            used = neighbors < self.nb_vertices
            rows = torch.zeros(self.nb_vertices + 1, dtype=torch.int64)
            torch.cumsum(used.sum(1), 0, out=rows[1:])
            self._csr_indices = (rows, neighbors[used], used)
        return self._csr_indices

    @csr_indices.setter
    def csr_indices(self, value: tuple[torch.Tensor, ...] | None) -> None:
        self._csr_indices = value

    @property
    def vertex_faces(self) -> torch.Tensor:
        """`(V, K)` triangles that contain each vertex, in increasing
        order, padded with `F` (lazy)."""
        if self._vertex_faces is None:
            nf = self.nb_faces
            faces = torch.arange(nf, device=self.faces.device)
            rows = self.faces.reshape(-1)
            cols = faces[:, None].expand(nf, 3).reshape(-1)
            table, _ = padded_table(rows, cols, self.nb_vertices, fill=nf)
            self._vertex_faces = table
        return self._vertex_faces

    @vertex_faces.setter
    def vertex_faces(self, value: torch.Tensor | None) -> None:
        self._vertex_faces = value

    # ------------------------------------------------------------------
    # Topological invariants
    # ------------------------------------------------------------------

    @property
    def edge_counts(self) -> torch.Tensor:
        """`(E,)` number of triangles that share each edge (lazy)."""
        if self._edge_counts is None:
            nv = max(self.nb_vertices, 1)
            work = _index_device(self.faces.device)
            faces = self.faces.to(work)
            edges = self.edges.to(work)
            ends = faces.roll(-1, 1)
            keys = minimum(faces, ends) * nv + maximum(faces, ends)
            index = searchsorted(
                edges[:, 0] * nv + edges[:, 1], keys.reshape(-1)
            )
            counts = torch.bincount(index, minlength=len(edges))
            self._edge_counts = counts.to(self.faces.device)
        return self._edge_counts

    @edge_counts.setter
    def edge_counts(self, value: torch.Tensor | None) -> None:
        self._edge_counts = value

    @property
    def nb_edges(self) -> int:
        """Number of (unique) edges."""
        return len(self.edges)

    @property
    def boundary_edges(self) -> torch.Tensor:
        """`(B, 2)` edges that belong to a single triangle."""
        return self.edges[self.edge_counts == 1]

    @property
    def boundary_vertices(self) -> torch.Tensor:
        """`(V,)` boolean mask of the vertices on a boundary."""
        mask = torch.zeros(
            self.nb_vertices, dtype=torch.bool, device=self.faces.device
        )
        mask[self.boundary_edges.reshape(-1)] = True
        return mask

    @property
    def used_vertices(self) -> torch.Tensor:
        """`(V,)` boolean mask of the vertices that belong to a triangle."""
        mask = torch.zeros(
            self.nb_vertices, dtype=torch.bool, device=self.faces.device
        )
        mask[self.faces.reshape(-1)] = True
        return mask

    @property
    def is_closed(self) -> bool:
        """Whether every edge is shared by exactly two triangles (no
        boundary, and no edge shared by more than two triangles)."""
        return bool((self.edge_counts == 2).all())

    @property
    def is_edge_manifold(self) -> bool:
        """Whether no edge is shared by more than two triangles."""
        return bool((self.edge_counts <= 2).all())

    @property
    def is_oriented(self) -> bool:
        """
        Whether the triangles are oriented consistently: two triangles
        that share an edge run along it in opposite directions (each
        directed edge `(i, j)` belongs to at most one triangle).
        """
        nv = max(self.nb_vertices, 1)
        faces = self.faces.to(_index_device(self.faces.device))
        keys = (faces * nv + faces.roll(-1, 1)).reshape(-1)
        return len(torch.unique(keys)) == len(keys)

    @property
    def components(self) -> torch.Tensor:
        """`(V,)` connected component of each vertex, numbered from 0 in
        the order of their smallest vertex (lazy). Vertices that belong
        to no triangle are components of their own."""
        if self._components is None:
            roots = _connected_roots(self.edges, self.nb_vertices)
            labels = torch.unique(roots, return_inverse=True)[1]
            self._components = labels.to(self.faces.device)
        return self._components

    @components.setter
    def components(self, value: torch.Tensor | None) -> None:
        self._components = value

    @property
    def nb_components(self) -> int:
        """Number of connected components (of the vertices that belong to
        a triangle)."""
        used = self.used_vertices
        if not bool(used.any()):
            return 0
        return len(torch.unique(self.components[used]))

    @property
    def nb_boundaries(self) -> int:
        """Number of boundary loops (connected components of the
        boundary edges)."""
        boundary = self.boundary_edges
        if len(boundary) == 0:
            return 0
        roots = _connected_roots(boundary, self.nb_vertices)
        return len(torch.unique(roots[boundary.reshape(-1)]))

    @property
    def boundary_loops(self) -> list[torch.Tensor]:
        """
        Boundary loops, as lists of vertices in the order of the
        triangles' orientation (the surface is on the left when walking
        along them, seen from outside), longest first. A vertex where
        several boundaries meet (not a manifold) ends the loop that
        reaches it first.

        Returns
        -------
        loops : list[(N_i,) int64 tensor]
        """
        nv = max(self.nb_vertices, 1)
        faces = self.faces.cpu()
        start = faces.reshape(-1)
        end = faces.roll(-1, 1).reshape(-1)
        keys = minimum(start, end) * nv + maximum(start, end)
        counts = self.edge_counts.cpu()
        edges = self.edges.cpu()
        index = searchsorted(edges[:, 0] * nv + edges[:, 1], keys)
        on_boundary = counts[index] == 1
        successor = dict(
            zip(start[on_boundary].tolist(), end[on_boundary].tolist())
        )
        loops, seen = [], set()
        for first in sorted(successor):
            if first in seen:
                continue
            loop, vertex = [], first
            while vertex not in seen and vertex in successor:
                seen.add(vertex)
                loop.append(vertex)
                vertex = successor[vertex]
            loops.append(torch.tensor(loop, dtype=torch.int64))
        loops.sort(key=len, reverse=True)
        return [loop.to(self.faces.device) for loop in loops]

    @property
    def euler_characteristic(self) -> int:
        """`V - E + F`, with `V` the number of vertices that belong to a
        triangle (2 for a sphere, 0 for a torus)."""
        nv = int(self.used_vertices.sum())
        return nv - self.nb_edges + self.nb_faces

    @property
    def genus(self) -> int:
        """
        Total genus (number of handles) of the surface, assumed
        orientable: `(2 C - χ - B) / 2`, with `C` its number of
        connected components, `χ` its Euler characteristic and `B` its
        number of boundary loops. 0 for a sphere or a disc, 1 for a
        torus.

        Raises
        ------
        ValueError
            If an edge is shared by more than two triangles.
        """
        if not self.is_edge_manifold:
            raise ValueError("The genus of a non-manifold mesh is undefined")
        twice = (
            2 * self.nb_components
            - self.euler_characteristic
            - self.nb_boundaries
        )
        return twice // 2

    def check_sphere(self) -> None:
        """
        Check that the mesh is a closed surface of genus 0 in one piece
        (a topological sphere), as spherical maps need.

        Raises
        ------
        ValueError
            If it is not.
        """
        if not self.is_closed:
            raise ValueError(
                "Expected a closed mesh (every edge shared by two triangles)"
            )
        if self.nb_components != 1:
            raise ValueError(
                f"Expected a mesh in one piece, got {self.nb_components} "
                "connected components"
            )
        if self.genus != 0:
            raise ValueError(
                f"Expected a mesh of genus 0, got genus {self.genus}"
            )

    def build(self) -> Topology:
        """
        Compute `neighbors` and `degree` now, e.g. before compiling a
        network that uses them.

        Returns
        -------
        self : Topology
        """
        _ = self.neighbors, self.degree  # computed on access
        return self

    def slots(self, rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """
        Position of edges `(i, j)` in the flattened neighbour table.

        `neighbors.reshape(-1)[slots(i, j)] == j`, for values attached to
        edges (e.g. the weights of [`neighbor_sum`][]).

        Parameters
        ----------
        rows, cols : (N,) integer tensors
            Vertices `i` and `j` of existing edges.

        Returns
        -------
        slots : (N,) int64 tensor
            Indices into `neighbors.reshape(-1)`.
        """
        nv = self.nb_vertices
        width = self.neighbors.shape[1]
        neighbors = self.neighbors.to(_index_device(self.neighbors.device))
        # rows are sorted and padded with nv: keys increase along the
        # flattened table
        base = torch.arange(nv, device=neighbors.device) * (nv + 1)
        keys = (neighbors + base[:, None]).reshape(-1)
        query = rows.to(keys) * (nv + 1) + cols.to(keys)
        slots = searchsorted(keys, query)
        if width == 0 or bool(
            (keys[slots.clamp(max=len(keys) - 1)] != query).any()
        ):
            raise ValueError("Some pairs are not edges of the mesh")
        return slots.to(self.neighbors.device)

    def neighbor_sum(
        self, x: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        Sum of the values of the 1-ring neighbours of each vertex.

        Parameters
        ----------
        x : (..., V, C) tensor
        weights : (..., V, K) tensor, optional
            Weight of each neighbour, aligned with `neighbors` (padding
            entries are ignored); leading dimensions broadcast with those
            of `x`. Default: 1.

        Returns
        -------
        sum : (..., V, C) tensor
            `sum[i] = sum_k weights[i, k] * x[neighbors[i, k]]`.
        """
        if self.uses_csr(x, weights):
            return self.csr_sum(self.csr_matrix(weights, x.dtype), x)
        return self._gathered_neighbor_sum(x, weights)

    def uses_csr(
        self, x: torch.Tensor, weights: torch.Tensor | None = None
    ) -> bool:
        """Whether [`neighbor_sum`][] is a product with a CSR matrix for
        these inputs (on the CPU, where torch has such products)."""
        return (
            x.device.type == "cpu"
            and x.dtype in _SPARSE_DTYPES
            and (weights is None or not weights.requires_grad)
            and (weights is None or weights.dim() == 2)
            and self._csr_available(x.dtype)
        )

    def _gathered_neighbor_sum(
        self, x: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        """1-ring sum by one gather per neighbour slot."""
        zero = x.new_zeros(x.shape[:-2] + (1, x.shape[-1]))
        padded = torch.cat([x, zero], -2)
        out = gather_rows(padded, self.neighbors[:, 0])
        if weights is not None:
            weights = weights.to(x)
            out = out * weights[..., :1]
        for k in range(1, self.neighbors.shape[1]):
            rows = gather_rows(padded, self.neighbors[:, k])
            if weights is None:
                out = out.add_(rows)
            else:
                out = out.addcmul_(rows, weights[..., k : k + 1])
        return out

    def csr_sum(self, matrix: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """1-ring sum as a product with a [`csr_matrix`][]: one pass over
        the neighbours instead of `K` gathers."""
        batch = x.shape[:-2]
        flat = movedim(x, -2, 0).reshape(self.nb_vertices, -1)
        out = matrix @ flat
        return movedim(out.reshape(self.nb_vertices, *batch, -1), 0, -2)

    def csr_matrix(
        self, weights: torch.Tensor | None, dtype: torch.dtype
    ) -> torch.Tensor:
        """CPU CSR matrix of the 1-ring with these weights (default 1)."""
        rows, columns, used = self.csr_indices
        if weights is None:
            values = torch.ones(len(columns), dtype=dtype)
        else:
            values = weights.detach().to("cpu", dtype)[used]
        shape = (self.nb_vertices, self.nb_vertices)
        with warnings.catch_warnings():  # "CSR support is in beta"
            warnings.simplefilter("ignore", UserWarning)
            return torch.sparse_csr_tensor(rows, columns, values, shape)

    def _csr_available(self, dtype: torch.dtype) -> bool:
        """Whether this torch has CSR products for `dtype` (checked once,
        with the invariants of the matrix where torch can check them)."""
        if dtype in self._csr_works:
            return self._csr_works[dtype]
        works = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            try:
                matrix = self.csr_matrix(None, dtype)
                try:
                    rows, cols = matrix.crow_indices(), matrix.col_indices()
                    torch.sparse_csr_tensor(
                        rows,
                        cols,
                        matrix.values(),
                        matrix.shape,
                        check_invariants=True,
                    )
                except TypeError:  # torch < 2.0: no invariant checks
                    pass
                matrix @ torch.zeros(self.nb_vertices, 1, dtype=dtype)
            except (AttributeError, RuntimeError, NotImplementedError):
                works = False
        self._csr_works[dtype] = works
        return works

    def neighbor_mean(
        self, x: torch.Tensor, self_loops: bool = False
    ) -> torch.Tensor:
        """
        Mean of the values of the 1-ring neighbours of each vertex.

        Parameters
        ----------
        x : (..., V, C) tensor
        self_loops : bool
            Count each vertex as its own neighbour.

        Returns
        -------
        mean : (..., V, C) tensor
        """
        total = self.neighbor_sum(x)
        degree = self.degree.to(x.dtype)
        if self_loops:
            return (total + x) / (degree + 1)
        return total / degree

    def smooth(
        self, x: torch.Tensor, nb_iter: int = 1, inplace: bool = False
    ) -> torch.Tensor:
        """
        Replace each value by the mean over the vertex and its 1-ring
        neighbours, `nb_iter` times.

        This is FreeSurfer's iterative averaging of curvatures
        (`MRISaverageCurvatures`) and of vertex positions
        (`MRISaverageVertexPositions`, as `mris_smooth -nw` runs it).

        Parameters
        ----------
        x : (..., V, C) tensor
        nb_iter : int
            Number of averages.
        inplace : bool
            Write the result into `x` (not with autograd).

        Returns
        -------
        smoothed : (..., V, C) tensor
        """
        degree = self.degree.to(x.dtype) + 1
        out = x
        for i in range(nb_iter):
            total = self.neighbor_sum(out)
            if inplace or i > 0 and not out.requires_grad:
                out = out.add_(total).div_(degree)
            else:
                out = (out + total) / degree
        return out

    def neighborhood(
        self, order: int = 1, pad_self: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Vertices at most `order` edges away from each vertex (k-ring),
        the vertex itself excluded.

        Parameters
        ----------
        order : int
            Size of the neighbourhood (1: the 1-ring, `neighbors`).
        pad_self : bool
            Pad each row with its own vertex instead of `V` (see
            [`pad_with_self`][]).

        Returns
        -------
        table : (V, K) int64 tensor
            Neighbours of each vertex in increasing order, then padding;
            on the device of the topology.
        counts : (V,) int64 tensor
            Number of neighbours of each vertex.
        """
        if order < 1:
            raise ValueError(f"order must be at least 1, got {order}")
        nv = self.nb_vertices
        if order == 1:
            table, counts = self.neighbors, self.degree[:, 0].long()
        else:
            table, counts = self._k_ring(order)
        if pad_self:
            table = pad_with_self(table, nv)
        return table, counts

    def _k_ring(self, order: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Padded table of the k-ring, built by blocks of vertices so that
        memory does not grow with the size of the mesh."""
        nv = self.nb_vertices
        neighbors = self.neighbors.to(_index_device(self.neighbors.device))
        width = neighbors.shape[1]
        padded = torch.cat([neighbors, neighbors.new_full((1, width), nv)])
        blocks = []
        for start in range(0, nv, _RING_BLOCK):
            rows = torch.arange(
                start, min(start + _RING_BLOCK, nv), device=padded.device
            )
            ring = padded[rows]
            for _ in range(order - 1):
                # the ring and the neighbours of each of its vertices
                extension = padded[ring].reshape(len(rows), -1)
                ring = _unique_rows(torch.cat([ring, extension], 1), rows, nv)
            blocks.append(ring)
        width = max(block.shape[1] for block in blocks)
        table = padded.new_full((nv, width), nv)
        for start, block in zip(range(0, nv, _RING_BLOCK), blocks):
            table[start : start + len(block), : block.shape[1]] = block
        table = table.to(self.neighbors.device)
        return table, (table < nv).sum(1)


class MeshMap(_TableModule):
    """
    Link between a coarse and a fine topology.

    It is defined by pairs `(coarse vertex, fine vertex)`: pooling takes,
    for each coarse vertex, the maximum over its fine vertices;
    unpooling takes, for each fine vertex, the maximum over the coarse
    vertices paired with it. An optional interpolation (`index`,
    `weight`) gives values at the fine vertices as weighted sums of
    coarse values (barycentric coordinates, edge midpoints, ...).

    Parameters
    ----------
    coarse, fine : (N,) integer tensors
        Pairs of coarse and fine vertices. Every vertex of both meshes
        should appear in at least one pair.
    nb_coarse, nb_fine : int
        Number of coarse and fine vertices.
    index : (nb_fine, K) integer tensor, optional
        Coarse vertices whose values are combined at each fine vertex.
    weight : (nb_fine, K) tensor, optional
        Their weights (stored as float32).
    """

    _TABLES = ("pool_table", "unpool_table", "index", "weight")
    pool_table: torch.Tensor
    unpool_table: torch.Tensor
    index: torch.Tensor | None
    weight: torch.Tensor | None

    def __init__(
        self,
        coarse: torch.Tensor,
        fine: torch.Tensor,
        nb_coarse: int,
        nb_fine: int,
        index: torch.Tensor | None = None,
        weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        coarse, fine = _as_index(coarse), _as_index(fine)
        self.nb_coarse, self.nb_fine = int(nb_coarse), int(nb_fine)
        pool, _ = padded_table(coarse, fine, self.nb_coarse)
        unpool, _ = padded_table(fine, coarse, self.nb_fine)
        self.pool_table, self.unpool_table = pool, unpool
        if (index is None) != (weight is None):
            raise ValueError("Give both index and weight, or neither")
        if index is not None:
            index = _as_index(index)
            weight = torch.as_tensor(weight).to(index.device, torch.float32)
            if index.shape != weight.shape or len(index) != self.nb_fine:
                raise ValueError("index and weight must be (nb_fine, K)")
        self.index, self.weight = index, weight

    def extra_repr(self) -> str:
        return f"nb_coarse={self.nb_coarse}, nb_fine={self.nb_fine}"

    @classmethod
    def midpoints(cls, edges: torch.Tensor, nb_vertices: int) -> MeshMap:
        """
        Map of an edge-midpoint subdivision whose fine vertices are the
        coarse vertices followed by one vertex per edge (in the order of
        `edges`).

        Each coarse vertex is paired with itself and with the midpoints
        of its edges; interpolation copies coarse vertices and averages
        the two ends of each edge.

        Parameters
        ----------
        edges : (E, 2) integer tensor
            Unique edges of the coarse mesh.
        nb_vertices : int
            Number of coarse vertices.

        Returns
        -------
        map : MeshMap
        """
        edges = _as_index(edges)
        nv, ne = int(nb_vertices), len(edges)
        own = torch.arange(nv, device=edges.device)
        new = torch.arange(nv, nv + ne, device=edges.device)
        coarse = torch.cat([own, edges[:, 0], edges[:, 1]])
        fine = torch.cat([own, new, new])
        index = torch.cat([own[:, None].expand(-1, 2), edges])
        weight = torch.full(index.shape, 0.5, device=edges.device)
        return cls(coarse, fine, nv, nv + ne, index, weight)

    @staticmethod
    def _reduce(
        x: torch.Tensor, table: torch.Tensor, reduce: str
    ) -> torch.Tensor:
        if reduce not in ("max", "min"):
            raise ValueError(f"Unknown reduction {reduce!r} (max or min)")
        op = maximum if reduce == "max" else minimum
        out = gather_rows(x, table[:, 0])
        for k in range(1, table.shape[1]):
            out = op(out, gather_rows(x, table[:, k]))
        return out

    def pool(self, x: torch.Tensor, reduce: str = "max") -> torch.Tensor:
        """
        Fine → coarse: reduce over the fine vertices of each coarse vertex.

        Parameters
        ----------
        x : (..., nb_fine, C) tensor
        reduce : {'max', 'min'}

        Returns
        -------
        y : (..., nb_coarse, C) tensor
        """
        return self._reduce(x, self.pool_table, reduce)

    def unpool(self, x: torch.Tensor, reduce: str = "max") -> torch.Tensor:
        """
        Coarse → fine: reduce over the coarse vertices of each fine vertex.

        Parameters
        ----------
        x : (..., nb_coarse, C) tensor
        reduce : {'max', 'min'}

        Returns
        -------
        y : (..., nb_fine, C) tensor
        """
        return self._reduce(x, self.unpool_table, reduce)

    def upsample(self, x: torch.Tensor) -> torch.Tensor:
        """
        Interpolate coarse vertex values (e.g. coordinates) at the fine
        vertices.

        Parameters
        ----------
        x : (..., nb_coarse, C) tensor

        Returns
        -------
        y : (..., nb_fine, C) tensor
        """
        if self.index is None or self.weight is None:
            raise ValueError("This map has no interpolation weights")
        weight = self.weight.to(x.dtype)
        out = gather_rows(x, self.index[:, 0]) * weight[:, :1]
        for k in range(1, self.index.shape[1]):
            out.addcmul_(
                gather_rows(x, self.index[:, k]), weight[:, k : k + 1]
            )
        return out

    def interpolate_transpose(self, x: torch.Tensor) -> torch.Tensor:
        """
        Transpose of [`upsample`][]: `Pᵀ x`, with `P` the
        `(nb_fine, nb_coarse)` interpolation matrix. It moves fine
        values that sum (e.g. masses, gradients of a loss with respect to
        the fine values) to the coarse vertices.

        Parameters
        ----------
        x : (..., nb_fine, C) tensor

        Returns
        -------
        y : (..., nb_coarse, C) tensor
        """
        if self.index is None or self.weight is None:
            raise ValueError("This map has no interpolation weights")
        weight = self.weight.to(x.dtype)
        shape = x.shape[:-2] + (self.nb_coarse, x.shape[-1])
        out = x.new_zeros(shape)
        for k in range(self.index.shape[1]):
            out = out.index_add(
                -2 % x.dim(), self.index[:, k], x * weight[:, k : k + 1]
            )
        return out

    def restrict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Fine → coarse: weighted mean of the fine values at each coarse
        vertex, with the interpolation weights (`D⁻¹ Pᵀ x`, `D` the sums
        of the weights of each coarse vertex). With an edge-midpoint map,
        each coarse vertex averages itself (weight 1) and the midpoints
        of its edges (weight ½): the "full weighting" of multigrid.

        Constant values are kept, so that it suits values (curvature,
        thickness, coordinates) rather than masses (see
        [`interpolate_transpose`][]).

        Parameters
        ----------
        x : (..., nb_fine, C) tensor

        Returns
        -------
        y : (..., nb_coarse, C) tensor
        """
        ones = x.new_ones(self.nb_fine, 1)
        total = self.interpolate_transpose(ones)
        return self.interpolate_transpose(x) / total.clamp_min(1e-12)


class MeshPyramid(nn.Module):
    """
    Topologies of increasing resolution and the maps between them, for
    multi-resolution (coarse-to-fine) methods: multigrid solves,
    coarse-to-fine registration or fitting, smoothing across scales.

    Parameters
    ----------
    levels : sequence[Topology]
        Level 0 is the coarsest.
    maps : sequence[MeshMap]
        `maps[i]` links level `i` (coarse) to level `i + 1` (fine).
    """

    def __init__(self, levels: list[Topology], maps: list[MeshMap]) -> None:
        super().__init__()
        if len(maps) != len(levels) - 1:
            raise ValueError("Expected one map between consecutive levels")
        for i, link in enumerate(maps):
            nc, nf = levels[i].nb_vertices, levels[i + 1].nb_vertices
            if (link.nb_coarse, link.nb_fine) != (nc, nf):
                raise ValueError(
                    f"Map {i} links {link.nb_coarse} to {link.nb_fine} "
                    f"vertices, levels have {nc} and {nf}"
                )
        self.levels = nn.ModuleList(levels)
        self.maps = nn.ModuleList(maps)

    @classmethod
    def icosphere(
        cls, level: int, dtype: torch.dtype = torch.float32
    ) -> tuple[MeshPyramid, list[torch.Tensor]]:
        """
        Icospheres of levels `0..level` and the maps between them.

        Parameters
        ----------
        level : int
        dtype : torch.dtype
            Data type of the vertices.

        Returns
        -------
        pyramid : MeshPyramid
        vertices : list[(V_l, 3) tensor]
            Vertices of each level, on the unit sphere.
        """
        from .functional.ico import iter_icospheres

        levels, maps, vertices = [], [], []
        for coords, topology, link in iter_icospheres(level, dtype):
            levels.append(topology)
            vertices.append(coords)
            if link is not None:
                maps.append(link)
        return cls(levels, maps), vertices

    @classmethod
    def decimations(
        cls,
        coords: torch.Tensor,
        topology: TopologyLike,
        nb_levels: int,
        factor: float = 4.0,
        **kwargs,
    ) -> tuple[MeshPyramid, list[torch.Tensor]]:
        """
        A mesh (the finest level) and `nb_levels - 1` successive
        decimations of it, each with about `factor` times fewer vertices
        (see [`decimate`][fiery.surf.functional.decimation.decimate]):
        multi-resolution methods (e.g. multigrid) on any mesh.

        Each map pairs the coarse vertices with the fine vertices that
        were merged into them (pooling), and interpolates coarse values
        at the fine vertices with their barycentric coordinates on the
        coarse mesh (closest points).

        Parameters
        ----------
        coords : (V, 3) tensor
        topology : Topology or (F, 3) integer tensor
        nb_levels : int
        factor : float
        **kwargs
            Options of `decimate`.

        Returns
        -------
        pyramid : MeshPyramid
        vertices : list[(V_l, 3) tensor]
            Vertices of each level (coarsest first).
        """
        from .functional.barycentric import locate
        from .functional.decimation import decimate

        topology = as_topology(topology, len(coords))
        levels, maps, vertices = [topology], [], [coords]
        for _ in range(nb_levels - 1):
            fine, fine_coords = levels[0], vertices[0]
            nb_fine = fine.nb_vertices
            coarse = decimate(
                fine_coords, fine, int(round(nb_fine / factor)), **kwargs
            )
            coarse_topology = Topology(coarse.faces, len(coarse.coords))
            location = locate(
                fine_coords,
                coarse.coords,
                coarse_topology,
                "closest",
                init=coarse.vertex_map,
            )
            index = coarse_topology.faces[location.faces]
            link = MeshMap(
                coarse.vertex_map,
                torch.arange(nb_fine, device=coords.device),
                len(coarse.coords),
                nb_fine,
                index,
                location.barycentric,
            )
            levels.insert(0, coarse_topology)
            maps.insert(0, link)
            vertices.insert(0, coarse.coords)
        return cls(levels, maps), vertices

    @classmethod
    def subdivisions(cls, topology: Topology, nb_levels: int) -> MeshPyramid:
        """
        A topology (level 0) and `nb_levels - 1` successive edge-midpoint
        subdivisions of it (see [`subdivide`][]).

        Parameters
        ----------
        topology : Topology
        nb_levels : int

        Returns
        -------
        pyramid : MeshPyramid
        """
        levels, maps = [topology], []
        for _ in range(nb_levels - 1):
            fine, link = subdivide(levels[-1])
            levels.append(fine)
            maps.append(link)
        return cls(levels, maps)

    def __len__(self) -> int:
        return len(self.levels)

    def __getitem__(self, level: int) -> Topology:
        return self.levels[level]

    def map_to(self, level: int) -> MeshMap:
        """The map from level `level - 1` to level `level`."""
        level = level % len(self)
        if level < 1:
            raise IndexError("Level 0 has no coarser level")
        return self.maps[level - 1]

    def upsample(
        self, x: torch.Tensor, level: int, target: int | None = None
    ) -> torch.Tensor:
        """
        Interpolate values of `level` at the vertices of a finer level.

        Parameters
        ----------
        x : (..., V_level, C) tensor
        level : int
        target : int, optional
            Default: `level + 1`.

        Returns
        -------
        y : (..., V_target, C) tensor
        """
        level = level % len(self)
        target = level + 1 if target is None else target % len(self)
        for fine in range(level + 1, target + 1):
            x = self.map_to(fine).upsample(x)
        return x

    def restrict(
        self, x: torch.Tensor, level: int, target: int | None = None
    ) -> torch.Tensor:
        """
        Average values of `level` at the vertices of a coarser level (see
        [`MeshMap.restrict`][]).

        Parameters
        ----------
        x : (..., V_level, C) tensor
        level : int
        target : int, optional
            Default: `level - 1`.

        Returns
        -------
        y : (..., V_target, C) tensor
        """
        level = level % len(self)
        target = level - 1 if target is None else target % len(self)
        for fine in range(level, target, -1):
            x = self.map_to(fine).restrict(x)
        return x

    def pool(
        self, x: torch.Tensor, level: int, reduce: str = "max"
    ) -> torch.Tensor:
        """Pool values from `level` to `level - 1` (see
        [`MeshMap.pool`][])."""
        return self.map_to(level).pool(x, reduce)

    def unpool(
        self, x: torch.Tensor, level: int, reduce: str = "max"
    ) -> torch.Tensor:
        """Unpool values from `level - 1` to `level` (see
        [`MeshMap.unpool`][])."""
        return self.map_to(level).unpool(x, reduce)


def subdivide(topology: Topology) -> tuple[Topology, MeshMap]:
    """
    Split each triangle in four at the midpoints of its edges.

    Vertices and triangles are in the order of FreeSurfer's icospheres
    (see [`icosphere`][fiery.surf.functional.ico.icosphere]). The fine
    vertices are the coarse ones, followed by one per edge, in the order
    in which the triangles first have them (`ca`, `bc`, `ab` for a
    triangle `(a, b, c)`). The fine triangles are `(a, ab, ca)` for each
    triangle, then `(ca, bc, c)`, `(ab, bc, ca)` and `(ab, b, bc)` for
    each triangle (orientation kept).

    Parameters
    ----------
    topology : Topology

    Returns
    -------
    fine : Topology
    map : MeshMap
        See [`MeshMap.midpoints`][]; `map.upsample(vertices)` gives the
        fine vertex coordinates.
    """
    device = topology.faces.device
    faces = topology.faces.to(_index_device(device))
    nv = topology.nb_vertices
    # the edges of the triangles, as keys i * nv + j (i < j)
    i = faces[:, [2, 1, 0]].reshape(-1)
    j = faces[:, [0, 2, 1]].reshape(-1)
    keys = minimum(i, j) * nv + maximum(i, j)
    unique, index = torch.unique(keys, return_inverse=True)
    # number the edges by their first appearance
    count = len(keys)
    order = torch.arange(count, device=faces.device)
    order = (index * count + order).sort()[0]
    start = torch.ones_like(order, dtype=torch.bool)
    start[1:] = order[1:] // count != order[:-1] // count
    order = (order[start] % count).argsort()
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device)
    unique = unique[order]
    edges = torch.stack([unique // nv, unique % nv], -1)

    a, b, c = faces.unbind(-1)
    ca, bc, ab = (rank[index] + nv).reshape(-1, 3).unbind(-1)
    children = torch.stack([ca, bc, c, ab, bc, ca, ab, b, bc], -1)
    fine_faces = torch.cat(
        [torch.stack([a, ab, ca], -1), children.reshape(-1, 3)]
    )
    fine = Topology(fine_faces.to(device), nv + len(edges))
    return fine, MeshMap.midpoints(edges.to(device), nv)
