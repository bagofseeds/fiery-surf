"""
Measures between the white and pial surfaces of a hemisphere: cortical
thickness, volume, and the midthickness surface.

The two surfaces share their faces (the same mesh, deformed), as
FreeSurfer's and TopoFit's are: vertex `i` of one corresponds to vertex
`i` of the other.

When the pial surface is the white surface moved by a flow in `K` steps
(as the deformation networks of TopoFit v2 do),
the thickness and the mid surface can also be measured along the flow,
either one step at a time ([`FlowMeasures`][]) or from its `K + 1` surfaces
(its *path*: `path[0]` white, `path[-1]` pial, all with the same faces).
"""

from __future__ import annotations

from typing import Sequence

import torch

from .._linalg import dot
from ..topology import TopologyLike, as_topology, pad_with_self
from .geometry import (
    _scatter_corners,
    as_faces,
    gather_rows,
    vertex_normals,
)

__all__ = [
    "FLOW_OUTPUTS",
    "FlowMeasures",
    "MIDTHICKNESS_METHODS",
    "THICKNESS_METHODS",
    "flow_drift",
    "midthickness",
    "nearest_vertices",
    "thickness",
    "vertex_volumes",
]

#: Thickness methods: those of any two surfaces, then those of a flow.
THICKNESS_METHODS = ("nearest", "chord", "flow", "orthogonal")

#: Midthickness methods: of any two surfaces, then of a flow.
MIDTHICKNESS_METHODS = ("mean", "flow")

#: What [`FlowMeasures`][] can return.
FLOW_OUTPUTS = ("pial", "path", "mid", "thickness", "orthogonal", "drift")

#: Moves of the nearest-vertex descent between two checks of convergence
#: (each check waits for the device).
_MOVES_PER_CHECK = 4


# ----------------------------------------------------------------------
# Measures along a flow
# ----------------------------------------------------------------------


class FlowMeasures:
    """
    Measures of a flow of surfaces, accumulated one step at a time.

    A flow moves the vertices of a surface in `K` steps (e.g. TopoFit
    v2's flow from the white to the pial surface). Call [`start`][] with
    the first surface, [`step`][] with the surface after each step, then
    [`results`][]. Only what the outputs need is kept: lengths are
    accumulated per vertex, the normals of only one surface are kept at
    a time, and the surfaces themselves are kept only for `'path'` and
    `'mid'`.

    Outputs, with `s_k` the `k`-th step of a vertex and `n_k` the
    normalised mean of the unit normals of the surfaces before and after
    that step:

    - `'pial'`: the last surface;
    - `'path'`: all `K + 1` surfaces;
    - `'mid'`: the point halfway along the path of each vertex (in arc
      length);
    - `'thickness'`: the length of the path, `Σ_k |s_k|`;
    - `'orthogonal'`: the length of the trajectory orthogonal to the
      surfaces, `Σ_k s_k · n_k` (negative totals set to 0);
    - `'drift'`: the tangential motion, `Σ_k |n_k × s_k|`.

    Parameters
    ----------
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
        Faces of the surfaces, oriented counterclockwise seen from
        outside once `affine` is applied (for `'orthogonal'` and
        `'drift'`).
    outputs : sequence of str
        Outputs to compute (see above).
    affine : (4, 4) tensor, optional
        Applied to the surfaces before measuring (e.g. voxel → world):
        lengths are in its output space, surfaces in that of the input.
    """

    def __init__(
        self,
        topology: TopologyLike,
        outputs: Sequence[str],
        affine: torch.Tensor | None = None,
    ) -> None:
        outputs = tuple(outputs)
        unknown = set(outputs) - set(FLOW_OUTPUTS)
        if unknown:
            raise ValueError(
                f"Unknown flow outputs {sorted(unknown)} "
                f"({', '.join(FLOW_OUTPUTS)})"
            )
        self.faces = None if topology is None else as_faces(topology)
        self.outputs = outputs
        self.affine = affine
        wanted = set(outputs)
        self._lengths_needed = bool(wanted & {"thickness", "mid"})
        self._normals_needed = bool(wanted & {"orthogonal", "drift"})
        self._path_needed = bool(wanted & {"path", "mid"})

    def _measured(self, coords: torch.Tensor) -> torch.Tensor:
        """The surface in the space of the measures (a new tensor)."""
        if self.affine is None:
            return coords.clone()
        affine = self.affine.to(coords)
        return torch.matmul(coords, affine[:3, :3].T).add_(affine[:3, 3])

    def start(self, coords: torch.Tensor) -> None:
        """
        Set the first surface.

        Parameters
        ----------
        coords : (..., V, 3) tensor
        """
        self._last = coords
        self._previous = self._measured(coords)
        zeros = self._previous.new_zeros(self._previous.shape[:-1])
        self._sums = {
            name: zeros.clone()
            for name in ("thickness", "orthogonal", "drift")
            if name in self.outputs
        }
        self._lengths: list[torch.Tensor] = []
        self._path = [coords.clone()] if self._path_needed else []
        self._normals = None
        if self._normals_needed:
            self._normals = vertex_normals(self._previous, self.faces)

    def step(self, coords: torch.Tensor) -> None:
        """
        Add the surface after a step.

        Parameters
        ----------
        coords : (..., V, 3) tensor
        """
        self._last = coords
        if self._path_needed:
            self._path.append(coords.clone())
        current = self._measured(coords)
        step = current - self._previous

        if self._lengths_needed:
            length = step.norm(dim=-1)
            if "thickness" in self._sums:
                self._sums["thickness"].add_(length)
            if "mid" in self.outputs:
                self._lengths.append(length)

        if self._normals_needed:
            normals = vertex_normals(current, self.faces)
            tiny = torch.finfo(normals.dtype).tiny
            mean = torch.nn.functional.normalize(
                self._normals + normals, dim=-1, eps=tiny
            )
            if "orthogonal" in self._sums:
                self._sums["orthogonal"].add_(dot(step, mean))
            if "drift" in self._sums:
                drift = torch.cross(mean, step, dim=-1).norm(dim=-1)
                self._sums["drift"].add_(drift)
            self._normals = normals

        self._previous = current

    def results(self) -> dict[str, torch.Tensor]:
        """
        The outputs.

        Returns
        -------
        outputs : dict[str, tensor]
            `'pial'`, `'mid'`: `(..., V, 3)`; `'path'`:
            `(K + 1, ..., V, 3)`; the others `(..., V)`.
        """
        out = dict(self._sums)
        if "orthogonal" in out:
            out["orthogonal"] = out["orthogonal"].clamp_min(0)
        if "pial" in self.outputs:
            out["pial"] = self._last
        if self._path_needed:
            path = torch.stack(self._path)
            self._path = []
            if "mid" in self.outputs:
                out["mid"] = _arc_midpoint(path, torch.stack(self._lengths))
            if "path" in self.outputs:
                out["path"] = path
        return {name: out[name] for name in self.outputs}

    @classmethod
    def of_path(
        cls,
        path: torch.Tensor,
        topology: TopologyLike,
        outputs: Sequence[str],
        affine: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        The outputs of a whole path.

        Parameters
        ----------
        path : (K + 1, ..., V, 3) tensor
        topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
        outputs : sequence of str
        affine : (4, 4) tensor, optional

        Returns
        -------
        outputs : dict[str, tensor]
        """
        measures = cls(topology, outputs, affine)
        measures.start(path[0])
        for surface in path[1:]:
            measures.step(surface)
        return measures.results()


def _arc_midpoint(path: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Point halfway along the path of each vertex, in arc length:
    `path (K + 1, ..., V, 3)`, `lengths (K, ..., V)` of its steps."""
    travelled = lengths.cumsum(0)
    half = travelled[-1] / 2
    # the step in which each vertex passes half its length
    index = (travelled < half).sum(0, keepdim=True)
    index = index.clamp_max_(len(lengths) - 1)
    before = (travelled - lengths).gather(0, index)
    length = lengths.gather(0, index)
    tiny = torch.finfo(lengths.dtype).tiny
    fraction = (half - before[0]).div_(length[0].clamp_min(tiny))[..., None]
    index = index[..., None].expand((1,) + path.shape[1:])
    start = path.gather(0, index)[0]
    end = path.gather(0, index + 1)[0]
    return torch.lerp(start, end, fraction)


# ----------------------------------------------------------------------
# Mid surface and thickness
# ----------------------------------------------------------------------


def midthickness(
    white: torch.Tensor | None,
    pial: torch.Tensor | None,
    method: str = "mean",
    path: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Surface halfway between the white and pial surfaces.

    FreeSurfer's `?h.graymid` (`mris_expand -thickness lh.white 0.5`,
    not run by recon-all) deforms the white surface outwards by half the
    thickness; HCP's `midthickness` is the mean of corresponding
    vertices.

    Parameters
    ----------
    white, pial : (V, 3) tensor
        White and pial surfaces (same faces). With `path`, they may be
        `None`.
    method : {'mean', 'flow'}
        - `'mean'`: the mean of corresponding vertices, as HCP's
          (`wb_command -surface-average`);
        - `'flow'` (needs `path`): the point halfway along the path of
          each vertex, in arc length. On TopoFit v2's flow, this point is
          a median 0.13 mm from the mean, whereas the surface after
          half the steps is a median 0.8 mm away (the flow travels 80%
          of its path in its first half).
    path : (K + 1, V, 3) tensor, optional
        Surfaces of a flow from the white to the pial surface.

    Returns
    -------
    mid : (V, 3) tensor
    """
    if method == "mean":
        if path is not None:
            white = path[0] if white is None else white
            pial = path[-1] if pial is None else pial
        return (white + pial).div_(2)
    if method == "flow":
        if path is None:
            raise ValueError("Midthickness method 'flow' needs a path")
        lengths = (path[1:] - path[:-1]).norm(dim=-1)
        return _arc_midpoint(path, lengths)
    raise ValueError(
        f"Unknown method {method!r} ({', '.join(MIDTHICKNESS_METHODS)})"
    )


def thickness(
    white: torch.Tensor | None,
    pial: torch.Tensor | None,
    topology: TopologyLike,
    method: str = "nearest",
    max_thickness: float | None = 5.0,
    path: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Cortical thickness at each vertex.

    Parameters
    ----------
    white, pial : (V, 3) tensor
        White and pial surfaces (same faces). With `path`, they may be
        `None` (default: its first and last surfaces).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces, oriented counterclockwise seen from
        outside (for `'orthogonal'`).
    method : {'nearest', 'chord', 'flow', 'orthogonal'}
        - `'nearest'`: as FreeSurfer's `mris_thickness`, the mean of the
          distance from the white vertex to the nearest pial vertex and
          from the pial vertex to the nearest white vertex. The nearest
          vertices are found by descent along the edges from the
          corresponding vertex (see [`nearest_vertices`][]), whereas
          FreeSurfer searches a neighbourhood of the vertex. The two may
          differ where the surfaces fold sharply.
        - `'chord'`: the distance between corresponding vertices,
          `|pial[i] - white[i]|`.
        - `'flow'` (needs `path`): the length of the path of each vertex
          along the flow (see [`FlowMeasures`][]).
        - `'orthogonal'` (needs `path`): the length of the trajectory
          orthogonal to the intermediate surfaces of the flow: the path
          without its tangential part (see [`flow_drift`][] and
          [`FlowMeasures`][]).
    max_thickness : float, optional
        Clamp the thickness to this value (FreeSurfer: 5 mm).
    path : (K + 1, V, 3) tensor, optional
        Surfaces of a flow from the white (`path[0]`) to the pial
        (`path[-1]`) surface.

    Returns
    -------
    thickness : (V,) tensor
    """
    if path is not None:
        white = path[0] if white is None else white
        pial = path[-1] if pial is None else pial
    if method in ("flow", "orthogonal") and path is None:
        raise ValueError(f"Thickness method {method!r} needs a path")

    if method == "nearest":
        out = _nearest_thickness(white, pial, topology)
    elif method == "chord":
        out = (pial - white).norm(dim=-1)
    elif method == "flow":
        out = FlowMeasures.of_path(path, topology, ("thickness",))["thickness"]
    elif method == "orthogonal":
        out = FlowMeasures.of_path(path, topology, ("orthogonal",))[
            "orthogonal"
        ]
    else:
        raise ValueError(
            f"Unknown method {method!r} ({', '.join(THICKNESS_METHODS)})"
        )

    if max_thickness is not None:
        out = out.clamp_max(max_thickness)
    return out


def _nearest_thickness(
    white: torch.Tensor,
    pial: torch.Tensor,
    topology: TopologyLike,
) -> torch.Tensor:
    """Mean of the distances to the nearest vertex of the other surface."""
    topology = as_topology(topology, len(white))
    _, to_pial = nearest_vertices(white, pial, topology)
    _, to_white = nearest_vertices(pial, white, topology)
    return (to_pial + to_white) / 2


def flow_drift(path: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Tangential motion of each vertex along a flow, the part of its path
    that the `'orthogonal'` [`thickness`][] leaves out (see
    [`FlowMeasures`][]).

    Parameters
    ----------
    path : (K + 1, V, 3) tensor
        Surfaces of the flow (same faces).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    drift : (V,) tensor
    """
    return FlowMeasures.of_path(path, topology, ("drift",))["drift"]


def nearest_vertices(
    points: torch.Tensor,
    coords: torch.Tensor,
    topology: TopologyLike,
    init: torch.Tensor | None = None,
    max_iter: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Nearest vertex of a mesh to each point, by descent along the edges of
    the mesh from a first guess.

    Each point moves from its current vertex to the neighbour closest to
    it, until no neighbour is closer. The result is a local minimum of
    the distance, which is the nearest vertex when the first guess is
    close enough (for example, the corresponding vertex of the other
    surface of the same hemisphere).

    Parameters
    ----------
    points : (N, 3) tensor
    coords : (V, 3) tensor
        Vertices of the mesh.
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    init : (N,) integer tensor, optional
        First guess (default: `arange(N)`, which needs `N == V`).
    max_iter : int
        Maximum number of moves.

    Returns
    -------
    index : (N,) int64 tensor
        Nearest vertex of each point.
    distance : (N,) tensor
        Distance to it.
    """
    device = coords.device
    topology = as_topology(topology, len(coords))
    # padding entries point to the vertex itself, which is never closer
    neighbors = pad_with_self(topology.neighbors.to(device), len(coords))
    if init is None:
        index = torch.arange(len(points), device=device)
    else:
        index = init.to(device, torch.int64, copy=True)
    distance = (gather_rows(coords, index) - points).norm(dim=-1)

    # several moves between checks of convergence, which wait for the
    # device: points that have converged stay put meanwhile
    active = torch.arange(len(points), device=device)
    moves = 0
    while len(active) and moves < max_iter:
        for _ in range(min(_MOVES_PER_CHECK, max_iter - moves)):
            current = index[active]
            best, best_index = _closest_neighbor(
                points[active],
                coords,
                neighbors[current],
                current,
                distance[active],
            )
            moved = best_index != current
            index[active] = best_index
            distance[active] = best
            moves += 1
        active = active[moved]
    return index, distance


def _closest_neighbor(
    points: torch.Tensor,
    coords: torch.Tensor,
    candidates: torch.Tensor,
    index: torch.Tensor,
    distance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Closest of the candidates `(A, K)` to each point `(A, 3)`, or its
    current vertex `index` at `distance` if none is closer; one column
    of candidates at a time."""
    best, best_index = distance, index
    for k in range(candidates.shape[1]):
        dist = (gather_rows(coords, candidates[:, k]) - points).norm(dim=-1)
        closer = dist < best
        best = torch.where(closer, dist, best)
        best_index = torch.where(closer, candidates[:, k], best_index)
    return best, best_index


# ----------------------------------------------------------------------
# Volume
# ----------------------------------------------------------------------


def vertex_volumes(
    white: torch.Tensor,
    pial: torch.Tensor,
    topology: TopologyLike,
    exact: bool = False,
) -> torch.Tensor:
    """
    Volume of cortex attached to each vertex (FreeSurfer's `?h.volume`).

    The space between a white triangle `(a, b, c)` and its pial triangle
    `(A, B, C)` is split into three tetrahedra, `(a, b, c, A)`,
    `(b, c, A, B)` and `(c, A, B, C)`, whose volume is shared equally
    between the three vertices of the triangle, as FreeSurfer's
    `vertexvol --th3` (Winkler et al., 2018).

    The sides of these prisms are not flat, and each triangle cuts them
    along diagonals that depend on the order of its vertices: the pieces
    of neighbouring triangles overlap or leave gaps, so that the volumes
    only sum approximately to the volume between the surfaces. With
    `exact`, each side is the average of its two cuts, the same for the
    two triangles that share it, and volumes are signed.

    Parameters
    ----------
    white, pial : (..., V, 3) tensor
        White and pial surfaces (same faces).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    exact : bool
        Volumes that sum to the volume between the surfaces (for closed
        surfaces, to rounding errors), and do not depend on the order of
        the vertices of the triangles. They are negative where the pial
        surface is inside the white one (triangles are oriented
        outwards). Default: as FreeSurfer.

    Returns
    -------
    volume : (..., V) tensor

    References
    ----------
    1. Winkler AM, Greve DN, Bjuland KJ, et al. "Joint Analysis of
       Cortical Area and Thickness as a Replacement for the Analysis of
       the Volume of the Cerebral Cortex." *Cerebral Cortex* 28(2)
       (2018), 738–749.
    """
    faces = as_faces(topology)
    a, b, c = (gather_rows(white, faces[:, k]) for k in range(3))
    pa, pb, pc = (gather_rows(pial, faces[:, k]) for k in range(3))
    volume = _prism_volume(a, b, c, pa, pb, pc, signed=exact)
    if exact:  # the other diagonals (this order reverses the triangles)
        other = _prism_volume(c, b, a, pc, pb, pa, signed=True)
        volume = volume.sub_(other).div_(2)
        del other
    del a, b, c, pa, pb, pc
    third = volume.div_(3)[..., None].expand(*volume.shape, 3)
    return _scatter_corners(third, faces, white.shape[-2])


def _prism_volume(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    pa: torch.Tensor,
    pb: torch.Tensor,
    pc: torch.Tensor,
    signed: bool,
) -> torch.Tensor:
    """Volume of the prisms, as three tetrahedra."""
    volume = _tetrahedron_volume(a, b, c, pa, signed)
    volume.add_(_tetrahedron_volume(b, c, pa, pb, signed))
    volume.add_(_tetrahedron_volume(c, pa, pb, pc, signed))
    return volume


def _tetrahedron_volume(
    p: torch.Tensor,
    q: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    signed: bool = False,
) -> torch.Tensor:
    """Volume of the tetrahedra `(p, q, r, s)`: `det(q-p, r-p, s-p) / 6`,
    or its absolute value."""
    normal = torch.cross(q - p, r - p, dim=-1)
    volume = dot(normal, s - p) / 6
    return volume if signed else volume.abs()
