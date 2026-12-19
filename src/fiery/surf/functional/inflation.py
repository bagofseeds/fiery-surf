"""
Inflation of cortical surfaces, and the sulcal depth it measures.

Two methods:

- `'cmcf'` (default): conformalized mean-curvature flow (Kazhdan et al.,
  2012), as in LaPy's `tria_mean_curvature_flow`: semi-implicit steps
  `(M + t S₀) x' = M x`, with the stiffness matrix `S₀` of the input
  surface and the lumped mass matrix `M` of the current one (see
  [`operators`][fiery.surf.functional.operators]). Each step solves this
  sparse system by conjugate gradient, started from the current surface.
  Fast and free of folds; the surface tends to a sphere as steps are
  added.
- `'freesurfer'`: gradient descent of a spring energy (smoothing) and a
  metric-distortion energy (keeping the lengths of edges), with the
  gradient averaged over neighbourhoods that shrink at each stage, as
  in FreeSurfer's `mris_inflate` (Fischl et al., 1999).

Run until it converges, the conformalized flow maps the surface onto a
sphere ([`spherize`][]): a conformal spherical map, as LaPy's.

Both inflations keep the centroid and the total area of the input: the
surface is moved back and rescaled after each step. The sulcal depth
(FreeSurfer's `?h.sulc`) is the displacement of each vertex along its
normal, accumulated over the steps (rescalings excluded): positive for
vertices that move outwards, i.e. in sulci, and negative on gyral
crowns.

References
----------
1. Kazhdan M, Solomon J, Ben-Chen M. "Can Mean-Curvature Flow be
   Modified to be Non-singular?" *Computer Graphics Forum* 31(5) (2012),
   1745–1754.
2. Reuter M, Wachinger C, Lombaert H, Diers K. LaPy: toolbox for
   differential geometry on triangle and tetrahedra meshes (MIT
   license). <https://github.com/Deep-MI/LaPy>
3. Fischl B, Sereno MI, Dale AM. "Cortical Surface-Based Analysis II:
   Inflation, Flattening, and a Surface-Based Coordinate System."
   *NeuroImage* 9(2) (1999), 195–207.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Iterator, NamedTuple, Sequence

import torch

from .._linalg import conjugate_gradient, dot, has_splu, splu_solver
from ..topology import (
    Topology,
    TopologyLike,
    as_topology,
    pad_with_self,
)
from .geometry import (
    _centroid_and_area,
    centroid,
    face_normals,
    gather_rows,
    normalize_area,
    vertex_areas,
    vertex_normals,
)
from .operators import VertexOperator, nested_dissection, stiffness

__all__ = [
    "Inflated",
    "edge_lengths",
    "flatness",
    "folding_energy",
    "inflate",
    "inflate_cmcf",
    "inflate_freesurfer",
    "metric_distortion_energy",
    "spherize",
    "spring_energy",
]

logger = logging.getLogger(__name__)

#: Inflation methods.
METHODS = ("cmcf", "freesurfer")

#: Solvers of the steps of [`spherize`][].
SOLVERS = ("auto", "direct", "cg")


class Inflated(NamedTuple):
    """An inflated surface and the sulcal depth of its vertices."""

    vertices: torch.Tensor
    """`(V, 3)` inflated vertices (same centroid and area as the input)."""

    sulc: torch.Tensor
    """`(V,)` displacement along the normal accumulated during the
    inflation (in the units of the input, e.g. mm): positive in sulci."""


def inflate(
    coords: torch.Tensor,
    topology: TopologyLike,
    method: str = "cmcf",
    **kwargs,
) -> Inflated:
    """
    Inflate a surface.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    method : {'cmcf', 'freesurfer'}
        Conformalized mean-curvature flow ([`inflate_cmcf`][]) or
        FreeSurfer's energy descent ([`inflate_freesurfer`][]).
    **kwargs
        Options of the method.

    Returns
    -------
    inflated : Inflated
        Inflated vertices and sulcal depth (centred on zero).
    """
    if method == "cmcf":
        out = inflate_cmcf(coords, topology, **kwargs)
    elif method == "freesurfer":
        out = inflate_freesurfer(coords, topology, **kwargs)
    else:
        raise ValueError(f"Unknown method {method!r} (cmcf or freesurfer)")
    return out._replace(sulc=out.sulc.sub_(out.sulc.mean()))


# ----------------------------------------------------------------------
# Conformalized mean-curvature flow
# ----------------------------------------------------------------------


def inflate_cmcf(
    coords: torch.Tensor,
    topology: TopologyLike,
    steps: int = 10,
    step_size: float = 0.0015,
    tol: float = 1e-2,
    max_iter: int = 100,
    target_flatness: float = 0.0,
    delaunay: bool = False,
) -> Inflated:
    """
    Inflate a surface by conformalized mean-curvature flow.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    steps : int
        Number of steps of the flow.
    step_size : float
        Time step, for a surface scaled to the area of the unit sphere.
        The defaults (10 steps of 0.0015) give a surface close to
        FreeSurfer's `?h.inflated`; LaPy's flow, which ends on a sphere,
        takes steps of 1.
    tol : float
        Relative residual at which the conjugate gradient of each step
        stops (relative to the first residual, that of a zero
        displacement).
    max_iter : int
        Maximum number of conjugate-gradient iterations per step.
    target_flatness : float
        If positive, stop earlier when the [`flatness`][] of the surface
        reaches this value.
    delaunay : bool
        Build the stiffness matrix on the intrinsic Delaunay
        triangulation of the surface (see
        [`intrinsic`][fiery.surf.functional.intrinsic]): no negative
        weights from obtuse triangles, which can fold triangles on
        meshes with many near-degenerate ones; slower, and no better on
        regular cortical meshes.

    Returns
    -------
    inflated : Inflated
    """
    topology = as_topology(topology, len(coords))
    x, center, scale = normalize_area(coords, topology)
    sulc = coords.new_zeros(len(coords))

    flow = _cmcf_steps(x, step_size, tol, max_iter, topology, False, delaunay)
    for _ in range(steps):
        if target_flatness and flatness(x, topology) <= target_flatness:
            break
        x, displacement, normals, _ = next(flow)
        sulc.add_(dot(displacement, normals))
    flow.close()
    return Inflated(torch.addcmul(center, x, scale), sulc.mul_(scale))


def folding_energy(
    coords: torch.Tensor,
    topology: TopologyLike,
    reference: torch.Tensor,
    margin: float = 0.1,
) -> torch.Tensor:
    """
    Barrier against folded triangles: `Σ_f relu(margin ā - s_f)² / ā`,
    with `s_f` the area of triangle `f` signed by a reference
    orientation (positive when its normal agrees with the reference,
    negative when it is folded), and `ā` the mean triangle area.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
    reference : (F, 3) tensor
        Unit reference orientation of each triangle, e.g. the mean of
        the (smooth) vertex normals of its corners, or the radial
        direction on a sphere.
    margin : float
        Penalise triangles whose signed area is below this fraction of
        the mean area.

    Returns
    -------
    energy : () tensor
    """
    normals = face_normals(coords, topology)
    signed = 0.5 * dot(normals, reference)
    mean = normals.norm(dim=-1).mean().detach() / 2
    gap = (margin * mean - signed).clamp_min(0)
    return (gap * gap).sum() / mean


def _cmcf_steps(
    x: torch.Tensor,
    step_size: float,
    tol: float,
    max_iter: int,
    topology: Topology,
    direct: bool = False,
    delaunay: bool = False,
) -> Iterator[tuple[torch.Tensor, ...]]:
    """
    Steps of the conformalized mean-curvature flow of a surface scaled
    to the area of the unit sphere and centred on 0 (as
    [`normalize_area`][fiery.surf.functional.geometry.normalize_area] returns
    it).

    Each step solves `(M + t S₀) x' = M x` for the displacement
    `x' - x`: by conjugate gradient, from the displacement of the
    previous step and with the inverse of the diagonal as
    preconditioner, or (`direct`) by factorising the matrix (`tol` and
    `max_iter` are then not used).

    Yields
    ------
    coords : (V, 3) tensor
        Surface after the step (normalised again).
    displacement : (V, 3) tensor
        Displacement of the step (before normalisation).
    normals : (V, 3) tensor
        Vertex normals before the step.
    mass : (V, 1) tensor
        Vertex areas before the step.
    """
    stiff = stiffness(x, topology, delaunay)
    system = VertexOperator(
        stiff.diagonal.mul_(step_size),
        stiff.weights.mul_(step_size),
        stiff.topology,
    )
    del stiff
    displacement = None
    while True:
        normals = vertex_normals(x, topology)
        mass = vertex_areas(x, topology)[:, None]
        # (M + t S) (x + d) = M x  <=>  (M + t S) d = -t S x
        rhs = system(x).neg_()
        if direct:
            displacement = _solve_direct(system, mass, rhs, x)
        else:
            displacement = _solve_cg(
                system, mass, rhs, displacement, tol, max_iter
            )
        x, _, _ = normalize_area(x + displacement, topology)
        yield x, displacement, normals, mass


def _solve_direct(
    system: VertexOperator,
    mass: torch.Tensor,
    rhs: torch.Tensor,
    coords: torch.Tensor,
) -> torch.Tensor:
    """Solve `(M + system) d = rhs` by factorising the matrix (`coords`:
    the current surface, to order the vertices)."""
    diagonal = system.diagonal + mass[:, 0]
    matrix = VertexOperator(diagonal, system.weights, system.topology)
    order = nested_dissection(coords, system.topology)
    return splu_solver(matrix.to_sparse(), order)(rhs)


def _solve_cg(
    system: VertexOperator,
    mass: torch.Tensor,
    rhs: torch.Tensor,
    init: torch.Tensor | None,
    tol: float,
    max_iter: int,
) -> torch.Tensor:
    """Solve `(M + system) d = rhs` by conjugate gradient."""
    inverse_diagonal = (mass + system.diagonal[:, None]).reciprocal_()
    return conjugate_gradient(
        lambda y: system(y).addcmul_(mass, y),
        rhs,
        init=init,
        precond=lambda r: r * inverse_diagonal,
        tol=tol,
        max_iter=max_iter,
    )


def _use_direct(solver: str) -> bool:
    """Whether to solve directly (`'auto'`: if possible)."""
    if solver not in SOLVERS:
        raise ValueError(f"Unknown solver {solver!r} ({', '.join(SOLVERS)})")
    if solver == "auto":
        return has_splu()
    return solver == "direct"


def spherize(
    coords: torch.Tensor,
    topology: TopologyLike,
    radius: float = 100.0,
    step_size: float = 4 * math.pi,
    max_steps: int = 30,
    rtol: float = 1e-3,
    tol: float = 1e-4,
    max_iter: int = 10000,
    solver: str = "auto",
    check: bool = True,
    mobius: bool = False,
    delaunay: bool = False,
) -> torch.Tensor:
    """
    Map a closed surface of genus 0 onto a sphere, by conformalized
    mean-curvature flow run until it converges to a sphere (as LaPy's
    `tria_mean_curvature_flow`).

    The map is conformal: it preserves angles, not areas or distances.
    FreeSurfer's `mris_sphere` instead minimises the metric distortion
    of the inflated surface, so this map cannot replace FreeSurfer's
    `?h.sphere` in `mris_register`;
    [`unfold_sphere`][fiery.surf.functional.unfolding.unfold_sphere]
    starts from it and lowers its distortion of areas (by a factor of
    three on a white surface), without folds.

    The flow stops when a step moves the surface (scaled to the area of
    the unit sphere) by less than `rtol` in root mean square (weighted
    by vertex areas), or after `max_steps` steps. The result is then
    centred on 0 and each vertex is projected radially onto the sphere
    of radius `radius`.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    radius : float
        Radius of the sphere (FreeSurfer: 100 mm).
    step_size : float
        Time step, for a surface scaled to the area of the unit sphere
        (default: LaPy's step of 1 on a surface of unit area).
    max_steps : int
        Maximum number of steps.
    rtol : float
        Stop when a step moves the surface by less than this.
    tol : float
        Relative residual at which the conjugate gradient of each step
        stops (the flow does not converge if the steps are solved
        coarsely).
    max_iter : int
        Maximum number of conjugate-gradient iterations per step.
    solver : {'auto', 'direct', 'cg'}
        How to solve the system of each step: by factorising its matrix
        (`'direct'`: much faster, always on the CPU, needs SciPy and, on
        Linux, torch 2.0) or by conjugate gradient (`'cg'`). `'auto'`:
        direct if possible.
    delaunay : bool
        Build the stiffness matrix on the intrinsic Delaunay
        triangulation of the surface (see `inflate_cmcf`).
    mobius : bool
        Möbius-centre the map (see
        [`mobius_centre`][fiery.surf.functional.sphere.mobius_centre]),
        with the vertex areas of the input as masses: still conformal,
        with far less area distortion when the flow has crowded parts
        of the surface.
    check : bool
        Check first that the mesh is a topological sphere (see
        [`Topology.check_sphere`][fiery.surf.topology.Topology.check_sphere]).

    Returns
    -------
    sphere : (V, 3) tensor
        Vertices on the sphere of radius `radius` centred on 0.

    Raises
    ------
    ValueError
        With `check`, if the mesh is not closed, in one piece and of
        genus 0: the flow would not end on a sphere.
    """
    topology = as_topology(topology, len(coords))
    if check:
        topology.check_sphere()
    x, _, _ = normalize_area(coords, topology)

    direct = _use_direct(solver)
    flow = _cmcf_steps(x, step_size, tol, max_iter, topology, direct, delaunay)
    for step in range(max_steps):
        previous = x
        x, _, _, mass = next(flow)
        change = _rms_change(x, previous, mass[:, 0])
        logger.debug("Sphere: step %d, change %.2e", step + 1, change)
        if change < rtol:
            break
    else:
        logger.warning(
            "Sphere: no convergence after %d steps (change %.2e)",
            max_steps,
            change,
        )
    flow.close()

    x = x - centroid(x, topology)
    x = x.mul_(radius / x.norm(dim=-1, keepdim=True))
    if mobius:
        from .sphere import mobius_centre

        x = mobius_centre(x, vertex_areas(coords, topology))
    return x


def _rms_change(
    x: torch.Tensor, previous: torch.Tensor, weights: torch.Tensor
) -> float:
    """Root mean square of the motion of the vertices, weighted."""
    motion = x - previous
    squared = dot(motion, motion)
    return float(dot(squared, weights) / weights.sum()) ** 0.5


# ----------------------------------------------------------------------
# Spring and metric-distortion energies (Fischl et al., 1999)
# ----------------------------------------------------------------------


def edge_lengths(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Length of each edge, in the neighbour table of a topology.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    lengths : (..., V, K) tensor
        `|x[i] - x[neighbors[i, k]]|` (0 in padding entries).
    """
    nv = coords.shape[-2]
    topology = as_topology(topology, nv)
    table = pad_with_self(topology.neighbors.to(coords.device), nv)
    out = coords.new_empty(coords.shape[:-2] + tuple(table.shape))
    for k in range(table.shape[1]):
        offset = gather_rows(coords, table[:, k]).sub_(coords)
        out[..., k] = offset.norm(dim=-1)
    return out


def flatness(coords: torch.Tensor, topology: TopologyLike) -> torch.Tensor:
    """
    Mean distance from the neighbours of each vertex to its tangent
    plane, relative to the mean length of the edges.

    About 0.09 on a white surface, and 0.008 on FreeSurfer's
    `?h.inflated`.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    flatness : (...) tensor
    """
    nv = coords.shape[-2]
    topology = as_topology(topology, nv)
    normals = vertex_normals(coords, topology)
    # padding entries are the vertex itself: a zero offset
    table = pad_with_self(topology.neighbors.to(coords.device), nv)
    heights = lengths = coords.new_zeros(coords.shape[:-2])
    for k in range(table.shape[1]):
        offset = gather_rows(coords, table[:, k]).sub_(coords)
        heights = heights + dot(offset, normals).abs().sum(-1)
        lengths = lengths + offset.norm(dim=-1).sum(-1)
    return heights / lengths


def spring_energy(
    coords: torch.Tensor, topology: TopologyLike, grad: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Spring energy: `E = Σ_edges |x_i - x_j|² / (2 n)`, with `n` the
    number of edges.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    grad : bool
        Also return the gradient.

    Returns
    -------
    energy : (...) tensor
    gradient : (..., V, 3) tensor, if `grad`
        `Σ_j (x_i - x_j) / n`.
    """
    topology = as_topology(topology, coords.shape[-2])
    nb_edges = float(topology.degree.sum()) / 2
    degree = topology.degree.to(coords)
    # (deg_i x_i - Σ_j x_j) / n
    gradient = topology.neighbor_sum(coords).neg_().addcmul_(degree, coords)
    gradient.div_(nb_edges)
    # Σ_i Σ_j (x_i - x_j)·x_i counts each edge twice: Σ_edges |x_i - x_j|²
    energy = (gradient * coords).sum((-1, -2)) / 2
    return (energy, gradient) if grad else energy


def metric_distortion_energy(
    coords: torch.Tensor,
    lengths: torch.Tensor,
    topology: TopologyLike,
    grad: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Metric distortion: `E = Σ_edges (d_ij - d⁰_ij)² / (2 n)`, with `d`
    the lengths of the edges, `d⁰` their target lengths and `n` the
    number of edges.

    Parameters
    ----------
    coords : (..., V, 3) tensor
    lengths : (..., V, K) tensor
        Target lengths `d⁰` (see [`edge_lengths`][]; 0 in padding
        entries).
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    grad : bool
        Also return the gradient.

    Returns
    -------
    energy : (...) tensor
    gradient : (..., V, 3) tensor, if `grad`
        `Σ_j (d_ij - d⁰_ij) (x_i - x_j) / (d_ij n)`.
    """
    topology = as_topology(topology, coords.shape[-2])
    nb_edges = float(topology.degree.sum()) / 2
    current = edge_lengths(coords, topology)
    error = current - lengths  # 0 in padding entries
    # each edge is in the table twice
    energy = (error * error).sum((-1, -2)) / (4 * nb_edges)
    if not grad:
        return energy

    tiny = torch.finfo(coords.dtype).tiny
    weights = error.div_(current.clamp_min_(tiny))
    del current
    # (Σ_j w_ij) x_i - Σ_j w_ij x_j
    gradient = topology.neighbor_sum(coords, weights).neg_()
    gradient.addcmul_(weights.sum(-1, keepdim=True), coords)
    return energy, gradient.div_(nb_edges)


# ----------------------------------------------------------------------
# Energy descent (Fischl et al., 1999)
# ----------------------------------------------------------------------


def inflate_freesurfer(
    coords: torch.Tensor,
    topology: TopologyLike,
    averages: Sequence[int] = (8, 4, 2, 1),
    steps: int = 40,
    distortion: float = 0.1,
    step_size: float = 1.0,
    target_flatness: float = 0.008,
    reference: torch.Tensor | None = None,
) -> Inflated:
    """
    Inflate a surface by descent of a spring and a metric-distortion
    energy, with averaged gradients.

    Steps that would turn a triangle over, or halve its area, are
    shortened. Run far beyond the flatness of an inflated brain (e.g.
    on a surface that is already a sphere), the averaged gradients
    still slowly degrade the mesh: `target_flatness` and `steps` bound
    the run.

    The energy is `spring + distortion * metric` (see
    [`spring_energy`][] and [`metric_distortion_energy`][]; target
    lengths: those of the input). Each stage averages the gradient over
    the 1-ring `averages[i]` times, then runs `steps` steps of
    backtracking line search along it.

    Parameters
    ----------
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    averages : sequence[int]
        Number of averages of the gradient, at each stage.
    steps : int
        Number of steps per stage.
    distortion : float
        Weight of the metric distortion (FreeSurfer's `-dist`).
    step_size : float
        Initial step, relative to `n / (max degree)` (whose spring step
        moves each vertex to the centroid of its neighbours).
    target_flatness : float
        Stop when the [`flatness`][] of the surface reaches this value.
    reference : (V, 3) tensor, optional
        Coordinates of the surface whose edge lengths (scaled to the
        area of the input) the metric distortion keeps. Default: the
        input itself, which is the original surface when it is inflated
        directly. Pass the original surface when the input is not it,
        e.g. to refine an inflation from another method:
        `inflate_freesurfer(inflated, faces, reference=white)`.

    Returns
    -------
    inflated : Inflated
    """
    topology = as_topology(topology, len(coords))
    center, area = _centroid_and_area(coords, topology)
    if reference is None:
        target = edge_lengths(coords, topology)
    else:
        if not torch.is_tensor(reference) or reference.shape != coords.shape:
            raise TypeError(
                "reference must be the (V, 3) coordinates of the surface "
                "whose lengths are kept (e.g. the original surface), "
                f"got {type(reference).__name__}"
            )
        # lengths of the reference, scaled to the area of the input
        _, reference_area = _centroid_and_area(reference, topology)
        scale = (area / reference_area).sqrt()
        target = edge_lengths(reference, topology) * scale
    nb_edges = float(topology.degree.sum()) / 2
    base = nb_edges / float(topology.degree.max())

    def energy(
        y: torch.Tensor, grad: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        spring = spring_energy(y, topology, grad)
        metric = metric_distortion_energy(y, target, topology, grad)
        if not grad:
            return spring + distortion * metric
        value = spring[0] + distortion * metric[0]
        return value, spring[1].add_(metric[1], alpha=distortion)

    x = coords
    sulc = coords.new_zeros(len(coords))
    for nb_averages in averages:
        lr = step_size * base
        for _ in range(steps):
            if flatness(x, topology) <= target_flatness:
                return Inflated(x, sulc)

            value, gradient = energy(x, grad=True)
            direction = topology.smooth(gradient, nb_averages)
            slope = dot(direction.reshape(-1), gradient.reshape(-1))
            del gradient
            if slope <= 0:
                break

            moved, lr = _backtrack(
                energy, x, direction, value, slope, lr, 1e-6 * base, topology
            )
            if moved is None:
                break

            # sulcal depth: motion along the normal, -lr (direction · n)
            normals = vertex_normals(x, topology)
            sulc.add_(dot(direction, normals), alpha=-lr)
            x = _rescale(moved, topology, center, area)
            lr = min(1.5 * lr, 16 * step_size * base)  # stability
    return Inflated(x, sulc)


def _backtrack(
    energy: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    direction: torch.Tensor,
    value: torch.Tensor,
    slope: torch.Tensor,
    lr: float,
    min_lr: float,
    topology: TopologyLike,
) -> tuple[torch.Tensor | None, float]:
    """
    Backtracking line search along `-direction`: halve the step until the
    energy decreases enough (Armijo) and no triangle turns over or
    shrinks to less than half its area.

    Returns the moved surface (`None` if the step falls below `min_lr`)
    and the step.
    """
    before = face_normals(x, topology)
    half_squared = dot(before, before).mul_(0.5)
    while lr > min_lr:
        moved = torch.add(x, direction, alpha=-lr)
        flips = dot(face_normals(moved, topology), before) < half_squared
        if not bool(flips.any()):
            if energy(moved) <= value - 1e-4 * lr * slope:
                return moved, lr
        lr /= 2
    return None, lr


def _rescale(
    coords: torch.Tensor,
    topology: TopologyLike,
    center: torch.Tensor,
    area: torch.Tensor,
) -> torch.Tensor:
    """Move a surface to a centroid and scale it to an area."""
    current_center, current_area = _centroid_and_area(coords, topology)
    scale = (area / current_area).sqrt_()
    return (coords - current_center).mul_(scale).add_(center)
