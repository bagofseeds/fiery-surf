"""
Distances between surfaces: how far each surface is from another, and
the usual summaries (Hausdorff distance and its percentiles, average
symmetric surface distance, Chamfer distance), for instance to evaluate
surface reconstructions.

Distances are measured from the vertices of each surface to the closest
point of the other surface (not to its vertices: see
[`locate`][fiery.surf.functional.barycentric.locate]), in both
directions. Means and percentiles are weighted by the areas of the
vertices (`weighted=True`), so that they estimate integrals over the
surfaces rather than averages over vertices, which would favour finely
meshed regions.

- Hausdorff distance: the largest distance, in either direction;
- its `p`-th percentile (e.g. HD95): the larger of the two directional
  percentiles (as MONAI computes it);
- average symmetric surface distance (ASSD): the mean of the distances
  of both directions together;
- Chamfer distance: the sum of the mean squared distances of the two
  directions.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ..topology import TopologyLike, as_topology
from .barycentric import locate
from .geometry import vertex_areas

__all__ = ["SurfaceComparison", "compare_surfaces", "point_to_surface"]


class SurfaceComparison(NamedTuple):
    """Distances between two surfaces (see [`compare_surfaces`][])."""

    forward: torch.Tensor
    """`(V1,)` distance from each vertex of the first surface to the
    second."""

    backward: torch.Tensor
    """`(V2,)` distance from each vertex of the second surface to the
    first."""

    hausdorff: torch.Tensor
    """`()` largest distance, in either direction."""

    percentile: torch.Tensor
    """`()` larger of the two directional percentiles (e.g. HD95)."""

    assd: torch.Tensor
    """`()` average symmetric surface distance."""

    chamfer: torch.Tensor
    """`()` sum of the mean squared distances of both directions."""


def point_to_surface(
    points: torch.Tensor, coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Distance from points to the closest point of a surface.

    Parameters
    ----------
    points : (N, 3) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.

    Returns
    -------
    distance : (N,) tensor
    """
    return locate(points, coords, topology, "closest").distance


def _weighted_percentile(
    values: torch.Tensor, weights: torch.Tensor, q: float
) -> torch.Tensor:
    """The smallest value below which a fraction `q` of the weight is."""
    order = torch.argsort(values)
    cumulative = torch.cumsum(weights[order], 0)
    cumulative = cumulative / cumulative[-1]
    target = cumulative.new_tensor([q / 100])
    index = int((cumulative < target).sum())
    return values[order][min(index, len(values) - 1)]


def compare_surfaces(
    coords1: torch.Tensor,
    topology1: TopologyLike,
    coords2: torch.Tensor,
    topology2: TopologyLike,
    percentile: float = 95.0,
    weighted: bool = True,
) -> SurfaceComparison:
    """
    Distances between two surfaces and their summaries (see the
    [module][fiery.surf.functional.comparison]).

    Parameters
    ----------
    coords1 : (V1, 3) tensor
    topology1 : Topology or (F1, 3) integer tensor
    coords2 : (V2, 3) tensor
    topology2 : Topology or (F2, 3) integer tensor
    percentile : float
        Percentile of the robust Hausdorff distance (95: HD95).
    weighted : bool
        Weight vertices by their areas (else, all the same).

    Returns
    -------
    comparison : SurfaceComparison
    """
    topology1 = as_topology(topology1, len(coords1))
    topology2 = as_topology(topology2, len(coords2))
    forward = point_to_surface(coords1, coords2, topology2)
    backward = point_to_surface(coords2, coords1, topology1)
    if weighted:
        w1 = vertex_areas(coords1, topology1).to(forward)
        w2 = vertex_areas(coords2, topology2).to(backward)
    else:
        w1, w2 = torch.ones_like(forward), torch.ones_like(backward)
    hausdorff = torch.max(forward.max(), backward.max())
    robust = torch.max(
        _weighted_percentile(forward, w1, percentile),
        _weighted_percentile(backward, w2, percentile),
    )
    assd = ((w1 * forward).sum() + (w2 * backward).sum()) / (
        w1.sum() + w2.sum()
    )
    chamfer = (w1 * forward**2).sum() / w1.sum() + (
        w2 * backward**2
    ).sum() / w2.sum()
    return SurfaceComparison(
        forward, backward, hausdorff, robust, assd, chamfer
    )
