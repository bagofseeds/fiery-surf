"""
Clusters of vertices: the connected components of a mask on a surface
(e.g. of a thresholded statistical map, or of a parcel), with their
sizes and areas.
"""

from __future__ import annotations

from typing import NamedTuple

import torch

from ..topology import TopologyLike, _connected_roots, as_topology
from .geometry import vertex_areas

__all__ = ["Clusters", "clusters"]


class Clusters(NamedTuple):
    """Connected components of a mask (see [`clusters`][])."""

    labels: torch.Tensor
    """`(V,)` cluster of each vertex (0 for the largest, ...; -1 outside
    the mask)."""

    sizes: torch.Tensor
    """`(K,)` number of vertices of each cluster."""

    areas: torch.Tensor | None
    """`(K,)` area of each cluster (sum of its vertex areas), if the
    coordinates were given."""


def clusters(
    mask: torch.Tensor,
    topology: TopologyLike,
    coords: torch.Tensor | None = None,
) -> Clusters:
    """
    Connected components of a mask of vertices (two vertices of the mask
    are connected if an edge of the mesh joins them), numbered by
    decreasing area (or size, without coordinates).

    Parameters
    ----------
    mask : (V,) boolean tensor
    topology : Topology or (F, 3) integer tensor
        The mesh, or its faces.
    coords : (V, 3) tensor, optional
        Vertices, for the areas.

    Returns
    -------
    clusters : Clusters
    """
    mask = torch.as_tensor(mask).bool()
    nv = len(mask)
    topology = as_topology(topology, nv)
    edges = topology.edges.to(mask.device)
    inside = mask[edges[:, 0]] & mask[edges[:, 1]]
    roots = _connected_roots(edges[inside], nv).to(mask.device)
    labels = torch.full((nv,), -1, dtype=torch.long, device=mask.device)
    if not bool(mask.any()):
        empty = torch.zeros(0, dtype=torch.long, device=mask.device)
        return Clusters(
            labels, empty, None if coords is None else empty.to(coords)
        )
    _, inverse = torch.unique(roots[mask], return_inverse=True)
    count = int(inverse.max()) + 1
    sizes = torch.bincount(inverse, minlength=count)
    areas = None
    if coords is not None:
        weights = vertex_areas(coords, topology)[mask.to(coords.device)]
        areas = torch.zeros(count, dtype=coords.dtype, device=coords.device)
        areas.index_add_(0, inverse.to(coords.device), weights)
        key = areas
    else:
        key = sizes.to(torch.float64)
    order = torch.argsort(key, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(count, device=order.device)
    labels[mask] = rank.to(mask.device)[inverse]
    sizes = sizes[order.to(sizes.device)]
    if areas is not None:
        areas = areas[order.to(areas.device)]
    return Clusters(labels, sizes, areas)
