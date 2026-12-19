"""
Exact nearest vertices of point clouds, with a spatial grid.

The vertices are sorted into the cells of a uniform grid. The nearest
vertex of a point is searched in the `3 × 3 × 3` cells around the point's
cell: if it is closer than the size of a cell, no vertex outside these
cells can be closer, and it is exact. Points for which this does not
hold are searched again on grids 4 and 16 times coarser, then, if still
unresolved (far from every vertex), exhaustively. Everything is sorting
and vectorised arithmetic, on any device.
"""

from __future__ import annotations

import torch

from .._compat import amin, floor_divide, searchsorted

__all__ = ["nearest_vertex"]

#: Points searched at once.
_BLOCK = 1 << 14


def _first_per_group(group: torch.Tensor, value: torch.Tensor, size: int):
    """Position of the smallest value of each group (-1 if empty)."""
    out = torch.full((size,), -1, dtype=torch.long, device=group.device)
    if len(group) == 0:
        return out
    rank = torch.empty_like(group)
    rank[torch.argsort(value)] = torch.arange(len(value), device=group.device)
    order = torch.argsort(group * len(value) + rank)
    sorted_group = group[order]
    head = torch.ones_like(sorted_group, dtype=torch.bool)
    head[1:] = sorted_group[1:] != sorted_group[:-1]
    out[sorted_group[head]] = order[head]
    return out


def _grid(coords: torch.Tensor, lower: torch.Tensor, cell: float):
    grid = torch.floor((coords - lower) / cell).long()
    size = grid.max(0).values + 3
    key = (grid[:, 0] * size[1] + grid[:, 1]) * size[2] + grid[:, 2]
    key, order = key.sort()
    return key, order, size


def _search(
    block: torch.Tensor,
    coords: torch.Tensor,
    lower: torch.Tensor,
    cell: float,
    grid: tuple,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Nearest vertex in the 27 cells around each point (inf if none)."""
    key_v, order, size = grid
    device = coords.device
    nb = len(block)
    step = torch.arange(27, device=device)
    offsets = (
        torch.stack(
            [floor_divide(step, 9), floor_divide(step, 3) % 3, step % 3], -1
        )
        - 1
    )
    grid_p = torch.floor((block - lower) / cell).long()
    cells = grid_p[:, None, :] + offsets[None]  # (B, 27, 3)
    inside = ((cells >= 0) & (cells < size)).all(-1)
    keys = (cells[..., 0] * size[1] + cells[..., 1]) * size[2] + cells[..., 2]
    first = searchsorted(key_v, keys.reshape(-1))
    last = searchsorted(key_v, keys.reshape(-1) + 1)
    counts = (last - first) * inside.reshape(-1).long()
    query = torch.arange(nb, device=device).repeat_interleave(27)
    query = query.repeat_interleave(counts)
    starts = first.repeat_interleave(counts)
    within = torch.arange(len(starts), device=device) - (
        torch.cumsum(counts, 0) - counts
    ).repeat_interleave(counts)
    candidate = order[starts + within]
    dist = (coords[candidate] - block[query]).norm(dim=-1)
    best = _first_per_group(query, dist, nb)
    found = best >= 0
    index = torch.zeros(nb, dtype=torch.long, device=device)
    distance = torch.full(
        (nb,), float("inf"), dtype=coords.dtype, device=device
    )
    index[found] = candidate[best[found]]
    distance[found] = dist[best[found]]
    return index, distance


def nearest_vertex(
    points: torch.Tensor,
    coords: torch.Tensor,
    cell: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Nearest vertex of each point (exactly; see the
    [module][fiery.surf.functional.nearest]).

    Parameters
    ----------
    points : (N, 3) tensor
    coords : (V, 3) tensor
    cell : float, optional
        Size of the cells of the finest grid (default: about two
        vertices per cell for vertices spread on a surface).

    Returns
    -------
    index : (N,) int64 tensor
    distance : (N,) tensor
    """
    points = points.to(coords)
    nv = len(coords)
    lower = amin(torch.cat([coords, points]), 0)
    if cell is None:
        extent = float((coords.max(0).values - coords.min(0).values).max())
        # a surface of V vertices in a box of side L: cells of side
        # L sqrt(2 / V) hold about two
        cell = max(extent * (2.0 / max(nv, 1)) ** 0.5, 1e-12)
    index = torch.zeros(len(points), dtype=torch.long, device=coords.device)
    distance = torch.full(
        (len(points),), float("inf"), dtype=coords.dtype, device=coords.device
    )
    todo = torch.arange(len(points), device=coords.device)
    for scale in (1, 4, 16):
        if len(todo) == 0:
            break
        size = cell * scale
        grid = _grid(coords, lower, size)
        for start in range(0, len(todo), _BLOCK):
            part = todo[start : start + _BLOCK]
            found, dist = _search(points[part], coords, lower, size, grid)
            better = dist < distance[part]
            index[part[better]] = found[better]
            distance[part[better]] = dist[better]
        # exact once closer than a cell
        todo = todo[distance[todo] > size]
    for start in range(0, len(todo), _BLOCK):
        part = todo[start : start + _BLOCK]
        distance[part], index[part] = torch.cdist(points[part], coords).min(-1)
    return index, distance
