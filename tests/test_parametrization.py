"""Boundary loops and flattening of disc-like patches."""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf import Topology
from fiery.surf._linalg import has_splu
from fiery.surf.functional import differential as D
from fiery.surf.functional import flatten_disc, icosphere, surface_area

F64 = torch.float64


def _cap(level: int = 3, height: float = -0.3):
    """A spherical cap (a disc), with its vertices renumbered."""
    x, f = icosphere(level, F64)
    faces = f[(x[f][..., 2] > height).all(-1)]
    used = torch.unique(faces)
    remap = torch.full((len(x),), -1, dtype=torch.long)
    remap[used] = torch.arange(len(used))
    return x[used], Topology(remap[faces])


def test_boundary_loops() -> None:
    coords, topology = _cap()
    (loop,) = topology.boundary_loops
    assert len(loop) == int(topology.boundary_vertices.sum())
    # consecutive vertices are boundary edges, in the faces' orientation
    pairs = set(map(tuple, topology.boundary_edges.tolist()))
    for a, b in zip(loop.tolist(), loop.roll(-1).tolist()):
        assert (min(a, b), max(a, b)) in pairs
    # counterclockwise seen from outside (+z): positive signed area
    xy = coords[loop][:, :2]
    signed = (
        xy[:, 0] * xy.roll(-1, 0)[:, 1] - xy.roll(-1, 0)[:, 0] * xy[:, 1]
    ).sum()
    assert float(signed) > 0
    _, faces = icosphere(1)
    assert Topology(faces).boundary_loops == []


@pytest.mark.parametrize("weights", ["uniform", "cotangent"])
@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_flatten_disc(weights: str, solver: str) -> None:
    if solver == "direct" and not has_splu():
        pytest.skip("needs SciPy and, on Linux, torch 2.0")
    coords, topology = _cap(3)
    uv = flatten_disc(coords, topology, weights, solver)
    distortion = D.distortion(coords, uv, topology)
    assert bool((distortion.area > 0).all())  # no flipped triangle
    (loop,) = topology.boundary_loops
    radius = math.sqrt(float(surface_area(coords, topology)) / math.pi)
    assert torch.allclose(
        uv[loop].norm(dim=-1), torch.full((len(loop),), radius, dtype=F64)
    )
    if weights == "cotangent":
        assert float(distortion.conformal.mean()) < 1.1


def test_flatten_disc_checks() -> None:
    coords, topology = _cap(3, height=-2.0)  # the whole sphere
    with pytest.raises(ValueError):
        flatten_disc(coords, topology)
    coords, topology = _cap(3)
    with pytest.raises(ValueError):
        flatten_disc(coords, topology, weights="other")
