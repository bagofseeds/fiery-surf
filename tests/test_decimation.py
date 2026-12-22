"""Decimation by quadric-error edge collapses, and decimation pyramids."""

from __future__ import annotations

import math

import torch

import fiery.surf as fs
from fiery.surf import MeshPyramid, Topology
from fiery.surf.functional import (
    icosphere,
    mass,
    self_intersections,
    signed_distance,
    stiffness,
    surface_area,
)
from fiery.surf.functional.decimation import decimate
from fiery.surf.functional.operators import VertexOperator
from fiery.surf.multigrid import Multigrid

F64 = torch.float64


def _bumpy(level: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    x, faces = icosphere(level, F64)
    wave = torch.sin(5 * x[:, :1]) * torch.cos(4 * x[:, 1:2])
    return x * (1 + 0.1 * wave), faces


def _torus(n: int = 30, m: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    u = torch.arange(n, dtype=F64)[:, None] * 2 * math.pi / n
    v = torch.arange(m, dtype=F64)[None] * 2 * math.pi / m
    radius = 2 + torch.cos(v)
    points = torch.stack(
        [
            radius * torch.cos(u),
            radius * torch.sin(u),
            torch.sin(v).expand(n, m),
        ],
        -1,
    ).reshape(-1, 3)
    faces = []
    for i in range(n):
        for j in range(m):
            a, b = i * m + j, ((i + 1) % n) * m + j
            c, d = ((i + 1) % n) * m + (j + 1) % m, i * m + (j + 1) % m
            faces += [[a, b, c], [a, c, d]]
    return points, torch.tensor(faces)


def test_decimate_sphere() -> None:
    coords, faces = _bumpy(4)
    result = decimate(coords, faces, 0.2)
    assert len(result.coords) == round(0.2 * len(coords))
    topology = Topology(result.faces, len(result.coords))
    assert topology.is_closed and topology.is_oriented
    assert topology.genus == 0 and topology.nb_components == 1
    assert len(self_intersections(result.coords, result.faces).pairs) == 0
    ratio = surface_area(result.coords, result.faces) / surface_area(
        coords, faces
    )
    assert abs(float(ratio) - 1) < 0.01
    distance = signed_distance(coords, result.coords, result.faces).abs()
    assert float(distance.mean()) < 0.005 and float(distance.max()) < 0.05
    # every original vertex maps to a vertex, every vertex is an image
    assert int(result.vertex_map.min()) == 0
    assert len(torch.unique(result.vertex_map)) == len(result.coords)


def test_decimate_keeps_genus_and_boundaries() -> None:
    points, faces = _torus()
    result = decimate(points, faces, 80)
    topology = Topology(result.faces, len(result.coords))
    assert (
        len(result.coords) == 80 and topology.genus == 1 and topology.is_closed
    )
    # an open cap: its boundary is kept
    x, f = icosphere(3, F64)
    cap = f[(x[f][..., 2] > 0).all(-1)]
    used = torch.unique(cap)
    remap = torch.full((len(x),), -1, dtype=torch.long)
    remap[used] = torch.arange(len(used))
    coords, cap = x[used], remap[cap]
    before = Topology(cap)
    result = decimate(coords, cap, 0.5)
    after = Topology(result.faces, len(result.coords))
    assert after.nb_boundaries == 1 and after.genus == 0
    assert int(after.boundary_vertices.sum()) == int(
        before.boundary_vertices.sum()
    )


def test_decimation_pyramid_and_multigrid() -> None:
    coords, faces = _bumpy(5)
    pyramid, vertices = MeshPyramid.decimations(coords, faces, 3)
    sizes = [t.nb_vertices for t in pyramid.levels]
    assert sizes[-1] == len(coords) and sizes[0] < sizes[1] < sizes[2]
    # interpolation of coordinates is close to the fine surface
    up = pyramid.upsample(vertices[1], 1)
    assert float((up - vertices[2]).norm(dim=-1).max()) < 0.05
    operators, diagonals = [], []
    for level, v in enumerate(vertices):
        s = stiffness(v, pyramid[level])
        m = mass(v, pyramid[level], lumped=True).diagonal
        op = VertexOperator(s.diagonal + 1e-3 * m, s.weights, pyramid[level])
        operators.append(op)
        diagonals.append(op.diagonal[:, None].clone())
    mg = Multigrid(pyramid, operators, diagonals)
    torch.manual_seed(0)
    b = torch.randn(len(coords), 1, dtype=F64)
    x, iterations = mg.solve(b, tol=1e-8, return_iterations=True)
    assert iterations < 30
    assert float((operators[-1](x) - b).norm() / b.norm()) < 1e-8


def test_mesh_decimate() -> None:
    mesh = fs.Mesh(*_bumpy(3))
    coarse, vertex_map = mesh.decimate(0.5)
    assert isinstance(coarse, fs.Mesh) and coarse.topology.genus == 0
    assert vertex_map.shape == (mesh.nb_vertices,)


def test_decimate_far_from_the_origin() -> None:
    """Quadrics are centred: single precision is enough at any offset."""
    coords, faces = _bumpy(4)
    coords = coords.float() * 100
    offset = torch.tensor([1000.0, -2000.0, 500.0])
    there = decimate(coords + offset, faces, 0.2)
    assert len(there.coords) == round(0.2 * len(coords))
    distance = signed_distance(
        coords.double(), (there.coords - offset).double(), there.faces
    ).abs()
    assert float(distance.mean()) < 0.5 and float(distance.max()) < 5
    # vertices that were not merged are exactly where they were
    there = decimate(coords + offset, faces, 0.8)
    alone = torch.bincount(there.vertex_map)[there.vertex_map] == 1
    assert bool(alone.any())
    assert torch.equal(
        there.coords[there.vertex_map[alone]], (coords + offset)[alone]
    )
