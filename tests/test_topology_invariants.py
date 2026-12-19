"""
Topological invariants of `Topology` (boundary, orientation, components,
Euler characteristic, genus), and its tensor-like `.to()`.
"""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf.functional import icosphere, spherize
from fiery.surf.topology import Topology


def _grid(n: int, m: int, wrap_i: bool, wrap_j: bool) -> torch.Tensor:
    """Faces of an `n × m` grid of vertices, split into triangles, whose
    rows and columns may wrap around (both: a torus; one: a cylinder;
    none: a disc)."""
    faces = []
    for i in range(n if wrap_i else n - 1):
        for j in range(m if wrap_j else m - 1):
            a = i * m + j
            b = ((i + 1) % n) * m + j
            c = ((i + 1) % n) * m + (j + 1) % m
            d = i * m + (j + 1) % m
            faces += [[a, b, c], [a, c, d]]
    return torch.tensor(faces)


def _torus(n: int = 8, m: int = 6) -> tuple[torch.Tensor, torch.Tensor]:
    faces = _grid(n, m, True, True)
    u = torch.arange(n, dtype=torch.float64)[:, None] * 2 * math.pi / n
    v = torch.arange(m, dtype=torch.float64)[None, :] * 2 * math.pi / m
    radius = 2 + torch.cos(v)
    coords = torch.stack(
        [
            radius * torch.cos(u),
            radius * torch.sin(u),
            torch.sin(v).expand(n, m),
        ],
        -1,
    )
    return coords.reshape(-1, 3), faces


def test_sphere() -> None:
    _, faces = icosphere(2)
    topology = Topology(faces)
    assert topology.is_closed
    assert topology.is_edge_manifold
    assert topology.is_oriented
    assert topology.nb_components == 1
    assert topology.nb_boundaries == 0
    assert len(topology.boundary_edges) == 0
    assert not bool(topology.boundary_vertices.any())
    assert topology.euler_characteristic == 2
    assert topology.genus == 0
    assert bool((topology.edge_counts == 2).all())
    topology.check_sphere()


def test_torus() -> None:
    topology = Topology(_grid(8, 6, True, True))
    assert topology.is_closed
    assert topology.is_oriented
    assert topology.euler_characteristic == 0
    assert topology.genus == 1
    with pytest.raises(ValueError, match="genus"):
        topology.check_sphere()


def test_double_torus_from_two_tori() -> None:
    """Two tori, apart: two components, total genus 2."""
    faces = _grid(8, 6, True, True)
    topology = Topology(torch.cat([faces, faces + 48]))
    assert topology.nb_components == 2
    assert topology.euler_characteristic == 0
    assert topology.genus == 2
    labels = topology.components
    assert torch.equal(labels[:48], torch.zeros(48, dtype=torch.long))
    assert torch.equal(labels[48:], torch.ones(48, dtype=torch.long))


def test_disc_and_cylinder() -> None:
    disc = Topology(_grid(5, 4, False, False))
    assert not disc.is_closed
    assert disc.is_edge_manifold
    assert disc.nb_boundaries == 1
    assert disc.euler_characteristic == 1
    assert disc.genus == 0
    # the boundary of a 5 × 4 grid: its 2 × (4 + 3) outer edges
    assert len(disc.boundary_edges) == 14
    assert int(disc.boundary_vertices.sum()) == 14
    with pytest.raises(ValueError, match="closed"):
        disc.check_sphere()

    cylinder = Topology(_grid(6, 4, True, False))
    assert cylinder.nb_boundaries == 2
    assert cylinder.euler_characteristic == 0
    assert cylinder.genus == 0


def test_orientation_and_manifoldness() -> None:
    _, faces = icosphere(1)
    flipped = faces.clone()
    flipped[0] = flipped[0].flip(0)
    assert not Topology(flipped).is_oriented
    # a third triangle on an edge of a tetrahedron
    tetra = torch.tensor([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
    assert Topology(tetra).genus == 0
    fin = Topology(torch.cat([tetra, torch.tensor([[0, 1, 4]])]))
    assert not fin.is_edge_manifold
    assert not fin.is_closed
    with pytest.raises(ValueError, match="manifold"):
        _ = fin.genus


def test_unused_vertices_are_ignored() -> None:
    """Vertices in no triangle do not change the invariants, but are
    components of their own in `components`."""
    _, faces = icosphere(1)
    topology = Topology(faces, nb_vertices=45)
    assert topology.genus == 0
    assert topology.nb_components == 1
    assert topology.euler_characteristic == 2
    assert not bool(topology.used_vertices[42:].any())
    assert topology.components[42:].tolist() == [1, 2, 3]


def test_spherize_checks_topology() -> None:
    coords, faces = _torus()
    with pytest.raises(ValueError, match="genus"):
        spherize(coords, faces)


def test_to_is_like_tensors() -> None:
    _, faces = icosphere(1)
    topology = Topology(faces).build()
    # nothing to do: the same object
    assert topology.to("cpu") is topology
    assert topology.cpu() is topology
    # a copy: the original is left as it was
    double = topology.to(torch.float64)
    assert double is not topology
    assert double.degree.dtype == torch.float64
    assert topology.degree.dtype == torch.float32
    assert double.faces is topology.faces  # integer tables are shared
    assert double.nb_vertices == topology.nb_vertices
    assert double.genus == 0
