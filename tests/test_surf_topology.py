"""
Tests of mesh connectivity (`fiery.surf.topology`, `ico`) and normals.
"""

from __future__ import annotations

import hashlib

import pytest
import torch

from fiery.surf._compat import TORCH_VERSION
from fiery.surf.functional import (
    face_normals,
    icosphere,
    iter_icospheres,
    vertex_normals,
)
from fiery.surf.topology import MeshMap, Topology, padded_table, subdivide


def _ring(faces: torch.Tensor, nv: int) -> list[set[int]]:
    ring: list[set[int]] = [set() for _ in range(nv)]
    for a, b, c in faces.tolist():
        for i, j in ((a, b), (b, c), (c, a)):
            ring[i].add(j)
            ring[j].add(i)
    return ring


# --- topology -------------------------------------------------------------


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_icosphere_invariants(level: int) -> None:
    vertices, faces = icosphere(level, torch.float64)
    nv, nf = 10 * 4**level + 2, 20 * 4**level
    assert vertices.shape == (nv, 3) and faces.shape == (nf, 3)
    assert torch.allclose(
        vertices.norm(dim=-1), torch.ones(nv, dtype=torch.float64)
    )
    topo = Topology(faces)
    edges = topo.edges
    assert nv - len(edges) + nf == 2  # Euler characteristic of a sphere
    # closed, consistently oriented: each directed edge appears once
    directed = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    assert len(torch.unique(directed, dim=0)) == 3 * nf
    # outward triangles (counterclockwise seen from outside)
    centers = vertices[faces].mean(1)
    assert (face_normals(vertices, faces) * centers).sum(-1).min() > 0
    degree = topo.degree[:, 0]
    assert int((degree == 5).sum()) == 12
    assert bool(((degree == 5) | (degree == 6)).all())


def test_icosphere_is_nested() -> None:
    vertices = [v for v, _, _ in iter_icospheres(3, torch.float64)]
    for coarse, fine in zip(vertices[:-1], vertices[1:]):
        assert torch.equal(fine[: len(coarse)], coarse)


def test_padded_table() -> None:
    rows = torch.tensor([2, 0, 2, 2, 0])
    cols = torch.tensor([5, 1, 3, 4, 0])
    table, counts = padded_table(rows, cols, 4)
    assert counts.tolist() == [2, 0, 3, 0]
    assert table.tolist() == [[0, 1, 0], [0, 0, 0], [3, 4, 5], [0, 0, 0]]
    table, _ = padded_table(rows, cols, 4, fill=-1)
    assert table.tolist() == [[0, 1, -1], [-1] * 3, [3, 4, 5], [-1] * 3]


def test_neighbor_sum_and_mean() -> None:
    _, faces = icosphere(2)
    topo = Topology(faces)
    nv = topo.nb_vertices
    ring = _ring(faces, nv)
    x = torch.randn(2, nv, 4, dtype=torch.float64)
    ref_sum = torch.stack([x[:, sorted(r)].sum(1) for r in ring], 1)
    assert torch.allclose(topo.neighbor_sum(x), ref_sum)
    deg = torch.tensor([len(r) for r in ring], dtype=torch.float64)[:, None]
    assert torch.allclose(topo.neighbor_mean(x), ref_sum / deg)
    with_self = topo.neighbor_mean(x, self_loops=True)
    assert torch.allclose(with_self, (ref_sum + x) / (deg + 1))


def test_neighbor_sum_sparse_matches_gathers() -> None:
    """The CPU sparse product gives the sum of the gathered rows."""
    _, faces = icosphere(3)
    topo = Topology(faces)
    x = torch.randn(3, topo.nb_vertices, 5)
    padded = torch.cat([x, x.new_zeros(3, 1, 5)], -2)
    ref = sum(
        padded.index_select(-2, topo.neighbors[:, k])
        for k in range(topo.neighbors.shape[1])
    )
    assert torch.allclose(topo.neighbor_sum(x), ref, atol=1e-5)
    # batch-free input, and a dtype without the sparse path
    assert torch.allclose(topo.neighbor_sum(x[0]), ref[0], atol=1e-5)
    if TORCH_VERSION >= (1, 10):  # CPU bfloat16 gathers
        half = topo.neighbor_sum(x.to(torch.bfloat16)).float()
        assert torch.allclose(half, ref, atol=0.2, rtol=0.05)


def test_subdivide_map() -> None:
    _, faces = icosphere(1)
    coarse = Topology(faces)
    fine, link = subdivide(coarse)
    nv = coarse.nb_vertices
    # one vertex per edge, in the order in which the triangles have them
    edges = []
    for a, b, c in faces.tolist():
        for edge in ((c, a), (b, c), (a, b)):
            if sorted(edge) not in edges:
                edges.append(sorted(edge))
    edges = torch.tensor(edges)
    assert len(edges) == len(coarse.edges)
    assert fine.nb_vertices == nv + len(edges)
    x = torch.randn(nv, 3, dtype=torch.float64)
    up = link.upsample(x)
    assert torch.equal(up[:nv], x)
    assert torch.allclose(up[nv:], x[edges].mean(1))
    # pooling: each coarse vertex, max over itself and its edge midpoints
    y = torch.randn(fine.nb_vertices, 5)
    pooled = link.pool(y)
    for v in range(nv):
        ids = [v] + [
            nv + e for e, (i, j) in enumerate(edges.tolist()) if v in (i, j)
        ]
        assert torch.equal(pooled[v], y[ids].max(0).values)
    # unpooling: coarse vertices copied, midpoints take the max of the ends
    unpooled = link.unpool(x)
    assert torch.equal(unpooled[:nv], x)
    assert torch.equal(unpooled[nv:], x[edges].max(1).values)
    assert torch.equal(link.unpool(x, "min")[nv:], x[edges].min(1).values)


@pytest.mark.parametrize(
    "level, digest", [(5, "190a5f3f846d2a64"), (6, "aedeee238a28dc7f")]
)
def test_icosphere_is_that_of_freesurfer(level: int, digest: str) -> None:
    """Triangles of `?h.sphere.reg` of fsaverage5 and fsaverage6 (hash of
    the array that nibabel reads), and their first vertices. (Level 7 is
    fsaverage's: checked against TemplateFlow's `tpl-fsaverage` sphere.)"""
    vertices, faces = icosphere(level, torch.float64)
    data = faces.numpy().astype("<i4").tobytes()
    assert hashlib.sha256(data).hexdigest().startswith(digest)
    expected = torch.tensor(
        [
            [0, 0, 1],
            [0.2764, -0.8507, 0.4472],
            [0.8944, 0, 0.4472],
            [0.2764, 0.8507, 0.4472],
        ],
        dtype=torch.float64,
    )
    assert torch.allclose(vertices[:4], expected, atol=1e-4, rtol=0)


def test_mesh_map_from_pairs() -> None:
    coarse = torch.tensor([0, 0, 1, 1, 1])
    fine = torch.tensor([0, 2, 1, 2, 3])
    link = MeshMap(coarse, fine, 2, 4)
    y = torch.randn(4, 2)
    assert torch.equal(link.pool(y)[0], y[[0, 2]].max(0).values)
    assert torch.equal(link.pool(y)[1], y[[1, 2, 3]].max(0).values)
    x = torch.randn(2, 2)
    assert torch.equal(link.unpool(x)[2], x.max(0).values)
    assert torch.equal(link.unpool(x)[3], x[1])
    with pytest.raises(ValueError):
        link.upsample(x)


def test_topology_tables_follow_module_but_not_state_dict() -> None:
    _, faces = icosphere(1)
    coarse = Topology(faces)
    fine, link = subdivide(coarse)
    fine.build()
    net = torch.nn.ModuleList([coarse, fine, link])
    assert net.state_dict() == {}
    assert net.to(torch.float64) is net  # moved in place, as modules are
    assert link.weight.dtype == torch.float64
    assert fine.neighbors.dtype == torch.int64
    assert fine.degree.dtype == torch.float64


# --- vertex operations ----------------------------------------------------


def test_vertex_normals() -> None:
    vertices, faces = icosphere(2, torch.float64)
    vertices = vertices * torch.tensor([1.0, 2.0, 0.5], dtype=torch.float64)
    normals = vertex_normals(vertices, faces)
    ref = torch.zeros_like(vertices)
    for f in faces.tolist():
        v0, v1, v2 = vertices[f]
        n = torch.cross(v1 - v0, v2 - v0, dim=-1)
        for i in f:
            ref[i] += n
    ref = ref / ref.norm(dim=-1, keepdim=True)
    assert torch.allclose(normals, ref)
    unit = vertex_normals(vertices, faces, area_weighted=False)
    assert torch.allclose(
        unit.norm(dim=-1), torch.ones(len(vertices), dtype=torch.float64)
    )
    batched = vertex_normals(torch.stack([vertices, -vertices]), faces)
    assert torch.allclose(batched[0], normals)
    assert torch.allclose(batched[1], normals)  # point reflection flips twice


# --- layers ---------------------------------------------------------------


# --- vertex flow ------------------------------------------------------------


def test_mesh_ops_autograd() -> None:
    """In-place accumulations keep the graph valid: gradients of
    `neighbor_sum`, `upsample` and `vertex_normals` (double, finite
    differences)."""
    torch.manual_seed(0)
    _, faces = icosphere(1)
    coarse = Topology(faces)
    _, link = subdivide(coarse)
    x = torch.randn(coarse.nb_vertices, 2, dtype=torch.float64)
    x.requires_grad_()
    assert torch.autograd.gradcheck(coarse.neighbor_sum, (x,))
    assert torch.autograd.gradcheck(link.upsample, (x,))
    verts, faces = icosphere(1)
    verts = verts.double().requires_grad_()
    for eps in (0, 1e-3):
        assert torch.autograd.gradcheck(
            lambda v, eps=eps: vertex_normals(v, faces, eps=eps), (verts,)
        )
        with torch.no_grad():
            ref = vertex_normals(verts, faces, eps=eps)
        assert torch.allclose(vertex_normals(verts, faces, eps=eps), ref)
