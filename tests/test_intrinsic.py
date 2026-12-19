"""Intrinsic Delaunay triangulations and their Laplacian."""

from __future__ import annotations

import torch

from fiery.surf import Topology
from fiery.surf.functional import (
    cotangents,
    icosphere,
    stiffness,
    surface_area,
)
from fiery.surf.functional.intrinsic import (
    _areas,
    cotangents_from_lengths,
    intrinsic_delaunay,
)

F64 = torch.float64


def _folded(level: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """A sphere with deep, narrow sulci: many obtuse triangles."""
    x, faces = icosphere(level, F64)
    lon = torch.atan2(x[:, 1], x[:, 0])
    lat = torch.asin(x[:, 2].clamp(-1, 1))
    depth = 0.35 * torch.relu(torch.sin(9 * lon) * torch.cos(7 * lat)) ** 0.5
    return 60 * x * (1 - depth[:, None]), faces


def test_cotangents_from_lengths() -> None:
    coords, faces = _folded(2)
    corners = coords[faces]
    lengths = torch.stack(
        [
            (corners[:, 2] - corners[:, 1]).norm(dim=-1),
            (corners[:, 0] - corners[:, 2]).norm(dim=-1),
            (corners[:, 1] - corners[:, 0]).norm(dim=-1),
        ],
        -1,
    )
    assert torch.allclose(
        cotangents_from_lengths(lengths), cotangents(coords, faces)
    )


def test_intrinsic_delaunay() -> None:
    coords, faces = _folded(4)
    before = stiffness(coords, faces)
    result = intrinsic_delaunay(coords, faces)
    topology = Topology(result.faces, len(coords))
    # the same vertices and surface, a valid triangulation
    assert result.faces.shape == faces.shape
    assert topology.is_edge_manifold and topology.is_closed
    assert topology.is_oriented and topology.genus == 0
    area = surface_area(coords, faces)
    assert torch.allclose(_areas(result.lengths).sum(), area)
    # (nearly) all edges Delaunay: non-negative weights
    after = stiffness(coords, faces, delaunay=True)
    bad_before = int((before.weights > 1e-12).sum()) // 2
    bad_after = int((after.weights > 1e-12).sum()) // 2
    assert bad_before > 100 and bad_after == result.remaining
    assert bad_after < bad_before / 20
    # still a Laplacian: symmetric, constants in its null space
    ones = torch.ones(len(coords), 1, dtype=F64)
    assert after(ones).abs().max() < 1e-9
    dense = after.to_sparse().to_dense()
    assert torch.allclose(dense, dense.T)
    # a Delaunay mesh is left as it is
    x, f = icosphere(3, F64)
    untouched = intrinsic_delaunay(x, f)
    assert untouched.flips == 0 and torch.equal(untouched.faces, f)


def test_delaunay_reduces_folds() -> None:
    from fiery.surf.functional import face_normals, inflate_cmcf

    coords, faces = _folded(5)

    def folds(y: torch.Tensor) -> int:
        n = face_normals(y, faces, normalize=True)
        return int(((n * y[faces].mean(1)).sum(-1) < 0).sum())

    plain = folds(inflate_cmcf(coords, faces, delaunay=False).vertices)
    fixed = folds(inflate_cmcf(coords, faces, delaunay=True).vertices)
    assert fixed < plain
