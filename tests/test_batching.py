"""Batches of meshes with the same faces: every batched function gives
the same result on a batch as mesh by mesh. And every public name of
every module can be imported."""

from __future__ import annotations

import importlib
import pkgutil

import pytest
import torch

import fiery.surf
import fiery.surf.functional as F
from fiery.surf.functional import differential as D
from fiery.surf.functional import harmonics as H

F64 = torch.float64
X, FACES = F.icosphere(2, F64)
VOLUME = torch.rand(
    5, 5, 5, dtype=F64, generator=torch.Generator().manual_seed(1)
)

CASES = {
    "face_normals": lambda c: F.face_normals(c, FACES),
    "vertex_normals": lambda c: F.vertex_normals(c, FACES),
    "face_areas": lambda c: F.face_areas(c, FACES),
    "vertex_areas": lambda c: F.vertex_areas(c, FACES),
    "vertex_areas_mixed": lambda c: F.vertex_areas(c, FACES, "mixed"),
    "corner_angles": lambda c: F.corner_angles(c, FACES),
    "surface_area": lambda c: F.surface_area(c, FACES),
    "centroid": lambda c: F.centroid(c, FACES),
    "normalize_area": lambda c: F.normalize_area(c, FACES)[0],
    "cotangents": lambda c: F.cotangents(c, FACES),
    "stiffness": lambda c: F.stiffness(c, FACES)(c),
    "mass": lambda c: F.mass(c, FACES)(c),
    "mass_lumped": lambda c: F.mass(c, FACES, lumped=True)(c),
    "edge_lengths": lambda c: F.edge_lengths(c, FACES),
    "flatness": lambda c: F.flatness(c, FACES),
    "spring_energy": lambda c: F.spring_energy(c, FACES),
    "metric_distortion": lambda c: F.metric_distortion_energy(
        c, F.edge_lengths(1.1 * c, FACES), FACES
    ),
    "mean_curvature": lambda c: F.mean_curvature(c, FACES),
    "gaussian_curvature": lambda c: F.gaussian_curvature(c, FACES),
    "principal_quadric": lambda c: F.principal_curvatures(c, FACES),
    "principal_cotangent": lambda c: F.principal_curvatures(
        c, FACES, "cotangent"
    ),
    "principal_directions": lambda c: F.principal_curvatures(
        c, FACES, return_directions=True
    )[1],
    "curvature_smoothed": lambda c: F.curvature(c, FACES, "k2", smooth=2),
    "quadric_fit": lambda c: F.quadric_fit(c, FACES)[0],
    "thickness": lambda c: F.thickness(c, 1.1 * c, FACES, "chord"),
    "midthickness": lambda c: F.midthickness(c, 1.1 * c),
    "vertex_volumes": lambda c: F.vertex_volumes(c, 1.1 * c, FACES),
    "face_frames": lambda c: D.face_frames(c, FACES),
    "jacobians": lambda c: D.jacobians(c, 1.3 * c, FACES),
    "metric_tensors": lambda c: D.metric_tensors(c, 1.3 * c, FACES),
    "distortion": lambda c: D.distortion(c, 1.3 * c, FACES).area,
    "face_to_vertex": lambda c: D.face_to_vertex(
        F.face_areas(c, FACES), c, FACES
    ),
    "gradient": lambda c: D.gradient(c[..., 0], c, FACES),
    "divergence": lambda c: D.divergence(
        D.gradient(c[..., 0], c, FACES), c, FACES
    ),
    "spherical_harmonics": lambda c: H.spherical_harmonics(c, 3),
    "sample_volume": lambda c: F.volumes.sample_volume(VOLUME, c + 2),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_batch_matches_loop(name: str) -> None:
    generator = torch.Generator().manual_seed(0)
    noise = torch.randn(len(X), 1, dtype=F64, generator=generator)
    batch = torch.stack([X * (1 + 0.1 * noise), 2 * X + 0.1])
    fn = CASES[name]
    batched = fn(batch)
    loop = torch.stack([fn(mesh) for mesh in batch])
    assert torch.allclose(batched, loop, atol=1e-10)


def test_sparse_needs_one_matrix() -> None:
    batch = torch.stack([X, 2 * X])
    with pytest.raises(ValueError):
        F.stiffness(batch, FACES).to_sparse()


def _modules():
    yield fiery.surf
    for info in pkgutil.walk_packages(fiery.surf.__path__, "fiery.surf."):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        yield importlib.import_module(info.name)


@pytest.mark.parametrize("module", list(_modules()), ids=lambda m: m.__name__)
def test_public_names_exist(module) -> None:
    for name in getattr(module, "__all__", []):
        assert hasattr(module, name), f"{module.__name__}.{name}"
