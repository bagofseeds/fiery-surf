"""
`Mesh`: methods are the functions of `fiery.surf.functional`, meshes
share their topology, and behave like tensors.
"""

from __future__ import annotations

import math

import pytest
import torch

import fiery.surf as fs
from fiery.surf import functional as F

F64 = torch.float64


def _sphere(level: int = 3, radius: float = 1.0) -> fs.Mesh:
    mesh = fs.Mesh.icosphere(level, F64)
    return mesh.with_coords(mesh.coords * radius)


def test_construction() -> None:
    coords, faces = F.icosphere(1)
    mesh = fs.Mesh(coords, faces)
    assert mesh.nb_vertices == 42 and mesh.nb_faces == 80
    assert mesh.faces is mesh.topology.faces
    assert mesh.dtype == torch.float32 and mesh.batch_shape == ()
    assert "nb_vertices=42" in repr(mesh)
    # integer coordinates become floating point
    assert fs.Mesh(coords.round().long(), faces).dtype.is_floating_point
    with pytest.raises(ValueError):
        fs.Mesh(coords[:, :2], faces)
    with pytest.raises(ValueError):  # a topology of another size
        fs.Mesh(coords[:10], mesh.topology)


def test_methods_match_functions() -> None:
    mesh = _sphere()
    x, topology = mesh.coords, mesh.topology
    pairs = [
        (mesh.face_normals(), F.face_normals(x, topology)),
        (mesh.vertex_normals(), F.vertex_normals(x, topology)),
        (mesh.face_areas(), F.face_areas(x, topology)),
        (mesh.vertex_areas("mixed"), F.vertex_areas(x, topology, "mixed")),
        (mesh.corner_angles(), F.corner_angles(x, topology)),
        (mesh.surface_area(), F.surface_area(x, topology)),
        (mesh.centroid(), F.centroid(x, topology)),
        (mesh.edge_lengths(), F.edge_lengths(x, topology)),
        (mesh.cotangents(), F.cotangents(x, topology)),
        (mesh.curvature("k1"), F.curvature(x, topology, "k1")),
        (mesh.principal_curvatures(), F.principal_curvatures(x, topology)),
        (mesh.mean_curvature(), F.mean_curvature(x, topology)),
        (mesh.gaussian_curvature(), F.gaussian_curvature(x, topology)),
        (mesh.flatness(), F.flatness(x, topology)),
    ]
    for got, expected in pairs:
        assert torch.equal(got, expected)
    ones = torch.ones(mesh.nb_vertices, 1, dtype=F64)
    assert torch.allclose(mesh.mass()(ones).sum(), mesh.surface_area())
    assert mesh.stiffness()(ones).abs().max() < 1e-12


def test_derived_meshes_share_the_topology() -> None:
    white = _sphere(radius=10)
    pial = white.with_coords(white.coords * 1.2)
    assert pial.topology is white.topology
    for mesh in (
        white.smooth(2),
        white.normalize_area()[0],
        white.midthickness(pial),
        white.detach(),
        white.clone(),
    ):
        assert mesh.topology is white.topology
    mid = white.midthickness(pial)
    assert torch.allclose(
        mid.coords.norm(dim=-1), torch.full([642], 11.0, dtype=F64)
    )
    thickness = white.thickness(pial, "chord")
    assert torch.allclose(thickness, torch.full([642], 2.0, dtype=F64))
    assert torch.equal(white.thickness(pial.coords, "chord"), thickness)
    shell = 4 / 3 * math.pi * (12**3 - 10**3)
    assert abs(float(white.vertex_volumes(pial).sum()) / shell - 1) < 0.02
    with pytest.raises(ValueError):
        white.thickness(_sphere(1))


def test_inflate_and_spherize() -> None:
    mesh = _sphere(3, radius=50)
    bumpy = mesh.with_coords(
        mesh.coords * (1 + 0.1 * torch.sin(4 * mesh.coords[:, :1] / 50))
    )
    inflated, sulc = bumpy.inflate()
    assert isinstance(inflated, fs.Mesh) and sulc.shape == (642,)
    assert inflated.topology is bumpy.topology
    assert float(inflated.flatness()) < float(bumpy.flatness())
    sphere = bumpy.spherize(radius=100.0, solver="cg")
    assert torch.allclose(
        sphere.coords.norm(dim=-1), torch.full([642], 100.0, dtype=F64)
    )


def test_subdivide_and_nearest_vertices() -> None:
    mesh = fs.Mesh.icosphere(1, F64)
    fine = mesh.subdivide()
    assert fine.nb_vertices == 162 and fine.nb_faces == 320
    assert torch.equal(fine.coords[:42], mesh.coords)
    assert fine.topology.genus == 0
    index, distance = mesh.nearest_vertices(mesh.coords * 1.01)
    assert torch.equal(index, torch.arange(42))
    assert torch.allclose(distance, torch.full([42], 0.01, dtype=F64))


def test_batches() -> None:
    mesh = fs.Mesh.icosphere(2, F64)
    batch = fs.stack([mesh, mesh.with_coords(2 * mesh.coords)])
    assert batch.batch_shape == (2,)
    areas = batch.surface_area()
    assert torch.allclose(areas[1], 4 * areas[0])
    normals = batch.vertex_normals()
    assert torch.allclose(normals[0], normals[1])
    assert batch.smooth().coords.shape == batch.coords.shape
    with pytest.raises(ValueError):
        fs.stack([mesh, fs.Mesh.icosphere(2, F64)])  # another topology


def test_to_is_like_tensors() -> None:
    mesh = fs.Mesh.icosphere(1)
    assert mesh.to("cpu") is mesh
    assert mesh.float() is mesh
    double = mesh.double()
    assert double.dtype == F64 and mesh.dtype == torch.float32
    assert double.topology is mesh.topology  # same device: shared
    mesh.requires_grad_()
    mesh.surface_area().backward()
    assert mesh.coords.grad is not None and mesh.detach().coords.grad is None


def test_read_write(tmp_path) -> None:
    mesh = fs.Mesh.icosphere(2)
    for name in ("lh.sphere", "lh.sphere.surf.gii"):
        if name.endswith(".gii"):
            pytest.importorskip("nibabel")
        mesh.write(tmp_path / name)
        back = fs.Mesh.read(tmp_path / name)
        assert torch.equal(back.coords, mesh.coords)
        assert torch.equal(back.faces, mesh.faces)


def test_geometry_methods_match_functions() -> None:
    mesh = _sphere(3)
    inflated = mesh.with_coords(mesh.coords * 2)
    x, t = mesh.coords, mesh.topology
    assert torch.equal(mesh.jacobians(inflated), F.jacobians(x, 2 * x, t))
    assert torch.allclose(
        mesh.metric_tensors(inflated),
        4 * torch.eye(2, dtype=F64).expand(t.nb_faces, 2, 2),
    )
    distortion = mesh.distortion(inflated)
    area = mesh.face_to_vertex(distortion.area)
    assert torch.allclose(area, torch.full((642,), 4.0, dtype=F64))
    assert torch.equal(mesh.face_frames(), F.face_frames(x, t))
    values = x[:, 0]
    assert torch.equal(mesh.gradient(values), F.gradient(values, x, t))
    assert torch.equal(
        mesh.vertex_to_face(values), F.vertex_to_face(values, t)
    )
    field = mesh.gradient(values)
    assert torch.equal(mesh.divergence(field), F.divergence(field, x, t))
    distance = mesh.geodesic_distance(torch.tensor([0]), solver="cg")
    assert float(distance[0]) == pytest.approx(0, abs=1e-6)
    assert mesh.diffuse(values, 0.01, solver="cg").shape == values.shape
    modes = mesh.laplacian_eigenmodes(4, method="dense")
    assert modes.vectors.shape == (642, 4)


def test_points_projections_and_harmonics() -> None:
    from fiery.surf import projections

    mesh = _sphere(3)
    fine = _sphere(4)
    values = mesh.coords @ torch.tensor([1.0, -1.0, 2.0], dtype=F64)
    resampled = mesh.resample(values, fine, "radial")
    expected = fine.coords @ torch.tensor([1.0, -1.0, 2.0], dtype=F64)
    assert float((resampled - expected).abs().max()) < 0.05
    faces, bary = mesh.sample_points(10)
    points = mesh.interpolate(mesh.coords, faces, bary)
    location = mesh.locate(points)
    assert torch.allclose(
        location.distance, torch.zeros(10, dtype=F64), atol=1e-12
    )
    uv = mesh.project(projections.LambertAzimuthal(center=mesh.coords[0]))
    assert uv.shape == (642, 2)
    coefficients = mesh.sh_analysis(values, 2)
    assert torch.allclose(
        mesh.spherical_harmonics(2) @ coefficients, values, atol=1e-10
    )
    cap = fs.Mesh(*_cap_tensors())
    flat = cap.flatten("uniform", solver="cg")
    assert bool((cap.distortion(flat).area > 0).all())


def _cap_tensors() -> tuple[torch.Tensor, torch.Tensor]:
    x, f = F.icosphere(2, F64)
    faces = f[(x[f][..., 2] > -0.3).all(-1)]
    used = torch.unique(faces)
    remap = torch.full((len(x),), -1, dtype=torch.long)
    remap[used] = torch.arange(len(used))
    return x[used], remap[faces]
