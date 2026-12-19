"""
Surfaces (`fiery.surf.io.surface`): FreeSurfer binary and GIfTI, against
nibabel's readers, with the FreeSurfer metadata (volume geometry, space,
history).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fiery.surf.functional import icosphere
from fiery.surf.io import Surface, VolumeGeometry, read_surface, write_surface

nib = pytest.importorskip("nibabel")
np = pytest.importorskip("numpy")

F64 = torch.float64


def _geometry() -> VolumeGeometry:
    """An oblique, anisotropic, off-centre volume."""
    angle = torch.tensor(0.3, dtype=F64)
    c, s = torch.cos(angle), torch.sin(angle)
    rotation = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=F64
    )
    turn = torch.eye(3, dtype=F64)
    turn[0, 0], turn[0, 1], turn[1, 0], turn[1, 1] = c, -s, s, c
    return VolumeGeometry.from_params(
        (160, 192, 176), (1.0, 1.2, 0.9), turn @ rotation, (5.0, -12.0, 20.0)
    )


def _surface(**kwargs) -> Surface:
    vertices, faces = icosphere(2)
    return Surface(vertices * 60, faces, **kwargs)


def test_geometry_params_round_trip() -> None:
    geometry = _geometry()
    voxel_size, rotation, center, shear = geometry.params()
    assert torch.allclose(voxel_size, torch.tensor([1.0, 1.2, 0.9], dtype=F64))
    assert torch.allclose(center, torch.tensor([5.0, -12.0, 20.0], dtype=F64))
    assert torch.allclose(shear, torch.zeros(3, dtype=F64), atol=1e-12)
    assert torch.allclose(rotation @ rotation.T, torch.eye(3, dtype=F64))
    again = VolumeGeometry.from_params(
        geometry.shape, voxel_size, rotation, center
    )
    assert torch.allclose(again.affine, geometry.affine)
    # tkr: LIA, voxel shape / 2 at the origin
    tkr = VolumeGeometry.tkr((256, 256, 256))
    assert torch.allclose(tkr.center, torch.zeros(3, dtype=F64))
    expected = torch.tensor(
        [[-1, 0, 0, 128], [0, 0, 1, -128], [0, -1, 0, 128], [0, 0, 0, 1]],
        dtype=F64,
    )
    assert torch.equal(tkr.affine, expected)


def test_freesurfer_round_trip_and_nibabel(tmp_path: Path) -> None:
    surface = _surface(geometry=_geometry(), history=["mris_make_surfaces"])
    path = tmp_path / "lh.white"
    write_surface(path, surface)
    back = read_surface(path)
    assert torch.equal(back.vertices, surface.vertices)
    assert torch.equal(back.faces, surface.faces)
    assert back.history == surface.history
    assert not back.real_ras
    assert back.geometry.shape == (160, 192, 176)
    assert torch.allclose(back.geometry.affine, surface.geometry.affine)
    # nibabel reads it, and its volume info agrees
    coords, faces, info = nib.freesurfer.read_geometry(
        str(path), read_metadata=True
    )
    assert np.array_equal(coords, surface.vertices.numpy())
    assert np.array_equal(faces, surface.faces.numpy())
    assert list(info["volume"]) == [160, 192, 176]
    assert np.allclose(info["cras"], [5.0, -12.0, 20.0])
    assert np.allclose(info["voxelsize"], [1.0, 1.2, 0.9])
    # and we read nibabel's files
    other = tmp_path / "rh.white"
    nib.freesurfer.write_geometry(str(other), coords, faces, volume_info=info)
    theirs = read_surface(other)
    assert torch.equal(theirs.vertices, surface.vertices)
    assert torch.allclose(theirs.geometry.affine, surface.geometry.affine)


def test_freesurfer_without_geometry(tmp_path: Path) -> None:
    path = tmp_path / "lh.sphere"
    write_surface(path, _surface(real_ras=True))
    back = read_surface(path)
    assert back.geometry is None and back.real_ras


@pytest.mark.parametrize("real_ras", [False, True])
def test_gifti_round_trip(tmp_path: Path, real_ras: bool) -> None:
    geometry = _geometry()
    surface = _surface(
        geometry=geometry, real_ras=real_ras, history=["a", "b"]
    )
    path = tmp_path / "lh.pial.surf.gii"
    write_surface(path, surface)
    back = read_surface(path)
    assert torch.equal(back.vertices, surface.vertices)
    assert torch.equal(back.faces, surface.faces)
    assert back.real_ras == real_ras
    assert back.history == ["a", "b"]
    assert torch.allclose(back.geometry.affine, geometry.affine)

    img = nib.load(str(path))
    coords, tris = img.darrays
    meta = dict(coords.meta)
    assert meta["AnatomicalStructurePrimary"] == "CortexLeft"
    assert meta["AnatomicalStructureSecondary"] == "Pial"
    assert dict(tris.meta)["TopologicalType"] == "Closed"
    # the transform moves tkr coordinates to scanner RAS (or back)
    xform = torch.as_tensor(coords.coordsys.xform)
    expected = geometry.scanner_from_tkr
    if real_ras:
        expected = torch.inverse(expected)
    assert torch.allclose(xform, expected)


def test_gifti_open_surface(tmp_path: Path) -> None:
    vertices, faces = icosphere(1)
    path = tmp_path / "patch.surf.gii"
    write_surface(path, Surface(vertices, faces[:40]))
    tris = nib.load(str(path)).darrays[1]
    assert dict(tris.meta)["TopologicalType"] == "Open"
