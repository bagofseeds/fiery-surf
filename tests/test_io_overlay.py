"""
Surface overlays (`fiery.surf.io.overlay`): FreeSurfer curv files, GIfTI
and MGH, against nibabel's readers and writers.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fiery.surf.io import _nibabel, read_overlay, write_overlay

nib = pytest.importorskip("nibabel")
np = pytest.importorskip("numpy")


def test_curv_round_trip_and_nibabel(tmp_path: Path) -> None:
    values = torch.randn(17)
    path = tmp_path / "lh.curv"
    write_overlay(path, values, nb_faces=30)
    assert torch.equal(read_overlay(path), values)
    assert np.array_equal(nib.freesurfer.read_morph_data(path), values.numpy())
    # nibabel's writer (with its face count)
    other = tmp_path / "lh.thickness"
    nib.freesurfer.write_morph_data(other, values.numpy(), fnum=30)
    assert torch.equal(read_overlay(other), values)
    assert path.read_bytes() == other.read_bytes()


def test_old_curv_format(tmp_path: Path) -> None:
    """Pre-2000 FreeSurfer curv: 3-byte counts, int16 hundredths."""
    path = tmp_path / "lh.curv"
    values = [125, -50, 0]
    data = (3).to_bytes(3, "big") + (2).to_bytes(3, "big")
    data += b"".join(v.to_bytes(2, "big", signed=True) for v in values)
    path.write_bytes(data)
    assert torch.allclose(read_overlay(path), torch.tensor([1.25, -0.5, 0]))


def test_gifti_round_trip(tmp_path: Path) -> None:
    values = torch.randn(11, dtype=torch.float64)
    path = tmp_path / "lh.sulc.shape.gii"
    write_overlay(path, values)
    assert torch.equal(read_overlay(path), values.float())
    img = nib.load(path)
    assert (
        img.darrays[0].intent == nib.nifti1.intent_codes["NIFTI_INTENT_SHAPE"]
    )


def test_gifti_frames(tmp_path: Path) -> None:
    values = torch.randn(11, 3)
    path = tmp_path / "lh.frames.func.gii"
    write_overlay(path, values)
    assert torch.equal(read_overlay(path), values)
    assert len(nib.load(str(path)).darrays) == 3


@pytest.mark.parametrize("suffix", [".mgh", ".mgz"])
@pytest.mark.parametrize("frames", [None, 4])
def test_mgh_round_trip(tmp_path: Path, suffix: str, frames: int) -> None:
    shape = (13,) if frames is None else (13, frames)
    values = torch.randn(shape)
    path = tmp_path / ("lh.thickness" + suffix)
    write_overlay(path, values)
    assert torch.equal(read_overlay(path), values)
    data = _nibabel.read_mgh(path)
    assert data.shape[:3] == (13, 1, 1)
    assert np.allclose(data.reshape(shape), values.numpy())


def test_curv_holds_one_value_per_vertex(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        write_overlay(tmp_path / "lh.curv", torch.randn(5, 2))
