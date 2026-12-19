"""FreeSurfer annotations and labels, against nibabel; clusters."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from fiery.surf.functional import icosphere
from fiery.surf.functional.clusters import clusters
from fiery.surf.io import (
    Annotation,
    Label,
    read_annot,
    read_label,
    write_annot,
    write_label,
)

nib = pytest.importorskip("nibabel")
np = pytest.importorskip("numpy")


def _annotation(nv: int = 50) -> Annotation:
    generator = torch.Generator().manual_seed(0)
    labels = torch.randint(-1, 3, (nv,), generator=generator)
    colors = torch.tensor([[25, 5, 25, 0], [220, 20, 10, 0], [20, 220, 60, 0]])
    return Annotation(labels, colors, ["unknown", "precentral", "insula"])


def test_annot_round_trip_and_nibabel(tmp_path: Path) -> None:
    annotation = _annotation()
    path = tmp_path / "lh.test.annot"
    write_annot(path, annotation)
    back = read_annot(path)
    assert torch.equal(back.labels, annotation.labels)
    assert torch.equal(back.colors, annotation.colors)
    assert back.names == annotation.names
    labels, ctab, names = nib.freesurfer.read_annot(str(path))
    assert np.array_equal(labels, annotation.labels.numpy())
    assert np.array_equal(ctab[:, :4], annotation.colors.numpy())
    assert [n.decode() for n in names] == annotation.names
    # and nibabel's files
    other = tmp_path / "rh.test.annot"
    full = np.hstack([ctab[:, :4], np.zeros((3, 1), dtype=ctab.dtype)])
    nib.freesurfer.write_annot(str(other), labels, full, names)
    theirs = read_annot(other)
    assert torch.equal(theirs.labels, annotation.labels)
    assert theirs.mask("insula").sum() == (annotation.labels == 2).sum()


def test_annot_old_colour_table(tmp_path: Path) -> None:
    """The old colour-table format: its number of entries first."""
    import struct

    annotation = _annotation(10)
    values = annotation.values()
    path = tmp_path / "old.annot"
    with open(path, "wb") as f:
        f.write(struct.pack(">i", 10))
        for v, label in enumerate(annotation.labels.tolist()):
            f.write(
                struct.pack(">ii", v, int(values[label]) if label >= 0 else 0)
            )
        f.write(struct.pack(">ii", 1, 3))  # tag, number of entries
        name = b"table.txt\x00"
        f.write(struct.pack(">i", len(name)) + name)
        for entry, rgbt in zip(annotation.names, annotation.colors.tolist()):
            data = entry.encode() + b"\x00"
            f.write(struct.pack(">i", len(data)) + data)
            f.write(struct.pack(">iiii", *rgbt))
    back = read_annot(path)
    assert torch.equal(back.labels, annotation.labels)
    assert back.names == annotation.names


def test_annot_needs_distinct_colours(tmp_path: Path) -> None:
    annotation = _annotation()
    annotation.colors[2] = annotation.colors[1]
    with pytest.raises(ValueError):
        write_annot(tmp_path / "bad.annot", annotation)


def test_label_round_trip_and_nibabel(tmp_path: Path) -> None:
    vertices = torch.tensor([3, 7, 11, 40])
    coords = torch.tensor(
        [
            [1.25, -2.5, 3.0],
            [0.125, 0.0, -1.0],
            [10.0, 20.0, 30.0],
            [-5.5, 6.5, 7.75],
        ],
        dtype=torch.float64,
    )
    values = torch.tensor([0.5, 1.0, 0.25, 0.0], dtype=torch.float64)
    path = tmp_path / "lh.test.label"
    write_label(path, Label(vertices, coords, values))
    back = read_label(path)
    assert torch.equal(back.vertices, vertices)
    assert torch.allclose(back.coords, coords)
    assert torch.allclose(back.values, values)
    assert int(back.mask(50).sum()) == 4
    theirs, scalars = nib.freesurfer.read_label(str(path), read_scalars=True)
    assert np.array_equal(theirs, vertices.numpy())
    assert np.allclose(scalars, values.numpy())


def test_clusters() -> None:
    x, faces = icosphere(3, torch.float64)
    # two caps around the poles, and the equator band
    north, south = x[:, 2] > 0.7, x[:, 2] < -0.5
    mask = north | south
    found = clusters(mask, faces, x)
    assert len(found.sizes) == 2
    assert int(found.sizes.sum()) == int(mask.sum())
    # numbered by decreasing area: the southern cap is larger
    assert bool((found.labels[south] == 0).all())
    assert bool((found.labels[north] == 1).all())
    assert bool((found.labels[~mask] == -1).all())
    assert float(found.areas[0]) > float(found.areas[1])
    by_size = clusters(mask, faces)
    assert by_size.areas is None and torch.equal(by_size.labels, found.labels)
    none = clusters(torch.zeros(len(x), dtype=torch.bool), faces)
    assert len(none.sizes) == 0
