"""
FreeSurfer annotations (`lh.aparc.annot`: a parcellation of the
vertices, with its colour table) and labels (`lh.cortex.label`: a set
of vertices with coordinates and values). No dependency beyond torch.

Annotation layout (big-endian `int32`): the number of vertices `V`, then
`V` pairs `(vertex, value)`, where the value of a vertex is the colour
of its parcel packed as `r + 2⁸ g + 2¹⁶ b` (0: unlabelled), then a tag
(1) and the colour table, in either of two formats:

- old: its number of entries, the length and characters of the name of
  the table file, then for each entry the length and characters of its
  name and its `r, g, b, t` (`t`: transparency, `255 - alpha`);
- new (version `-2`, written here): `-2`, the largest index plus one,
  the table file name, the number of entries, then for each entry its
  index, name, and `r, g, b, t`.

Label layout (text): a comment line, the number of vertices, then one
line `vertex x y z value` per vertex.

FreeSurfer sources: the formats as nibabel's `freesurfer.io` reads and
writes them.
"""

from __future__ import annotations

import dataclasses
from typing import BinaryIO

import torch

from ._typing import PathLike
from .surface import _read_array, _read_int, _write_array, _write_int

__all__ = [
    "Annotation",
    "Label",
    "read_annot",
    "read_label",
    "write_annot",
    "write_label",
]


@dataclasses.dataclass
class Annotation:
    """A parcellation of the vertices of a surface."""

    labels: torch.Tensor
    """`(V,)` int64 index of the parcel of each vertex in `names` and
    `colors` (-1: unlabelled)."""

    colors: torch.Tensor
    """`(K, 4)` int64 colour of each parcel: `r, g, b, t`, with `t` the
    transparency (`255 - alpha`)."""

    names: list
    """`K` names of the parcels."""

    def values(self) -> torch.Tensor:
        """`(K,)` packed colours `r + 2⁸ g + 2¹⁶ b`: the values that the
        file stores for the vertices of each parcel."""
        rgb = self.colors[:, :3].long()
        return rgb[:, 0] + rgb[:, 1] * 256 + rgb[:, 2] * 65536

    def mask(self, name: str) -> torch.Tensor:
        """`(V,)` boolean mask of the vertices of a parcel."""
        return self.labels == self.names.index(name)


@dataclasses.dataclass
class Label:
    """A set of vertices of a surface, with their coordinates and
    values."""

    vertices: torch.Tensor
    """`(N,)` int64 vertex indices."""

    coords: torch.Tensor
    """`(N, 3)` their coordinates (surface RAS)."""

    values: torch.Tensor
    """`(N,)` their values (e.g. probabilities)."""

    comment: str = ""
    """The first line of the file (without `#`)."""

    def mask(self, nb_vertices: int) -> torch.Tensor:
        """`(V,)` boolean mask of the vertices of the label."""
        out = torch.zeros(nb_vertices, dtype=torch.bool)
        out[self.vertices] = True
        return out


def _read_string(f: BinaryIO) -> str:
    length = _read_int(f)
    return f.read(length).split(b"\x00")[0].decode("utf-8", "replace")


def _write_string(f: BinaryIO, text: str) -> None:
    data = text.encode("utf-8") + b"\x00"
    _write_int(f, len(data))
    f.write(data)


def read_annot(path: PathLike) -> Annotation:
    """
    Read a FreeSurfer annotation (see the [module][fiery.surf.io.annot]).

    Parameters
    ----------
    path : str or PathLike

    Returns
    -------
    annotation : Annotation
        Vertices whose value is in no entry of the table (0, or a colour
        missing from it) are unlabelled (-1).
    """
    with open(path, "rb") as f:
        nv = _read_int(f)
        pairs = _read_array(f, 2 * nv, torch.int32).reshape(nv, 2).long()
        values = torch.zeros(nv, dtype=torch.long)
        values[pairs[:, 0]] = pairs[:, 1]
        tag = f.read(4)
        if len(tag) < 4 or int.from_bytes(tag, "big", signed=True) != 1:
            raise ValueError(f"{path}: no colour table")
        version = _read_int(f)
        if version > 0:  # old format: the number of entries
            _read_string(f)  # table file name
            entries = [
                (i, _read_string(f), _read_array(f, 4, torch.int32))
                for i in range(version)
            ]
        elif version == -2:
            _read_int(f)  # largest index + 1
            _read_string(f)
            count = _read_int(f)
            entries = []
            for _ in range(count):
                index = _read_int(f)
                name = _read_string(f)
                entries.append((index, name, _read_array(f, 4, torch.int32)))
        else:
            raise ValueError(f"{path}: unknown colour table version {version}")
    entries.sort(key=lambda entry: entry[0])
    names = [name for _, name, _ in entries]
    colors = (
        torch.stack([rgbt.long() for _, _, rgbt in entries])
        if entries
        else torch.zeros(0, 4, dtype=torch.long)
    )
    annotation = Annotation(
        torch.full((nv,), -1, dtype=torch.long), colors, names
    )
    table = annotation.values()
    for k in range(len(names)):
        annotation.labels[values == table[k]] = k
    return annotation


def write_annot(path: PathLike, annotation: Annotation) -> None:
    """
    Write a FreeSurfer annotation (new colour table format).

    Parameters
    ----------
    path : str or PathLike
    annotation : Annotation
        Parcels must have distinct colours (their packed `r, g, b`
        identify them in the file).
    """
    labels = torch.as_tensor(annotation.labels).long().cpu()
    colors = torch.as_tensor(annotation.colors).long().cpu()
    table = annotation.values().cpu()
    if len(torch.unique(table)) != len(table):
        raise ValueError("Parcels must have distinct colours")
    values = torch.where(
        labels >= 0, table[labels.clamp_min(0)], torch.zeros_like(labels)
    )
    nv = len(labels)
    with open(path, "wb") as f:
        _write_int(f, nv)
        pairs = torch.stack([torch.arange(nv), values], -1)
        _write_array(f, pairs, torch.int32)
        _write_int(f, 1)  # tag: a colour table follows
        _write_int(f, -2)
        _write_int(f, len(colors))
        _write_string(f, "NOFILE")
        _write_int(f, len(colors))
        for index, (name, rgbt) in enumerate(zip(annotation.names, colors)):
            _write_int(f, index)
            _write_string(f, name)
            _write_array(f, rgbt, torch.int32)


def read_label(path: PathLike) -> Label:
    """
    Read a FreeSurfer label (see the [module][fiery.surf.io.annot]).

    Parameters
    ----------
    path : str or PathLike

    Returns
    -------
    label : Label
    """
    with open(path) as f:
        comment = f.readline().strip().lstrip("#").strip()
        count = int(f.readline().split()[0])
        rows = [f.readline().split() for _ in range(count)]
    vertices = torch.tensor([int(row[0]) for row in rows], dtype=torch.long)
    data = torch.tensor(
        [[float(x) for x in row[1:5]] for row in rows], dtype=torch.float64
    )
    data = data.reshape(-1, 4)
    return Label(vertices, data[:, :3], data[:, 3], comment)


def write_label(path: PathLike, label: Label) -> None:
    """
    Write a FreeSurfer label.

    Parameters
    ----------
    path : str or PathLike
    label : Label
    """
    vertices = torch.as_tensor(label.vertices).long().cpu().tolist()
    coords = (
        torch.as_tensor(label.coords).double().cpu().reshape(-1, 3).tolist()
    )
    values = torch.as_tensor(label.values).double().cpu().reshape(-1).tolist()
    comment = label.comment or "!ascii label , from subject  vox2ras=TkReg"
    with open(path, "w") as f:
        f.write(f"#{comment}\n{len(vertices)}\n")
        for vertex, (x, y, z), value in zip(vertices, coords, values):
            # (FreeSurfer's precision for coordinates)
            f.write(f"{vertex} {x:.3f} {y:.3f} {z:.3f} {value:.10g}\n")
