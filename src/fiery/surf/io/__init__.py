"""
Read and write surfaces and overlays.

- [`read_surface`][fiery.surf.io.read_surface],
  [`write_surface`][fiery.surf.io.write_surface]: triangle surfaces,
  FreeSurfer binary (`lh.white`, ...) or GIfTI (`*.surf.gii`), with
  their FreeSurfer metadata ([`Surface`][fiery.surf.io.Surface]: volume
  geometry, coordinate space, command history);
- [`read_overlay`][fiery.surf.io.read_overlay],
  [`write_overlay`][fiery.surf.io.write_overlay]: values at the
  vertices, FreeSurfer curv (`lh.thickness`, ...), GIfTI
  (`*.shape.gii`, `*.func.gii`) or MGH (`*.mgh`, `*.mgz`);
- [`read_annot`][fiery.surf.io.read_annot],
  [`write_annot`][fiery.surf.io.write_annot]: FreeSurfer annotations
  (parcellations with their colour tables), and
  [`read_label`][fiery.surf.io.read_label],
  [`write_label`][fiery.surf.io.write_label]: FreeSurfer labels.

FreeSurfer surfaces, curv files, annotations and labels are read and
written by this package;
GIfTI and MGH files need nibabel (`pip install 'fiery-surf[io]'`).
[`Mesh.read`][fiery.surf.mesh.Mesh.read] and
[`Mesh.write`][fiery.surf.mesh.Mesh.write] use these functions.
"""

from __future__ import annotations

from ._typing import PathLike
from .annot import (
    Annotation,
    Label,
    read_annot,
    read_label,
    write_annot,
    write_label,
)
from .overlay import read_overlay, write_overlay
from .surface import Surface, read_surface, write_surface
from .volinfo import VolumeGeometry

__all__ = [
    "Annotation",
    "Label",
    "PathLike",
    "Surface",
    "VolumeGeometry",
    "read_annot",
    "read_label",
    "read_overlay",
    "read_surface",
    "write_annot",
    "write_label",
    "write_overlay",
    "write_surface",
]
