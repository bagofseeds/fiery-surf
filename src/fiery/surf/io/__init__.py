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
  (`*.shape.gii`, `*.func.gii`) or MGH (`*.mgh`, `*.mgz`).

FreeSurfer surfaces and curv files are read and written by this package;
GIfTI and MGH files need nibabel (`pip install 'fiery-surf[io]'`).
[`Mesh.read`][fiery.surf.mesh.Mesh.read] and
[`Mesh.write`][fiery.surf.mesh.Mesh.write] use these functions.
"""

from __future__ import annotations

from ._typing import PathLike
from .overlay import read_overlay, write_overlay
from .surface import Surface, read_surface, write_surface
from .volinfo import VolumeGeometry

__all__ = [
    "PathLike",
    "Surface",
    "VolumeGeometry",
    "read_overlay",
    "read_surface",
    "write_overlay",
    "write_surface",
]
