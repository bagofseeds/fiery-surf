"""
Read and write triangle surfaces: FreeSurfer binary (`lh.white`, ...) and
GIfTI (`*.gii`, `*.surf.gii`).

The format follows the file extension: `.gii` is GIfTI, anything else is
FreeSurfer's binary triangle format.

FreeSurfer binary
-----------------
Layout (big-endian): 3-byte magic `-2` (`FF FF FE`), a creation line and
an empty line, `int32` vertex and face counts, `float32` vertices
`(V, 3)`, `int32` faces `(F, 3)`, then tags: 20 (volume geometry, 8 text
lines), 2 (`int32` "real RAS" flag), 3 (history, `int64` length + text).
Vertices are in surface ("tkr") RAS of the geometry.

FreeSurfer source: surfa 0.6.3 `io/mesh.py` (`FreeSurferIO`) and
`io/fsio.py` (`read_tag`, `write_tag`).

GIfTI
-----
Two data arrays: `NIFTI_INTENT_POINTSET` (`float32` vertices) and
`NIFTI_INTENT_TRIANGLE` (`int32` faces), as FreeSurfer's `mris_convert`
writes them. Coordinates are written **as they are**: like
`mris_convert`, we do not move tkr coordinates to scanner RAS. The space
is recorded in the coordinate system of the vertex array instead:

- tkr RAS (`real_ras=False`) with a geometry: `DataSpace =
  NIFTI_XFORM_UNKNOWN`, `TransformedSpace = NIFTI_XFORM_SCANNER_ANAT` and
  `MatrixData` the tkr-to-scanner matrix (`vox2ras @ inv(tkr_vox2ras)`,
  i.e. a translation by the geometry's c_ras for conformed volumes);
- scanner RAS (`real_ras=True`) with a geometry: `DataSpace =
  NIFTI_XFORM_SCANNER_ANAT`, `TransformedSpace = NIFTI_XFORM_UNKNOWN`
  and the scanner-to-tkr matrix;
- without a geometry: identity, both spaces `NIFTI_XFORM_UNKNOWN` (tkr)
  or `NIFTI_XFORM_SCANNER_ANAT` (scanner). FreeSurfer would look for a
  talairach transform next to the file instead; we do not.

On reading, `real_ras` is True if `DataSpace` is
`NIFTI_XFORM_SCANNER_ANAT` (FreeSurfer's rule, so GIfTI files from other
software that only declare scanner RAS are recognised too).

The volume geometry has no GIfTI equivalent: it is stored in the vertex
array's metadata with FreeSurfer's keys (`VolGeomFname`, `VolGeomWidth`,
`VolGeomHeight`, `VolGeomDepth`, `VolGeom{X,Y,Z}size`,
`VolGeom{X,Y,Z}_{R,A,S}`, `VolGeomC_{R,A,S}`), plus `SurfaceCenter{X,Y,Z}`
(centre of the bounding box of the vertices). Values are written with
full float64 precision (FreeSurfer writes `%f`, which it also reads).
The geometry is read back if the 18 numeric keys are present
(`VolGeomFname` defaults to `none`). The history is stored as
`NUM_TAG_CMDLINE` and `TAG_CMDLINE#<i>` (nibabel strips leading and
trailing whitespace from metadata values), and the hemisphere and surface
type guessed from the file name (`lh.`/`rh.`, `.white`, `.pial`, ...) as
`AnatomicalStructurePrimary`, `AnatomicalStructureSecondary` and
`GeometricType`.

FreeSurfer source: `utils/gifti.cpp` (`MRISwriteGIFTISurface`,
`mrisReadGIFTIdanum`), freesurfer/freesurfer `dev` branch.
"""

from __future__ import annotations

import array
import dataclasses
import os
import sys
from collections.abc import Mapping
from typing import BinaryIO

import torch

from .._compat import amax, amin
from ._nibabel import gifti, intent_codes, open_gifti, xform_codes
from ._typing import PathLike
from .volinfo import (
    VolumeGeometry,
    format_volume_info,
    parse_volume_info,
    shearless_components,
)

__all__ = ["Surface", "read_surface", "write_surface"]

TAG_OLD_XFORM = 1
TAG_OLD_REAL_RAS = 2
TAG_HISTORY = 3
TAG_REAL_RAS = 4
TAG_OLD_SURF_GEOM = 20
_LENGTHLESS = (TAG_OLD_SURF_GEOM, TAG_OLD_REAL_RAS, TAG_REAL_RAS)


@dataclasses.dataclass
class Surface:
    """A triangle mesh with FreeSurfer metadata."""

    vertices: torch.Tensor
    """`(V, 3)` float32 vertex coordinates: surface (tkr) RAS, or
    scanner RAS if `real_ras`."""

    faces: torch.Tensor
    """`(F, 3)` int64 vertex indices of each triangle."""

    geometry: VolumeGeometry | None = None
    """Geometry of the volume the surface was made from (tag 20;
    `VolGeom*` metadata in GIfTI)."""

    real_ras: bool = False
    """Whether vertices are in scanner RAS instead of tkr RAS (tag 2;
    `DataSpace` in GIfTI)."""

    history: list[str] = dataclasses.field(default_factory=list)
    """Command history (tag 3; `TAG_CMDLINE#<i>` metadata in GIfTI)."""

    geometry_filename: str = "none"
    """File name stored with the geometry (informative only)."""


def _read_int(f: BinaryIO, size: int = 4) -> int:
    return int.from_bytes(f.read(size), byteorder="big", signed=True)


def _write_int(f: BinaryIO, value: int, size: int = 4) -> None:
    f.write(int(value).to_bytes(size, byteorder="big", signed=True))


# Big-endian 4-byte arrays <-> tensors. The stdlib `array` module does the
# byte swapping; its "f" and "i" codes are 4 bytes on all supported
# platforms (checked below).
_ARRAY_CODES = {torch.float32: "f", torch.int32: "i"}


def _array(code: str) -> array.array:
    out = array.array(code)
    if out.itemsize != 4:
        raise RuntimeError(f"array code {code!r} is not 4 bytes")
    return out


def _read_array(f: BinaryIO, count: int, dtype: torch.dtype) -> torch.Tensor:
    """Read `count` big-endian 4-byte values into a 1D tensor."""
    buffer = _array(_ARRAY_CODES[dtype])
    buffer.frombytes(f.read(4 * count))
    if len(buffer) != count:
        raise EOFError(f"Expected {count} values, got {len(buffer)}")
    if sys.byteorder == "little":
        buffer.byteswap()
    if not count:
        return torch.zeros(0, dtype=dtype)
    if hasattr(torch, "frombuffer"):  # torch >= 1.10
        return torch.frombuffer(buffer, dtype=dtype).clone()
    return torch.tensor(buffer.tolist(), dtype=dtype)


def _write_array(
    f: BinaryIO, values: torch.Tensor, dtype: torch.dtype
) -> None:
    """Write a tensor (any shape, C order) as big-endian 4-byte values."""
    values = values.detach().to("cpu", dtype).reshape(-1)
    buffer = _array(_ARRAY_CODES[dtype])
    buffer.fromlist(values.tolist())
    if sys.byteorder == "little":
        buffer.byteswap()
    f.write(buffer.tobytes())


def _is_gifti(path: PathLike) -> bool:
    return os.fspath(path).lower().endswith(".gii")


def read_surface(path: PathLike) -> Surface:
    """
    Read a triangle surface (FreeSurfer binary or GIfTI).

    Parameters
    ----------
    path : str or PathLike
        `.gii` (including `.surf.gii`) files are read as GIfTI, anything
        else as a FreeSurfer binary surface.

    Returns
    -------
    surface : Surface

    Raises
    ------
    ImportError
        For GIfTI, if nibabel is not installed.
    """
    if _is_gifti(path):
        return _read_gifti(path)
    return _read_freesurfer(path)


def write_surface(path: PathLike, surface: Surface) -> None:
    """
    Write a triangle surface (FreeSurfer binary or GIfTI).

    Parameters
    ----------
    path : str or PathLike
        `.gii` (including `.surf.gii`) files are written as GIfTI,
        anything else as a FreeSurfer binary surface.
    surface : Surface
        Vertices are written as float32 and faces as int32. Coordinates
        are written as they are, in the space given by `real_ras`.

    Raises
    ------
    ImportError
        For GIfTI, if nibabel is not installed.
    """
    if _is_gifti(path):
        _write_gifti(path, surface)
    else:
        _write_freesurfer(path, surface)


# ---------------------------------------------------------------------------
#   FreeSurfer binary
# ---------------------------------------------------------------------------


def _read_freesurfer(path: PathLike) -> Surface:
    """Read a FreeSurfer binary triangle surface."""
    with open(path, "rb") as f:
        magic = _read_int(f, 3)
        if magic != -2:
            raise NotImplementedError(f"Unsupported surface magic {magic}")
        f.readline(200)
        f.readline()
        nv = _read_int(f)
        nf = _read_int(f)
        vertices = _read_array(f, nv * 3, torch.float32).reshape(nv, 3)
        faces = _read_array(f, nf * 3, torch.int32).reshape(nf, 3)
        surf = Surface(vertices, faces.long())
        while True:
            tag = _read_int(f)
            if tag == 0:
                break
            if tag == TAG_OLD_XFORM:
                length = _read_int(f)
            elif tag in _LENGTHLESS:
                length = 0
            else:
                length = _read_int(f, 8)
            if tag == TAG_HISTORY:
                text = f.read(length).decode("utf-8").rstrip("\x00")
                surf.history.append(text)
            elif tag == TAG_OLD_SURF_GEOM:
                lines = [f.readline().decode("utf-8") for _ in range(8)]
                geom, name = parse_volume_info(lines)
                surf.geometry, surf.geometry_filename = geom, name
            elif tag in (TAG_OLD_REAL_RAS, TAG_REAL_RAS):
                surf.real_ras = _read_int(f) != 0
            else:
                f.read(length)
    return surf


def _write_freesurfer(path: PathLike, surface: Surface) -> None:
    """Write a FreeSurfer binary triangle surface (surfa's layout)."""
    vertices = torch.as_tensor(surface.vertices)
    faces = torch.as_tensor(surface.faces)
    with open(path, "wb") as f:
        _write_int(f, -2, 3)
        f.write(b"\n\n")
        _write_int(f, len(vertices))
        _write_int(f, len(faces))
        _write_array(f, vertices, torch.float32)
        _write_array(f, faces, torch.int32)
        _write_int(f, TAG_OLD_SURF_GEOM)
        info = format_volume_info(surface.geometry, surface.geometry_filename)
        f.write(info.encode("utf-8"))
        _write_int(f, TAG_OLD_REAL_RAS)
        _write_int(f, int(surface.real_ras))
        for hist in surface.history:
            data = hist.encode("utf-8")
            _write_int(f, TAG_HISTORY)
            _write_int(f, len(data), 8)
            f.write(data)


# ---------------------------------------------------------------------------
#   GIfTI
# ---------------------------------------------------------------------------

_VOLGEOM_SHAPE = ("VolGeomWidth", "VolGeomHeight", "VolGeomDepth")
_VOLGEOM_SIZE = ("VolGeomXsize", "VolGeomYsize", "VolGeomZsize")
_VOLGEOM_ROT = tuple(
    tuple(f"VolGeom{axis}_{ras}" for ras in "RAS") for axis in "XYZ"
)
_VOLGEOM_CENTER = ("VolGeomC_R", "VolGeomC_A", "VolGeomC_S")

# File name patterns -> (secondary structure, geometric type), in the
# order of `MRISwriteGIFTISurface` (later matches win).
_SECONDARY = (
    (".orig", "GrayWhite"),
    (".smoothwm", "GrayWhite"),
    (".white", "GrayWhite"),
    (".graymid", "MidThickness"),
    (".gray", "Pial"),
    (".pial", "Pial"),
)
_GEOTYPE = (
    (".orig", "Reconstruction"),
    (".smoothwm", "Reconstruction"),
    (".white", "Anatomical"),
    (".gray", "Anatomical"),
    (".graymid", "Anatomical"),
    (".pial", "Anatomical"),
    (".inflated", "Inflated"),
    (".sphere", "Spherical"),
    (".qsphere", "Spherical"),
    ("pial-outer", "Hull"),
)


def _meta_dict(meta) -> dict[str, str]:
    """GIfTI metadata as a dict (nibabel < 4 is not a mapping)."""
    if meta is None:
        return {}
    if isinstance(meta, Mapping):
        return dict(meta)
    return dict(meta.metadata)


def _gifti_meta(values: dict[str, str]):
    """GIfTI metadata from a dict (nibabel < 4 is not a mapping)."""
    meta = gifti().GiftiMetaData
    if issubclass(meta, Mapping):
        return meta(values)
    return meta.from_dict(values)  # nibabel < 4


def _anatomy(name: str) -> dict[str, str]:
    """FreeSurfer's guess of the GIfTI anatomy keys from a file name."""
    meta = {}
    if "lh." in name:
        meta["AnatomicalStructurePrimary"] = "CortexLeft"
    if "rh." in name:
        meta["AnatomicalStructurePrimary"] = "CortexRight"
    for key, table in (
        ("AnatomicalStructureSecondary", _SECONDARY),
        ("GeometricType", _GEOTYPE),
    ):
        for pattern, value in table:
            if pattern in name:
                meta[key] = value
    return meta


def _volgeom_meta(geometry: VolumeGeometry, filename: str) -> dict[str, str]:
    voxsize, rotation, center = shearless_components(geometry)
    # FreeSurfer ignores the geometry if `VolGeomFname` is empty
    meta = {"VolGeomFname": filename or "none"}
    meta.update(zip(_VOLGEOM_SHAPE, (str(int(s)) for s in geometry.shape)))
    meta.update(zip(_VOLGEOM_SIZE, map(repr, voxsize.tolist())))
    for keys, column in zip(_VOLGEOM_ROT, rotation.T.tolist()):
        meta.update(zip(keys, map(repr, column)))
    meta.update(zip(_VOLGEOM_CENTER, map(repr, center.tolist())))
    return meta


def _parse_volgeom(meta: dict[str, str]) -> tuple[VolumeGeometry | None, str]:
    keys = _VOLGEOM_SHAPE + _VOLGEOM_SIZE + sum(_VOLGEOM_ROT, ())
    keys += _VOLGEOM_CENTER
    if not all(key in meta for key in keys):
        return None, "none"

    def floats(names: tuple) -> torch.Tensor:
        values = [float(meta[name]) for name in names]
        return torch.tensor(values, dtype=torch.float64)

    shape = tuple(int(meta[key]) for key in _VOLGEOM_SHAPE)
    voxsize = floats(_VOLGEOM_SIZE)
    rotation = torch.stack([floats(keys) for keys in _VOLGEOM_ROT], dim=1)
    center = floats(_VOLGEOM_CENTER)
    geometry = VolumeGeometry.from_params(shape, voxsize, rotation, center)
    return geometry, meta.get("VolGeomFname") or "none"


def _coordsys(surface: Surface):
    """FreeSurfer's DataSpace / TransformedSpace / MatrixData."""
    scanner, unknown = "NIFTI_XFORM_SCANNER_ANAT", "NIFTI_XFORM_UNKNOWN"
    coordsys = gifti().GiftiCoordSystem
    geometry = surface.geometry
    if geometry is None:
        space = scanner if surface.real_ras else unknown
        xform = torch.eye(4, dtype=torch.float64)
        return coordsys(space, space, xform.numpy())
    xform = geometry.scanner_from_tkr
    if surface.real_ras:
        spaces = (scanner, unknown)
        xform = torch.inverse(xform)
    else:
        spaces = (unknown, scanner)
    return coordsys(*spaces, xform.numpy())  # nibabel boundary


def _read_gifti(path: PathLike) -> Surface:
    """Read the first point set and triangle arrays of a GIfTI file."""
    img = open_gifti(path)
    pointset = intent_codes()["NIFTI_INTENT_POINTSET"]
    triangle = intent_codes()["NIFTI_INTENT_TRIANGLE"]
    coords = next((d for d in img.darrays if d.intent == pointset), None)
    tris = next((d for d in img.darrays if d.intent == triangle), None)
    if coords is None or tris is None:
        raise ValueError(f"{path}: no point set or triangle array")

    # nibabel boundary
    vertices = torch.as_tensor(coords.data).to(torch.float32).reshape(-1, 3)
    faces = torch.as_tensor(tris.data).to(torch.int64).reshape(-1, 3)

    meta = _meta_dict(coords.meta)
    geometry, filename = _parse_volgeom(meta)
    surf = Surface(vertices, faces, geometry, geometry_filename=filename)
    scanner = xform_codes()["NIFTI_XFORM_SCANNER_ANAT"]
    systems = coords.coordsys
    if not isinstance(systems, (list, tuple)):
        systems = [] if systems is None else [systems]
    surf.real_ras = any(
        xform_codes()[cs.dataspace] == scanner for cs in systems
    )
    for i in range(int(meta.get("NUM_TAG_CMDLINE", 0))):
        command = meta.get(f"TAG_CMDLINE#{i}")
        if command is None:
            break
        surf.history.append(command)
    return surf


def _write_gifti(path: PathLike, surface: Surface) -> None:
    """Write a surface as GIfTI (`mris_convert`'s layout)."""
    path = os.fspath(path)
    vertices = torch.as_tensor(surface.vertices).detach()
    vertices = vertices.to("cpu", torch.float32).reshape(-1, 3)
    faces = torch.as_tensor(surface.faces).detach()
    faces = faces.to("cpu", torch.int32).reshape(-1, 3)

    name = os.path.basename(path)
    coords_meta = _anatomy(name)
    if surface.geometry is not None:
        coords_meta.update(
            _volgeom_meta(surface.geometry, surface.geometry_filename)
        )
        if len(vertices):
            center = (amin(vertices, 0) + amax(vertices, 0)) / 2
        else:
            center = torch.zeros(3)
        names = ("SurfaceCenterX", "SurfaceCenterY", "SurfaceCenterZ")
        coords_meta.update(zip(names, map(repr, center.tolist())))
    if surface.history:
        coords_meta["NUM_TAG_CMDLINE"] = str(len(surface.history))
        for i, command in enumerate(surface.history):
            coords_meta[f"TAG_CMDLINE#{i}"] = command
    faces_meta = {"TopologicalType": _topological_type(faces)}
    coords_meta["Name"] = faces_meta["Name"] = name

    # nibabel boundary
    module = gifti()
    coords = module.GiftiDataArray(
        vertices.numpy(),
        intent="NIFTI_INTENT_POINTSET",
        datatype="NIFTI_TYPE_FLOAT32",
        coordsys=_coordsys(surface),
        meta=_gifti_meta(coords_meta),
    )
    tris = module.GiftiDataArray(
        faces.numpy(),
        intent="NIFTI_INTENT_TRIANGLE",
        datatype="NIFTI_TYPE_INT32",
        meta=_gifti_meta(faces_meta),
    )
    tris.coordsys = None
    module.GiftiImage(darrays=[coords, tris]).to_filename(path)


def _topological_type(faces: torch.Tensor) -> str:
    """GIfTI's `TopologicalType`: `Closed` or `Open` (FreeSurfer always
    writes `Closed`)."""
    from ..topology import Topology

    if len(faces) == 0:
        return "Open"
    return "Closed" if Topology(faces.long()).is_closed else "Open"
