"""
Read and write surface overlays (values at the vertices: curvature,
thickness, ...): FreeSurfer "curv" files (`lh.curv`, `lh.thickness`,
...), GIfTI (`*.gii`, e.g. `*.shape.gii`) and MGH (`*.mgh`, `*.mgz`).

The format follows the file extension: `.gii` is GIfTI, `.mgh` and
`.mgz` are MGH, anything else is FreeSurfer's curv format. GIfTI and MGH
need nibabel; curv files do not.

An overlay is a `(V,)` tensor, or `(V, K)` for `K` values per vertex
(GIfTI and MGH only: one data array or frame per column).

FreeSurfer curv
---------------
Layout (big-endian): 3-byte magic `-1` (`FF FF FF`, "new" format),
`int32` number of vertices, `int32` number of faces of the surface,
`int32` number of values per vertex (1), then `float32` values. The
older format (3-byte vertex and face counts, `int16` values in
hundredths) is read, not written. As nibabel's
`freesurfer.read_morph_data`.

GIfTI
-----
One `float32` data array of intent `NIFTI_INTENT_SHAPE` per column, as
FreeSurfer's `mris_convert -c` writes them.

MGH
---
A volume of shape `(V, 1, 1)` (or `(V, 1, 1, K)` frames), as
FreeSurfer's `mri_surf2surf` writes overlays, with an identity
vox2ras.
"""

from __future__ import annotations

import os

import torch

from ._nibabel import gifti, nibabel, open_gifti, read_mgh
from ._typing import PathLike
from .surface import (
    _gifti_meta,
    _is_gifti,
    _read_array,
    _read_int,
    _write_array,
    _write_int,
)

__all__ = ["read_overlay", "write_overlay"]

#: Magic number of the "new" curv format.
NEW_VERSION_MAGIC = 0xFFFFFF


def _is_mgh(path: PathLike) -> bool:
    return os.fspath(path).lower().endswith((".mgh", ".mgz"))


def read_overlay(path: PathLike) -> torch.Tensor:
    """
    Read a surface overlay (FreeSurfer curv, GIfTI or MGH).

    Parameters
    ----------
    path : str or PathLike
        `.gii` files are read as GIfTI, `.mgh` and `.mgz` as MGH,
        anything else as a FreeSurfer curv file.

    Returns
    -------
    values : (V,) or (V, K) float32 tensor
        `(V, K)` if the file has several data arrays (GIfTI) or frames
        (MGH).

    Raises
    ------
    ImportError
        For GIfTI and MGH, if nibabel is not installed.
    """
    if _is_gifti(path):
        img = open_gifti(path)
        if not img.darrays:
            raise ValueError(f"{path}: no data array")
        # nibabel boundary
        columns = [
            torch.as_tensor(d.data).to(torch.float32).reshape(-1)
            for d in img.darrays
        ]
        return columns[0] if len(columns) == 1 else torch.stack(columns, -1)
    if _is_mgh(path):
        data = torch.as_tensor(read_mgh(path))  # nibabel boundary
        if data.dim() > 3 and data.shape[3] > 1:
            return data.reshape(-1, data.shape[3])
        return data.reshape(-1)
    with open(path, "rb") as f:
        magic = _read_int(f, 3)
        if magic == -1:  # new format (0xFFFFFF)
            nv = _read_int(f)
            _read_int(f)  # faces
            per_vertex = _read_int(f)
            if per_vertex != 1:
                raise NotImplementedError(
                    f"{path}: {per_vertex} values per vertex"
                )
            return _read_array(f, nv, torch.float32)
        # old format: the magic was the number of vertices
        nv = magic
        _read_int(f, 3)
        data = f.read(2 * nv)
        values = [
            int.from_bytes(data[i : i + 2], "big", signed=True)
            for i in range(0, len(data), 2)
        ]
        return torch.tensor(values, dtype=torch.float32) / 100


def write_overlay(
    path: PathLike, values: torch.Tensor, nb_faces: int = 0
) -> None:
    """
    Write a surface overlay (FreeSurfer curv, GIfTI or MGH).

    Parameters
    ----------
    path : str or PathLike
        `.gii` files are written as GIfTI, `.mgh` and `.mgz` as MGH,
        anything else as a FreeSurfer curv file ("new" format).
    values : (V,) or (V, K) tensor
        Written as float32. Several columns need GIfTI or MGH.
    nb_faces : int
        Number of faces of the surface (stored in FreeSurfer's curv
        header, which FreeSurfer checks against the surface when it
        reads the file).

    Raises
    ------
    ImportError
        For GIfTI and MGH, if nibabel is not installed.
    """
    values = torch.as_tensor(values).detach().to("cpu", torch.float32)
    if values.dim() not in (1, 2):
        raise ValueError(
            f"Expected (V,) or (V, K) values, got {values.dim()}D"
        )
    columns = values.unbind(-1) if values.dim() == 2 else (values,)
    if _is_gifti(path):
        module = gifti()
        arrays = []
        for column in columns:
            array = module.GiftiDataArray(
                column.contiguous().numpy(),  # nibabel boundary
                intent="NIFTI_INTENT_SHAPE",
                datatype="NIFTI_TYPE_FLOAT32",
                meta=_gifti_meta({"Name": os.path.basename(os.fspath(path))}),
            )
            array.coordsys = None
            arrays.append(array)
        module.GiftiImage(darrays=arrays).to_filename(os.fspath(path))
        return
    if _is_mgh(path):
        nib = nibabel()
        data = values.reshape(len(values), 1, 1, -1)
        if values.dim() == 1:
            data = data[..., 0]
        affine = torch.eye(4, dtype=torch.float64).numpy()
        img = nib.freesurfer.mghformat.MGHImage(data.numpy(), affine)
        nib.save(img, os.fspath(path))
        return
    if len(columns) != 1:
        raise ValueError("FreeSurfer curv files hold one value per vertex")
    with open(path, "wb") as f:
        _write_int(f, -1, 3)
        _write_int(f, len(values))
        _write_int(f, int(nb_faces))
        _write_int(f, 1)
        _write_array(f, values, torch.float32)
