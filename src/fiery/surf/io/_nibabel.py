"""
Lazy access to nibabel, which only GIfTI and MGH files need (FreeSurfer
surfaces and curv files are read and written without it).
"""

from __future__ import annotations

import gzip
import os
from types import ModuleType

from ._typing import PathLike

_HINT = (
    "nibabel is needed to read and write GIfTI and MGH files: "
    "pip install 'fiery-surf[io]'"
)


def nibabel() -> ModuleType:
    """The nibabel package, or an ImportError that says how to get it."""
    try:
        import nibabel
    except ImportError as error:  # pragma: no cover - depends on the env
        raise ImportError(_HINT) from error
    return nibabel


def gifti() -> ModuleType:
    """`nibabel.gifti`."""
    nibabel()
    from nibabel import gifti

    return gifti


def intent_codes() -> object:
    """`nibabel.nifti1.intent_codes.code`: intent names to codes."""
    nibabel()
    from nibabel.nifti1 import intent_codes

    return intent_codes.code


def xform_codes() -> object:
    """`nibabel.nifti1.xform_codes.code`: space names to codes."""
    nibabel()
    from nibabel.nifti1 import xform_codes

    return xform_codes.code


def open_gifti(path: PathLike) -> object:
    """Read a GIfTI image, closing the file afterwards (nibabel's
    `from_filename` leaves it open)."""
    module = gifti()
    from nibabel.fileholders import FileHolder

    with open(path, "rb") as f:
        holder = FileHolder(os.fspath(path), f)
        return module.GiftiImage.from_file_map({"image": holder})


def read_mgh(path: PathLike) -> object:
    """Read the data of an MGH or MGZ image as a float32 array, closing
    the file afterwards (nibabel's `load` leaves it open)."""
    mgh = nibabel().freesurfer.mghformat
    from nibabel.fileholders import FileHolder

    path = os.fspath(path)
    opener = gzip.open if path.lower().endswith(".mgz") else open
    with opener(path, "rb") as f:
        holder = FileHolder(path, f)
        img = mgh.MGHImage.from_file_map({"image": holder}, mmap=False)
        return img.get_fdata(dtype="float32")
