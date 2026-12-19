"""
FreeSurfer's "volume info" block (LTA source/target, surface geometry).

The geometry itself is a [`VolumeGeometry`][]; the block adds a file
name and a validity flag (`valid = 0` is read as no geometry).

The block is 8 text lines:

```
valid = 1
filename = none
volume = 256 256 256
voxelsize = 1.000000000000000e+00 1.000000000000000e+00 1.000000000000000e+00
xras   = -1.000000000000000e+00 0.000000000000000e+00 0.000000000000000e+00
yras   = 0.000000000000000e+00 0.000000000000000e+00 -1.000000000000000e+00
zras   = 0.000000000000000e+00 1.000000000000000e+00 0.000000000000000e+00
cras   = 0.000000000000000e+00 0.000000000000000e+00 0.000000000000000e+00
```

`xras`, `yras`, `zras` are the columns of the rotation, `cras` the world
coordinates of voxel `shape / 2`. Shear cannot be stored.

FreeSurfer source: surfa 0.6.3 `io/fsio.py`
(`image_geometry_to_string`, `image_geometry_from_string`).
"""

from __future__ import annotations

import dataclasses
from typing import Sequence, Union

import torch

from .._compat import inv

__all__ = [
    "VolumeGeometry",
    "format_volume_info",
    "parse_volume_info",
    "shearless_components",
]

Vector = Union[float, Sequence[float], torch.Tensor]

#: Rotation of the LIA orientation (columns: world direction of each
#: voxel axis), FreeSurfer's conformed and "tkr" orientation.
LIA = ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))


def _vector(x: Vector, size: int = 3) -> torch.Tensor:
    x = torch.as_tensor(x, dtype=torch.float64).reshape(-1)
    return x.expand(size).clone() if len(x) == 1 else x


def _qr(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    linalg = getattr(torch, "linalg", None)
    if linalg is not None and hasattr(linalg, "qr"):
        return linalg.qr(a)
    return torch.qr(a)  # torch < 1.8


@dataclasses.dataclass
class VolumeGeometry:
    """
    Shape and voxel-to-world ("vox2ras") matrix of the volume that a
    surface was made from.

    Surfaces store it so that their coordinates, which are in the
    surface ("tkr") RAS space of the volume, can be moved to scanner RAS
    (see [`scanner_from_tkr`][]).
    """

    shape: tuple[int, int, int]
    """Number of voxels along each axis."""

    affine: torch.Tensor
    """`(4, 4)` float64 voxel-to-world (scanner RAS) matrix."""

    def __post_init__(self) -> None:
        self.shape = tuple(int(s) for s in self.shape)  # type: ignore
        if len(self.shape) != 3:
            raise ValueError(f"Expected a 3D shape, got {self.shape}")
        affine = torch.as_tensor(self.affine, dtype=torch.float64)
        if affine.shape == (3, 4):
            last = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64)
            affine = torch.cat([affine, last])
        if affine.shape != (4, 4):
            raise ValueError(
                f"Expected a (4, 4) affine, got {tuple(affine.shape)}"
            )
        self.affine = affine.cpu()

    @classmethod
    def from_params(
        cls,
        shape: Sequence[int],
        voxel_size: Vector,
        rotation: torch.Tensor | Sequence[Sequence[float]],
        center: Vector,
        shear: Vector | None = None,
    ) -> VolumeGeometry:
        """
        Geometry from voxel size, rotation, centre and shear (as surfa's
        `ImageGeometry`): linear part `rotation @ diag(voxel_size) @
        shear`, voxel `shape / 2` at `center`.

        Parameters
        ----------
        shape : (3,) sequence[int]
        voxel_size : float or (3,) sequence[float]
        rotation : (3, 3) tensor
            Its columns are the world directions of the voxel axes.
        center : (3,) sequence[float]
            World coordinates of voxel `shape / 2` (FreeSurfer's `c_ras`).
        shear : (3,) sequence[float], optional
            `(xy, xz, yz)` entries of the unit upper-triangular shear.

        Returns
        -------
        geometry : VolumeGeometry
        """
        rotation = torch.as_tensor(rotation, dtype=torch.float64)
        shear_matrix = torch.eye(3, dtype=torch.float64)
        if shear is not None:
            shear_matrix[[0, 0, 1], [1, 2, 2]] = _vector(shear)
        affine = torch.eye(4, dtype=torch.float64)
        linear = rotation @ (torch.diag(_vector(voxel_size)) @ shear_matrix)
        affine[:3, :3] = linear
        half = torch.as_tensor(list(shape), dtype=torch.float64) / 2
        affine[:3, 3] = _vector(center) - linear @ half
        return cls(tuple(shape), affine)  # type: ignore[arg-type]

    @classmethod
    def tkr(
        cls, shape: Sequence[int], voxel_size: Vector = 1.0
    ) -> VolumeGeometry:
        """
        FreeSurfer's surface ("tkr") RAS geometry of a volume: LIA with
        the volume's voxel size, voxel `shape / 2` at the origin.

        Parameters
        ----------
        shape : (3,) sequence[int]
        voxel_size : float or (3,) sequence[float]

        Returns
        -------
        geometry : VolumeGeometry
        """
        return cls.from_params(shape, voxel_size, LIA, (0.0, 0.0, 0.0))

    @property
    def linear(self) -> torch.Tensor:
        """`(3, 3)` linear part of the affine."""
        return self.affine[:3, :3].clone()

    @property
    def voxel_size(self) -> torch.Tensor:
        """`(3,)` voxel size: norms of the columns of the linear part."""
        return self.linear.pow(2).sum(0).sqrt()

    @property
    def center(self) -> torch.Tensor:
        """`(3,)` world coordinates of voxel `shape / 2` (`c_ras`)."""
        half = torch.as_tensor(list(self.shape), dtype=torch.float64) / 2
        return self.affine[:3, :3] @ half + self.affine[:3, 3]

    def params(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Voxel size, rotation, centre and shear (inverse of
        [`from_params`][]): QR decomposition of the linear part, with a
        positive voxel size.

        Returns
        -------
        voxel_size : (3,) tensor
        rotation : (3, 3) tensor
        center : (3,) tensor
        shear : (3,) tensor
        """
        q, r = _qr(self.linear)
        diagonal = torch.diagonal(r)
        signs = torch.where(
            diagonal < 0, -torch.ones_like(diagonal), torch.ones_like(diagonal)
        )
        voxel_size = diagonal.abs()
        rotation = q * signs  # flip columns so that diag(r) > 0
        upper = (r * signs[:, None]) / voxel_size[:, None]
        shear = upper[[0, 0, 1], [1, 2, 2]]
        return voxel_size, rotation, self.center, shear

    @property
    def tkr_affine(self) -> torch.Tensor:
        """`(4, 4)` voxel-to-tkr matrix of this volume (see [`tkr`][])."""
        voxel_size, _, _ = shearless_components(self)
        return type(self).tkr(self.shape, voxel_size).affine

    @property
    def scanner_from_tkr(self) -> torch.Tensor:
        """`(4, 4)` matrix that moves surface (tkr) coordinates to scanner
        RAS: `affine @ inv(tkr_affine)` (a translation by `c_ras` for
        conformed volumes)."""
        return self.affine @ inv(self.tkr_affine)


def shearless_components(
    geometry: VolumeGeometry,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Voxel size, rotation and centre of a geometry, without shear.

    surfa's `shearless_components`: [`VolumeGeometry.params`][] or, if
    the shear is not negligible, the column norms and normalised columns
    of the affine.

    Parameters
    ----------
    geometry : VolumeGeometry

    Returns
    -------
    voxsize : (3,) float64 tensor
    rotation : (3, 3) float64 tensor
    center : (3,) float64 tensor
    """
    voxsize, rotation, center, shear = geometry.params()
    if bool((shear.abs() > 1e-5).any()):
        voxsize = geometry.voxel_size
        rotation = geometry.linear / voxsize
    return voxsize, rotation, center


def _vec(key: str, values: torch.Tensor) -> str:
    values = values.tolist()
    # `+ 0.0` turns -0 into 0, so the text does not depend on the sign of
    # zeros, which varies between linear algebra backends
    text = " ".join(f"{float(v) + 0.0:.15e}" for v in values)
    return key + "= " + text + "\n"


def format_volume_info(
    geometry: VolumeGeometry | None, filename: str | None = "none"
) -> str:
    """
    Format a volume-info block (8 lines, each ending with a newline).

    Parameters
    ----------
    geometry : VolumeGeometry or None
        3D geometry. `None` writes `valid = 0` with surfa's default
        geometry (256³, 1 mm, LIA, centred at 0).
    filename : str
        Stored file name (informative only; empty means `none`).

    Returns
    -------
    text : str
    """
    valid = 1
    if geometry is None:
        valid = 0
        geometry = VolumeGeometry.from_params((256,) * 3, 1.0, LIA, (0,) * 3)
    voxsize, rotation, center = shearless_components(geometry)
    text = f"valid = {valid}\n"
    text += f"filename = {filename or 'none'}\n"
    text += "volume = {} {} {}\n".format(*geometry.shape)
    text += _vec("voxelsize ", voxsize)
    text += _vec("xras   ", rotation[:, 0])
    text += _vec("yras   ", rotation[:, 1])
    text += _vec("zras   ", rotation[:, 2])
    text += _vec("cras   ", center)
    return text


def parse_volume_info(
    lines: Sequence[str],
) -> tuple[VolumeGeometry | None, str]:
    """
    Parse a volume-info block.

    Parameters
    ----------
    lines : sequence of str
        The 8 lines of the block (`valid`, `filename`, `volume`,
        `voxelsize`, `xras`, `yras`, `zras`, `cras`).

    Returns
    -------
    geometry : VolumeGeometry or None
        `None` if the block is marked invalid.
    filename : str
        Stored file name (`'none'` if absent).
    """
    lines = list(lines)
    valid = lines[0].split()
    if valid[0] != "valid":
        raise ValueError(f"Expected 'valid', got {lines[0]!r}")
    fields = lines[1].split("=", 1)
    filename = (fields[1].strip() if len(fields) > 1 else "") or "none"
    if valid[2] == "0":
        return None, filename
    shape = tuple(int(s) for s in lines[2].split()[2:])
    voxsize, xrot, yrot, zrot, center = (_floats(line) for line in lines[3:8])
    rotation = torch.stack([xrot, yrot, zrot], dim=1)
    return VolumeGeometry.from_params(
        shape, voxsize, rotation, center
    ), filename


def _floats(line: str) -> torch.Tensor:
    """Values after `key =` as a float64 tensor."""
    return torch.tensor(
        [float(v) for v in line.split()[2:]], dtype=torch.float64
    )
