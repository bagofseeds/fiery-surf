"""
Values of volumes (images) at points of surfaces: sampling at the
vertices, and the gradient of the volume there.

Points are in world coordinates; the voxel-to-world matrix (`affine`)
of the volume maps voxel indices to them. FreeSurfer surfaces are in
the surface ("tkr") space of their volume: pass the tkr affine of the
volume (see
[`VolumeGeometry.tkr_affine`][fiery.surf.io.volinfo.VolumeGeometry.tkr_affine]),
or move the vertices to scanner space first.

Nearest-neighbour and linear interpolation use
`torch.nn.functional.grid_sample`. Higher spline orders, and other
boundary conditions, use [`fiery.interpol`](https://bagofseeds.github.io/fiery-interpol/)
(`pip install git+https://github.com/bagofseeds/fiery-interpol`), if
installed.
"""

from __future__ import annotations

import importlib.util

import torch
from torch.nn import functional as F

from .._autograd import pointwise_jacobian
from .._compat import inv, movedim

__all__ = ["sample_volume", "volume_gradient"]

#: Boundary conditions of `grid_sample` (`align_corners=True`).
_PADDING = {
    "zero": "zeros",
    "zeros": "zeros",
    "border": "border",
    "replicate": "border",
    "nearest": "border",
    "reflection": "reflection",
    "mirror": "reflection",
    "dct1": "reflection",
}


def _voxels(points: torch.Tensor, affine: torch.Tensor | None) -> torch.Tensor:
    if affine is None:
        return points
    affine = torch.as_tensor(affine).to(points)
    world_to_voxel = inv(affine)
    return points @ world_to_voxel[:3, :3].T + world_to_voxel[:3, 3]


def _has_interpol() -> bool:
    return importlib.util.find_spec("fiery.interpol") is not None


def sample_volume(
    volume: torch.Tensor,
    points: torch.Tensor,
    affine: torch.Tensor | None = None,
    order: int = 1,
    bound: str = "zero",
    prefilter: bool = True,
) -> torch.Tensor:
    """
    Values of a volume at points (e.g. the vertices of a surface).

    Parameters
    ----------
    volume : (X, Y, Z) or (C, X, Y, Z) tensor
    points : (..., N, 3) tensor
        World coordinates (voxel indices if `affine` is None).
    affine : (4, 4) tensor, optional
        Voxel-to-world matrix of the volume.
    order : int
        Interpolation order: 0 (nearest), 1 (linear), or higher (spline,
        needs fiery-interpol).
    bound : str
        Boundary condition: `'zero'`, `'border'` (`'replicate'`) or
        `'reflection'` (`'mirror'`, `'dct1'`); with fiery-interpol, any
        of its conditions (e.g. `'dct2'`).
    prefilter : bool
        For spline orders: interpolate the volume (filter it into spline
        coefficients first) rather than smooth it.

    Returns
    -------
    values : (..., N) or (..., N, C) tensor
    """
    channels = volume.dim() == 4
    if not channels:
        volume = volume[None]
    if volume.dim() != 4:
        raise ValueError(f"Expected a 3D volume, got {tuple(volume.shape)}")
    volume = (
        volume.to(points.dtype)
        if volume.dtype.is_floating_point
        else volume.to(points)
    )
    voxels = _voxels(points, affine)
    batch = voxels.shape[:-1]
    flat = voxels.reshape(-1, 3)
    if order <= 1 and bound in _PADDING:
        out = _grid_sample(volume, flat, order, _PADDING[bound])
    elif _has_interpol():
        out = _interpol(volume, flat, order, bound, prefilter)
    else:
        raise ImportError(
            f"Order {order} with bound {bound!r} needs fiery-interpol: "
            "pip install git+https://github.com/bagofseeds/fiery-interpol"
        )
    out = movedim(out.reshape(volume.shape[0], *batch), 0, -1)
    return out if channels else out[..., 0]


def _grid_sample(
    volume: torch.Tensor, voxels: torch.Tensor, order: int, padding: str
) -> torch.Tensor:
    """`(C, N)` values by `grid_sample` (voxel indices `(N, 3)`)."""
    shape = torch.as_tensor(
        volume.shape[1:], dtype=voxels.dtype, device=voxels.device
    )
    scale = (shape - 1).clamp_min(1)
    normalised = voxels * (2 / scale) - 1
    # grid_sample's last dimension is (W, H, D): reversed
    grid = normalised.flip(-1).reshape(1, -1, 1, 1, 3)
    mode = "nearest" if order == 0 else "bilinear"
    out = F.grid_sample(
        volume[None], grid, mode=mode, padding_mode=padding, align_corners=True
    )
    return out.reshape(volume.shape[0], -1)


def _interpol(
    volume: torch.Tensor,
    voxels: torch.Tensor,
    order: int,
    bound: str,
    prefilter: bool,
) -> torch.Tensor:
    """`(C, N)` values by fiery-interpol's `grid_pull`."""
    from fiery import interpol

    grid = voxels.reshape(1, -1, 1, 1, 3)
    out = interpol.grid_pull(
        volume[None],
        grid,
        interpolation=order,
        bound=bound,
        extrapolate=True,
        prefilter=prefilter and order > 1,
    )
    return out.reshape(volume.shape[0], -1)


def volume_gradient(
    volume: torch.Tensor,
    points: torch.Tensor,
    affine: torch.Tensor | None = None,
    order: int = 1,
    bound: str = "zero",
    prefilter: bool = True,
    create_graph: bool = False,
) -> torch.Tensor:
    """
    Gradient of the interpolated volume at points, in world coordinates
    (by automatic differentiation of [`sample_volume`][]: exact for the
    interpolation used; piecewise constant for linear interpolation).

    Parameters
    ----------
    volume : (X, Y, Z) or (C, X, Y, Z) tensor
    points : (N, 3) tensor
    affine : (4, 4) tensor, optional
    order, bound, prefilter
        See [`sample_volume`][].
    create_graph : bool
        Keep the graph, to differentiate the gradient.

    Returns
    -------
    gradient : (N, 3) or (N, C, 3) tensor
    """
    channels = volume.dim() == 4

    def sample(p: torch.Tensor) -> torch.Tensor:
        out = sample_volume(volume, p, affine, order, bound, prefilter)
        return out if channels else out[..., None]

    jac = pointwise_jacobian(sample, points, create_graph)
    return jac if channels else jac[..., 0, :]
