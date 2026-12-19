"""
Deformations of the sphere: exponentiation of velocity fields,
composition, resampling of fields through deformations, Jacobians, and
gradients of fields at the vertices — the building blocks of
diffeomorphic spherical registration (as DARTEL's on images).

A deformation `φ` of a spherical mesh (centred on 0) is stored as the
positions `φ(x)` of its vertices, on the same sphere: `(V, 3)`. Between
vertices it is interpolated linearly on each triangle and projected back
on the sphere. A velocity field is a tangent field `(V, 3)` (see
[`project_tangent`][fiery.surf.functional.regularisers.project_tangent]).

`exp(v)` follows the flow of a stationary velocity for a unit time, by
scaling and squaring: `φ = exp_x(v / 2ᴷ)` (the exponential map of the
sphere: geodesics), then `K` times `φ ← φ ∘ φ`. Each composition locates
`φ(x)` on the mesh (radially), starting from where the previous one
found it, which takes a few steps: the cost is that of a few
interpolations of the mesh.

References
----------
1. Arsigny V, Commowick O, Pennec X, Ayache N. "A Log-Euclidean
   Framework for Statistics on Diffeomorphisms." *MICCAI* (2006).
2. Ashburner J. "A fast diffeomorphic image registration algorithm."
   *NeuroImage* 38 (2007), 95–113.
"""

from __future__ import annotations

import torch

from ..topology import TopologyLike, as_topology
from .barycentric import interpolate, locate
from .differential import distortion, face_to_vertex, gradient
from .regularisers import project_tangent
from .sphere import exp_map, log_map

__all__ = [
    "compose",
    "exponentiate",
    "jacobian_determinant",
    "pull",
    "vertex_gradient",
    "velocity_from_displacement",
]


def _radius(sphere: torch.Tensor) -> torch.Tensor:
    return sphere.norm(dim=-1).mean()


def _on_sphere(points: torch.Tensor, radius: torch.Tensor) -> torch.Tensor:
    return points * (radius / points.norm(dim=-1, keepdim=True))


def _nearest_corner(
    topology: TopologyLike, faces: torch.Tensor, barycentric: torch.Tensor
) -> torch.Tensor:
    """The vertex of each located point's triangle closest to it, to
    start the next search from."""
    corners = as_topology(topology).faces.to(faces.device)[faces]
    return corners.gather(-1, barycentric.argmax(-1, keepdim=True))[:, 0]


def compose(
    phi: torch.Tensor,
    psi: torch.Tensor,
    sphere: torch.Tensor,
    topology: TopologyLike,
    init: torch.Tensor | None = None,
    return_init: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """
    Composition `φ ∘ ψ` of deformations of a spherical mesh: `φ`
    interpolated at the points `ψ(x)`.

    Parameters
    ----------
    phi, psi : (V, 3) tensors
        Deformations (positions of the vertices).
    sphere : (V, 3) tensor
        The spherical mesh, centred on 0.
    topology : Topology or (F, 3) integer tensor
        Its faces.
    init : (V,) integer tensor, optional
        Vertices to start locating `ψ(x)` from (default: the vertices
        themselves, which suits deformations close to the identity).
    return_init : bool
        Also return the vertices near `ψ(x)`, to start the next search.

    Returns
    -------
    composed : (V, 3) tensor
    init : (V,) int64 tensor, if `return_init`
    """
    topology = as_topology(topology, len(sphere))
    if init is None:
        init = torch.arange(len(sphere), device=sphere.device)
    location = locate(psi, sphere, topology, "radial", init=init)
    out = interpolate(phi, topology, location.faces, location.barycentric)
    out = _on_sphere(out, _radius(phi))
    if return_init:
        corner = _nearest_corner(
            topology, location.faces, location.barycentric
        )
        return out, corner
    return out


def exponentiate(
    velocity: torch.Tensor,
    sphere: torch.Tensor,
    topology: TopologyLike,
    steps: int = 6,
) -> torch.Tensor:
    """
    Deformation of the sphere obtained by following a stationary
    velocity field for a unit time (scaling and squaring; see the
    [module][fiery.surf.functional.flows]).

    Parameters
    ----------
    velocity : (V, 3) tensor
        Tangent velocity (in the units of the sphere: on a sphere of
        radius `r`, a rotation by `θ` has speed `r θ` at its equator).
    sphere : (V, 3) tensor
        The spherical mesh, centred on 0.
    topology : Topology or (F, 3) integer tensor
        Its faces.
    steps : int
        Number of squarings `K` (the field is divided by `2ᴷ` first).

    Returns
    -------
    phi : (V, 3) tensor
        Positions of the vertices after the deformation, on the sphere.
        `exponentiate(-v)` is its inverse.
    """
    topology = as_topology(topology, len(sphere))
    radius = _radius(sphere)
    unit = sphere / sphere.norm(dim=-1, keepdim=True)
    small = project_tangent(velocity, unit) / (2**steps)
    phi = _on_sphere(exp_map(unit, small / radius), radius)
    init = None
    for _ in range(steps):
        phi, init = compose(phi, phi, sphere, topology, init, return_init=True)
    return phi


def pull(
    values: torch.Tensor,
    phi: torch.Tensor,
    sphere: torch.Tensor,
    topology: TopologyLike,
    init: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    A field of the sphere seen through a deformation: `f ∘ φ` (the
    field at the points `φ(x)`), e.g. the features of a moving subject
    in the space of a template.

    Parameters
    ----------
    values : (V,) or (V, C) tensor
        Field at the vertices of the spherical mesh.
    phi : (N, 3) tensor
        Deformation (or any points of the sphere).
    sphere : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor
    init : (N,) integer tensor, optional
        Vertices near `φ(x)` (default: the nearest of a subset).

    Returns
    -------
    values : (N,) or (N, C) tensor
    """
    location = locate(phi, sphere, topology, "radial", init=init)
    return interpolate(values, topology, location.faces, location.barycentric)


def jacobian_determinant(
    phi: torch.Tensor, sphere: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Local change of area of a deformation of the sphere: the ratio of
    the areas of the triangles after and before it, averaged (by area)
    at each vertex. Values below 0 cannot happen (areas are unsigned);
    folds show as triangles whose orientation flips, see
    [`distortion`][fiery.surf.functional.differential.distortion] and
    the signed areas of
    [`spherical_triangle_areas`][fiery.surf.functional.sphere.spherical_triangle_areas].

    Parameters
    ----------
    phi : (V, 3) tensor
    sphere : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor

    Returns
    -------
    determinant : (V,) tensor
    """
    ratio = distortion(sphere, phi, topology).area
    return face_to_vertex(ratio, sphere, topology)


def vertex_gradient(
    values: torch.Tensor, coords: torch.Tensor, topology: TopologyLike
) -> torch.Tensor:
    """
    Gradient of a piecewise-linear field at the vertices: the
    area-weighted mean of its gradients on the triangles around each
    vertex, projected on the tangent plane (e.g. the gradient of the
    moving features in a Gauss–Newton step of a registration).

    Parameters
    ----------
    values : (V,) tensor
    coords : (V, 3) tensor
    topology : Topology or (F, 3) integer tensor

    Returns
    -------
    gradient : (V, 3) tensor
    """
    from .geometry import vertex_normals

    grad = face_to_vertex(gradient(values, coords, topology), coords, topology)
    return project_tangent(grad, vertex_normals(coords, topology))


def velocity_from_displacement(
    phi: torch.Tensor, sphere: torch.Tensor
) -> torch.Tensor:
    """
    The tangent field whose geodesics reach `φ(x)` in a unit time:
    `log_x(φ(x))` (the inverse of the exponential map at each vertex, a
    first-order approximation of the velocity of `φ` when it is small).

    Parameters
    ----------
    phi : (V, 3) tensor
    sphere : (V, 3) tensor

    Returns
    -------
    velocity : (V, 3) tensor
    """
    radius = _radius(sphere)
    return log_map(sphere / radius, phi / radius) * radius
