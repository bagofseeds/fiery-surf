"""
Functions on tensors: vertex coordinates and faces in, tensors out.

Vertices are `(..., V, 3)` floating-point tensors (leading batch
dimensions allowed wherever a function says so) and faces `(F, 3)`
integer tensors, oriented counterclockwise seen from outside (as
FreeSurfer's), so that normals point outwards. Wherever a function takes
the faces of a mesh, it also takes a [`Topology`][fiery.surf.Topology]:
the faces and the tables computed from them (edges, neighbours, ...),
which are then shared between calls instead of being computed by each.

- [`geometry`][fiery.surf.functional.geometry]: face and vertex normals,
  angles, face and vertex areas, centroid and normalisation;
- [`operators`][fiery.surf.functional.operators]: stiffness (cotangent
  Laplacian) and mass matrices of linear finite elements;
- [`curvature`][fiery.surf.functional.curvature]: principal, mean and
  Gaussian curvatures (quadric fit or discrete operators);
- [`inflation`][fiery.surf.functional.inflation]: inflation
  (conformalized mean-curvature flow, or FreeSurfer-like energy
  descent), sulcal depth, and conformal spherical map;
- [`metrics`][fiery.surf.functional.metrics]: cortical thickness, volume
  and midthickness surface, from the white and pial surfaces, or from
  the flow between them;
- [`ico`][fiery.surf.functional.ico]: icospheres.

Memory: no function holds more than a few arrays of the size of the
vertices or faces at a time. Neighbourhoods are processed one column of
their table at a time, flows one step at a time, and k-rings in blocks
of vertices.
"""

from __future__ import annotations

from .curvature import (
    curvature,
    curvature_mode,
    gaussian_curvature,
    mean_curvature,
    principal_curvatures,
    quadric_fit,
)
from .geometry import (
    centroid,
    corner_angles,
    face_areas,
    face_normals,
    normalize_area,
    surface_area,
    vertex_areas,
    vertex_normals,
)
from .ico import icosahedron, icosphere, iter_icospheres
from .inflation import (
    Inflated,
    edge_lengths,
    flatness,
    inflate,
    inflate_cmcf,
    inflate_freesurfer,
    metric_distortion_energy,
    spherize,
    spring_energy,
)
from .metrics import (
    FLOW_OUTPUTS,
    MIDTHICKNESS_METHODS,
    THICKNESS_METHODS,
    FlowMeasures,
    flow_drift,
    midthickness,
    nearest_vertices,
    thickness,
    vertex_volumes,
)
from .operators import (
    VertexOperator,
    cotangents,
    mass,
    nested_dissection,
    stiffness,
)

__all__ = [
    "FLOW_OUTPUTS",
    "FlowMeasures",
    "Inflated",
    "MIDTHICKNESS_METHODS",
    "THICKNESS_METHODS",
    "VertexOperator",
    "centroid",
    "corner_angles",
    "cotangents",
    "curvature",
    "curvature_mode",
    "edge_lengths",
    "face_areas",
    "face_normals",
    "flatness",
    "flow_drift",
    "gaussian_curvature",
    "icosahedron",
    "icosphere",
    "inflate",
    "inflate_cmcf",
    "inflate_freesurfer",
    "iter_icospheres",
    "mass",
    "mean_curvature",
    "metric_distortion_energy",
    "midthickness",
    "nearest_vertices",
    "nested_dissection",
    "normalize_area",
    "principal_curvatures",
    "quadric_fit",
    "spherize",
    "spring_energy",
    "stiffness",
    "surface_area",
    "thickness",
    "vertex_areas",
    "vertex_normals",
    "vertex_volumes",
]
