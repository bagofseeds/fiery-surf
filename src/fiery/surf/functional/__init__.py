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
- [`differential`][fiery.surf.functional.differential]: tangent frames,
  Jacobians and metric tensors of maps between meshes (inflation,
  spherical maps, flattening, charts), distortion, gradient,
  divergence, geodesic distances;
- [`barycentric`][fiery.surf.functional.barycentric]: location of points
  on a mesh (closest point, or radial for spheres), interpolation,
  resampling between meshes, random points on a surface;
- [`parametrization`][fiery.surf.functional.parametrization]:
  flattening of disc-like patches (Tutte, harmonic);
- [`sphere`][fiery.surf.functional.sphere]: spherical coordinates,
  great-circle distances, exponential and logarithmic maps, rotations,
  spherical triangles;
- [`harmonics`][fiery.surf.functional.harmonics]: real spherical
  harmonics, analysis and synthesis of fields on spherical meshes,
  rotations, power spectra, smoothing;
- [`latlon`][fiery.surf.functional.latlon]: latitude–longitude grids
  of the sphere (Gauss–Legendre or equiangular): quadrature, frames,
  interpolation across the poles, finite-difference gradients,
  resampling to and from spherical meshes;
- [`unfolding`][fiery.surf.functional.unfolding]: spherical maps with
  low distortion (symmetric Dirichlet energy), as `mris_sphere`;
- [`spectral`][fiery.surf.functional.spectral]: Laplace–Beltrami
  eigenmodes, fields in their basis, heat diffusion, heat kernel
  signatures;
- [`regularisers`][fiery.surf.functional.regularisers]: regularisers of
  tangent velocity fields (absolute, membrane, bending, linear
  elasticity), as DARTEL's;
- [`flows`][fiery.surf.functional.flows]: deformations of the sphere:
  exponentiation of velocities, composition, resampling through
  deformations, Jacobians;
- [`volumes`][fiery.surf.functional.volumes]: values and gradients of
  volumes at points of surfaces;
- [`clusters`][fiery.surf.functional.clusters]: connected components
  of masks of vertices;
- [`comparison`][fiery.surf.functional.comparison]: distances between
  surfaces (Hausdorff, HD95, ASSD, Chamfer);
- [`nearest`][fiery.surf.functional.nearest]: exact nearest vertices
  (spatial grid);
- [`decimation`][fiery.surf.functional.decimation]: simplification by
  quadric-error edge collapses (parallel passes);
- [`distance`][fiery.surf.functional.distance]: signed distances to
  closed surfaces, at points and on volumes;
- [`intrinsic`][fiery.surf.functional.intrinsic]: intrinsic Delaunay
  triangulations and their Laplacian (no negative weights);
- [`intersections`][fiery.surf.functional.intersections]:
  self-intersections (spatial hash and exact tests);
- [`ico`][fiery.surf.functional.ico]: icospheres.

Batches: the functions that compute local quantities (geometry,
operators, curvatures, energies, measures between surfaces, the
differential geometry of maps, spherical harmonics, sampling of volumes)
take coordinates with leading batch dimensions, `(..., V, 3)`: several
meshes with the same faces (e.g. the outputs of a network for a batch of
subjects on a template topology). The iterative algorithms (inflation,
spherical maps, geodesic distances, flattening, diffusion, eigenmodes,
decimation, location of points, flows, distances to surfaces) work on one
mesh at a time.

Memory: no function holds more than a few arrays of the size of the
vertices or faces at a time. Neighbourhoods are processed one column of
their table at a time, flows one step at a time, and k-rings in blocks
of vertices.
"""

from __future__ import annotations

from . import (
    flows,
    harmonics,
    latlon,
    regularisers,
    spectral,
    sphere,
    volumes,
)
from .barycentric import (
    Location,
    barycentric_coordinates,
    closest_points_on_triangles,
    interpolate,
    locate,
    resample,
    sample_points,
)
from .clusters import Clusters, clusters
from .comparison import SurfaceComparison, compare_surfaces, point_to_surface
from .curvature import (
    curvature,
    curvature_mode,
    gaussian_curvature,
    mean_curvature,
    principal_curvatures,
    quadric_fit,
)
from .decimation import Decimation, decimate
from .differential import (
    Distortion,
    distortion,
    divergence,
    face_frames,
    face_to_vertex,
    geodesic_distance,
    gradient,
    jacobians,
    metric_tensors,
    singular_values,
    vertex_to_face,
)
from .distance import (
    Pseudonormals,
    distance_volume,
    pseudonormals,
    signed_distance,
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
from .ico import IcosphereLocator, icosahedron, icosphere, iter_icospheres
from .inflation import (
    Inflated,
    edge_lengths,
    flatness,
    folding_energy,
    inflate,
    inflate_cmcf,
    inflate_freesurfer,
    metric_distortion_energy,
    spherize,
    spring_energy,
)
from .intersections import Intersections, self_intersections
from .intrinsic import (
    IntrinsicTriangulation,
    cotangents_from_lengths,
    intrinsic_delaunay,
    intrinsic_stiffness,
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
from .nearest import nearest_vertex
from .operators import (
    VertexOperator,
    cotangents,
    mass,
    nested_dissection,
    stiffness,
)
from .parametrization import flatten_disc
from .spectral import fwhm_to_time, smooth_fwhm
from .unfolding import sphere_distortion, unfold_sphere

__all__ = [
    "Clusters",
    "Decimation",
    "Distortion",
    "IcosphereLocator",
    "FLOW_OUTPUTS",
    "FlowMeasures",
    "Inflated",
    "Intersections",
    "IntrinsicTriangulation",
    "Location",
    "MIDTHICKNESS_METHODS",
    "Pseudonormals",
    "SurfaceComparison",
    "THICKNESS_METHODS",
    "VertexOperator",
    "barycentric_coordinates",
    "centroid",
    "closest_points_on_triangles",
    "clusters",
    "compare_surfaces",
    "corner_angles",
    "cotangents",
    "cotangents_from_lengths",
    "curvature",
    "curvature_mode",
    "decimate",
    "distance_volume",
    "distortion",
    "divergence",
    "edge_lengths",
    "face_areas",
    "face_frames",
    "face_normals",
    "face_to_vertex",
    "flatness",
    "flatten_disc",
    "flow_drift",
    "flows",
    "folding_energy",
    "fwhm_to_time",
    "gaussian_curvature",
    "geodesic_distance",
    "gradient",
    "harmonics",
    "icosahedron",
    "icosphere",
    "inflate",
    "inflate_cmcf",
    "inflate_freesurfer",
    "interpolate",
    "intrinsic_delaunay",
    "intrinsic_stiffness",
    "iter_icospheres",
    "jacobians",
    "latlon",
    "locate",
    "mass",
    "mean_curvature",
    "metric_distortion_energy",
    "metric_tensors",
    "midthickness",
    "nearest_vertex",
    "nearest_vertices",
    "nested_dissection",
    "normalize_area",
    "point_to_surface",
    "principal_curvatures",
    "pseudonormals",
    "quadric_fit",
    "regularisers",
    "resample",
    "sample_points",
    "self_intersections",
    "signed_distance",
    "singular_values",
    "smooth_fwhm",
    "spectral",
    "sphere",
    "sphere_distortion",
    "spherize",
    "spring_energy",
    "stiffness",
    "surface_area",
    "thickness",
    "unfold_sphere",
    "vertex_areas",
    "vertex_normals",
    "vertex_to_face",
    "vertex_volumes",
    "volumes",
]
