# fiery-surf

Triangle meshes and surfaces in PyTorch.

`fiery.surf` is a [`fiery`](https://bagofseeds.github.io/fiery/) match of
classical tools for triangle meshes: cortical surfaces such as FreeSurfer's,
but also any orientable mesh (open or closed, of any genus). Everything runs
on tensors, on any device, with autograd.

```shell
pip install fiery-surf            # torch only
pip install "fiery-surf[io]"      # + nibabel, for GIfTI and MGH files
pip install "fiery-surf[all]"     # + scipy, for direct sparse solves
```

## Three levels

| Level | What it is | Holds |
| ----- | ---------- | ----- |
| `fiery.surf.functional` | functions on tensors: coordinates `(..., V, 3)` and faces `(F, 3)` in, tensors out | nothing |
| `Topology` | the faces, the tables computed from them (edges, neighbours, k-rings, components) and the topological invariants | tables, computed when first needed |
| `Mesh` | coordinates and a topology, with a method for each function | coordinates |

The functions are the implementation; the methods of `Mesh` call them.
Every function that takes faces also takes a `Topology`, which then shares
its tables between calls instead of rebuilding them.

```python
import fiery.surf as fs

white = fs.Mesh.read("lh.white")
pial = white.with_coords(fs.Mesh.read("lh.pial").coords)  # same topology

white.topology.genus                 # 0
white.topology.is_closed             # True
curv = white.curvature("mean")       # (V,)
area = white.vertex_areas()          # (V,)
inflated, sulc = white.inflate()     # Mesh, (V,)
sphere = white.spherize()            # conformal map onto a sphere
thickness = white.thickness(pial)    # (V,)

# the same, on tensors
import fiery.surf.functional as F
normals = F.vertex_normals(white.coords, white.faces)
```

Meshes behave like tensors: methods return new meshes, which share the
topology of the mesh they come from (`with_coords`, `smooth`, `inflate`,
`to`, ...). Nothing computed from the coordinates is kept, since
coordinates often change during an optimisation.

`Topology` is an `nn.Module`: a network that holds one moves its tables
with its own `.to(device)`, and they stay out of its `state_dict`. Called
directly, `Topology.to()` returns a moved copy, like `Tensor.to()`, so that
a topology shared by several meshes is never moved under their feet.

## What is in it

- **Connectivity**: edges, 1-ring and k-ring neighbourhoods, neighbour sums,
  means and smoothing, subdivision, decimation (quadric-error edge
  collapses, in parallel passes), multi-resolution pyramids of subdivisions
  or decimations (interpolation and restriction between levels), boundary loops, orientation, connected
  components, Euler characteristic, genus.
- **Geometry**: face and vertex normals, angles, face and vertex areas
  (barycentric or mixed Voronoi), centroid, area normalisation.
- **Operators**: stiffness (cotangent Laplacian) and mass matrices of linear
  finite elements.
- **Differential geometry**: tangent frames; Jacobians and metric tensors of
  the map between two embeddings of a mesh (a surface and its inflated,
  spherical or flattened version, a chart and its surface); area, angle and
  length distortion; gradient and divergence; geodesic distances (heat
  method).
- **Curvature**: principal, mean and Gaussian curvatures, by quadric fit
  (as FreeSurfer's) or discrete operators.
- **Inflation and spherical maps**: conformalized mean-curvature flow,
  FreeSurfer-like energy descent, sulcal depth, conformal map onto a sphere.
- **Sphere ↔ plane projections** (`fiery.surf.projections`): stereographic,
  Lambert azimuthal equal-area, azimuthal equidistant, gnomonic,
  orthographic, equirectangular, Mercator, Lambert cylindrical; forward and
  inverse maps, their Jacobians, metric tensors, area elements and scale
  factors. Spherical coordinates, exponential and logarithmic maps,
  great-circle distances.
- **Flattening** of disc-like patches (Tutte, harmonic).
- **Surface comparisons**: Hausdorff distance and its percentiles (HD95),
  average symmetric surface distance, Chamfer distance; exact nearest
  vertices (spatial grid).
- **Smoothing by FWHM** along the surface (heat diffusion), and clusters of
  masks of vertices.
- **Möbius centring** of conformal spherical maps.
- **Points on surfaces**: location (closest point, or radial for spheres),
  barycentric interpolation, resampling between meshes (as `mri_surf2surf`
  through spherical registrations), uniform random points.
- **Spherical harmonics**: real orthonormal basis, analysis (least squares
  or quadrature) and synthesis on spherical meshes, rotations of
  coefficients, power spectra, smoothing; **Laplace–Beltrami eigenmodes**, heat diffusion and heat
  kernel signatures on any surface.
- **Spherical registration tools**: regularisers of tangent velocity
  fields (absolute, membrane, bending, linear elasticity with covariant
  derivatives: rotations are free), exponentiation of velocities by scaling
  and squaring, composition, resampling through deformations, Jacobians;
  geometric multigrid on icosphere pyramids (V-cycles, full multigrid, or
  as a preconditioner of conjugate gradients) for the Gauss–Newton steps.
- **Volumes at vertices**: sampling and gradients (nearest, linear; spline
  orders with [`fiery-interpol`](https://github.com/bagofseeds/fiery-interpol)).
- **Signed distances** to closed surfaces: at points, and on volumes (exact
  in a narrow band, angle-weighted pseudo-normals for signs, far field by
  the distance transform of
  [`fiery-distmap`](https://github.com/bagofseeds/fiery-distmap) or
  truncation); **self-intersections** (spatial hash, exact tests).
- **Cortical measures**: thickness, midthickness surface and volume, between
  white and pial surfaces or along a flow between them.
- **Icospheres**.
- **I/O** (`fiery.surf.io`): FreeSurfer surfaces, curv files, annotations
  and labels (no extra dependency), GIfTI surfaces and overlays, MGH/MGZ
  overlays (nibabel).

The distortion of any map between embeddings is one call, e.g. after an
inflation:

```python
inflated, sulc = white.inflate()
d = white.distortion(inflated)        # per triangle: singular values,
                                      # area ratio, conformal, isometric
area = white.face_to_vertex(d.area)   # per vertex
g = white.metric_tensors(inflated)    # (F, 2, 2) pulled-back metric
```

## Compatibility

Python ≥ 3.7 and torch ≥ 1.4. Functions that newer versions of torch provide
have fallbacks on older ones. Direct sparse solves in spherical maps need
SciPy (and, on Linux, torch ≥ 2.0); conjugate gradient is used otherwise.

## License

MIT. Parts are adapted from [synthsurf](https://github.com/balbasty/synthsurf),
[LaPy](https://github.com/Deep-MI/LaPy) and
[surfa](https://github.com/freesurfer/surfa), all MIT: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
