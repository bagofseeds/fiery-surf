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
  means and smoothing, subdivision, boundary, orientation, connected
  components, Euler characteristic, genus.
- **Geometry**: face and vertex normals, angles, face and vertex areas
  (barycentric or mixed Voronoi), centroid, area normalisation.
- **Operators**: stiffness (cotangent Laplacian) and mass matrices of linear
  finite elements.
- **Curvature**: principal, mean and Gaussian curvatures, by quadric fit
  (as FreeSurfer's) or discrete operators.
- **Inflation and spherical maps**: conformalized mean-curvature flow,
  FreeSurfer-like energy descent, sulcal depth, conformal map onto a sphere.
- **Cortical measures**: thickness, midthickness surface and volume, between
  white and pial surfaces or along a flow between them.
- **Icospheres**.
- **I/O** (`fiery.surf.io`): FreeSurfer surfaces and curv files (no extra
  dependency), GIfTI surfaces and overlays, MGH/MGZ overlays (nibabel).

## Compatibility

Python ≥ 3.7 and torch ≥ 1.4. Functions that newer versions of torch provide
have fallbacks on older ones. Direct sparse solves in spherical maps need
SciPy (and, on Linux, torch ≥ 2.0); conjugate gradient is used otherwise.

## License

MIT. Parts are adapted from [synthsurf](https://github.com/balbasty/synthsurf),
[LaPy](https://github.com/Deep-MI/LaPy) and
[surfa](https://github.com/freesurfer/surfa), all MIT: see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
