"""
Triangle meshes and surfaces in PyTorch.

Three levels, each built on the one below:

- **Tensors**: [`fiery.surf.functional`][fiery.surf.functional] takes
  vertex coordinates `(..., V, 3)` and faces `(F, 3)` and returns
  tensors: normals, areas, curvatures, Laplacian and mass matrices,
  inflation, spherical maps, cortical thickness, ...
- **Connectivity**: a [`Topology`][fiery.surf.Topology] holds the faces
  and the tables computed from them (edges, neighbours, k-rings,
  connected components), computed when first needed and then kept; and
  its topological invariants (boundary, Euler characteristic, genus).
  Every function that takes faces also takes a topology, which then
  shares its tables between calls.
- **Meshes**: a [`Mesh`][fiery.surf.Mesh] holds coordinates and a
  topology, with a method for each function. Meshes behave like tensors:
  methods return new meshes, which share the topology.

```python
import fiery.surf as fs

white = fs.Mesh.read("lh.white")
pial = white.with_coords(fs.Mesh.read("lh.pial").coords)  # one topology
white.topology.genus                    # 0
curv = white.curvature("mean")          # (V,)
inflated, sulc = white.inflate()
sphere = white.spherize()
thickness = white.thickness(pial)

# or, with tensors
normals = fs.functional.vertex_normals(white.coords, white.faces)
```

Surfaces need not be closed or of genus 0, except where a function says
so (spherical maps check it). Triangles must be oriented consistently,
counterclockwise seen from outside, as FreeSurfer's.

Multigrid solvers on mesh pyramids (e.g. the Gauss–Newton steps of
spherical registration): [`fiery.surf.multigrid`][fiery.surf.multigrid].

Maps between the sphere and the plane, with their Jacobians and metric
tensors: [`fiery.surf.projections`][fiery.surf.projections].

Reading and writing files: [`fiery.surf.io`][fiery.surf.io] (GIfTI and
MGH need nibabel).

Parts of this package are adapted from
[synthsurf](https://github.com/balbasty/synthsurf), and the conformalized
mean-curvature flow follows [LaPy](https://github.com/Deep-MI/LaPy) (both
MIT; see `THIRD_PARTY_NOTICES.md`).
"""

from __future__ import annotations

from . import functional, multigrid, projections
from .mesh import Mesh, stack
from .topology import (
    MeshMap,
    MeshPyramid,
    Topology,
    as_topology,
    subdivide,
)

try:
    from ._version import __version__
except ImportError:  # pragma: no cover - not installed
    __version__ = "0+unknown"

__all__ = [
    "Mesh",
    "MeshMap",
    "MeshPyramid",
    "Topology",
    "__version__",
    "as_topology",
    "functional",
    "multigrid",
    "projections",
    "stack",
    "subdivide",
]
