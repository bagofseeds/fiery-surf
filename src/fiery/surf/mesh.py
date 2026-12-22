"""
Triangle meshes: vertex coordinates and their connectivity.

A [`Mesh`][] holds the coordinates of its vertices and a
[`Topology`][fiery.surf.topology.Topology]. Its methods are thin wrappers
around the functions of [`fiery.surf.functional`][fiery.surf.functional],
which take tensors.

Meshes behave like tensors: operations return new meshes and leave
theirs as they were. A mesh built from another one's coordinates
(`white.with_coords(pial_coords)`, or the result of `smooth()`,
`inflate()`, `spherize()`, ...) shares its topology, and with it the
tables computed from the faces (edges, neighbours, ...): they are
computed once for all the surfaces of a hemisphere.

Nothing computed from the coordinates (normals, areas, curvatures, ...)
is kept by the mesh: coordinates are often updated during an
optimisation, and kept values would go stale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import torch

from . import functional as F
from .topology import Topology, TopologyLike, as_topology

if TYPE_CHECKING:
    from .functional.operators import VertexOperator
    from .io import PathLike
    from .projections import Projection

__all__ = ["Mesh", "stack"]


class Mesh:
    """
    A triangle mesh.

    Parameters
    ----------
    coords : (..., V, 3) tensor
        Vertex coordinates. Leading batch dimensions hold meshes that
        share their faces: the methods that compute local quantities
        (geometry, operators, curvatures, measures, differential
        geometry of maps, spherical harmonics, sampling of volumes)
        accept them; the iterative algorithms (inflation, spherical
        maps, geodesics, flattening, diffusion, eigenmodes, decimation,
        location of points, distances) work on a single mesh (see
        [`fiery.surf.functional`][fiery.surf.functional]).
    topology : Topology or (F, 3) integer tensor
        Connectivity of the mesh, or its faces (oriented
        counterclockwise seen from outside, as FreeSurfer's). A topology
        is shared with the meshes built from this one.

    Attributes
    ----------
    coords : (..., V, 3) tensor
    topology : Topology
    """

    def __init__(self, coords: torch.Tensor, topology: TopologyLike) -> None:
        coords = torch.as_tensor(coords)
        if not coords.dtype.is_floating_point:
            coords = coords.to(torch.get_default_dtype())
        if coords.dim() < 2 or coords.shape[-1] != 3:
            raise ValueError(
                f"Expected (..., V, 3) coordinates, got {tuple(coords.shape)}"
            )
        if torch.is_tensor(topology):
            topology = torch.as_tensor(topology).to(coords.device)
        self.coords = coords
        self.topology = as_topology(topology, coords.shape[-2])

    # ------------------------------------------------------------------
    # Construction, conversion
    # ------------------------------------------------------------------

    @classmethod
    def icosphere(
        cls, level: int = 0, dtype: torch.dtype = torch.float32
    ) -> Mesh:
        """
        Icosphere of a given level, on the unit sphere (see
        [`icosphere`][fiery.surf.functional.ico.icosphere]).

        Parameters
        ----------
        level : int
            Number of subdivisions of the icosahedron: `10·4^level + 2`
            vertices.
        dtype : torch.dtype

        Returns
        -------
        mesh : Mesh
        """
        coords, faces = F.icosphere(level, dtype)
        return cls(coords, Topology(faces, len(coords)))

    @classmethod
    def read(cls, path: PathLike) -> Mesh:
        """
        Read a surface file: FreeSurfer binary or GIfTI (needs nibabel;
        see [`read_surface`][fiery.surf.io.read_surface]).

        Parameters
        ----------
        path : str or PathLike

        Returns
        -------
        mesh : Mesh
        """
        from .io import read_surface

        surface = read_surface(path)
        return cls(surface.vertices, surface.faces)

    def write(self, path: PathLike) -> None:
        """
        Write a surface file, without metadata (see
        [`write_surface`][fiery.surf.io.write_surface]: use it to write
        a volume geometry).

        Parameters
        ----------
        path : str or PathLike
            GIfTI if it ends with `.gii`, else FreeSurfer binary.
        """
        from .io import Surface, write_surface

        if self.coords.dim() != 2:
            raise ValueError("Only a single mesh can be written")
        write_surface(path, Surface(self.coords, self.faces))

    def with_coords(self, coords: torch.Tensor) -> Mesh:
        """
        A mesh with other coordinates and the same topology.

        Parameters
        ----------
        coords : (..., V, 3) tensor

        Returns
        -------
        mesh : Mesh
        """
        return type(self)(coords, self.topology)

    def to(self, *args, **kwargs) -> Mesh:
        """
        A copy with its coordinates converted by `Tensor.to` (same
        arguments), and its topology on their device. Returns `self` if
        nothing changes.

        Returns
        -------
        mesh : Mesh
        """
        coords = self.coords.to(*args, **kwargs)
        topology = self.topology.to(coords.device)
        if coords is self.coords and topology is self.topology:
            return self
        return type(self)(coords, topology)

    def cpu(self) -> Mesh:
        """A copy on the CPU (or `self`)."""
        return self.to("cpu")

    def cuda(self, device: int | torch.device | None = None) -> Mesh:
        """A copy on a CUDA device (or `self`)."""
        return self.to(torch.device("cuda") if device is None else device)

    def float(self) -> Mesh:
        """A copy with float32 coordinates (or `self`)."""
        return self.to(torch.float32)

    def double(self) -> Mesh:
        """A copy with float64 coordinates (or `self`)."""
        return self.to(torch.float64)

    def detach(self) -> Mesh:
        """A mesh whose coordinates are detached from the graph."""
        return self.with_coords(self.coords.detach())

    def clone(self) -> Mesh:
        """A mesh with a copy of the coordinates (same topology)."""
        return self.with_coords(self.coords.clone())

    def requires_grad_(self, requires_grad: bool = True) -> Mesh:
        """Record operations on the coordinates (in place); returns
        `self`."""
        self.coords.requires_grad_(requires_grad)
        return self

    def __repr__(self) -> str:
        batch = tuple(self.coords.shape[:-2])
        extra = f", batch={batch}" if batch else ""
        return (
            f"{type(self).__name__}(nb_vertices={self.nb_vertices}, "
            f"nb_faces={self.nb_faces}{extra}, dtype={self.dtype}, "
            f"device={self.device})"
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def faces(self) -> torch.Tensor:
        """`(F, 3)` vertex indices of each triangle."""
        return self.topology.faces

    @property
    def nb_vertices(self) -> int:
        """Number of vertices."""
        return self.topology.nb_vertices

    @property
    def nb_faces(self) -> int:
        """Number of triangles."""
        return self.topology.nb_faces

    @property
    def batch_shape(self) -> torch.Size:
        """Leading batch dimensions of the coordinates."""
        return self.coords.shape[:-2]

    @property
    def dtype(self) -> torch.dtype:
        """Data type of the coordinates."""
        return self.coords.dtype

    @property
    def device(self) -> torch.device:
        """Device of the coordinates."""
        return self.coords.device

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def face_normals(self, normalize: bool = False) -> torch.Tensor:
        """
        Normal of each triangle, of norm twice its area unless
        `normalize` (see
        [`face_normals`][fiery.surf.functional.geometry.face_normals]).
        Batched.

        Returns
        -------
        normals : (..., F, 3) tensor
        """
        return F.face_normals(self.coords, self.topology, normalize)

    def vertex_normals(
        self, area_weighted: bool = True, eps: float = 0.0
    ) -> torch.Tensor:
        """
        Unit normal of each vertex (see
        [`vertex_normals`][fiery.surf.functional.geometry.vertex_normals]).
        Batched.

        Returns
        -------
        normals : (..., V, 3) tensor
        """
        return F.vertex_normals(self.coords, self.topology, area_weighted, eps)

    def face_areas(self) -> torch.Tensor:
        """
        Area of each triangle. Batched.

        Returns
        -------
        areas : (..., F) tensor
        """
        return F.face_areas(self.coords, self.topology)

    def vertex_areas(self, kind: str = "barycentric") -> torch.Tensor:
        """
        Area attached to each vertex (see
        [`vertex_areas`][fiery.surf.functional.geometry.vertex_areas]).
        Batched.

        Returns
        -------
        areas : (..., V) tensor
        """
        return F.vertex_areas(self.coords, self.topology, kind)

    def corner_angles(self) -> torch.Tensor:
        """
        Angle at each corner of each triangle. Batched.

        Returns
        -------
        angles : (..., F, 3) tensor
        """
        return F.corner_angles(self.coords, self.topology)

    def surface_area(self) -> torch.Tensor:
        """
        Total area. Batched.

        Returns
        -------
        area : (...) tensor
        """
        return F.surface_area(self.coords, self.topology)

    def centroid(self) -> torch.Tensor:
        """
        Centre of mass of the surface. Batched.

        Returns
        -------
        centroid : (..., 3) tensor
        """
        return F.centroid(self.coords, self.topology)

    def normalize_area(self) -> tuple[Mesh, torch.Tensor, torch.Tensor]:
        """
        Move the centroid to the origin and scale the surface to the area
        of the unit sphere (see
        [`normalize_area`][fiery.surf.functional.geometry.normalize_area]).
        Batched.

        Returns
        -------
        mesh : Mesh
        center : (..., 3) tensor
        scale : (...) tensor
        """
        coords, center, scale = F.normalize_area(self.coords, self.topology)
        return self.with_coords(coords), center, scale

    def edge_lengths(self) -> torch.Tensor:
        """
        Length of each edge, in the neighbour table of the topology (see
        [`edge_lengths`][fiery.surf.functional.inflation.edge_lengths]).

        Returns
        -------
        lengths : (V, K) tensor
        """
        return F.edge_lengths(self.coords, self.topology)

    # ------------------------------------------------------------------
    # Operators
    # ------------------------------------------------------------------

    def cotangents(self) -> torch.Tensor:
        """
        Cotangent of the angle at each corner of each triangle.

        Returns
        -------
        cot : (F, 3) tensor
        """
        return F.cotangents(self.coords, self.topology)

    def stiffness(self) -> VertexOperator:
        """
        Stiffness matrix (cotangent Laplacian) of linear finite elements
        (see [`stiffness`][fiery.surf.functional.operators.stiffness]).

        Returns
        -------
        operator : VertexOperator
        """
        return F.stiffness(self.coords, self.topology)

    def mass(self, lumped: bool = False) -> VertexOperator:
        """
        Mass matrix of linear finite elements (see
        [`mass`][fiery.surf.functional.operators.mass]).

        Returns
        -------
        operator : VertexOperator
        """
        return F.mass(self.coords, self.topology, lumped)

    # ------------------------------------------------------------------
    # Curvature
    # ------------------------------------------------------------------

    def curvature(
        self,
        mode: str = "mean",
        method: str = "quadric",
        rings: int = 2,
        smooth: int = 0,
    ) -> torch.Tensor:
        """
        Curvature of each vertex (see
        [`curvature`][fiery.surf.functional.curvature.curvature]).

        Parameters
        ----------
        mode : {'mean', 'gaussian', 'k1', 'k2'}
        method : {'quadric', 'cotangent'}
        rings : int
            Neighbourhood of the quadric fit.
        smooth : int
            Number of neighbour averages of the result.

        Returns
        -------
        curvature : (V,) tensor
        """
        return F.curvature(
            self.coords, self.topology, mode, method, rings, smooth
        )

    def principal_curvatures(
        self,
        method: str = "quadric",
        rings: int = 2,
        return_directions: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Principal curvatures of each vertex (see
        [`principal_curvatures`][fiery.surf.functional.curvature.principal_curvatures]).

        Returns
        -------
        curvatures : (V, 2) tensor
        directions : (V, 2, 3) tensor, if `return_directions`
        """
        return F.principal_curvatures(
            self.coords,
            self.topology,
            method,
            rings,
            return_directions=return_directions,
        )

    def mean_curvature(self) -> torch.Tensor:
        """
        Mean curvature of each vertex, from the cotangent Laplacian (see
        [`mean_curvature`][fiery.surf.functional.curvature.mean_curvature]).

        Returns
        -------
        curvature : (V,) tensor
        """
        return F.mean_curvature(self.coords, self.topology)

    def gaussian_curvature(self) -> torch.Tensor:
        """
        Gaussian curvature of each vertex, from angle defects (see
        [`gaussian_curvature`][fiery.surf.functional.curvature.gaussian_curvature]).

        Returns
        -------
        curvature : (V,) tensor
        """
        return F.gaussian_curvature(self.coords, self.topology)

    # ------------------------------------------------------------------
    # Smoothing, subdivision, inflation, spherical maps
    # ------------------------------------------------------------------

    def smooth(self, nb_iter: int = 1) -> Mesh:
        """
        Replace each vertex by the mean of itself and its neighbours,
        `nb_iter` times (see
        [`Topology.smooth`][fiery.surf.topology.Topology.smooth]).
        Batched.

        Returns
        -------
        mesh : Mesh
        """
        return self.with_coords(self.topology.smooth(self.coords, nb_iter))

    def decimate(
        self, target: int | float = 0.25, **kwargs
    ) -> tuple[Mesh, torch.Tensor]:
        """
        Simplify the mesh by quadric-error edge collapses (see
        [`decimate`][fiery.surf.functional.decimation.decimate]).

        Parameters
        ----------
        target : int or float
            Number (int) or fraction (float) of vertices to keep.

        Returns
        -------
        mesh : Mesh
        vertex_map : (V,) int64 tensor
            Vertex of the new mesh that each vertex was merged into.
        """
        result = F.decimate(self.coords, self.topology, target, **kwargs)
        return type(self)(result.coords, result.faces), result.vertex_map

    def subdivide(self) -> Mesh:
        """
        Split each triangle in four at the midpoints of its edges (see
        [`subdivide`][fiery.surf.topology.subdivide]). Batched.

        Returns
        -------
        mesh : Mesh
            Its vertices are those of this mesh followed by the
            midpoints of its edges.
        """
        from .topology import subdivide

        topology, link = subdivide(self.topology)
        return type(self)(link.upsample(self.coords), topology)

    def inflate(
        self, method: str = "cmcf", **kwargs
    ) -> tuple[Mesh, torch.Tensor]:
        """
        Inflate the surface (see
        [`inflate`][fiery.surf.functional.inflation.inflate], which
        lists the options of each method).

        Parameters
        ----------
        method : {'cmcf', 'freesurfer'}

        Returns
        -------
        inflated : Mesh
            Same centroid and area as this one.
        sulc : (V,) tensor
            Sulcal depth: displacement along the normal accumulated
            during the inflation (positive in sulci).
        """
        out = F.inflate(self.coords, self.topology, method, **kwargs)
        return self.with_coords(out.vertices), out.sulc

    def spherize(self, radius: float = 100.0, **kwargs) -> Mesh:
        """
        Conformal map of a closed surface of genus 0 onto a sphere (see
        [`spherize`][fiery.surf.functional.inflation.spherize], which
        lists the options).

        Parameters
        ----------
        radius : float
            Radius of the sphere, centred on 0.

        Returns
        -------
        sphere : Mesh
        """
        return self.with_coords(
            F.spherize(self.coords, self.topology, radius, **kwargs)
        )

    def unfold_sphere(
        self, sphere: Mesh | torch.Tensor | None = None, **kwargs
    ) -> Mesh:
        """
        Spherical map with low distortion of areas and angles, and
        without folds (see
        [`unfold_sphere`][fiery.surf.functional.unfolding.unfold_sphere]):
        the symmetric Dirichlet energy, from a first (by default
        conformal) map.

        Parameters
        ----------
        sphere : Mesh or (V, 3) tensor, optional
            First map (default: `self.spherize()`).

        Returns
        -------
        sphere : Mesh
        """
        if isinstance(sphere, Mesh):
            sphere = sphere.coords
        return self.with_coords(
            F.unfold_sphere(self.coords, self.topology, sphere, **kwargs)
        )

    def flatness(self) -> torch.Tensor:
        """
        Mean distance from the neighbours of each vertex to its tangent
        plane, relative to the mean edge length (see
        [`flatness`][fiery.surf.functional.inflation.flatness]).

        Returns
        -------
        flatness : () tensor
        """
        return F.flatness(self.coords, self.topology)

    # ------------------------------------------------------------------
    # Maps to other embeddings: Jacobians, metrics, distortion
    # ------------------------------------------------------------------

    def face_frames(self) -> torch.Tensor:
        """
        Orthonormal tangent frame of each triangle (see
        [`face_frames`][fiery.surf.functional.differential.face_frames]).
        Batched.

        Returns
        -------
        frames : (..., F, 3, 2) tensor
        """
        return F.face_frames(self.coords, self.topology)

    def jacobians(
        self, target: Mesh | torch.Tensor, frame: str = "local"
    ) -> torch.Tensor:
        """
        Jacobian, on each triangle, of the piecewise-linear map from this
        mesh to another embedding of it: its inflated, spherical or
        flattened version, or another surface of the same topology (see
        [`jacobians`][fiery.surf.functional.differential.jacobians]).

        Parameters
        ----------
        target : Mesh or (..., V, 2 or 3) tensor
        frame : {'local', 'ambient'}

        Returns
        -------
        jacobians : (..., F, Dt, 2) or (..., F, Dt, 3) tensor
        """
        return F.jacobians(
            self.coords, self._coords_of(target), self.topology, frame
        )

    def metric_tensors(self, target: Mesh | torch.Tensor) -> torch.Tensor:
        """
        Metric of another embedding pulled back onto this mesh, on each
        triangle (see
        [`metric_tensors`][fiery.surf.functional.differential.metric_tensors]).

        Returns
        -------
        metrics : (..., F, 2, 2) tensor
        """
        return F.metric_tensors(
            self.coords, self._coords_of(target), self.topology
        )

    def distortion(self, target: Mesh | torch.Tensor) -> F.Distortion:
        """
        Area, angle and length distortion of the map from this mesh to
        another embedding of it, on each triangle (see
        [`distortion`][fiery.surf.functional.differential.distortion];
        [`face_to_vertex`][] gives values at the vertices).

        Returns
        -------
        distortion : Distortion
        """
        return F.distortion(
            self.coords, self._coords_of(target), self.topology
        )

    # ------------------------------------------------------------------
    # Fields
    # ------------------------------------------------------------------

    def face_to_vertex(self, values: torch.Tensor) -> torch.Tensor:
        """
        Area-weighted mean of values on the triangles around each vertex.

        Parameters
        ----------
        values : (..., F) or (..., F, C) tensor

        Returns
        -------
        values : (..., V) or (..., V, C) tensor
        """
        return F.face_to_vertex(values, self.coords, self.topology)

    def vertex_to_face(self, values: torch.Tensor) -> torch.Tensor:
        """
        Mean of the values at the vertices of each triangle.

        Parameters
        ----------
        values : (..., V) tensor

        Returns
        -------
        values : (..., F) tensor
        """
        return F.vertex_to_face(values, self.topology)

    def gradient(self, values: torch.Tensor) -> torch.Tensor:
        """
        Gradient of a piecewise-linear field on each triangle (see
        [`gradient`][fiery.surf.functional.differential.gradient]).

        Parameters
        ----------
        values : (..., V) tensor

        Returns
        -------
        gradient : (..., F, 3) tensor
        """
        return F.gradient(values, self.coords, self.topology)

    def divergence(self, field: torch.Tensor) -> torch.Tensor:
        """
        Integrated divergence of a field constant on each triangle (see
        [`divergence`][fiery.surf.functional.differential.divergence]).

        Parameters
        ----------
        field : (..., F, 3) tensor

        Returns
        -------
        divergence : (..., V) tensor
        """
        return F.divergence(field, self.coords, self.topology)

    def geodesic_distance(
        self, sources: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        """
        Geodesic distance from a set of vertices, by the heat method (see
        [`geodesic_distance`][fiery.surf.functional.differential.geodesic_distance]).

        Parameters
        ----------
        sources : (N,) integer tensor

        Returns
        -------
        distance : (V,) tensor
        """
        return F.geodesic_distance(
            self.coords, self.topology, sources, **kwargs
        )

    def diffuse(
        self, values: torch.Tensor, time: float, steps: int = 1, **kwargs
    ) -> torch.Tensor:
        """
        Heat diffusion of a field on the surface (see
        [`diffuse`][fiery.surf.functional.spectral.diffuse]).

        Parameters
        ----------
        values : (V,) or (V, C) tensor
        time : float
            In squared units of the coordinates.
        steps : int

        Returns
        -------
        values : (V,) or (V, C) tensor
        """
        return F.spectral.diffuse(
            values, self.coords, self.topology, time, steps, **kwargs
        )

    def smooth_fwhm(
        self, values: torch.Tensor, fwhm: float, steps: int = 16, **kwargs
    ) -> torch.Tensor:
        """
        Smooth a field along the surface with a kernel of given full
        width at half maximum (see
        [`smooth_fwhm`][fiery.surf.functional.spectral.smooth_fwhm]).

        Parameters
        ----------
        values : (V,) or (V, C) tensor
        fwhm : float
            In the units of the coordinates.
        steps : int

        Returns
        -------
        values : (V,) or (V, C) tensor
        """
        return F.spectral.smooth_fwhm(
            values, self.coords, self.topology, fwhm, steps, **kwargs
        )

    def laplacian_eigenmodes(
        self, nb_modes: int, lumped: bool = False, method: str = "auto"
    ) -> F.spectral.Eigenmodes:
        """
        Eigenmodes of the Laplace–Beltrami operator of smallest
        eigenvalues (see
        [`laplacian_eigenmodes`][fiery.surf.functional.spectral.laplacian_eigenmodes]).

        Returns
        -------
        modes : Eigenmodes
        """
        return F.spectral.laplacian_eigenmodes(
            self.coords, self.topology, nb_modes, lumped, method
        )

    # ------------------------------------------------------------------
    # Points of the surface
    # ------------------------------------------------------------------

    def locate(
        self, points: torch.Tensor, mode: str = "closest", **kwargs
    ) -> F.Location:
        """
        Point of the mesh that corresponds to each query point: closest
        point, or (`'radial'`) the intersection with the ray from the
        origin (see [`locate`][fiery.surf.functional.barycentric.locate]).

        Parameters
        ----------
        points : (N, 3) tensor
        mode : {'closest', 'radial'}

        Returns
        -------
        location : Location
        """
        return F.locate(points, self.coords, self.topology, mode, **kwargs)

    def interpolate(
        self,
        values: torch.Tensor,
        faces: torch.Tensor,
        barycentric: torch.Tensor,
    ) -> torch.Tensor:
        """
        Values of a field at points of the mesh, given by their triangles
        and barycentric coordinates (see
        [`interpolate`][fiery.surf.functional.barycentric.interpolate]).

        Parameters
        ----------
        values : (V,) or (..., V, C) tensor
        faces : (N,) integer tensor
        barycentric : (N, 3) tensor

        Returns
        -------
        values : (N,) or (..., N, C) tensor
        """
        return F.interpolate(values, self.topology, faces, barycentric)

    def resample(
        self,
        values: torch.Tensor,
        target: Mesh | torch.Tensor,
        mode: str = "closest",
    ) -> torch.Tensor:
        """
        Values of a field of this mesh at the vertices of another mesh,
        or at points (see
        [`resample`][fiery.surf.functional.barycentric.resample]). Between
        the spherical registrations of two subjects, use `mode='radial'`.

        Parameters
        ----------
        values : (V,) or (V, C) tensor
        target : Mesh or (N, 3) tensor
        mode : {'closest', 'radial'}

        Returns
        -------
        values : (N,) or (N, C) tensor
        """
        points = target.coords if isinstance(target, Mesh) else target
        return F.resample(values, self.coords, self.topology, points, mode)

    def sample_points(
        self, nb_points: int, generator: torch.Generator | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Random points uniformly distributed on the surface (see
        [`sample_points`][fiery.surf.functional.barycentric.sample_points]).

        Returns
        -------
        faces : (N,) int64 tensor
        barycentric : (N, 3) tensor
        """
        return F.sample_points(
            self.coords, self.topology, nb_points, generator
        )

    def sample_volume(
        self,
        volume: torch.Tensor,
        affine: torch.Tensor | None = None,
        order: int = 1,
        bound: str = "zero",
    ) -> torch.Tensor:
        """
        Values of a volume at the vertices (see
        [`sample_volume`][fiery.surf.functional.volumes.sample_volume];
        FreeSurfer surfaces need the tkr affine of their volume).

        Parameters
        ----------
        volume : (X, Y, Z) or (C, X, Y, Z) tensor
        affine : (4, 4) tensor, optional
            Voxel-to-world matrix of the volume.
        order : int
        bound : str

        Returns
        -------
        values : (..., V) or (..., V, C) tensor
        """
        return F.volumes.sample_volume(
            volume, self.coords, affine, order, bound
        )

    def self_intersections(self, **kwargs) -> F.Intersections:
        """
        Pairs of triangles that cross each other (see
        [`self_intersections`][fiery.surf.functional.intersections.self_intersections]).

        Returns
        -------
        intersections : Intersections
        """
        return F.self_intersections(self.coords, self.topology, **kwargs)

    def signed_distance(self, points: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Signed distance from points near a closed surface (positive
        outside; see
        [`signed_distance`][fiery.surf.functional.distance.signed_distance]).

        Parameters
        ----------
        points : (N, 3) tensor

        Returns
        -------
        distance : (N,) tensor
        """
        return F.signed_distance(points, self.coords, self.topology, **kwargs)

    def distance_volume(
        self,
        shape: Sequence[int],
        affine: torch.Tensor | None = None,
        band: float = 2.0,
        far: str = "auto",
        signed: bool = True,
    ) -> torch.Tensor:
        """
        Approximate signed distance from the voxels of a volume to a
        closed surface (see
        [`distance_volume`][fiery.surf.functional.distance.distance_volume]).

        Parameters
        ----------
        shape : (3,) sequence[int]
        affine : (4, 4) tensor, optional
            Voxel-to-world matrix of the volume.
        band : float
            Half-width of the band of exact distances, in voxels.
        far : {'auto', 'edt', 'truncate'}
        signed : bool

        Returns
        -------
        distance : (X, Y, Z) tensor
        """
        return F.distance_volume(
            self.coords, self.topology, shape, affine, band, far, signed
        )

    def distance_to(self, points: torch.Tensor) -> torch.Tensor:
        """
        Distance from points to the closest point of the surface (see
        [`point_to_surface`][fiery.surf.functional.comparison.point_to_surface]).

        Parameters
        ----------
        points : (N, 3) tensor

        Returns
        -------
        distance : (N,) tensor
        """
        return F.point_to_surface(points, self.coords, self.topology)

    def compare(
        self, other: Mesh, percentile: float = 95.0, weighted: bool = True
    ) -> F.SurfaceComparison:
        """
        Distances between this surface and another, and their summaries:
        Hausdorff distance and its percentile, average symmetric surface
        distance, Chamfer distance (see
        [`compare_surfaces`][fiery.surf.functional.comparison.compare_surfaces]).

        Parameters
        ----------
        other : Mesh
        percentile : float
        weighted : bool

        Returns
        -------
        comparison : SurfaceComparison
        """
        return F.compare_surfaces(
            self.coords,
            self.topology,
            other.coords,
            other.topology,
            percentile,
            weighted,
        )

    # ------------------------------------------------------------------
    # Planar maps and spherical harmonics
    # ------------------------------------------------------------------

    def project(self, projection: Projection) -> torch.Tensor:
        """
        Plane coordinates of the vertices of a spherical mesh by a map
        projection (see [`projections`][fiery.surf.projections]); its
        distortion as a piecewise-linear map is `self.distortion(uv)`.

        Parameters
        ----------
        projection : Projection

        Returns
        -------
        uv : (..., V, 2) tensor
        """
        return projection.forward(self.coords)

    def flatten(self, weights: str = "cotangent", **kwargs) -> torch.Tensor:
        """
        Plane coordinates of the vertices of a patch with the topology
        of a disc (see
        [`flatten_disc`][fiery.surf.functional.parametrization.flatten_disc]).

        Parameters
        ----------
        weights : {'cotangent', 'uniform'}

        Returns
        -------
        uv : (V, 2) tensor
        """
        return F.flatten_disc(self.coords, self.topology, weights, **kwargs)

    def spherical_harmonics(self, degree: int) -> torch.Tensor:
        """
        Real spherical harmonics at the vertices of a spherical mesh
        (centred on 0; see
        [`spherical_harmonics`][fiery.surf.functional.harmonics.spherical_harmonics]).

        Returns
        -------
        basis : (..., V, (L + 1)²) tensor
        """
        return F.harmonics.spherical_harmonics(self.coords, degree)

    def sh_analysis(
        self,
        values: torch.Tensor,
        degree: int,
        method: str = "lstsq",
        regularization: float = 0.0,
    ) -> torch.Tensor:
        """
        Spherical-harmonic coefficients of a field at the vertices of a
        spherical mesh (centred on 0; see
        [`sh_analysis`][fiery.surf.functional.harmonics.sh_analysis]).
        With the coordinates of the surface it maps as values (e.g.
        `sphere.sh_analysis(white.coords, 20)`), a description of the
        shape of that surface (SPHARM).

        Parameters
        ----------
        values : (V,) or (V, C) tensor
        degree : int
        method : {'lstsq', 'quadrature'}
        regularization : float

        Returns
        -------
        coefficients : ((L + 1)²,) or ((L + 1)², C) tensor
        """
        return F.harmonics.sh_analysis(
            values, self.coords, self.topology, degree, method, regularization
        )

    # ------------------------------------------------------------------
    # Measures between two surfaces of the same topology
    # ------------------------------------------------------------------

    def _coords_of(self, other: Mesh | torch.Tensor) -> torch.Tensor:
        coords = other.coords if isinstance(other, Mesh) else other
        if coords.shape[-2] != self.nb_vertices:
            raise ValueError(
                f"Expected a mesh of {self.nb_vertices} vertices, got "
                f"{coords.shape[-2]}"
            )
        return coords

    def thickness(
        self,
        pial: Mesh | torch.Tensor,
        method: str = "nearest",
        max_thickness: float | None = 5.0,
    ) -> torch.Tensor:
        """
        Cortical thickness between this (white) surface and a pial
        surface of the same topology (see
        [`thickness`][fiery.surf.functional.metrics.thickness]).

        Parameters
        ----------
        pial : Mesh or (V, 3) tensor
        method : {'nearest', 'chord'}
        max_thickness : float, optional

        Returns
        -------
        thickness : (V,) tensor
        """
        return F.thickness(
            self.coords,
            self._coords_of(pial),
            self.topology,
            method,
            max_thickness,
        )

    def midthickness(
        self, pial: Mesh | torch.Tensor, method: str = "mean"
    ) -> Mesh:
        """
        Surface halfway between this (white) surface and a pial surface
        of the same topology (see
        [`midthickness`][fiery.surf.functional.metrics.midthickness]).

        Returns
        -------
        mid : Mesh
        """
        return self.with_coords(
            F.midthickness(self.coords, self._coords_of(pial), method)
        )

    def vertex_volumes(
        self, pial: Mesh | torch.Tensor, exact: bool = False
    ) -> torch.Tensor:
        """
        Volume between this (white) surface and a pial surface of the
        same topology, attached to each vertex (see
        [`vertex_volumes`][fiery.surf.functional.metrics.vertex_volumes]).

        Returns
        -------
        volumes : (V,) tensor
        """
        return F.vertex_volumes(
            self.coords, self._coords_of(pial), self.topology, exact
        )

    def nearest_vertices(
        self,
        points: torch.Tensor,
        init: torch.Tensor | None = None,
        max_iter: int = 1000,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Vertex of this mesh nearest to each point, by descent along the
        edges from `init` (see
        [`nearest_vertices`][fiery.surf.functional.metrics.nearest_vertices]).

        Parameters
        ----------
        points : (N, 3) tensor
        init : (N,) integer tensor, optional
        max_iter : int

        Returns
        -------
        index : (N,) int64 tensor
        distance : (N,) tensor
        """
        return F.nearest_vertices(
            points, self.coords, self.topology, init, max_iter
        )


def stack(meshes: Sequence[Mesh]) -> Mesh:
    """
    Stack meshes of the same topology into a batch.

    Parameters
    ----------
    meshes : sequence[Mesh]
        Meshes that share their topology (the same object).

    Returns
    -------
    mesh : Mesh
        Coordinates `(N, ..., V, 3)`, with the topology of the first.
    """
    meshes = list(meshes)
    topology = meshes[0].topology
    if any(mesh.topology is not topology for mesh in meshes[1:]):
        raise ValueError("Only meshes that share their topology can stack")
    return Mesh(torch.stack([mesh.coords for mesh in meshes]), topology)
