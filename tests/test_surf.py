"""
Tests of the surface geometry of `fiery.surf`: areas, finite-element
operators, curvature, inflation, thickness and volume, on meshes whose
answers are known (spheres, ellipsoids, planes).
"""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf._linalg import has_splu, splu_solver
from fiery.surf.functional import (
    centroid,
    corner_angles,
    curvature,
    edge_lengths,
    face_areas,
    face_normals,
    flatness,
    flow_drift,
    gaussian_curvature,
    icosphere,
    inflate,
    mass,
    mean_curvature,
    metric_distortion_energy,
    midthickness,
    nearest_vertices,
    nested_dissection,
    normalize_area,
    principal_curvatures,
    spherize,
    spring_energy,
    stiffness,
    surface_area,
    thickness,
    vertex_areas,
    vertex_normals,
    vertex_volumes,
)
from fiery.surf.topology import (
    Topology,
    as_faces,
    as_topology,
    mesh_edges,
    neighbor_table,
    pad_with_self,
)

from .helpers import eigvalsh, meshgrid_ij, mps_available

F64 = torch.float64


def _sphere(level: int = 4, radius: float = 1.0) -> tuple:
    vertices, faces = icosphere(level, F64)
    return vertices * radius, faces


def _grid(n: int = 9) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A flat triangulated square in z = 0, and its interior vertices."""
    i, j = meshgrid_ij(torch.arange(n), torch.arange(n))
    vertices = torch.stack(
        [i.reshape(-1), j.reshape(-1), torch.zeros(n * n, dtype=i.dtype)], -1
    ).to(F64)
    index = (i * n + j)[:-1, :-1].reshape(-1)
    faces = torch.cat(
        [
            torch.stack([index, index + n, index + n + 1], -1),
            torch.stack([index, index + n + 1, index + 1], -1),
        ]
    )
    interior = ((i > 1) & (i < n - 2) & (j > 1) & (j < n - 2)).reshape(-1)
    return vertices, faces, interior


def _bumpy(level: int = 4, amplitude: float = 0.1) -> tuple:
    """A sphere with radial bumps (`bump > 0`: outwards)."""
    vertices, faces = _sphere(level)
    x, y, z = vertices.unbind(-1)
    bump = torch.sin(4 * x) * torch.cos(4 * y) * torch.sin(3 * z)
    return vertices * (1 + amplitude * bump)[:, None], faces, bump


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / a.norm() / b.norm())


# --- geometry ---------------------------------------------------------------


def test_areas_sum_to_surface_area() -> None:
    vertices, faces = _sphere(3, 2.0)
    total = surface_area(vertices, faces)
    assert torch.allclose(face_areas(vertices, faces).sum(), total)
    for kind in ("barycentric", "mixed"):
        assert torch.allclose(vertex_areas(vertices, faces, kind).sum(), total)
    # close to the area of the sphere
    assert abs(float(total) / (16 * math.pi) - 1) < 0.01
    with pytest.raises(ValueError):
        vertex_areas(vertices, faces, "voronoi")


def test_corner_angles_sum_to_pi() -> None:
    vertices, faces, _ = _bumpy(2)
    angles = corner_angles(vertices, faces)
    assert torch.allclose(
        angles.sum(-1), torch.full_like(angles[:, 0], math.pi)
    )


def test_normalize_area() -> None:
    vertices, faces = _sphere(3, 3.0)
    moved = vertices + torch.tensor([10.0, -5.0, 2.0], dtype=F64)
    normalized, center, scale = normalize_area(moved, faces)
    assert torch.allclose(
        surface_area(normalized, faces), torch.tensor(4 * math.pi, dtype=F64)
    )
    assert centroid(normalized, faces).abs().max() < 1e-12
    assert torch.allclose(normalized * scale + center, moved)


# --- operators --------------------------------------------------------------


def _dense_cotangent(
    vertices: torch.Tensor, faces: torch.Tensor
) -> torch.Tensor:
    """Stiffness matrix, by a loop over the corners of the triangles."""
    nv = len(vertices)
    out = torch.zeros(nv, nv, dtype=vertices.dtype)
    for face in faces.tolist():
        for k in range(3):
            i, j, o = face[(k + 1) % 3], face[(k + 2) % 3], face[k]
            a, b = vertices[i] - vertices[o], vertices[j] - vertices[o]
            cot = float((a * b).sum() / torch.cross(a, b, dim=0).norm())
            out[i, j] -= cot / 2
            out[j, i] -= cot / 2
            out[i, i] += cot / 2
            out[j, j] += cot / 2
    return out


def test_stiffness_matches_dense_and_is_a_laplacian() -> None:
    vertices, faces, _ = _bumpy(1)
    stiff = stiffness(vertices, faces)
    matrix = stiff.to_sparse().to_dense()
    assert torch.allclose(matrix, _dense_cotangent(vertices, faces))
    assert torch.allclose(matrix, matrix.T)
    ones = torch.ones(len(vertices), 1, dtype=F64)
    assert stiff(ones).abs().max() < 1e-12  # constants: null space
    assert eigvalsh(matrix).min() > -1e-10
    x = torch.randn(len(vertices), 4, dtype=F64)
    assert torch.allclose(stiff(x), matrix @ x)


def test_stiffness_gathered_matches_sparse() -> None:
    vertices, faces, _ = _bumpy(2)
    stiff = stiffness(vertices, faces)
    x = torch.randn(len(vertices), 3, dtype=F64)
    gathered = stiff.topology._gathered_neighbor_sum(x, stiff.weights)
    assert torch.allclose(
        stiff.topology.neighbor_sum(x, stiff.weights), gathered
    )


def test_mass_sums_to_area() -> None:
    vertices, faces, _ = _bumpy(2)
    area = surface_area(vertices, faces)
    full = mass(vertices, faces).to_sparse().to_dense()
    lumped = mass(vertices, faces, lumped=True)
    assert torch.allclose(full.sum(), area)
    assert torch.allclose(full, full.T)
    assert torch.allclose(full.sum(1), lumped.diagonal)
    assert torch.allclose(lumped.diagonal, vertex_areas(vertices, faces))
    x = torch.randn(len(vertices), 2, dtype=F64)
    assert torch.allclose(mass(vertices, faces)(x), full @ x)


# --- curvature --------------------------------------------------------------


@pytest.mark.parametrize(
    "method,rings", [("quadric", 1), ("quadric", 2), ("cotangent", 1)]
)
def test_sphere_curvature(method: str, rings: int) -> None:
    radius = 3.0
    # worst vertices: those of valence 5, from the 1-ring
    rtol = 0.06 if rings == 1 and method == "quadric" else 0.03
    vertices, faces = _sphere(4, radius)
    k = principal_curvatures(vertices, faces, method, rings)
    assert torch.allclose(k, torch.full_like(k, 1 / radius), rtol=rtol)
    mean = curvature(vertices, faces, "mean", method, rings)
    gauss = curvature(vertices, faces, "gaussian", method, rings)
    assert torch.allclose(mean, torch.full_like(mean, 1 / radius), rtol=rtol)
    assert torch.allclose(
        gauss, torch.full_like(gauss, radius**-2), rtol=2 * rtol
    )


def test_cotangent_operators_on_sphere() -> None:
    vertices, faces = _sphere(4, 2.0)
    assert torch.allclose(
        mean_curvature(vertices, faces),
        torch.tensor(0.5, dtype=F64),
        rtol=1e-3,
    )
    assert torch.allclose(
        gaussian_curvature(vertices, faces),
        torch.tensor(0.25, dtype=F64),
        rtol=1e-2,
    )
    # inward normals flip the sign of the mean curvature
    inward = -vertex_normals(vertices, faces)
    assert mean_curvature(vertices, faces, inward).max() < 0


def test_quadric_curvature_is_translation_invariant() -> None:
    """Offsets are taken from each vertex: no loss of precision far from
    the origin, even in float32."""
    vertices, faces = _sphere(4, 3.0)
    far = (vertices + 1000).float()
    k = principal_curvatures(far, faces, "quadric", 2)
    assert torch.allclose(k, torch.full_like(k, 1 / 3), rtol=0.05)


def test_ellipsoid_principal_curvatures() -> None:
    a, b, c = 3.0, 2.0, 1.5
    vertices, faces = _sphere(5)
    vertices = vertices * torch.tensor([a, b, c], dtype=F64)
    k, directions = principal_curvatures(
        vertices, faces, "quadric", 2, return_directions=True
    )
    # at (±a, 0, 0): a / c² (towards z) and a / b² (towards y)
    tip = vertices[:, 0].abs().argmax()
    assert torch.allclose(
        k[tip], torch.tensor([a / c**2, a / b**2], dtype=F64), rtol=0.03
    )
    assert directions[tip, 0, 2].abs() > 0.99  # k1 along z
    normals = vertex_normals(vertices, faces)
    assert (directions * normals[:, None]).sum(-1).abs().max() < 1e-6
    assert (directions[:, 0] * directions[:, 1]).sum(-1).abs().max() < 1e-6
    cot = principal_curvatures(vertices, faces, "cotangent")
    assert torch.allclose(cot[tip], k[tip], rtol=0.1)


@pytest.mark.parametrize("method", ["quadric", "cotangent"])
def test_flat_patch_has_no_curvature(method: str) -> None:
    vertices, faces, interior = _grid()
    for mode in ("mean", "gaussian", "k1", "k2"):
        values = curvature(vertices, faces, mode, method, rings=1)
        assert values[interior].abs().max() < 1e-10


def test_curvature_smoothing_and_modes() -> None:
    vertices, faces, _ = _bumpy(3)
    topology = Topology(faces)
    raw = curvature(vertices, topology)
    smooth = curvature(vertices, topology, smooth=5)
    assert smooth.std() < raw.std()
    assert torch.allclose(smooth, topology.smooth(raw[:, None], 5)[:, 0])
    k = principal_curvatures(vertices, faces)
    assert (k[:, 0] >= k[:, 1]).all()
    with pytest.raises(ValueError):
        curvature(vertices, faces, "max")


# --- topology helpers -------------------------------------------------------


def test_neighborhood_and_slots() -> None:
    _, faces = icosphere(2)
    topology = Topology(faces)
    nv = topology.nb_vertices
    ring1 = [set(row[row < nv].tolist()) for row in topology.neighbors]
    table, counts = topology.neighborhood(2)
    for i in range(nv):
        expected = set().union(ring1[i], *(ring1[j] for j in ring1[i])) - {i}
        assert set(table[i, : counts[i]].tolist()) == expected
    assert (table[:, :1] < nv).all()
    one, _ = topology.neighborhood(1)
    assert torch.equal(one, topology.neighbors)
    edges = topology.edges
    slots = topology.slots(edges[:, 0], edges[:, 1])
    assert torch.equal(topology.neighbors.reshape(-1)[slots], edges[:, 1])
    with pytest.raises(ValueError):
        topology.slots(torch.tensor([0]), torch.tensor([0]))


def test_topology_helpers_and_blocked_rings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fiery.surf import topology as topo_module

    _, faces = icosphere(2)
    topology = Topology(faces)
    nv = topology.nb_vertices
    table, degree = neighbor_table(faces)
    assert torch.equal(table, topology.neighbors)
    assert torch.equal(degree, topology.degree[:, 0].long())
    assert torch.equal(mesh_edges(faces), topology.edges)
    padded = pad_with_self(table, nv)
    rows = torch.arange(nv)[:, None].expand_as(table)
    assert torch.equal(padded[table < nv], table[table < nv])
    assert torch.equal(padded[table >= nv], rows[table >= nv])
    # k-rings do not depend on the size of the blocks they are built by
    ring, counts = topology.neighborhood(3)
    monkeypatch.setattr(topo_module, "_RING_BLOCK", 7)
    small, small_counts = topology.neighborhood(3)
    assert torch.equal(ring, small) and torch.equal(counts, small_counts)
    selfed, _ = topology.neighborhood(2, pad_self=True)
    assert (selfed < nv).all()


@pytest.mark.skipif(not mps_available(), reason="needs MPS")
def test_topology_on_mps_matches_cpu() -> None:
    # 50k vertices: keys of vertex pairs above 2**31, which MPS sorts
    # wrongly
    _, faces = icosphere(6)
    cpu = Topology(faces)
    mps = Topology(faces.to("mps"))
    assert mps.neighbors.device.type == "mps"
    assert torch.equal(cpu.neighbors, mps.neighbors.cpu())
    assert torch.equal(cpu.neighborhood(2)[0], mps.neighborhood(2)[0].cpu())
    edges = cpu.edges
    assert torch.equal(
        cpu.slots(edges[:, 0], edges[:, 1]),
        mps.slots(edges[:, 0].to("mps"), edges[:, 1].to("mps")).cpu(),
    )


def test_smooth_is_a_mean_with_self() -> None:
    vertices, faces = _sphere(2)
    topology = Topology(faces)
    once = topology.smooth(vertices)
    assert torch.allclose(
        once, topology.neighbor_mean(vertices, self_loops=True)
    )
    twice = topology.smooth(vertices, 2)
    assert torch.allclose(twice, topology.smooth(once))
    copy = vertices.clone()
    topology.smooth(copy, 2, inplace=True)
    assert torch.allclose(copy, twice)


# --- inflation --------------------------------------------------------------


def test_energy_gradients() -> None:
    """Analytic gradients of the inflation energies match autograd, and
    autograd's match finite differences."""
    vertices, faces, _ = _bumpy(1)
    topology = Topology(faces)
    target = edge_lengths(vertices, topology)
    moved = (vertices + 0.05 * torch.randn_like(vertices)).requires_grad_()
    for fn in (
        lambda x, grad=False: spring_energy(x, topology, grad),
        lambda x, grad=False: metric_distortion_energy(
            x, target, topology, grad
        ),
    ):
        energy, gradient = fn(moved.detach(), grad=True)
        (auto,) = torch.autograd.grad(fn(moved), moved)
        assert torch.allclose(gradient, auto)
        assert torch.allclose(energy, fn(moved).detach())
        assert torch.autograd.gradcheck(fn, (moved,))


def test_energies_of_known_meshes() -> None:
    vertices, faces = _sphere(2)
    topology = Topology(faces)
    lengths = edge_lengths(vertices, topology)
    used = topology.neighbors < topology.nb_vertices
    expected = (lengths**2 * used).sum() / 2 / (used.sum() / 2) / 2
    assert torch.allclose(spring_energy(vertices, topology), expected)
    assert metric_distortion_energy(vertices, lengths, topology) == 0
    bigger = metric_distortion_energy(2 * vertices, lengths, topology)
    assert torch.allclose(
        bigger, (lengths**2 * used).sum() / (4 * used.sum() / 2)
    )


@pytest.mark.parametrize("method", ["cmcf", "freesurfer"])
def test_inflation_smooths_and_keeps_area(method: str) -> None:
    vertices, faces, bump = _bumpy(4, 0.1)
    topology = Topology(faces)
    # (a sphere never gets as flat as FreeSurfer's inflated surfaces:
    # bounded number of steps)
    if method == "cmcf":
        kwargs = {"steps": 10, "step_size": 0.01}
    else:
        kwargs = {"steps": 5}
    out = inflate(vertices, topology, method, **kwargs)
    before = curvature(vertices, topology)
    after = curvature(out.vertices, topology)
    assert after.std() < 0.5 * before.std()
    area = surface_area(vertices, faces)
    assert torch.allclose(surface_area(out.vertices, faces), area)
    assert torch.allclose(
        centroid(out.vertices, faces), centroid(vertices, faces), atol=1e-8
    )
    assert flatness(out.vertices, topology) < flatness(vertices, topology)
    # dents move outwards: positive sulcal depth where the bumps go in
    assert abs(float(out.sulc.mean())) < 1e-8
    assert _corr(out.sulc, bump) < -0.8


def test_spherize_bumpy_ellipsoid(caplog: pytest.LogCaptureFixture) -> None:
    """A bumpy, off-centre ellipsoid maps onto the sphere of radius 100
    centred on 0, without turning a triangle over; the flow converges
    (to a sphere: no warning)."""
    vertices, faces, _ = _bumpy(4, 0.1)
    scale = torch.tensor([30.0, 20.0, 14.0], dtype=F64)
    vertices = vertices * scale + torch.tensor([5.0, -3.0, 2.0], dtype=F64)
    with caplog.at_level("WARNING"):
        sphere = spherize(vertices, faces)
    assert "no convergence" not in caplog.text
    assert torch.allclose(
        sphere.norm(dim=-1), torch.full((len(sphere),), 100.0, dtype=F64)
    )
    assert centroid(sphere, faces).abs().max() < 1.0
    normals = face_normals(sphere, faces)
    centres = sphere[faces].mean(1)
    assert ((normals * centres).sum(-1) > 0).all()
    # the vertices stay spread: no triangle collapses
    areas = face_areas(sphere, faces)
    assert areas.min() > 0.05 * areas.mean()


def test_nested_dissection_separates() -> None:
    """The order is a permutation; with it, the factors of a regular mesh
    stay sparse, and the solution is that of the dense system."""
    if not has_splu():
        pytest.skip("needs SciPy and, on Linux, torch 2.0")
    vertices, faces = _sphere(4)
    topology = Topology(faces)
    order = nested_dissection(vertices, topology)
    nv = len(vertices)
    assert torch.equal(order.sort().values, torch.arange(nv))
    operator = stiffness(vertices, topology)
    operator.diagonal = operator.diagonal + vertex_areas(vertices, faces)
    matrix = operator.to_sparse()
    dense = matrix.to_dense()
    expected = torch.linalg.solve(dense, vertices)
    for other in (None, order):
        solution = splu_solver(matrix, other)(vertices)
        assert torch.allclose(solution, expected, atol=1e-8)
    filled = torch.linalg.cholesky(dense[order][:, order]).abs() > 1e-14
    assert filled.sum() < 0.03 * nv * nv


def test_spherize_solvers_agree() -> None:
    """Both solvers give the same sphere; CG is the fallback."""
    if not has_splu():
        pytest.skip("needs SciPy and, on Linux, torch 2.0")
    vertices, faces, _ = _bumpy(3, 0.1)
    direct = spherize(vertices, faces, solver="direct")
    iterative = spherize(vertices, faces, solver="cg", tol=1e-10)
    assert torch.allclose(direct, iterative, atol=1e-3)
    single = spherize(vertices.float(), faces, solver="direct")
    assert single.dtype == torch.float32
    assert torch.allclose(single.double(), direct, atol=0.1)
    with pytest.raises(ValueError, match="solver"):
        spherize(vertices, faces, solver="magic")


def test_spherize_without_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    from fiery.surf.functional import inflation

    def unavailable(matrix: torch.Tensor) -> None:
        raise AssertionError("SciPy should not be used")

    monkeypatch.setattr(inflation, "splu_solver", unavailable)
    monkeypatch.setattr(inflation, "has_splu", lambda: False)
    vertices, faces, _ = _bumpy(2, 0.1)
    assert torch.isfinite(spherize(vertices, faces)).all()


def test_inflate_rejects_unknown_method() -> None:
    vertices, faces = _sphere(1)
    with pytest.raises(ValueError):
        inflate(vertices, faces, "laplace")


# --- thickness and volume ---------------------------------------------------


@pytest.mark.parametrize("method", ["nearest", "chord"])
def test_thickness_of_concentric_spheres(method: str) -> None:
    white, faces = _sphere(4, 10.0)
    pial = white * 1.25
    out = thickness(white, pial, faces, method)
    assert torch.allclose(out, torch.full_like(out, 2.5), rtol=1e-3)
    assert torch.allclose(
        thickness(white, white * 2, faces, method), torch.full_like(out, 5.0)
    )
    assert torch.allclose(
        thickness(white, white * 2, faces, method, None),
        torch.full_like(out, 10.0),
        rtol=1e-3,
    )


def test_nearest_thickness_finds_closer_vertices() -> None:
    """With the pial surface rotated, the nearest vertex is not the
    corresponding one: descent along the edges finds it."""
    white, faces = _sphere(3, 10.0)
    topology = Topology(faces)
    angle = 0.3
    rotation = torch.tensor(
        [
            [math.cos(angle), -math.sin(angle), 0],
            [math.sin(angle), math.cos(angle), 0],
            [0, 0, 1],
        ],
        dtype=F64,
    )
    pial = (white * 1.2) @ rotation.T
    index, distance = nearest_vertices(white, pial, topology)
    brute = torch.cdist(white, pial).min(-1)
    assert torch.allclose(distance, brute.values)
    assert (index != torch.arange(len(white))).any()
    back = torch.cdist(pial, white).min(-1).values
    expected = (brute.values + back) / 2
    nearest = thickness(white, pial, topology, "nearest")
    assert torch.allclose(nearest, expected)
    corresponding = thickness(white, pial, faces, "chord", None)
    assert corresponding.mean() > nearest.mean() + 0.5


def _radial_path(
    white: torch.Tensor, ratio: float, angle: float = 0.0, steps: int = 10
) -> torch.Tensor:
    """Surfaces of a flow that scales `white` by `ratio` and turns it by
    `angle` about z, in `steps` equal steps."""
    path = []
    for k in range(steps + 1):
        t = k / steps
        a = angle * t
        rotation = torch.tensor(
            [
                [math.cos(a), -math.sin(a), 0],
                [math.sin(a), math.cos(a), 0],
                [0, 0, 1],
            ],
            dtype=white.dtype,
        )
        path.append((white * (1 + (ratio - 1) * t)) @ rotation.T)
    return torch.stack(path)


def test_flow_thickness_of_a_radial_flow() -> None:
    """Concentric spheres joined by a radial flow: every method gives
    the difference of the radii, without drift."""
    white, faces = _sphere(4, 10.0)
    path = _radial_path(white, 1.25)
    for method in ("chord", "flow", "orthogonal"):
        out = thickness(None, None, faces, method, path=path)
        assert torch.allclose(out, torch.full_like(out, 2.5), rtol=1e-3)
    # (vertex normals of the icosphere are not quite radial)
    assert flow_drift(path, faces).max() < 0.01 * 2.5


def test_flow_thickness_of_a_turning_flow() -> None:
    """With a rotation added to the flow, the path is longer than the
    chord, the orthogonal length stays the difference of the radii, and
    the tangential part shows as drift."""
    white, faces = _sphere(4, 10.0)
    path = _radial_path(white, 1.25, angle=0.2)
    chord = thickness(None, None, faces, "chord", None, path=path)
    flow = thickness(None, None, faces, "flow", None, path=path)
    orthogonal = thickness(None, None, faces, "orthogonal", None, path=path)
    drift = flow_drift(path, faces)
    # away from the poles of the rotation (z axis)
    moving = white[:, 2].abs() < 5
    assert (flow[moving] > chord[moving] + 0.01).all()
    assert torch.allclose(
        orthogonal, torch.full_like(orthogonal, 2.5), rtol=0.01
    )
    assert (drift[moving] > 0.5).all()
    assert torch.allclose(
        drift.max(), torch.tensor(0.2 * 11.25, dtype=F64), rtol=0.01
    )


def test_flow_thickness_needs_a_path() -> None:
    white, faces = _sphere(1)
    for method in ("flow", "orthogonal"):
        with pytest.raises(ValueError):
            thickness(white, white * 2, faces, method)
    with pytest.raises(ValueError):
        thickness(white, white * 2, faces, "nowhere")


def test_flow_midthickness_is_halfway_in_arc_length() -> None:
    # one vertex along an L: 1 mm along x, then 3 mm along y (in two
    # steps); halfway (2 mm) is at (1, 1, 0)
    path = torch.tensor(
        [[[0.0, 0, 0]], [[1.0, 0, 0]], [[1.0, 1.5, 0]], [[1.0, 3, 0]]],
        dtype=torch.float64,
    )
    mid = midthickness(None, None, "flow", path)
    assert torch.allclose(
        mid, torch.tensor([[1.0, 1, 0]], dtype=torch.float64)
    )
    assert torch.allclose(
        midthickness(None, None, "mean", path),
        torch.tensor([[0.5, 1.5, 0]], dtype=torch.float64),
    )
    with pytest.raises(ValueError, match="path"):
        midthickness(path[0], path[-1], "flow")
    with pytest.raises(ValueError, match="Unknown"):
        midthickness(path[0], path[-1], "median")


def test_volume_of_a_shell() -> None:
    white, faces = _sphere(5, 10.0)
    pial = white * 1.2
    volume = vertex_volumes(white, pial, faces)
    exact = 4 / 3 * math.pi * (12.0**3 - 10.0**3)
    assert abs(float(volume.sum()) / exact - 1) < 0.01
    assert (volume > 0).all()
    mid = midthickness(white, pial)
    assert torch.allclose(mid, white * 1.1)


def test_topology_or_faces() -> None:
    """Functions take a `Topology` or the faces of the mesh."""
    vertices, faces, _ = _bumpy(3, 0.1)
    topology = Topology(faces)
    assert as_topology(topology) is topology
    assert as_topology(topology, len(vertices)) is topology
    assert as_topology(faces, len(vertices)).nb_vertices == len(vertices)
    assert as_faces(topology) is topology.faces and as_faces(faces) is faces
    with pytest.raises(ValueError, match="vertices"):
        as_topology(topology, len(vertices) + 1)
    pial = vertices * 1.2
    lengths = edge_lengths(vertices, topology)
    for function in (
        lambda t: vertex_normals(vertices, t),
        lambda t: vertex_areas(vertices, t, "mixed"),
        lambda t: normalize_area(vertices, t)[0],
        lambda t: stiffness(vertices, t)(vertices),
        lambda t: mass(vertices, t)(vertices),
        lambda t: mass(vertices, t, lumped=True)(vertices),
        lambda t: curvature(vertices, t, smooth=2),
        lambda t: curvature(vertices, t, "gaussian", "cotangent"),
        lambda t: inflate(vertices, t, steps=2).vertices,
        lambda t: flatness(vertices, t),
        lambda t: edge_lengths(vertices, t),
        lambda t: spring_energy(vertices, t),
        lambda t: metric_distortion_energy(pial, lengths, t),
        lambda t: thickness(vertices, pial, t),
        lambda t: nearest_vertices(vertices, pial, t)[1],
        lambda t: vertex_volumes(vertices, pial, t),
        lambda t: flow_drift(torch.stack([vertices, pial]), t),
        lambda t: nested_dissection(vertices, t),
    ):
        assert torch.equal(function(topology), function(faces))


def test_exact_volume_between_surfaces() -> None:
    white, faces, _ = _bumpy(3, 0.2)
    generator = torch.Generator().manual_seed(0)
    noise = torch.rand(white.shape, generator=generator, dtype=white.dtype)
    pial = 1.2 * white + 0.05 * noise

    def enclosed(x: torch.Tensor) -> torch.Tensor:
        a, b, c = x[faces].unbind(1)
        return (torch.cross(a, b, dim=-1) * c).sum() / 6

    expected = enclosed(pial) - enclosed(white)
    volume = vertex_volumes(white, pial, faces, exact=True)
    assert torch.allclose(volume.sum(), expected, rtol=1e-12)
    # whatever the first vertex of each triangle
    turned = faces.clone()
    turned[::2] = turned[::2].roll(1, 1)
    assert torch.allclose(
        vertex_volumes(white, pial, turned, exact=True), volume
    )
    # signed
    inward = vertex_volumes(pial, white, faces, exact=True)
    assert torch.allclose(inward.sum(), -expected, rtol=1e-12)
    # close to the volumes of FreeSurfer
    theirs = vertex_volumes(white, pial, faces)
    assert abs(float(theirs.sum() / expected) - 1) < 0.02
