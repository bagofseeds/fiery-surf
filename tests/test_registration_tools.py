"""Spherical registration tools: flow regularisers, multigrid, and
deformations of the sphere."""

from __future__ import annotations

import math

import pytest
import torch

from fiery.surf import MeshPyramid
from fiery.surf.functional import flows as Fl
from fiery.surf.functional import icosphere, mass, stiffness
from fiery.surf.functional.operators import VertexOperator
from fiery.surf.functional.regularisers import FlowRegulariser
from fiery.surf.functional.sphere import _axis_angle
from fiery.surf.multigrid import Multigrid, registration_multigrid

F64 = torch.float64
WEIGHTS = [
    dict(absolute=1.0),
    dict(membrane=1.0),
    dict(bending=1.0),
    dict(lame=(1.0, 0.0)),
    dict(lame=(0.0, 1.0)),
    dict(absolute=0.1, membrane=1.0, bending=0.5, lame=(0.3, 0.7)),
]


def _rotation_field(coords: torch.Tensor, theta: float = 1.0) -> torch.Tensor:
    axis = torch.tensor([0.3, -0.2, 0.9], dtype=F64)
    axis = axis / axis.norm()
    return theta * torch.cross(axis.expand_as(coords), coords, dim=-1)


@pytest.mark.parametrize("weights", WEIGHTS)
def test_regulariser_is_a_quadratic_form(weights: dict) -> None:
    x, faces = icosphere(2, F64)
    reg = FlowRegulariser(10 * x, faces, **weights)
    torch.manual_seed(0)
    u = reg.project(torch.randn(len(x), 3, dtype=F64))
    v = reg.project(torch.randn(len(x), 3, dtype=F64))
    assert float((u * reg(v)).sum()) == pytest.approx(
        float((v * reg(u)).sum())
    )
    assert float(reg.energy(u)) > 0
    leaf = u.clone().requires_grad_()
    (grad,) = torch.autograd.grad(reg.energy(leaf), leaf)
    assert torch.allclose(reg.project(grad), reg(u), atol=1e-10)
    # normal components are ignored
    normal = reg.normals * torch.rand(len(x), 1, dtype=F64)
    assert torch.allclose(reg(u + normal), reg(u))


def test_diagonals() -> None:
    x, faces = icosphere(1, F64)
    reg = FlowRegulariser(
        x, faces, absolute=0.2, membrane=1.0, lame=(0.3, 0.7)
    )
    diagonal = reg.diagonal()
    blocks = reg.block_diagonal()
    for vertex in (0, 7, 30):
        exact = torch.zeros(3, 3, dtype=F64)
        for i in range(3):
            e = torch.zeros(len(x), 3, dtype=F64)
            e[vertex, i] = 1
            column = reg._first_order(e, 1.0, 0.3, 0.7)[vertex]
            column = column + 0.2 * reg.mass[vertex] * e[vertex]
            exact[:, i] = column
            assert float(diagonal[vertex, i]) == pytest.approx(
                float(column[i])
            )
        n = reg.normals[vertex]
        proj = torch.eye(3, dtype=F64) - n[:, None] * n[None, :]
        assert torch.allclose(blocks[vertex], proj @ exact @ proj, atol=1e-12)


def test_rotations_are_free_for_elasticity() -> None:
    """Killing fields have no strain and no divergence: their elastic
    energy vanishes as the mesh is refined (it is not zero on a mesh)."""
    energies = []
    for level in (2, 3, 4):
        x, faces = icosphere(level, F64)
        reg = FlowRegulariser(x, faces, lame=(1.0, 1.0))
        field = _rotation_field(x)
        membrane = FlowRegulariser(x, faces, membrane=1.0).energy(field)
        energies.append(float(reg.energy(field) / membrane))
    assert energies[-1] < 1e-3
    assert energies[0] > energies[1] > energies[2]
    # on the unit sphere, |∇v|² = |v|² and Δv = -v for Killing fields
    x, faces = icosphere(4, F64)
    field = _rotation_field(x)
    absolute = FlowRegulariser(x, faces, absolute=1.0).energy(field)
    for weights in (dict(membrane=1.0), dict(bending=1.0)):
        energy = FlowRegulariser(x, faces, **weights).energy(field)
        assert float(energy / absolute) == pytest.approx(1.0, rel=0.02)


def test_scalar_multigrid_rate() -> None:
    pyramid, vertices = MeshPyramid.icosphere(4, F64)
    operators, diagonals = [], []
    for level, v in enumerate(vertices):
        s = stiffness(v, pyramid[level])
        m = mass(v, pyramid[level], lumped=True).diagonal
        op = VertexOperator(s.diagonal + 1e-3 * m, s.weights, pyramid[level])
        operators.append(op)
        diagonals.append(op.diagonal[:, None].clone())
    mg = Multigrid(pyramid, operators, diagonals)
    torch.manual_seed(0)
    b = torch.randn(len(vertices[-1]), 1, dtype=F64)
    x = torch.zeros_like(b)
    for _ in range(6):
        r = b - operators[-1](x)
        x = x + mg.vcycle(r)
    rate = float((b - operators[-1](x)).norm() / r.norm())
    assert rate < 0.2
    for method in ("pcg", "vcycle", "fmg"):
        y, iterations = mg.solve(
            b, tol=1e-8, max_iter=60, method=method, return_iterations=True
        )
        assert float((operators[-1](y) - b).norm() / b.norm()) < 1e-8
    with pytest.raises(ValueError):
        mg.solve(b, method="other")


@pytest.mark.parametrize(
    "weights",
    [
        dict(membrane=1.0),
        dict(bending=100.0),
        dict(lame=(1.0, 1.0), membrane=0.1),
        # mixtures, as SPM's (Shoot's defaults, then a balanced one)
        dict(membrane=1e-3, bending=0.2, lame=(0.05, 0.2)),
        dict(membrane=1.0, bending=100.0, lame=(1.0, 1.0)),
    ],
)
def test_registration_multigrid(weights: dict) -> None:
    pyramid, vertices = MeshPyramid.icosphere(4, F64)
    spheres = [100 * v for v in vertices]
    nv = len(spheres[-1])
    torch.manual_seed(0)
    gradient = torch.randn(nv, 3, dtype=F64)
    # a 3 × 3 curvature (rank 1, as a Gauss-Newton step's)
    direction = torch.randn(nv, 3, dtype=F64)
    hessian = 0.05 * direction[:, :, None] * direction[:, None, :]
    mg = registration_multigrid(
        pyramid, spheres, hessian, absolute=1e-4, **weights
    )
    b = mg.projections[-1](gradient)
    x, iterations = mg.solve(b, tol=1e-6, return_iterations=True)
    assert iterations <= 15
    assert float((mg.operators[-1](x) - b).norm() / b.norm()) < 1e-6
    assert float((x * mg.projections[-1](x)).sum()) == pytest.approx(
        float((x * x).sum())
    )


def test_exponentiate_rotation() -> None:
    x, faces = icosphere(4, F64)
    sphere = 100 * x
    theta = 0.4
    velocity = _rotation_field(sphere, theta)
    phi = Fl.exponentiate(velocity, sphere, faces)
    axis = torch.tensor([0.3, -0.2, 0.9], dtype=F64)
    rotation = _axis_angle(axis / axis.norm(), torch.tensor(theta, dtype=F64))
    error = (phi - sphere @ rotation.T).norm(dim=-1)
    assert float(error.max()) < 0.3  # mm, on edges of about 5 mm
    assert torch.allclose(
        phi.norm(dim=-1), torch.full((len(x),), 100.0, dtype=F64)
    )
    identity = Fl.compose(
        phi, Fl.exponentiate(-velocity, sphere, faces), sphere, faces
    )
    assert float((identity - sphere).norm(dim=-1).max()) < 0.5
    jac = Fl.jacobian_determinant(phi, sphere, faces)
    assert float((jac - 1).abs().max()) < 0.01
    zero = Fl.exponentiate(torch.zeros_like(sphere), sphere, faces)
    assert torch.allclose(zero, sphere)


def test_pull_gradient_and_logarithm() -> None:
    x, faces = icosphere(4, F64)
    sphere = 100 * x
    coef = torch.tensor([1.0, -2.0, 0.5], dtype=F64)
    values = sphere @ coef
    phi = Fl.exponentiate(_rotation_field(sphere, 0.2), sphere, faces)
    pulled = Fl.pull(values, phi, sphere, faces)
    # (up to the sag of the flat triangles under the sphere)
    assert float((pulled - phi @ coef).abs().max()) < 0.5
    # gradient of a linear function: its tangent part
    grad = Fl.vertex_gradient(values, sphere, faces)
    unit = x
    expected = coef - (unit @ coef)[:, None] * unit
    assert float((grad - expected).norm(dim=-1).max()) < 0.05
    small = 0.01 * _rotation_field(sphere)
    phi = Fl.exponentiate(small, sphere, faces)
    velocity = Fl.velocity_from_displacement(phi, sphere)
    assert torch.allclose(velocity, small, atol=0.01)
    assert math.isfinite(float(velocity.sum()))


def test_flow_regulariser_blocks():
    from fiery.surf import Topology
    from fiery.surf.functional import icosphere
    from fiery.surf.functional.regularisers import FlowRegulariser

    coords, faces = icosphere(2, torch.float64)
    topology = Topology(faces, len(coords))
    g = torch.Generator().manual_seed(0)
    for weights in (
        dict(absolute=0.3),
        dict(membrane=2.0),
        dict(lame=(0.7, 0.0)),
        dict(lame=(0.0, 1.3)),
        dict(absolute=0.1, membrane=1.0, lame=(0.5, 0.2)),
    ):
        reg = FlowRegulariser(coords, topology, **weights)
        matrix = reg.blocks()
        x = reg.project(
            torch.randn(coords.shape, generator=g, dtype=torch.float64)
        )
        expected = reg(x)
        for layout in ("csr", "coo"):
            sparse = matrix.to_sparse(layout)
            if sparse.layout == torch.sparse_coo:
                got = torch.sparse.mm(sparse, x.reshape(-1, 1))
            else:
                got = sparse @ x.reshape(-1, 1)
            assert torch.allclose(got.reshape(-1, 3), expected, atol=1e-12)
        dense = matrix.to_sparse("coo").to_dense()
        assert torch.allclose(dense, dense.T, atol=1e-12)
        assert torch.allclose(
            matrix.diagonal(), reg.block_diagonal(), atol=1e-12
        )
