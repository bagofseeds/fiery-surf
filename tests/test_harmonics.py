"""Spherical harmonics and Laplace–Beltrami eigenmodes."""

from __future__ import annotations

import importlib.util
import math

import pytest
import torch

from fiery.surf.functional import harmonics as H
from fiery.surf.functional import icosphere, sphere
from fiery.surf.functional import spectral as Sp

F64 = torch.float64
HAS_SCIPY = importlib.util.find_spec("scipy") is not None


def _reference(points: torch.Tensor, degree: int) -> torch.Tensor:
    """Real harmonics from the closed forms of degrees 0 to 2."""
    x, y, z = points.unbind(-1)
    c0 = 0.5 / math.sqrt(math.pi)
    c1 = math.sqrt(3 / (4 * math.pi))
    c2 = 0.5 * math.sqrt(15 / math.pi)
    c20 = 0.25 * math.sqrt(5 / math.pi)
    columns = [
        torch.full_like(x, c0),
        c1 * y,
        c1 * z,
        c1 * x,
        c2 * x * y,
        c2 * y * z,
        c20 * (3 * z * z - 1),
        c2 * x * z,
        0.5 * c2 * (x * x - y * y),
    ]
    return torch.stack(columns[: (degree + 1) ** 2], -1)


def test_closed_forms_and_poles() -> None:
    torch.manual_seed(0)
    p = torch.randn(200, 3, dtype=F64)
    p = p / p.norm(dim=-1, keepdim=True)
    assert torch.allclose(H.spherical_harmonics(p, 2), _reference(p, 2))
    poles = torch.tensor([[0, 0, 1.0], [0, 0, -1.0]], dtype=F64)
    assert torch.isfinite(H.spherical_harmonics(poles, 8)).all()
    ell, m = H.sh_degrees(3)
    assert ell.tolist() == [0, 1, 1, 1, 2, 2, 2, 2, 2] + [3] * 7
    assert m.tolist()[:4] == [0, -1, 0, 1]
    with pytest.raises(ValueError):
        H.spherical_harmonics(p, -1)


@pytest.mark.skipif(not HAS_SCIPY, reason="needs SciPy")
def test_against_scipy() -> None:
    from scipy import special

    torch.manual_seed(1)
    p = torch.randn(100, 3, dtype=F64)
    _, theta, phi = sphere.spherical(p)
    ours = H.spherical_harmonics(p, 6)
    ell, m = H.sh_degrees(6)
    newer = getattr(special, "sph_harm_y", None)
    for k in range(len(ell)):
        degree, order = int(ell[k]), int(m[k])
        if newer is not None:
            c = newer(degree, abs(order), theta.numpy(), phi.numpy())
        else:
            c = special.sph_harm(
                abs(order), degree, phi.numpy(), theta.numpy()
            )
        # (old torch has no complex tensors)
        real = torch.as_tensor(c.real.copy())
        imag = torch.as_tensor(c.imag.copy())
        sign = (-1) ** order * math.sqrt(2)
        if order == 0:
            expected = real
        elif order > 0:
            expected = sign * real
        else:
            expected = sign * imag
        assert torch.allclose(ours[:, k], expected.to(F64), atol=1e-12)


def test_analysis_synthesis_power_and_smoothing() -> None:
    x, faces = icosphere(4, F64)
    torch.manual_seed(0)
    coefficients = torch.randn(64, 2, dtype=F64)  # degree 7
    values = H.sh_synthesis(coefficients, x)
    fitted = H.sh_analysis(values, x, faces, 7)
    assert torch.allclose(fitted, coefficients, atol=1e-10)
    quadrature = H.sh_analysis(values, x, faces, 7, "quadrature")
    assert torch.allclose(quadrature, coefficients, atol=0.05)
    scalar = H.sh_analysis(values[:, 0], 3 * x, faces, 7)
    assert torch.allclose(scalar, coefficients[:, 0], atol=1e-10)
    power = H.sh_power(coefficients)
    assert power.shape == (8, 2)
    assert torch.allclose(power[1], (coefficients[1:4] ** 2).sum(0))
    smooth = H.sh_smooth(coefficients, time=0.1)
    assert torch.allclose(smooth[0], coefficients[0])
    assert torch.allclose(smooth[1:4], coefficients[1:4] * math.exp(-0.2))
    assert torch.allclose(
        H.sh_smooth(coefficients, fwhm=0.3),
        H.sh_smooth(coefficients, time=0.09 / (16 * math.log(2))),
    )
    with pytest.raises(ValueError):
        H.sh_smooth(coefficients)
    with pytest.raises(ValueError):
        H.sh_synthesis(torch.zeros(5), x)
    # regularisation shrinks the high degrees only
    damped = H.sh_analysis(values, x, faces, 7, regularization=1e-3)
    assert torch.allclose(damped[0], coefficients[0], atol=1e-2)
    assert bool((H.sh_power(damped)[-1] < power[-1]).all())


@pytest.mark.parametrize("method", ["dense", "scipy", "subspace"])
def test_sphere_eigenmodes(method: str) -> None:
    if method == "scipy" and not HAS_SCIPY:
        pytest.skip("needs SciPy")
    x, faces = icosphere(3, F64)
    modes = Sp.laplacian_eigenmodes(x, faces, 16, method=method)
    # l (l + 1), with multiplicities 2l + 1 (a little above, on a mesh)
    expected = torch.tensor([0] + [2] * 3 + [6] * 5 + [12] * 7, dtype=F64)
    assert torch.allclose(modes.values, expected, rtol=0.03, atol=1e-8)
    mass = modes.mass
    gram = modes.vectors.T @ (mass @ modes.vectors)
    assert torch.allclose(gram, torch.eye(16, dtype=F64), atol=1e-10)
    # a degree-1 field is (nearly) in the span of modes 1..3
    field = x[:, 2]
    coefficients = Sp.spectral_analysis(field, modes)
    assert torch.allclose(
        Sp.spectral_synthesis(coefficients, modes), field, atol=5e-3
    )
    assert coefficients[4:].abs().max() < 1e-8
    signature = Sp.heat_kernel_signature(modes, torch.tensor([0.1, 1.0]))
    assert signature.shape == (len(x), 2)
    assert float(signature.std(0)[0] / signature.mean(0)[0]) < 0.05  # uniform
    with pytest.raises(ValueError):
        Sp.laplacian_eigenmodes(x, faces, 4, method="other")


def test_diffusion() -> None:
    x, faces = icosphere(3, F64)
    torch.manual_seed(0)
    values = torch.randn(len(x), 3, dtype=F64)
    smooth = Sp.diffuse(values, x, faces, 0.05, steps=3, solver="cg")
    assert bool((smooth.std(0) < 0.3 * values.std(0)).all())
    # the integral is kept: Σ M f
    from fiery.surf.functional import vertex_areas

    area = vertex_areas(x, faces)[:, None]
    assert torch.allclose((area * smooth).sum(0), (area * values).sum(0))
    # a degree-1 harmonic decays as exp(-2 t), up to the time steps
    field = x[:, 2]
    decayed = Sp.diffuse(
        field, x, faces, 0.1, steps=50, solver="cg", tol=1e-12
    )
    assert torch.allclose(decayed, field * math.exp(-0.2), atol=0.01)


def test_smooth_fwhm_has_the_requested_width() -> None:
    """A spike smoothed on a large sphere: the Gaussian fitted to the
    result has the requested FWHM (within a few percent)."""
    x, faces = icosphere(5, F64)
    coords = 100 * x  # edges of about 4 mm
    source = int(torch.argmax(x[:, 2]))
    distance = 100 * torch.acos(x[:, 2].clamp(-1, 1))
    spike = torch.zeros(len(x), dtype=F64)
    spike[source] = 1
    fwhm = 25.0
    smooth = Sp.smooth_fwhm(spike, coords, faces, fwhm, solver="cg", tol=1e-12)
    peak = smooth.max()
    keep = (smooth > 0.05 * peak) & (distance > 0)
    # log(v / peak) = a - r² / (2 σ²)
    r2, y = distance[keep] ** 2, torch.log(smooth[keep] / peak)
    design = torch.stack([torch.ones_like(r2), -r2 / 2], -1)
    gram = design.T @ design
    a, inverse_variance = torch.inverse(gram) @ (design.T @ y)
    measured = 2 * math.sqrt(2 * math.log(2)) / float(inverse_variance) ** 0.5
    assert measured == pytest.approx(fwhm, rel=0.05)
    # mass is kept
    from fiery.surf.functional import vertex_areas

    area = vertex_areas(coords, faces)
    assert float((area * smooth).sum()) == pytest.approx(float(area[source]))
    assert Sp.fwhm_to_time(fwhm) == pytest.approx(fwhm**2 / (16 * math.log(2)))


def test_gauss_legendre() -> None:
    nodes, weights = H.gauss_legendre(5)
    assert float(weights.sum()) == pytest.approx(2.0)
    # exact for degree 9: ∫ x⁸ = 2 / 9
    assert float((weights * nodes**8).sum()) == pytest.approx(2 / 9)


def test_sh_rotations() -> None:
    from fiery.surf.functional.sphere import axis_angle_rotation

    x, _ = icosphere(4, F64)
    r1 = axis_angle_rotation(torch.tensor([0.3, -0.5, 0.8], dtype=F64), 1.1)
    r2 = axis_angle_rotation(torch.tensor([1.0, 0.0, 0.0], dtype=F64), 0.3)
    generator = torch.Generator().manual_seed(0)
    coefficients = torch.randn(81, 2, dtype=F64, generator=generator)  # L = 8
    rotated = H.sh_rotate(coefficients, r1)
    # the rotated field is f(Rᵀ x): its synthesis at x is f at Rᵀ x
    assert torch.allclose(
        H.sh_synthesis(rotated, x), H.sh_synthesis(coefficients, x @ r1)
    )
    d1, d2 = H.sh_rotation(r1, 8), H.sh_rotation(r2, 8)
    assert torch.allclose(d1 @ d1.T, torch.eye(81, dtype=F64), atol=1e-12)
    assert torch.allclose(H.sh_rotation(r1 @ r2, 8), d1 @ d2, atol=1e-12)
    assert torch.allclose(H.sh_power(rotated), H.sh_power(coefficients))
    eye = torch.eye(3, dtype=F64)
    assert torch.allclose(
        H.sh_rotation(eye, 8), torch.eye(81, dtype=F64), atol=1e-12
    )
    # block-diagonal: degrees are not mixed
    ell, _ = H.sh_degrees(8)
    assert float(d1[ell[:, None] != ell[None, :]].abs().max()) == 0


def test_mass_of_eigenmodes_is_sparse() -> None:
    x, faces = icosphere(3, F64)
    modes = Sp.laplacian_eigenmodes(x, faces, 4, method="dense")
    assert modes.mass.weights.numel() < 10 * len(x)
    ones = torch.ones(len(x), dtype=F64)
    area = float(ones @ (modes.mass @ ones))
    assert area == pytest.approx(float(modes.mass.diagonal.sum()) * 2)
    lumped = Sp.laplacian_eigenmodes(x, faces, 4, lumped=True, method="dense")
    assert lumped.mass.shape == (len(x),)
    assert float(lumped.mass.sum()) == pytest.approx(area)


def test_degrees_are_exact() -> None:
    ell, m = H.sh_degrees(300)
    orders = [torch.arange(2 * k + 1) for k in range(301)]
    expected = torch.cat([k + 0 * m for k, m in enumerate(orders)])
    assert torch.equal(ell, expected)
    assert torch.equal(m[-601:], torch.arange(-300, 301))
