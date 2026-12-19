"""Spherical maps with low distortion (symmetric Dirichlet energy)."""

from __future__ import annotations

import pytest
import torch

from fiery.surf._linalg import has_splu
from fiery.surf.functional import icosphere, spherize
from fiery.surf.functional.unfolding import sphere_distortion, unfold_sphere

F64 = torch.float64


def _bumpy(level: int = 4, amplitude: float = 0.05):
    vertices, faces = icosphere(level, F64)
    x, y, z = vertices.unbind(-1)
    bump = torch.sin(4 * x) * torch.cos(4 * y) * torch.sin(3 * z)
    return vertices * (1 + amplitude * bump)[:, None], faces


def _stretched():
    """An ellipsoid, whose conformal map distorts areas."""
    vertices, faces = _bumpy(4, 0.05)
    return vertices * torch.tensor([30.0, 12.0, 10.0], dtype=F64), faces


def test_unfolding_gradient() -> None:
    """The gradient of the energy matches finite differences, along the
    sphere."""
    from fiery.surf.functional.unfolding import _SymmetricDirichlet

    vertices, faces = _bumpy(2, 0.1)
    energy = _SymmetricDirichlet(vertices, faces)
    x = energy.project(vertices)
    gradient = energy.gradient(x)
    assert (gradient * x).sum(-1).abs().max() < 1e-12
    torch.manual_seed(0)
    for _ in range(5):
        move = energy.tangent(torch.randn_like(x), x)
        step = 1e-6
        ahead = energy(energy.project(x + step * move))
        behind = energy(energy.project(x - step * move))
        numeric = (ahead - behind) / (2 * step)
        assert float((gradient * move).sum()) == pytest.approx(
            numeric, rel=1e-5
        )


@pytest.mark.parametrize("direct", [True, False])
def test_unfold_sphere(monkeypatch: pytest.MonkeyPatch, direct: bool) -> None:
    """Less distortion of areas than the conformal map, on the sphere,
    without folds; with and without SciPy."""
    from fiery.surf.functional import unfolding

    if direct and not has_splu():
        pytest.skip("needs SciPy and torch 2.0")
    monkeypatch.setattr(unfolding, "has_splu", lambda: direct)
    vertices, faces = _stretched()
    conformal = spherize(vertices, faces)
    with torch.no_grad():
        unfolded = unfold_sphere(vertices, faces, conformal)
    radius = torch.full((len(vertices),), 100.0, dtype=F64)
    assert torch.allclose(unfolded.norm(dim=-1), radius)
    before = sphere_distortion(vertices, faces, conformal)
    after = sphere_distortion(vertices, faces, unfolded)
    assert not after["folded"].any()
    assert after["area"].abs().mean() < 0.4 * before["area"].abs().mean()
    assert after["shape"].mean() < 1
    single = unfold_sphere(vertices.float(), faces, conformal.float())
    assert single.dtype == torch.float32
    # (equally good maps may differ by a rotation)
    single = sphere_distortion(vertices, faces, single.double())
    assert not single["folded"].any()
    for name in ("area", "shape"):
        assert float(single[name].abs().mean()) == pytest.approx(
            float(after[name].abs().mean()), rel=0.05
        )


def test_unfold_sphere_repairs_folds(caplog: pytest.LogCaptureFixture) -> None:
    vertices, faces = _stretched()
    folded = spherize(vertices, faces)
    torch.manual_seed(0)
    folded = folded + 4 * torch.randn_like(folded)
    assert sphere_distortion(vertices, faces, folded)["folded"].any()
    unfolded = unfold_sphere(vertices, faces, folded)
    assert not sphere_distortion(vertices, faces, unfolded)["folded"].any()
    # turned inside out: returned as it is, with a warning
    with caplog.at_level("WARNING"):
        out = unfold_sphere(vertices, faces, vertices.flip(1))
    assert "not repaired" in caplog.text
    assert float(out.norm(dim=-1).mean()) == pytest.approx(100)


def test_distortion_of_a_sphere_is_zero() -> None:
    vertices, faces = icosphere(3, F64)
    measures = sphere_distortion(7 * vertices, faces, 21 * vertices)
    assert measures["area"].abs().max() < 1e-10
    assert measures["shape"].abs().max() < 1e-5
    assert not measures["folded"].any()
