"""
The fallbacks of `fiery.surf._compat` for older torch versions, checked
against the native functions by turning these off.
"""

from __future__ import annotations

import pytest
import torch

from fiery.surf import _compat


@pytest.fixture
def old_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use every fallback, as on torch 1.4."""
    for name in _compat.HAS:
        monkeypatch.setitem(_compat.HAS, name, False)


def test_searchsorted_fallback(old_torch: None) -> None:
    keys = torch.tensor([1, 3, 7, 10, 25])
    query = torch.tensor([[0, 1, 2, 3], [7, 8, 25, 30]])
    expected = [[0, 0, 1, 1], [2, 3, 4, 5]]
    assert _compat.searchsorted(keys, query).tolist() == expected
    # random, with repeated queries
    keys = torch.unique(torch.randint(0, 1000, (300,)))
    query = torch.randint(-5, 1005, (500,))
    reference = [int((keys < q).sum()) for q in query.tolist()]
    assert _compat.searchsorted(keys, query).tolist() == reference
    # floating point (rows of a grid), with queries on the keys
    keys = torch.sort(torch.rand(50, dtype=torch.float64)).values
    query = torch.cat([torch.rand(200, dtype=torch.float64), keys[::7]])
    reference = [int((keys < q).sum()) for q in query.tolist()]
    assert (
        _compat.searchsorted(keys, query.reshape(-1, 1)).reshape(-1).tolist()
        == reference
    )


def test_elementwise_fallbacks(old_torch: None) -> None:
    a, b = torch.randn(4, 5), torch.randn(4, 5)
    assert torch.equal(_compat.minimum(a, b), torch.min(a, b))
    assert torch.equal(_compat.maximum(a, b), torch.max(a, b))
    assert torch.allclose(_compat.hypot(a, b), (a * a + b * b).sqrt())
    zero = torch.zeros(3)
    assert torch.equal(_compat.hypot(zero, zero), zero)


def test_movedim_and_reductions_fallbacks(old_torch: None) -> None:
    x = torch.randn(2, 3, 4, 5)
    assert torch.equal(_compat.movedim(x, 1, -1), x.permute(0, 2, 3, 1))
    assert torch.equal(_compat.movedim(x, -1, 1), x.permute(0, 3, 1, 2))
    assert torch.equal(_compat.amax(x, 1), x.max(1).values)
    assert torch.equal(_compat.amin(x, 1), x.min(1).values)


def test_floor_divide_fallback(old_torch: None) -> None:
    x = torch.arange(0, 50)
    expected = [v // 7 for v in x.tolist()]
    assert _compat.floor_divide(x, 7).tolist() == expected


def test_inv_fallback(old_torch: None) -> None:
    eye = torch.eye(4, dtype=torch.float64)
    a = torch.randn(4, 4, dtype=torch.float64) + 4 * eye
    assert torch.allclose(a @ _compat.inv(a), eye)


@pytest.mark.usefixtures("old_torch")
def test_topology_with_fallbacks() -> None:
    """Edges, k-rings, slots, subdivision and invariants are the same
    with the fallbacks."""
    from fiery.surf.functional import icosphere
    from fiery.surf.topology import Topology, subdivide

    _, faces = icosphere(2)
    topology = Topology(faces)
    assert topology.genus == 0
    assert topology.nb_edges == 480
    fine, _ = subdivide(topology)
    assert fine.nb_vertices == 642
    assert fine.genus == 0
    rows, cols = topology.edges.unbind(-1)
    slots = topology.slots(rows, cols)
    assert torch.equal(topology.neighbors.reshape(-1)[slots], cols)


def test_asinh_and_eigh_fallbacks(old_torch: None) -> None:
    x = torch.linspace(-5, 5, 11, dtype=torch.float64)
    assert torch.allclose(_compat.asinh(x), torch.log(x + (x * x + 1).sqrt()))
    if not hasattr(torch, "symeig") or _compat.TORCH_VERSION >= (2, 0):
        pytest.skip("symeig is gone from this torch")
    a = torch.randn(4, 4, dtype=torch.float64)
    a = a + a.T
    values, vectors = _compat.eigh(a)
    assert torch.allclose(vectors @ torch.diag(values) @ vectors.T, a)


def test_components_without_scatter_reduce(old_torch: None) -> None:
    from fiery.surf.functional import icosphere
    from fiery.surf.topology import Topology

    _, faces = icosphere(1)
    topology = Topology(torch.cat([faces, faces + 42]))
    assert topology.nb_components == 2
