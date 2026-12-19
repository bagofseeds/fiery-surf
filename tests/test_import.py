"""Smoke tests: the package and its subpackages import."""

import importlib

import pytest


@pytest.mark.parametrize(
    "name", ["fiery.surf", "fiery.surf.functional", "fiery.surf.io"]
)
def test_importable(name: str) -> None:
    assert importlib.import_module(name) is not None
