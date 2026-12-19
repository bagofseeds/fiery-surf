"""Types of the I/O functions."""

from __future__ import annotations

import os
from typing import Union

PathLike = Union[str, "os.PathLike[str]"]
"""A file path: a string or a path-like object."""
