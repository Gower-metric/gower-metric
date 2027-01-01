# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from .config import Config
from .exceptions import IllegalStateError, PrecisionLossError, SharedMemoryError
from .metric import Gower

__all__ = [
    "Config",
    "Gower",
    "IllegalStateError",
    "PrecisionLossError",
    "SharedMemoryError",
]

__doc__ = """
Gower-metric: A Python package for computing Gower distance, similarity and matrices.
"""
