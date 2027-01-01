# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from .core.config import Config, FeatureType
from .core.exceptions import IllegalStateError, PrecisionLossError, SharedMemoryError
from .core.metric import Gower

__all__ = [
    "Config",
    "FeatureType",
    "Gower",
    "IllegalStateError",
    "PrecisionLossError",
    "SharedMemoryError",
]

__doc__ = """
Gower metric for mixed data types.
Gower metric is a distance metric that can handle mixed data types,
including numerical, categorical, binary, and ordinal data.
It is particularly useful in scenarios where datasets contain a combination
of different types of variables.
"""
