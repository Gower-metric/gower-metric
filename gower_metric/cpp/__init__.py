# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Native (C++/nanobind) core for the gower metric."""

from typing import TYPE_CHECKING

from gower_metric.cpp.cpp_engine import (
    CppConfig,
    CppConfigData,
    CppConfigDataF,
    CppConfigF,
)

# The package stub matches the precisions present in this build.
if not TYPE_CHECKING:
    try:
        from gower_metric.cpp.cpp_engine import CppConfigDataH, CppConfigH

        HAS_FLOAT16 = True
    except ImportError:  # pragma: no cover
        CppConfigH = None
        CppConfigDataH = None
        HAS_FLOAT16 = False

    _CppConfig = CppConfig | CppConfigF
    _ConfigClasses = (
        tuple[type[CppConfigF], type[CppConfigDataF]]
        | tuple[type[CppConfig], type[CppConfigData]]
    )

    if HAS_FLOAT16:
        _CppConfig |= CppConfigH
        _ConfigClasses = tuple[type[CppConfigH], type[CppConfigDataH]] | _ConfigClasses

    __all__ = [
        "HAS_FLOAT16",
        "CppConfig",
        "CppConfigData",
        "CppConfigDataF",
        "CppConfigDataH",
        "CppConfigF",
        "CppConfigH",
    ]
