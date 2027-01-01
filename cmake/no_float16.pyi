# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Literal, TypeAlias

from .cpp_engine import CppConfig, CppConfigData, CppConfigDataF, CppConfigF

HAS_FLOAT16: Literal[False]
CppConfigH: None
CppConfigDataH: None

# Imported by metric and config_builder.
_CppConfig: TypeAlias = CppConfig | CppConfigF  # noqa: PYI047
_ConfigClasses: TypeAlias = (  # noqa: PYI047
    tuple[type[CppConfigF], type[CppConfigDataF]]
    | tuple[type[CppConfig], type[CppConfigData]]
)

__all__ = [
    "HAS_FLOAT16",
    "CppConfig",
    "CppConfigData",
    "CppConfigDataF",
    "CppConfigDataH",
    "CppConfigF",
    "CppConfigH",
]
