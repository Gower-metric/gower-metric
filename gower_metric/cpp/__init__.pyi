# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import TypeAlias

from .cpp_engine import (
    CppConfig,
    CppConfigData,
    CppConfigDataF,
    CppConfigDataH,
    CppConfigF,
    CppConfigH,
)

# As in the Python module, mypy infers bool and Pyright infers Literal[True].
HAS_FLOAT16 = True  # noqa: PYI052

_CppConfig: TypeAlias = CppConfig | CppConfigF | CppConfigH  # noqa: PYI047
_ConfigClasses: TypeAlias = (  # noqa: PYI047
    tuple[type[CppConfigH], type[CppConfigDataH]]
    | tuple[type[CppConfigF], type[CppConfigDataF]]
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
