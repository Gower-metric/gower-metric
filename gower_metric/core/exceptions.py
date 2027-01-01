# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
import sys
import warnings
from inspect import currentframe
from pathlib import Path

_PACKAGE = f"{Path(__file__).parent.parent}{os.sep}"


def _warn_user(message: str) -> None:
    """Point to the caller, even when one public function calls another."""
    if sys.version_info >= (3, 12):
        warnings.warn(message, skip_file_prefixes=(_PACKAGE,))
        return

    level = 2
    frame = currentframe()
    if frame is not None:
        frame = frame.f_back
    while frame is not None and frame.f_code.co_filename.startswith(_PACKAGE):
        level += 1
        frame = frame.f_back
    warnings.warn(message, stacklevel=level)


class IllegalStateError(RuntimeError):
    """Raised when an operation is attempted in an invalid object state."""


class PrecisionLossError(ValueError):
    """Raised when rounding makes a varying numeric column constant."""


class SharedMemoryError(ValueError):
    """Raised when an output buffer shares memory with the data it is computed from."""
