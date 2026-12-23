# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT


class IllegalStateError(RuntimeError):
    """Raised when an operation is attempted in an invalid object state."""


class SharedMemoryError(ValueError):
    """Raised when an output buffer shares memory with the data it is computed from."""
