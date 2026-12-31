# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""A forked child must not hang if another library used OpenMP before the fork."""

import ctypes
import multiprocessing
import os
import signal
import sys

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.cpp import cpp_engine
from gower_metric.utils.matrix.distance import calculate_matrix

# Gives access to the OpenMP library that the engine uses.
_ENGINE = ctypes.CDLL(cpp_engine.__file__)


def _compute_in_forked_child() -> None:
    X = np.arange(4800.0).reshape(600, 8)  # large enough for several threads
    gower = Gower(Config(feature_types=dict.fromkeys(range(8), "numeric"))).fit(X)

    # Stands for another library, e.g. torch, that starts OpenMP threads.
    _ENGINE.omp_set_num_threads(2)
    _ENGINE.GOMP_parallel(_ENGINE.omp_get_thread_num, None, 0, 0)

    pid = os.fork()
    if pid == 0:
        signal.alarm(20)  # ends a child that hangs
        calculate_matrix(gower, X)
        calculate_matrix(gower, X, Y=X[::-1])
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0


@pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(_ENGINE, "GOMP_parallel"),
    reason="needs Linux and an engine built with OpenMP",
)
def test_forked_child_computes_after_another_library_used_openmp() -> None:
    # A new process, in which this package has not used OpenMP yet.
    process = multiprocessing.get_context("spawn").Process(
        target=_compute_in_forked_child,
    )
    process.start()
    process.join()
    assert process.exitcode == 0
