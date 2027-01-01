# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Check public annotations and optional float16 support after import."""

import importlib
import multiprocessing
import sys
import types
from collections.abc import Iterator
from typing import Self, get_type_hints

import pytest


def _check_type_hints(first: str) -> None:
    assert "gower_metric" not in sys.modules
    importlib.import_module(first)
    Gower = importlib.import_module("gower_metric").Gower
    matrix = importlib.import_module("gower_metric.utils.matrix.distance")
    similarity = importlib.import_module("gower_metric.utils.similarity")
    cpp = importlib.import_module("gower_metric.cpp")

    expected = cpp.CppConfig | cpp.CppConfigF | None
    if cpp.HAS_FLOAT16:
        expected |= cpp.CppConfigH
    assert get_type_hints(Gower.fit)["return"] is Self
    assert get_type_hints(Gower.cpp_config.fget)["return"] == expected
    assert get_type_hints(Gower.cpp_config.fset)["value"] == expected
    assert get_type_hints(matrix.calculate_matrix)["gower"] is Gower
    assert get_type_hints(similarity.calculate_similarity)["gower"] is Gower


@pytest.mark.parametrize(
    "first",
    ["gower_metric", "gower_metric.utils.matrix.distance"],
)
def test_type_hints_after_fresh_import(first: str) -> None:
    process = multiprocessing.get_context("spawn").Process(
        target=_check_type_hints,
        args=(first,),
    )
    process.start()
    process.join()
    assert process.exitcode == 0


@pytest.fixture
def cpp_package() -> Iterator[types.ModuleType]:
    """Reload the real package after a test has swapped the engine out."""
    package = importlib.import_module("gower_metric.cpp")
    original = sys.modules["gower_metric.cpp.cpp_engine"]
    try:
        yield package
    finally:
        sys.modules["gower_metric.cpp.cpp_engine"] = original
        importlib.reload(package)


def test_missing_half_precision_is_reported_as_unavailable(
    cpp_package: types.ModuleType,
) -> None:
    engine = sys.modules["gower_metric.cpp.cpp_engine"]
    stub = types.ModuleType("gower_metric.cpp.cpp_engine")
    for name in ("CppConfig", "CppConfigData", "CppConfigDataF", "CppConfigF"):
        setattr(stub, name, getattr(engine, name))
    sys.modules["gower_metric.cpp.cpp_engine"] = stub

    reloaded = importlib.reload(cpp_package)

    assert reloaded.HAS_FLOAT16 is False
    assert reloaded.CppConfigH is None
    assert reloaded.CppConfigDataH is None
