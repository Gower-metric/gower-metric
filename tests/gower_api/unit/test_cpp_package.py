# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Check runtime annotations and optional float16 support after import."""

import importlib
import multiprocessing
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Self, get_args, get_origin, get_type_hints

import pytest


def _check_type_hints(first: str) -> None:
    assert "gower_metric" not in sys.modules
    importlib.import_module(first)
    Gower = importlib.import_module("gower_metric").Gower
    matrix = importlib.import_module("gower_metric.utils.matrix.distance")
    similarity = importlib.import_module("gower_metric.utils.similarity")
    cpp = importlib.import_module("gower_metric.cpp")

    builder = importlib.import_module(
        "gower_metric.utils.cpp_middleware.config_builder",
    )
    configs = cpp.CppConfig | cpp.CppConfigF
    if cpp.HAS_FLOAT16:
        configs |= cpp.CppConfigH
    assert get_type_hints(builder.build_cpp_config) == {
        "self": Gower,
        "return": configs,
    }
    table = get_type_hints(builder)["CLASSES_BY_ITEMSIZE"]
    pairs = get_args(get_args(table)[1])
    classes = {tuple(get_args(t)[0] for t in get_args(pair)) for pair in pairs}
    assert classes == set(builder.CLASSES_BY_ITEMSIZE.values())

    expected = configs | None
    assert get_type_hints(Gower.fit)["return"] is Self
    assert get_type_hints(Gower.cpp_config.fget)["return"] == expected
    assert get_type_hints(Gower.cpp_config.fset)["value"] == expected
    assert get_type_hints(matrix.calculate_matrix)["gower"] is Gower
    assert get_type_hints(similarity.calculate_similarity)["gower"] is Gower


@pytest.mark.parametrize(
    "first",
    [
        "gower_metric",
        "gower_metric.utils.matrix.distance",
        "gower_metric.utils.cpp_middleware.config_builder",
    ],
)
def test_type_hints_after_fresh_import(first: str) -> None:
    process = multiprocessing.get_context("spawn").Process(
        target=_check_type_hints,
        args=(first,),
    )
    process.start()
    process.join()
    assert process.exitcode == 0


def test_helper_type_hints() -> None:
    gower = importlib.import_module("gower_metric").Gower
    for module, name in (
        ("cpp_middleware.config_builder", "as_fitted"),
        ("fit_checks", "check_column_order"),
        ("transforms.encoding", "fitted_codes"),
        ("weight_scaling", "scale_model_weights"),
    ):
        helper = getattr(importlib.import_module(f"gower_metric.utils.{module}"), name)
        assert get_type_hints(helper)["model"] is gower

    ranges = importlib.import_module("gower_metric.utils.ranges")
    arrays = importlib.import_module("gower_metric.utils.to_array")
    index = importlib.import_module("pandas").Index
    assert get_type_hints(ranges.enforce_oor_policy)["names"] == index | None
    names = get_type_hints(ranges.numeric_values)["names"]
    assert names == Sequence[object] | index | None
    view = get_type_hints(arrays.buffer_array)["view"]
    if sys.version_info >= (3, 14):
        assert view == memoryview[Any]
    else:
        assert view is memoryview
    hints = get_type_hints(gower._fit_for_transform)
    assert get_origin(hints["fit"]) is Callable
    assert get_args(hints["fit"]) == ([hints["X"]], object)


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
    assert reloaded._CppConfig == reloaded.CppConfig | reloaded.CppConfigF
    assert len(get_args(reloaded._ConfigClasses)) == 2
