# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import TYPE_CHECKING, assert_type

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.core.exceptions import IllegalStateError
from gower_metric.cpp import HAS_FLOAT16

DTYPE = np.float16 if HAS_FLOAT16 else np.float32

if TYPE_CHECKING:
    from gower_metric._typing import DataFrameOrArray, FloatArray

    def _check_transform_types(
        gower: Gower,
        df: pd.DataFrame,
        table: DataFrameOrArray,
    ) -> None:
        rows = [[0], [1]]
        array = np.asarray(rows)
        assert_type(gower.transform(df), pd.DataFrame)
        assert_type(gower.fit_transform(df), pd.DataFrame)
        assert_type(gower.transform(array), FloatArray)
        assert_type(gower.fit_transform(array), FloatArray)
        assert_type(gower.transform(rows), FloatArray)
        assert_type(gower.fit_transform(rows), FloatArray)
        assert_type(gower.transform(table), pd.DataFrame | FloatArray)
        assert_type(gower.fit_transform(table), pd.DataFrame | FloatArray)


def test_transform_before_fit() -> None:
    data = np.array([[0], [1], [0]], dtype=object)

    cfg = Config(
        feature_types={0: "binary_symmetric"},
    )
    gower = Gower(cfg)

    with pytest.raises(
        IllegalStateError,
        match="Operation not allowed: model is not fitted",
    ):
        gower.transform(data)


def test_transform_with_np_array() -> None:
    data = np.array(
        [
            ["low", True, False, "car", 4.5],
            ["medium", False, True, "plane", 1.8],
            ["high", False, True, "car", 0.95],
            ["low", True, False, "train", 1.11],
        ],
        dtype=object,
    )
    categorical_ordinal_values_order: dict[int | str, list[str]] | None = {
        0: ["low", "medium", "high"],
    }

    cfg = Config(
        feature_types={
            0: "categorical_ordinal",
            1: "binary_asymmetric",
            2: "binary_symmetric",
            3: "categorical_nominal",
            4: "ratio_scale_interval",
        },
        data_type=DTYPE,
        categorical_ordinal_values_order=categorical_ordinal_values_order,
    )
    gower = Gower(cfg).fit(data)
    transformed_data = gower.transform(data)

    expected_data = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 4.5],
            [1.0, 0.0, 1.0, 1.0, 1.8],
            [2.0, 0.0, 1.0, 0.0, 0.95],
            [0.0, 1.0, 0.0, 2.0, 1.11],
        ],
        dtype=DTYPE,
    )

    np.testing.assert_array_equal(transformed_data, expected_data)


def test_transform_with_df() -> None:
    data = pd.DataFrame(
        {
            "level": ["low", "medium", "high", "low"],
            "positive": [True, False, False, True],
            "negative": [False, True, True, False],
            "type": ["car", "plane", "car", "train"],
            "price": [4.5, 1.8, 0.95, 1.11],
        },
    )

    categorical_ordinal_values_order: dict[int | str, list[str]] | None = {
        "level": ["low", "medium", "high"],
    }

    cfg = Config(
        feature_types={
            "level": "categorical_ordinal",
            "positive": "binary_asymmetric",
            "negative": "binary_symmetric",
            "type": "categorical_nominal",
            "price": "ratio_scale_interval",
        },
        data_type=DTYPE,
        categorical_ordinal_values_order=categorical_ordinal_values_order,
    )
    gower = Gower(cfg).fit(data)
    transformed_data = gower.transform(data)

    expected_data = pd.DataFrame(
        {
            "level": [0.0, 1.0, 2.0, 0.0],
            "positive": [1.0, 0.0, 0.0, 1.0],
            "negative": [0.0, 1.0, 1.0, 0.0],
            "type": [0.0, 1.0, 0.0, 2.0],
            "price": [4.5, 1.8, 0.95, 1.11],
        },
        dtype=DTYPE,
    )

    pd.testing.assert_frame_equal(transformed_data, expected_data)


def test_missing_values_are_checked_at_comparison_time() -> None:
    cfg = Config(
        feature_types={0: "numeric"},
        data_type=None,
        missing_strategy="raise_error",
    )
    gower = Gower(cfg)
    encoded = gower.fit_transform([[0], [1], [np.nan]])

    assert isinstance(encoded, np.ndarray)
    assert encoded.dtype == np.float32
    assert np.isnan(encoded[2, 0])
    assert gower(encoded[0], encoded[1]) == 1
    with pytest.raises(ValueError, match=r"after encoding at b\[0\]"):
        gower(encoded[0], encoded[2])


def test_validate_transformation_pandas() -> None:
    data = pd.DataFrame(
        {
            "age": [25, 30, 35, 40, 45],
            "gender": ["male", "female", "male", "female", "male"],
            "income": [50000, 60000, 70000, 80000, 90000],
        },
    )
    ft: dict[str | int, str] = {
        "age": "ratio_scale_interval",
        "gender": "categorical_nominal",
        "income": "ratio_scale_interval",
    }
    cfg = Config(feature_types=ft)
    gower = Gower(cfg)
    gower.fit(data)
    d_t = gower.transform(data)

    for i in range(data.shape[0] - 1):
        assert gower(data.iloc[i], data.iloc[i + 1]) == pytest.approx(
            gower(d_t.iloc[i], d_t.iloc[i + 1]),
        )


def test_fit_transform() -> None:
    data = pd.DataFrame({"level": ["low", "medium", "high"]})
    cfg = Config(
        feature_types={"level": "categorical_ordinal"},
        categorical_ordinal_values_order={"level": ["low", "medium", "high"]},
        data_type=DTYPE,
    )
    gower = Gower(cfg)
    transformed_data = gower.fit_transform(data)
    expected_data = pd.DataFrame({"level": [0.0, 1.0, 2.0]}, dtype=DTYPE)
    pd.testing.assert_frame_equal(transformed_data, expected_data)
