# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.ranges import as_floats
from gower_metric.utils.similarity import calculate_similarity


def test_missing_values_skip_nan() -> None:
    """Test that missing values are handled correctly (ignored) in Gower similarity."""
    data = [
        [np.nan, "A"],
        [10.0, "A"],
        [np.nan, None],
    ]
    df = pd.DataFrame(data, columns=["num", "cat"])
    feature_types: dict[int | str, str] = {
        "num": "numeric",
        "cat": "categorical_nominal",
    }

    cfg = Config(
        feature_types=feature_types,
    )
    with pytest.warns(UserWarning, match="constant in the fitted data"):
        gower = Gower(cfg).fit(df)

    assert pytest.approx(gower(df.iloc[0], df.iloc[1]), rel=1e-6) == 0.0
    assert np.isnan(gower(df.iloc[0], df.iloc[2]))


@pytest.mark.parametrize(
    "kind",
    [
        "numeric",
        "categorical_nominal",
        "categorical_ordinal",
        "binary_symmetric",
        "binary_asymmetric",
    ],
)
def test_max_dist_counts_a_missing_value_as_a_full_difference(kind: str) -> None:
    """The matrix and the call agree for every type of feature."""
    low, high = ("a", "b") if kind.startswith("categorical") else (0, 1)
    X = np.array([[high, 0], [None, 0], [low, 1]], dtype=object)
    order = {0: ["a", "b"]} if kind == "categorical_ordinal" else None
    cfg = Config(
        feature_types={0: kind, 1: "numeric"},
        categorical_ordinal_values_order=order,
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(X)
    assert calculate_matrix(gower, X)[0, 1] == gower(X[0], X[1]) == 0.5


@pytest.mark.parametrize("given_as", ["object", "boolean", "array"])
@pytest.mark.parametrize("kind", ["binary_asymmetric", "binary_symmetric"])
def test_pd_na_is_a_missing_binary_value(kind: str, given_as: str) -> None:
    """Gower (1971), the missing value as pd.NA."""
    df = pd.DataFrame(
        [
            [False, False, True, True],
            [True, True, True, pd.NA],
            [True, True, True, True],
        ],
        dtype="boolean" if given_as == "boolean" else object,
    )
    data = df.to_numpy() if given_as == "array" else df
    gower = Gower(Config(feature_types=dict.fromkeys(range(4), kind))).fit(data)
    # The similarities Gower prints for this table, for either binary kind.
    want = np.array([[1, 1 / 3, 1 / 2], [1 / 3, 1, 1], [1 / 2, 1, 1]])
    eps = float(np.finfo(np.float32).eps)
    similarity = calculate_matrix(gower, data, matrix_type="similarity")
    np.testing.assert_allclose(similarity, want, rtol=0, atol=eps)
    rows = [data[i] if given_as == "array" else df.iloc[i] for i in range(3)]
    pairs = [[calculate_similarity(gower, a, b) for b in rows] for a in rows]
    np.testing.assert_allclose(pairs, want, rtol=0, atol=eps)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("dtype", [int, np.uint8, bool])
def test_a_gap_in_a_categorical_column_is_a_missing_value(dtype: type) -> None:
    """Gower (1971), the missing value in a column of integer or bool categories."""
    df = pd.DataFrame([[0, 0, 1], [1, 1, 1], [1, 1, 1]], dtype=dtype)
    df[3] = pd.Categorical([dtype(1), None, dtype(1)], [dtype(0), dtype(1)])
    kinds = dict.fromkeys(range(4), "binary_asymmetric")
    gower = Gower(Config(feature_types=kinds)).fit(df)
    # The similarities Gower prints for this table.
    want = np.array([[1, 1 / 3, 1 / 2], [1 / 3, 1, 1], [1 / 2, 1, 1]])
    eps = float(np.finfo(np.float32).eps)
    rows: list[Any] = [df.iloc[[i]] for i in range(3)]
    for similarity in (
        calculate_matrix(gower, df, matrix_type="similarity"),
        calculate_matrix(gower, df, Y=df, matrix_type="similarity"),
        [[calculate_similarity(gower, a, b) for b in rows] for a in rows],
    ):
        np.testing.assert_allclose(similarity, want, rtol=0, atol=eps)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_gap_stays_missing_when_x_and_y_are_encoded_together() -> None:
    """A gap is still missing when a category of X and Y does not fit float32."""
    df = pd.DataFrame({0: [2**24 + 1, 5, 2**24 + 1], 1: [0, 1, 1]})
    df[2] = pd.Categorical([1, None, 0], [0, 1])
    kinds = {0: "categorical_nominal", 1: "binary_symmetric", 2: "binary_symmetric"}
    gower = Gower(Config(feature_types=kinds)).fit(df)
    cross = calculate_matrix(gower, df, Y=df.iloc[[0, 2]])
    np.testing.assert_array_equal(cross, calculate_matrix(gower, df)[:, [0, 2]])


@pytest.mark.parametrize("given_as", ["object", "Float64", "array"])
@pytest.mark.parametrize("kind", ["numeric", "ratio_scale_interval"])
def test_pd_na_is_a_missing_numeric_value(kind: str, given_as: str) -> None:
    """Kaufman & Rousseeuw (1990), pd.NA gaps."""
    nan = np.nan
    gnp = [12180, 2050, 290, nan, 11730, nan, 240, 4500, 11360, nan, nan, 220]
    calories = [3800, 2498, nan, 2672, 3412, 2716, 1996, 3145, 3537, 3443, 3510, nan]
    life = [71.0, 59.3, 62.6, 64.3, 73.8, 52.7, 45.6, 73.2, 76.5, 69.0, 67.8, 43.5]
    table = np.array([gnp, calories, life]).T
    frame = pd.DataFrame(table, dtype=object).mask(np.isnan(table), pd.NA)
    if given_as == "Float64":
        frame = frame.astype("Float64")
    data = frame.to_numpy() if given_as == "array" else frame
    config = Config(feature_types=dict.fromkeys(range(3), kind), data_type=np.float64)
    gower = Gower(config).fit(data)
    np.testing.assert_array_equal(gower.transform(data), table)
    span = np.nanmax(table, axis=0) - np.nanmin(table, axis=0)
    want = np.nanmean(np.abs(table[:, None] - table[None, :]) / span, axis=2)
    eps = float(np.finfo(np.float64).eps)
    np.testing.assert_allclose(calculate_matrix(gower, data), want, rtol=0, atol=eps)
    rows = [data[i] if given_as == "array" else frame.iloc[i] for i in range(12)]
    pairs = [[gower(a, b) for b in rows] for a in rows]
    np.testing.assert_allclose(pairs, want, rtol=0, atol=eps)


@pytest.mark.parametrize("kind", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("given_as", ["frame", "array"])
def test_numpy_nat_is_a_missing_numeric_value(given_as: str, kind: Any) -> None:
    """A NumPy NaT in an object column is left out like a NaN."""
    nat = kind("NaT", "ns")
    table = np.array([[1, 1], [3, 3], [2, 2], [nat, 1]], dtype=object)
    data = pd.DataFrame(table).astype({1: float}) if given_as == "frame" else table
    gower = Gower(Config(feature_types=dict.fromkeys(range(2), "numeric"))).fit(data)
    want = [[1, 1], [3, 3], [2, 2], [np.nan, 1]]
    np.testing.assert_array_equal(gower.transform(data), want)
    long = np.tile(table, (300, 1))
    np.testing.assert_array_equal(gower.transform(long)[-4:], want)
    np.testing.assert_array_equal(calculate_matrix(gower, data)[0], [0, 1, 0.5, 0])
    rows = pd.DataFrame({0: [nat, nat], 1: [1, 3]})  # pandas makes 0 a date column
    np.testing.assert_array_equal(gower.transform(rows), [[np.nan, 1], [np.nan, 3]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # float16 cannot hold the integer behind NaT
        assert np.isnan(as_floats(rows[0].to_numpy(), np.float16)).all()
    low = np.array([nat, -1e19], dtype=object)
    np.testing.assert_array_equal(as_floats(low), [np.nan, -1e19])
    np.testing.assert_array_equal(calculate_matrix(gower, rows), [[0, 1], [1, 0]])
    low = np.array([nat, -1e19], dtype=object)  # a real number stays
    np.testing.assert_array_equal(as_floats(low), [np.nan, -1e19])
