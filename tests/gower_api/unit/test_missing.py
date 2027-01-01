# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import warnings
from datetime import date, timedelta
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.core.exceptions import SharedMemoryError
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.ranges import as_floats
from gower_metric.utils.similarity import calculate_similarity


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("matrix_type", ["distance", "similarity"])
@pytest.mark.parametrize("strategy", ["raise_error", "ignore", "max_dist"])
def test_missing_values_when_the_other_table_is_empty(
    reverse: bool,
    matrix_type: Any,
    strategy: Any,
) -> None:
    data = np.array([[0, 0], [0, 1]], dtype=np.float32)
    config = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy=strategy,
    )
    with pytest.warns(UserWarning, match="constant in the fitted data"):
        gower = Gower(config).fit(data)

    data[:, 0] = np.nan  # excluded at fit
    empty = data[:0]
    both = calculate_matrix(gower, empty, Y=empty.copy(), matrix_type=matrix_type)
    assert both.shape == (0, 0)
    X, Y = (empty, data) if reverse else (data, empty)
    shape = (len(X), len(Y))
    assert calculate_matrix(gower, X, Y=Y, matrix_type=matrix_type).shape == shape
    data[-1, 1] = np.nan
    if strategy == "raise_error":
        side = "Y" if reverse else "X"
        with pytest.raises(ValueError, match=rf"after encoding at {side}\[1, 1\]"):
            calculate_matrix(gower, X, Y=Y, matrix_type=matrix_type)
    else:
        assert calculate_matrix(gower, X, Y=Y, matrix_type=matrix_type).shape == shape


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


@pytest.mark.parametrize("encoded", [False, True])
def test_max_dist_keeps_a_record_at_zero_from_itself(encoded: bool) -> None:
    """Two people of unknown age may differ, one person of unknown age does not."""
    X = np.array([["a", 20.0], ["b", 30.0], ["a", None], ["a", None]], dtype=object)
    cfg = Config(
        feature_types={0: "categorical_nominal", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(X)
    table = np.asarray(gower.transform(X)) if encoded else X.tolist()
    want = [[0, 1, 0.5, 0.5], [1, 0, 1, 1], [0.5, 1, 0, 0.5], [0.5, 1, 0.5, 0]]

    np.testing.assert_array_equal(calculate_matrix(gower, table), want)
    np.testing.assert_array_equal(calculate_matrix(gower, table, Y=table), want)
    pairs = [[gower(x, y) for y in table] for x in table]
    np.testing.assert_array_equal(pairs, want)
    if encoded:  # rows of a table in one array are views of it
        df = pd.DataFrame(table, index=["a", ["b"], np.nan, pd.NA])
        pairs = [[gower(df.iloc[i], df.iloc[j]) for j in range(4)] for i in range(4)]
        np.testing.assert_array_equal(pairs, want)
        assert gower(df.iloc[2], df.iloc[2].rename("other")) == 0.5
        assert gower(df.iloc[2], df.iloc[2].rename("nan")) == 0.5
    assert gower(("a", None), ("a", None)) == 0.5  # Python keeps one tuple for both

    cfg = Config(feature_types={0: "binary_asymmetric"}, missing_strategy="max_dist")
    # an absence shared with itself is nothing to compare
    absent = np.array([0], dtype=np.float32 if encoded else int)
    assert np.isnan(Gower(cfg).fit(np.array([[0], [1]]))(absent, absent))


def test_max_dist_recognises_read_only_views_and_checks_the_mask() -> None:
    data = np.array([[0, 0], [1, 1], [0, np.nan]], dtype=np.float32)
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    view = data.view()
    view.flags.writeable = False
    assert gower(data[2], view[2]) == 0
    assert gower(data[2], view[2].copy()) == 0.5
    np.testing.assert_array_equal(
        calculate_matrix(gower, data, Y=view),
        calculate_matrix(gower, data),
    )

    masked = np.ma.masked_invalid(data, copy=False)
    assert gower(masked[2], masked[2]) == 0
    assert gower(masked[2:], masked[2]) == 0
    other = np.ma.array(data, mask=False)
    other[2, 0] = np.ma.masked
    assert gower(masked[2], other[2]) == 1
    assert gower(masked[2:], other[2]) == 1


def test_max_dist_matches_a_vector_to_its_one_row_view() -> None:
    data = np.array([[0, 0], [1, 1], [0, np.nan]], dtype=np.float32)
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    assert gower(data[2], data[2:]) == 0
    assert calculate_similarity(gower, data[2:], data[2]) == 1
    assert gower(data[2], data[2:].copy()) == 0.5
    frame = pd.DataFrame(data)
    assert gower(frame.iloc[2], frame.iloc[2:]) == 0
    assert gower(frame.iloc[2:], frame.iloc[2].rename("2")) == 0.5
    series = frame.iloc[2]
    assert calculate_matrix(gower, [series], Y=frame)[0, 2] == 0
    assert np.all(calculate_matrix(gower, frame, Y=[series, series])[2] == 0.5)
    for row in (data[2], data[2].data, data[2].tolist(), series):
        assert gower([row], row) == gower(row, (row,)) == 0
        wrapped = (row,)
        assert gower(wrapped, wrapped) == 0


def test_max_dist_does_not_merge_date_units_to_identify_a_row() -> None:
    frame = pd.DataFrame(
        {
            0: np.array(["2300-01-01", "2300-01-04"], dtype="datetime64[s]"),
            1: np.array(["2020-01-01", "2020-01-04"], dtype="datetime64[ns]"),
        },
    )
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
        out_of_range="clip",
        data_type=np.float64,
    )
    gower = Gower(cfg).fit(frame)
    column = frame.iloc[:, 0]
    assert gower(frame[:1], column) == 0.5
    assert calculate_matrix(gower, frame, Y=[column])[0, 0] == 0.5


def test_max_dist_keeps_separate_records_with_the_same_scalar() -> None:
    cfg = Config(feature_types={0: "numeric"}, missing_strategy="max_dist")
    gower = Gower(cfg).fit([[0], [1]])
    cell = np.array(np.nan)
    assert gower([cell], [cell]) == 1


def test_max_dist_matches_memoryviews_by_the_cells_they_visit() -> None:
    data = np.array([[0, np.nan], [1, 1], [0, np.nan], [0, 0]])
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    table, row = data.data, data[2].data
    assert gower(row, row[:]) == gower(data[2:3], row) == 0
    assert gower(row, data[0].data) == 0.5
    want = calculate_matrix(gower, data)
    out = np.empty((4, 2))
    assert calculate_matrix(gower, table, Y=table[2::-2], out=out) is out
    np.testing.assert_array_equal(out, want[:, 2::-2])
    np.testing.assert_array_equal(calculate_matrix(gower, data, Y=row), want[:, [2]])
    np.testing.assert_array_equal(calculate_matrix(gower, [row], Y=table), want[[2]])
    assert np.all(calculate_matrix(gower, [row, data[2]], Y=row) == 0.5)
    masked = np.ma.array(data[2])
    assert gower(row, masked) == 0.5
    distances = calculate_matrix(gower, [row, masked], Y=row)
    np.testing.assert_array_equal(distances, [[0], [0.5]])


def test_max_dist_does_not_format_series_names() -> None:
    data = np.array([[0, 0], [1, 1], [0, np.nan]])
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    left = pd.Series(data[2], name=1, copy=False)
    right = pd.Series(data[2], name="1", copy=False)
    assert gower(left, right) == 0.5
    left.name = right.name = 10**5000
    assert gower(left, right) == 0
    left.name, right.name = np.int64(1), 1
    assert gower(left, right) == 0


def test_max_dist_recognises_a_record_in_a_slice() -> None:
    data = np.array([[0, np.nan], [1, 1], [0, np.nan], [0, 0]])
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    want = calculate_matrix(gower, data)
    for table in (data, np.ma.masked_invalid(data), data.tolist(), pd.DataFrame(data)):
        rows = table[2::-2]
        out = np.empty((4, 2))
        assert calculate_matrix(gower, table, Y=rows, out=out) is out
        np.testing.assert_array_equal(out, want[:, 2::-2])
        row: Any = table.iloc[2] if isinstance(table, pd.DataFrame) else table[2]
        similarity = calculate_matrix(gower, table, Y=row, matrix_type="similarity")
        np.testing.assert_array_equal(similarity, 1 - want[:, [2]])
        if isinstance(table, pd.DataFrame):
            row = table.iloc[2:3]
            assert gower(row, row[:]) == 0
    assert calculate_matrix(gower, data, Y=data[2:].copy())[2, 0] == 0.5

    cfg = Config(feature_types={0: "binary_asymmetric"}, missing_strategy="max_dist")
    binary = np.array([[0], [1]])
    gower = Gower(cfg).fit(binary)
    assert np.isnan(calculate_matrix(gower, binary, Y=binary[:1])[0, 0])


def test_shared_codes_can_have_different_categories() -> None:
    codes = np.array([0, 1, -1], dtype=np.int8)

    def frame(order: str) -> pd.DataFrame:
        col = pd.Categorical.from_codes(codes, categories=pd.Index(list(order)))
        return pd.DataFrame({"letter": col}, copy=False)

    cfg = Config(feature_types={0: "categorical_nominal"}, missing_strategy="max_dist")
    X, Y = frame("ab"), frame("ba")
    gower = Gower(cfg).fit(X)
    assert calculate_matrix(gower, X, Y=Y)[0, 0] == 1


def test_max_dist_matches_only_unambiguous_rows_in_lists() -> None:
    data = np.array([[0, np.nan], [1, 1], [0, 0]])
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    gower = Gower(cfg).fit(data)
    rows: Any = list(data)
    assert calculate_matrix(gower, rows, Y=data[0])[0, 0] == 0
    repeated = rows[:1] * 2
    for X, Y in ((rows[:1], repeated), (repeated, rows[:1])):
        assert np.all(calculate_matrix(gower, X, Y=Y) == 0.5)
    values = np.array([np.nan, 0, 1])
    rows = [values[:2], values[::2]]
    assert calculate_matrix(gower, rows, Y=values[:2])[0, 0] == 0
    rows = [pd.Series(row, dtype="Int64") for row in data]
    assert calculate_matrix(gower, rows, Y=rows[0])[0, 0] == 0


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
        calculate_matrix(gower, df, Y=df.copy(), matrix_type="similarity"),
        [[calculate_similarity(gower, a, b) for b in rows] for a in rows],
    ):
        np.testing.assert_allclose(similarity, want, rtol=0, atol=eps)


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_a_gap_stays_missing_in_x_and_y() -> None:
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


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.int64, object, "M8[D]", "m8[ns]", "U2"],
)
def test_a_masked_cell_is_missing(dtype: Any) -> None:
    """On every path a NumPy mask counts as NaN and hides the value under it."""
    numbers = np.array([[1, 5], [9, 7], [2, 99], [99, 5]])
    values = numbers.astype(dtype)
    scale = {"M8[D]": 86400 * 10**9}.get(dtype, 1)
    X: Any = np.ma.array(values, mask=numbers == 99)
    gap: Any = np.where(numbers == 99, np.nan, numbers)
    gower = Gower(Config(feature_types={0: "numeric", 1: "categorical_nominal"}))
    want = calculate_matrix(gower.fit(gap * scale), gap * scale)

    gower.fit(X)

    codes = np.asarray(gower.transform(X))
    np.testing.assert_allclose(codes[:, 0], gap[:, 0] * scale, rtol=1e-6)
    assert np.isnan(codes[2, 1])
    np.testing.assert_array_equal(calculate_matrix(gower, X), want)
    rows: Any = list(X)
    np.testing.assert_array_equal(calculate_matrix(gower, X, Y=rows), want)
    np.testing.assert_array_equal(calculate_matrix(gower, X, Y=X[2]), want[:, [2]])
    for row in (X[1], values[1]):
        assert gower(row, X[2]) == gower(X[2], row) == want[1, 2]


def test_a_record_may_be_a_list_with_a_masked_cell() -> None:
    first, last = np.array(["2020-01-01", "2020-01-05"], "datetime64[D]")
    kinds = {0: "numeric", 1: "numeric"}
    gower: Any = Gower(Config(feature_types=kinds, data_type=np.float64))
    gower.fit([[1.0, first], [9.0, last]])
    assert gower([np.ma.masked, last], [1.0, first]) == 1
    rows: Any = [[9.0, np.ma.masked], [1.0, first]]
    np.testing.assert_array_equal(calculate_matrix(gower, rows), [[0, 1], [1, 0]])


def test_a_masked_label_in_a_list_is_missing() -> None:
    rows: Any = [["a", 0], ["b", 1], [np.ma.masked, 0]]
    config = Config(feature_types={0: "categorical_nominal", 1: "numeric"})
    gower = Gower(config).fit(rows)
    assert np.isnan(np.asarray(gower.transform(rows))[2, 0])
    assert calculate_matrix(gower, rows)[0, 2] == gower(rows[0], rows[2]) == 0
    assert gower(rows[0], np.asarray(rows[2], dtype=object)) == 0


@pytest.mark.parametrize("strategy", ["ignore", "max_dist", "raise_error"])
@pytest.mark.parametrize("frame", [False, True])
@pytest.mark.parametrize(
    "kind",
    [
        "categorical_nominal",
        "categorical_ordinal",
        "binary_symmetric",
        "binary_asymmetric",
    ],
)
def test_an_embedded_mask_is_not_a_label(kind: str, frame: bool, strategy: Any) -> None:
    labels = [0, 1] if kind == "binary_asymmetric" else ["a", "b"]
    values = np.array(
        [[labels[0], 0], [labels[1], 1], [np.ma.masked, 0], [np.ma.masked, 1]],
        dtype=object,
    )
    values.flags.writeable = False
    rows = pd.DataFrame(values, dtype=object) if frame else values
    config = Config(
        feature_types={0: kind, 1: "numeric"},
        missing_strategy=strategy,
        categorical_ordinal_values_order={0: ["a", "b"]}
        if kind == "categorical_ordinal"
        else None,
    )
    gower = Gower(config).fit(rows)
    assert np.isnan(np.asarray(gower.transform(rows))[2:, 0]).all()
    if strategy == "raise_error":
        with pytest.raises(ValueError, match=r"after encoding at X\[2, 0\]"):
            calculate_matrix(gower, rows)
    else:
        expected = 0.5 if strategy == "max_dist" else 0
        assert (
            calculate_matrix(gower, rows)[0, 2]
            == gower(values[0], values[2])
            == expected
        )
    assert np.asarray(rows)[2, 0] is np.ma.masked


def test_an_embedded_mask_in_a_string_array() -> None:
    dtype = np.dtypes.StringDType(na_object=np.ma.masked)
    rows = np.array([["a"], ["b"], [np.ma.masked]], dtype=dtype)
    config = Config(
        feature_types={0: "categorical_nominal"},
        missing_strategy="max_dist",
    )
    gower = Gower(config).fit(rows)
    assert np.isnan(np.asarray(gower.transform(rows))[2, 0])
    distances = calculate_matrix(gower, [rows[2], rows[0]], Y=rows[2])
    np.testing.assert_array_equal(distances, [[0], [1]])


@pytest.mark.parametrize("record", [[np.ma.masked], (np.ma.masked, np.ma.masked)])
def test_a_fully_masked_record_in_y(record: Any) -> None:
    rows = np.array([[0], [1]]).repeat(len(record), axis=1)
    config = Config(
        feature_types=dict.fromkeys(range(len(record)), "numeric"),
        missing_strategy="max_dist",
    )
    gower = Gower(config).fit(rows)
    np.testing.assert_array_equal(calculate_matrix(gower, rows, Y=record), [[1], [1]])


@pytest.mark.filterwarnings("error::UserWarning")
def test_a_mask_in_a_list_of_codes_keeps_the_other_codes() -> None:
    X: Any = [["a", 0], ["b", 1]]
    config = Config(
        feature_types={0: "categorical_nominal", 1: "numeric"},
        handle_unseen_categorical_nominal="missing",
    )
    gower = Gower(config).fit(X)
    rows = np.asarray(gower.transform(X)).tolist()
    rows[0][1] = np.ma.masked
    assert calculate_matrix(gower, rows)[0, 1] == gower(rows[0], rows[1]) == 1
    np.testing.assert_array_equal(calculate_matrix(gower, X, Y=rows[0]), [[0], [1]])


def test_integers_under_a_mask_are_not_codes() -> None:
    table = np.array([["1", 0], ["2", 1], ["3", 2]], dtype=object)
    kinds = {0: "categorical_nominal", 1: "numeric"}
    gower = Gower(Config(feature_types=kinds)).fit(table)
    X = np.ma.array([[1, 0], [2, 1]], mask=[[False, False], [False, True]])
    with pytest.raises(ValueError, match="unknown categories"):
        calculate_matrix(gower, X)


def test_out_may_not_be_the_data_of_a_masked_array() -> None:
    X = np.ma.masked_equal(np.arange(9.0).reshape(3, 3), 5)
    gower = Gower(Config(feature_types=dict.fromkeys(range(3), "numeric"))).fit(X)
    with pytest.raises(SharedMemoryError):
        calculate_matrix(gower, X, out=X.data)


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
@pytest.mark.parametrize("unit", ["ns", "s", "D"])
def test_dates_and_durations_agree_in_every_unit(kind: str, unit: str) -> None:
    """They count in nanoseconds, like the integers NumPy makes of them."""
    numbers = (np.array([[1, 5], [9, 7], [2, 5], [np.nan, 7]]) + 18262) * 86400
    whole = np.where(np.isnan(numbers), np.iinfo(np.int64).min, numbers)
    seconds = whole.astype(np.int64).astype(f"{kind}[s]")
    X = seconds.astype(f"{kind}[{unit}]")
    config = Config(feature_types={0: "numeric", 1: "numeric"}, data_type=np.float64)
    want = calculate_matrix(Gower(config).fit(numbers), numbers)

    for table in (X, pd.DataFrame(X)):
        gower = Gower(config).fit(table)
        for Y in (seconds, X, pd.DataFrame(X), X.astype(f"{kind}[D]")):
            np.testing.assert_array_equal(calculate_matrix(gower, Y), want)
            np.testing.assert_array_equal(calculate_matrix(gower, table, Y=Y), want)
            np.testing.assert_array_equal(gower.transform(Y), numbers * 1e9)
        beside = calculate_matrix(gower, table, Y=X[1])
        np.testing.assert_array_equal(beside, want[:, [1]])
        exact = X.astype(f"{kind}[ns]")
        rows: Any = [exact[0], *map(list, exact[1:])]
        for integers in (exact.tolist(), rows):
            np.testing.assert_array_equal(calculate_matrix(gower, X, Y=integers), want)
        assert gower(seconds[0], X[1]) == 1
        assert gower(seconds[0], X[3]) == want[0, 3]


@pytest.mark.parametrize(
    "start",
    [
        np.datetime64("12020-01-01", "s"),
        np.datetime64("9999-12-31", "ms"),
        np.timedelta64(10**9, "D").astype("timedelta64[s]"),
        np.timedelta64(1000000040, "D").astype("timedelta64[ms]"),
    ],
)
@pytest.mark.parametrize("policy", ["error", "clip"])
def test_time_units_survive_python_calendar_limits(start: Any, policy: Any) -> None:
    data = start + np.array([[0], [1], [4]], dtype="timedelta64[D]")
    frame = pd.DataFrame(data)
    days = data.astype(f"{data.dtype.kind}8[D]")
    ns = np.array(
        [int(t) * 86400 * 10**9 for t in days.astype(np.int64).flat],
        dtype=float,
    )
    distance = (ns[1] - ns[0]) / (ns[2] - ns[0])
    config = Config(
        feature_types={0: "numeric"},
        data_type=np.float64,
        out_of_range=policy,
    )
    for table in (data, frame):
        gower = Gower(config).fit(table)
        for other in (frame, data, list(data), days):
            np.testing.assert_array_equal(gower.transform(other), ns[:, None])
            assert calculate_matrix(gower, table, Y=other)[0, 1] == distance
        assert gower(data[0], frame.iloc[1]) == distance
        assert calculate_similarity(gower, frame.iloc[0], data[1]) == 1 - distance


@pytest.mark.parametrize(
    ("unit", "ticks", "ns"),
    [
        ("M8[Y]", 3 * 10**16, 94670856 * 10**25),
        ("M8[M]", 36 * 10**16, 94670856 * 10**25),
        ("m8[ms]", 2**53 + 1, (2**53 + 1) * 10**6),
        ("m8[293Y]", 1, 293 * 31556952 * 10**9),
    ],
)
def test_time_conversion_rounds_once(unit: str, ticks: int, ns: int) -> None:
    data = np.array([[0], [ticks]], dtype=unit)
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64)).fit(data)
    np.testing.assert_array_equal(gower.transform(data), [[0.0], [float(ns)]])
    assert gower(data[0], data[0]) == 0


@pytest.mark.parametrize("unit", ["M8[2D]", "m8[2s]", "m8"])
def test_time_labels_match_python_objects(unit: str) -> None:
    data = np.array([[1], [2]], dtype=np.int64).view(unit)
    gower = Gower(Config(feature_types={0: "categorical_nominal"})).fit(data)
    np.testing.assert_array_equal(gower.transform(data), gower.transform(data.tolist()))
    if unit == "M8[2D]":
        data[1] = np.datetime64("12020-01-01")
        gower.fit(data)
        np.testing.assert_array_equal(gower.transform(data), [[0], [1]])
        assert gower(data[0], data[1]) == 1


@pytest.mark.parametrize("unit", ["D", "ns"])
@pytest.mark.parametrize("kind", ["M8", "m8"])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_scaled_time_labels_match_pandas(kind: str, feature: str, unit: str) -> None:
    dates = np.array([-1, 2], dtype=f"{kind}[2{unit}]")
    boxed = np.array([[v] for v in dates], dtype=object)
    frame = pd.DataFrame({0: np.array([-2, 4], dtype=f"{kind}[{unit}]")})
    options: dict[str, Any] = {f"handle_unseen_{feature}": "missing"}
    model = Gower(Config(feature_types={0: feature}, **options))
    for train in (boxed, frame):
        model.fit(train)
        np.testing.assert_array_equal(model.transform(boxed), [[0], [1]])
        np.testing.assert_array_equal(model.transform(frame), [[0], [1]])
        matrix = calculate_matrix(model, boxed, Y=frame)
        np.testing.assert_array_equal(matrix, [[0, 1], [1, 0]])
        assert model(boxed[0], frame.iloc[0]) == 0
        unseen = np.array([[1], ["NaT"]], dtype=f"{kind}[2{unit}]")
        np.testing.assert_array_equal(model.transform(unseen), [[np.nan], [np.nan]])


@pytest.mark.parametrize("unit", ["M", "Y"])
def test_scaled_time_labels_keep_calendar_units(unit: str) -> None:
    scaled = np.array([[1], [2]], dtype=f"m8[2{unit}]")
    plain = np.array([[2], [4]], dtype=f"m8[{unit}]")
    model = Gower(Config(feature_types={0: "categorical_nominal"}))
    np.testing.assert_array_equal(model.fit_transform(scaled), [[2], [4]])
    np.testing.assert_array_equal(model.transform(plain), [[2], [4]])


@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_scaled_time_labels_distinguish_months_from_years(feature: str) -> None:
    months = np.array(1, dtype="m8[2M]")[()]
    years = np.timedelta64(2, "Y")
    mixed = np.array([[months], [years]], dtype=object)
    model = Gower(Config(feature_types={0: feature})).fit(mixed)
    np.testing.assert_array_equal(model.transform(mixed), [[0], [1]])
    assert model(mixed[0], mixed[1]) == 1
    twelve = np.timedelta64(12, "M")
    one = np.timedelta64(1, "Y")
    for pair in ((twelve, one), (one, twelve)):
        same = np.array([[pair[0]], [pair[1]], [np.timedelta64(24, "M")]], object)
        np.testing.assert_array_equal(model.fit_transform(same), [[0], [0], [1]])


@pytest.mark.parametrize("unit", ["M", "Y", "ns", "D"])
@pytest.mark.parametrize(
    "feature",
    ["categorical_nominal", "binary_symmetric", "binary_asymmetric"],
)
def test_scaled_time_label_beside_a_number(unit: str, feature: str) -> None:
    scaled = np.array(1, dtype=f"m8[2{unit}]")[()]
    plain = np.array(2, dtype=f"m8[{unit}]")[()]
    options: dict[str, Any] = {}
    if feature == "binary_asymmetric":
        options["binary_asymmetric_value_order"] = {0: [plain, 2]}
    model = Gower(Config(feature_types={0: feature}, **options))
    data = np.array([[scaled], [2]], dtype=object)
    np.testing.assert_array_equal(model.fit_transform(data), [[0], [2]])
    np.testing.assert_array_equal(model.transform([[plain], [2]]), [[0], [2]])
    assert model(data[0], data[1]) == 1
    assert calculate_matrix(model, data)[0, 1] == 1


def test_scaled_time_labels_keep_binary_order() -> None:
    labels = list(np.array([2, 1], dtype="m8[2ns]"))
    config = Config(
        feature_types={0: "binary_asymmetric"},
        binary_asymmetric_value_order={0: labels},
    )
    frame = pd.DataFrame({0: pd.to_timedelta([2, 4], unit="ns")})
    model = Gower(config).fit(frame)
    np.testing.assert_array_equal(model.transform(frame), [[1], [0]])
    np.testing.assert_array_equal(model.transform([[v] for v in labels]), [[0], [1]])


@pytest.mark.parametrize(
    "months",
    [np.timedelta64(2, "M"), np.array(1, dtype="m8[2M]")[()]],
)
def test_scaled_time_labels_separate_months_and_nanoseconds(months: Any) -> None:
    labels = [months, pd.Timedelta(2, "ns")]
    config = Config(
        feature_types={0: "binary_asymmetric"},
        binary_asymmetric_value_order={0: labels},
    )
    model = Gower(config).fit([[labels[1]]])
    np.testing.assert_array_equal(model.transform([[v] for v in labels]), [[0], [1]])


def test_scaled_time_labels_in_an_unseen_unit() -> None:
    config = Config(
        feature_types={0: "categorical_nominal"},
        handle_unseen_categorical_nominal="missing",
    )
    months = np.array([[1], [2]], dtype="m8[2M]")
    nanos = np.array([[2], [4]], dtype="m8[ns]")
    for train, query in ((months, nanos), (nanos, months)):
        model = Gower(config).fit(train)
        np.testing.assert_array_equal(model.transform(query), [[np.nan], [np.nan]])


@pytest.mark.parametrize("kind", ["M8", "m8"])
@pytest.mark.parametrize("unit", ["2ns", "2000ps", "2ps"])
def test_scaled_time_labels_do_not_overflow_into_nat(kind: str, unit: str) -> None:
    values = np.array([[-(2**62)], [0]], dtype=f"{kind}[{unit}]")
    model = Gower(Config(feature_types={0: "categorical_nominal"}))
    with pytest.raises(ValueError, match=r"int64.*coarser unit"):
        model.fit(values)
    valid = np.array([[-(2**62)], [0]], dtype=f"{kind}[1000ps]")
    np.testing.assert_array_equal(model.fit_transform(valid), [[0], [1]])


@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_unseen_scaled_time_label_outside_int64(feature: str) -> None:
    options: dict[str, Any] = {f"handle_unseen_{feature}": "warning"}
    model = Gower(Config(feature_types={0: feature}, **options))
    model.fit(np.array([[0], [2]], dtype="M8[ns]"))
    query = np.array([[-(2**62)], [1]], dtype="M8[2ns]")
    with pytest.warns(UserWarning, match="Treating as missing"):
        np.testing.assert_array_equal(model.transform(query), [[np.nan], [1]])
    model.fit(np.array([[0], [2]], dtype=object))
    with pytest.warns(UserWarning, match="Treating as missing"):
        np.testing.assert_array_equal(model.transform(query[:1]), [[np.nan]])


def test_scaled_time_labels_beside_an_unhashable_cell() -> None:
    config = Config(
        feature_types={0: "categorical_nominal"},
        handle_unseen_categorical_nominal="missing",
    )
    a, b = np.array([0, 4], dtype="m8[2ps]")
    model = Gower(config).fit([[a], [b]])
    np.testing.assert_array_equal(
        model.transform([[a], [b], [[2]]]),
        [[0], [4], [np.nan]],
    )


@pytest.mark.parametrize(
    "feature",
    ["categorical_nominal", "binary_symmetric", "binary_asymmetric"],
)
@pytest.mark.parametrize("policy", ["error", "warning", "missing"])
def test_durations_are_unseen_after_numeric_labels(feature: str, policy: str) -> None:
    options: dict[str, Any] = {f"handle_unseen_{feature}": policy}
    if feature == "binary_asymmetric":
        options["binary_asymmetric_value_order"] = {0: [2, 4]}
    model = Gower(Config(feature_types={0: feature}, **options)).fit([[2], [4]])
    scaled = np.array(2, dtype="m8[2M]")[()]
    months = np.array([[scaled], [np.timedelta64(4, "M")]], object)
    nanos = np.array([[2], [4]], dtype="m8[ns]")
    for query in (
        months,
        nanos,
        pd.DataFrame(nanos),
        pd.DataFrame(nanos).astype(object),
    ):
        if policy == "error":
            with pytest.raises(ValueError, match="column 0"):
                model.transform(query)
        elif policy == "warning":
            with pytest.warns(UserWarning, match="Treating as missing") as caught:
                np.testing.assert_array_equal(
                    model.transform(query),
                    [[np.nan], [np.nan]],
                )
            assert len(caught) == 1
        else:
            np.testing.assert_array_equal(model.transform(query), [[np.nan], [np.nan]])
    np.testing.assert_array_equal(model.transform([[2], [4]]), [[2], [4]])


@pytest.mark.parametrize(
    "feature",
    ["categorical_nominal", "binary_symmetric", "binary_asymmetric"],
)
def test_durations_do_not_match_numeric_ids_in_distances(feature: str) -> None:
    options: dict[str, Any] = {f"handle_unseen_{feature}": "missing"}
    if feature == "binary_asymmetric":
        options["binary_asymmetric_value_order"] = {0: [2, 4]}
    model = Gower(Config(feature_types={0: feature, 1: "numeric"}, **options))
    model.fit([[2, 0], [4, 1]])
    scaled = np.array(2, dtype="m8[2M]")[()]
    data = np.array([[scaled, 0], [np.timedelta64(4, "M"), 0]], object)
    assert model(data[0], data[1]) == 0
    np.testing.assert_array_equal(calculate_matrix(model, data), 0)
    assert model([2, 0], [4, 0]) == 0.5


@pytest.mark.parametrize("kind", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize(
    "feature",
    ["categorical_nominal", "binary_symmetric", "binary_asymmetric"],
)
def test_exact_time_order_across_units(kind: Any, feature: str) -> None:
    ticks = 86_400 * 10**12
    day, later = kind(1, "D"), kind(ticks + 1, "ps")
    data = np.array([[later], [day], [kind(ticks, "ps")]], object)
    options: dict[str, Any] = {}
    if feature == "binary_asymmetric":
        options["binary_asymmetric_value_order"] = {0: [later, day]}
    model = Gower(Config(feature_types={0: feature}, **options))
    for train in (data, data[::-1]):
        model.fit(train)
        want = [[0], [1], [1]] if options else [[1], [0], [0]]
        np.testing.assert_array_equal(model.transform(data), want)
        assert model(data[0], data[1]) == 1
        assert model(data[1], data[2]) == 0
        np.testing.assert_array_equal(calculate_matrix(model, data)[0, 1:], [1, 1])
    if options:
        for row in (data[:1], data[1:2]):
            model.fit(row)
            np.testing.assert_array_equal(model.transform(data), want)


@pytest.mark.parametrize("kind", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_exact_time_order_does_not_wrap(kind: Any, feature: str) -> None:
    model = Gower(Config(feature_types={0: feature}))
    for late in (kind(1, "2D"), kind(10_000_000, "s"), kind(1, "ns")):
        data = np.array([[late], [kind(1, "ps")]], object)
        np.testing.assert_array_equal(model.fit_transform(data), [[1], [0]])
        assert calculate_matrix(model, data.tolist())[0, 1] == 1


def test_exact_time_order_with_long_durations() -> None:
    span = timedelta.max
    short = np.timedelta64(2, "ps")
    config = Config(
        feature_types={0: "binary_symmetric"},
        binary_symmetric_value_order={0: [span, short]},
        handle_unseen_binary_symmetric="missing",
    )
    model = Gower(config).fit([[short], [span]])
    query = np.array(
        [[span], [short], [timedelta.min], [np.datetime64(2, "ps")]],
        object,
    )
    np.testing.assert_array_equal(
        model.transform(query),
        [[0], [1], [np.nan], [np.nan]],
    )


@pytest.mark.parametrize("kind", [np.datetime64, np.timedelta64])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_exact_time_order_accepts_integer_nanoseconds(kind: Any, feature: str) -> None:
    options: dict[str, Any] = {f"handle_unseen_{feature}": "missing"}
    model = Gower(Config(feature_types={0: feature}, **options))
    for ticks in (1, 2 * 10**9):
        label = kind(ticks, "ns")
        fine = kind(3, "ps")
        model.fit([[label], [fine]])
        for count in (1, 3):
            query = np.full((count, 1), ticks, dtype=np.int64)
            np.testing.assert_array_equal(model.transform(query), 1)
            np.testing.assert_array_equal(calculate_matrix(model, query, Y=[[fine]]), 1)
        assert model([ticks], [label]) == 0
        np.testing.assert_array_equal(model.transform([[0]]), [[np.nan]])
        assert model([0.0], [label]) == 1


def test_exact_time_order_keeps_time_zones_separate() -> None:
    config = Config(
        feature_types={0: "categorical_nominal"},
        handle_unseen_categorical_nominal="missing",
    )
    day = pd.Timestamp("1970-01-02")
    model = Gower(config).fit([[day], [np.datetime64(2, "ps")]])
    np.testing.assert_array_equal(
        model.transform([[day.value], [day.tz_localize("UTC")]]),
        [[1], [np.nan]],
    )
    labels = [day.tz_localize("UTC"), np.datetime64(2, "ps")]
    config = Config(
        feature_types={0: "binary_symmetric"},
        binary_symmetric_value_order={0: labels},
    )
    np.testing.assert_array_equal(
        Gower(config).fit_transform([[v] for v in labels]),
        [[0], [1]],
    )


@pytest.mark.parametrize("unit", ["ps", "fs", "as"])
def test_duration_ticks_require_a_binary_order(unit: str) -> None:
    data = np.array([[0], [1]], dtype=f"m8[{unit}]")
    model = Gower(Config(feature_types={0: "binary_asymmetric"}))
    with pytest.raises(ValueError, match="binary_asymmetric_value_order"):
        model.fit(data)


@pytest.mark.parametrize("kind", ["m8", "M8"])
def test_exact_time_order_uses_the_declared_unit(kind: str) -> None:
    declared = np.array([1000, 1001], dtype=f"{kind}[ps]")
    first = np.array(1, dtype=f"{kind}[ns]")[()]
    data = np.array([[first], [declared[1]]], object)
    config = Config(
        feature_types={0: "binary_asymmetric"},
        binary_asymmetric_value_order={0: list(declared)},
    )
    model = Gower(config).fit(data)
    expected = [[1000], [1001]] if kind == "m8" else [[0], [1]]
    np.testing.assert_array_equal(model.transform(data), expected)
    assert model(data[0], data[1]) == 1


@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_exact_time_order_distinguishes_nanoseconds_from_codes(feature: str) -> None:
    data = np.array([[1], [1000]], dtype="m8[ps]")
    model = Gower(Config(feature_types={0: feature}, data_type=np.float64)).fit(data)
    codes = np.asarray(model.transform(data))
    np.testing.assert_array_equal(codes, [[1], [1000]])
    for query in (np.array([[1]]), pd.DataFrame([[1]])):
        np.testing.assert_array_equal(model.transform(query), [[1000]])
        np.testing.assert_array_equal(calculate_matrix(model, query, Y=data), [[1, 0]])
    assert model([1], data[1]) == 0
    assert model(codes[0], data[1]) == 1


@pytest.mark.filterwarnings("ignore:.*generic:DeprecationWarning")
def test_durations_are_unseen_without_a_unit() -> None:
    data = np.array([[2], [4]], dtype="m8")
    config = Config(
        feature_types={0: "categorical_nominal"},
        handle_unseen_categorical_nominal="missing",
    )
    model = Gower(config).fit([[2], [4]])
    np.testing.assert_array_equal(model.transform(data), [[np.nan], [np.nan]])
    for row in (list(data[0]), data[0], list(data[0])):
        assert np.isnan(model(row, [2]))
    np.testing.assert_array_equal(model.fit_transform(data), [[0], [1]])
    numeric = Gower(Config(feature_types={0: "numeric"}))
    np.testing.assert_array_equal(numeric.fit_transform(data), [[2], [4]])


@pytest.mark.parametrize("kind", ["M8", "m8"])
def test_cached_times_keep_their_unit(kind: str) -> None:
    days = np.array([[0], [2**62]], dtype=f"{kind}[D]")
    five_days = np.array([2**62], dtype=f"{kind}[5D]")
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64))
    gower.fit([[0.0], [float(2**62 * 5 * 86400 * 10**9)]])
    assert gower(days[1], days[0]) == 0.2
    assert gower(five_days, days[0]) == 1


@pytest.mark.parametrize("wrap", [np.asarray, pd.DataFrame, lambda Z: [*map(list, Z)]])
def test_each_duration_counts_in_its_own_unit(wrap: Any) -> None:
    """Beside the same durations as a number of hours."""
    stays: list[Any] = [(48, "h"), (144, "15m"), (1, "D"), (120, "h"), (0, "3M")]
    cells: Any = np.empty((6, 2), dtype=object)
    cells[:, 0] = [*(np.timedelta64(n, unit) for n, unit in stays), np.ma.masked]
    cells[:, 1] = [48, 36, 24, 120, 0, 48]
    table = wrap(cells)
    config = Config(feature_types={0: "numeric", 1: "numeric"}, data_type=np.float64)
    gower = Gower(config).fit(table)
    want = [[0, 0.1, 0.2, 0.6, 0.4, 0]]
    np.testing.assert_allclose(calculate_matrix(gower, table)[:1], want, atol=1e-15)
    codes = gower.transform(table[:2])
    np.testing.assert_array_equal(codes, [[172800e9, 48], [129600e9, 36]])


def test_a_date_beyond_nanoseconds_beside_one_in_nanoseconds() -> None:
    far = np.array(["2020-01-01", "2300-01-01"], "datetime64[s]")
    X = pd.DataFrame({"a": far, "b": far[[0, 0]].astype("datetime64[ns]")})
    kinds = {"a": "numeric", "b": "categorical_nominal"}
    gower = Gower(Config(feature_types=kinds)).fit(X)
    np.testing.assert_array_equal(calculate_matrix(gower, X), [[0, 0.5], [0.5, 0]])
    first, second = cast("Any", (X.iloc[[0]], X.iloc[[1]]))
    assert gower(first, second) == 0.5


@pytest.mark.parametrize("wrap", [np.asarray, pd.DataFrame, lambda Z: [*map(list, Z)]])
def test_complex_numbers_are_refused(wrap: Any) -> None:
    X = np.array([[1.0], [3.0]])
    config = Config(feature_types={0: "numeric"})
    gower = Gower(config).fit(X)
    Z = wrap(X + 1j)
    for call in (Gower(config).fit, gower.transform):
        with pytest.raises(TypeError, match="complex"):
            call(Z)
    with pytest.raises(TypeError, match="complex"):
        calculate_matrix(gower, Z)
    with pytest.raises(TypeError, match="complex"):
        gower(X[0], X[1] + 1j)


def test_a_complex_number_among_numeric_strings_is_refused() -> None:
    X = np.array([["1"], [np.complex64(2 + 1j)]], dtype=object)
    with pytest.raises(TypeError, match="complex"):
        Gower(Config(feature_types={0: "numeric"})).fit(X)


def test_a_complex_nan_is_missing_even_if_its_real_part_is_finite() -> None:
    X = np.array([1, 4, np.complex64(complex(1, np.nan))], dtype=object)
    np.testing.assert_array_equal(as_floats(X), [1, 4, np.nan])


@pytest.mark.parametrize("kind", ["M8", "m8"])
@pytest.mark.parametrize(
    ("unit", "step"),
    [("ps", 1e-3), ("fs", 1e-6), ("as", 1e-9), ("2ns", 2), ("3ps", 0.003)],
)
def test_time_units_survive_an_object_cast(kind: str, unit: str, step: float) -> None:
    X = np.array([[-1], [0], [1]], dtype=f"{kind}[{unit}]")
    ns = np.array([[-step], [0], [step]])
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64)).fit(X)
    np.testing.assert_array_equal(gower.transform(X), ns)
    np.testing.assert_array_equal(calculate_matrix(gower, X, Y=ns).diagonal(), 0)
    assert gower(X[2], list(X[2])) == 0


@pytest.mark.parametrize("kind", ["M8", "m8"])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_equal_labels_in_nanoseconds_and_picoseconds(kind: str, feature: str) -> None:
    X = np.array([[5], [7]], dtype=f"{kind}[ns]")
    Y = X.astype(f"{kind}[ps]")
    options: dict[str, Any] = {f"handle_unseen_{feature}": "missing"}
    config = Config(feature_types={0: feature}, **options)
    gower = Gower(config).fit(X)
    np.testing.assert_array_equal(gower.transform(Y), gower.transform(X))
    nearby = np.array([[5000], [5001]], dtype=f"{kind}[ps]")
    np.testing.assert_array_equal(gower.transform(nearby), [[0], [np.nan]])
    both = np.array([[X[0, 0]], [Y[0, 0]], [X[1, 0]]], dtype=object)
    np.testing.assert_array_equal(gower.fit_transform(both), [[0], [0], [1]])
    assert gower(X[0], Y[0]) == 0
    assert calculate_matrix(gower.fit(nearby), nearby)[0, 1] == 1
    assert gower(nearby[0], pd.DataFrame(X).iloc[0]) == 0


def test_whole_nanoseconds_round_once_even_in_picoseconds() -> None:
    X = np.array([[0], [2**53 + 2**29 + 1]], dtype="m8[ns]")
    Y = X.astype("m8[ps]")
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float32)).fit(X)
    np.testing.assert_array_equal(gower.transform(Y), gower.transform(X))
    ticks = np.array([3_074_457_345_618_258_872], dtype="m8[3ps]")
    assert as_floats(ticks, np.float32)[0] == np.float32(9_223_372_036_854_776)


def test_a_duration_has_one_value_for_every_partner() -> None:
    gower: Any = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64))
    gower.fit(np.array([[0], [2000]]))
    a, b, c = [np.timedelta64(1000, "ps")], [0], [np.timedelta64(0, "ps")]
    for row in (a, np.asarray(a)):
        assert gower(row, c) == gower(row, b) == gower(row, c) == 0.0005
        assert gower(row, [1000]) == 0.4995


def test_a_year_and_twelve_months_are_the_same_duration() -> None:
    years = np.array([[0], [1], [2]], dtype="m8[Y]")
    months = years.astype("m8[M]")
    gower = Gower(Config(feature_types={0: "numeric"})).fit(years)
    np.testing.assert_array_equal(
        gower.transform(years),
        years.astype("m8[ns]").astype(np.float32),
    )
    np.testing.assert_array_equal(
        calculate_matrix(gower, years, Y=months).diagonal(),
        0,
    )
    assert gower(years[1], list(months[1])) == 0


def test_python_dates_are_numbers_and_do_not_mix_with_others() -> None:
    config = Config(feature_types={0: "numeric"}, data_type=np.float64)
    X = np.array([[date(2020, 1, 1)], [None], [date(2020, 1, 5)]], dtype=object)
    codes = Gower(config).fit_transform(X)
    np.testing.assert_array_equal(codes[[0, 2]], [[1577836800e9], [1578182400e9]])
    # a date beside it does not cut its hours
    X[1, 0] = pd.Timestamp("2020-01-01 18:00").to_pydatetime()
    np.testing.assert_array_equal(Gower(config).fit_transform(X)[1], [1577901600e9])
    for other in (timedelta(1), 18262.0, "18262"):
        X[1, 0] = other
        with pytest.raises(TypeError, match="mixes dates or durations"):
            Gower(config).fit(X)


def test_an_instant_is_one_number_in_every_unit() -> None:
    """A float64 does not hold every nanosecond since 1970."""
    rng = np.random.default_rng(0)
    moments = rng.integers(1_500_000_000_000, 1_600_000_000_000, (50, 1))
    X = moments.astype("datetime64[ms]")
    X[0] = "9999-12-31T23:59:59.999"  # a usual date for "no end"
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64)).fit(X)
    zoned = pd.DataFrame({0: pd.to_datetime(X[:, 0], utc=True)})
    for Y in (X[1:].astype("datetime64[ns]"), pd.DataFrame(X), zoned):
        np.testing.assert_array_equal(gower.transform(Y), gower.transform(X)[-len(Y) :])


def test_a_table_of_objects_may_have_a_constant_number() -> None:
    X = np.array([[5, "a"], [5, "b"]], dtype=object)
    gower = Gower(Config(feature_types={0: "numeric", 1: "categorical_nominal"}))
    with pytest.warns(UserWarning, match="constant"):
        codes = gower.fit_transform(X)
    np.testing.assert_array_equal(codes, [[0, 0], [0, 1]])


def test_a_date_among_many_numbers_is_refused() -> None:
    """Blocks of rows would each hold one kind of value."""
    X = np.arange(1025.0).reshape(-1, 1).astype(object)
    gower = Gower(Config(feature_types={0: "numeric"}, out_of_range="clip")).fit(X)
    X[1024] = pd.Timestamp("1970-01-05")
    with pytest.raises(TypeError, match="mixes dates"):
        gower.transform(X)
