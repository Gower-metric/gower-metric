# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for unique transform branches — NaN passthrough, degenerate columns, dtype variants."""

import itertools
import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from typing import Any, ClassVar, Literal, assert_type

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric._typing import FloatArray
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.to_array import as_array
from tests.conftest import NUMPY_NUMERIC_TYPES

BINARY_TYPES = ["binary_asymmetric", "binary_symmetric"]
CATEGORICAL_TYPES = ["categorical_nominal", "categorical_ordinal"]


def _binary_config(
    binary_type: str,
    feature_types: dict[int | str, str],
    **extra: Any,
) -> Config:
    """Build a Config for a binary + numeric column pair."""
    kw: dict[str, Any] = {
        "feature_types": feature_types,
        f"handle_unseen_{binary_type}": "missing",
        "out_of_range": "clip",
    }
    kw.update(extra)
    return Config(**kw)


def _categorical_config(cat_type: str, **extra: Any) -> Config:
    """Build a Config for a single categorical + numeric column."""
    kw: dict[str, Any] = {
        "feature_types": {0: cat_type, 1: "numeric"},
        f"handle_unseen_{cat_type}": "warning",
        "out_of_range": "clip",
    }
    if cat_type == "categorical_ordinal":
        kw["categorical_ordinal_values_order"] = extra.pop(
            "values_order",
            {0: ["low", "medium", "high"]},
        )
    kw.update(extra)
    return Config(**kw)


def _categorical_config_pandas(cat_type: str) -> Config:
    """Build a Config for a pandas categorical + numeric column pair."""
    kw: dict[str, Any] = {
        "feature_types": {"cat": cat_type, "val": "numeric"},
        f"handle_unseen_{cat_type}": "warning",
        "out_of_range": "clip",
    }
    if cat_type == "categorical_ordinal":
        kw["categorical_ordinal_values_order"] = {"cat": ["low", "medium", "high"]}
    return Config(**kw)


class TestBinaryNaNPassthrough:
    """NaN values in binary columns pass through as NaN."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def test_nan_passthrough_numpy(self) -> None:
        train = np.array([[0, 1.0], [1, 2.0]], dtype=object)
        test = np.array([[np.nan, 3.0]], dtype=object)
        cfg = _binary_config(self.binary_type, {0: self.binary_type, 1: "numeric"})
        result = Gower(cfg).fit(train).transform(test)
        assert np.isnan(float(result[0][0]))

    def test_nan_passthrough_pandas(self) -> None:
        train = pd.DataFrame({"flag": [0, 1], "val": [1.0, 2.0]})
        test = pd.DataFrame({"flag": [np.nan], "val": [3.0]})
        cfg = _binary_config(
            self.binary_type,
            {"flag": self.binary_type, "val": "numeric"},
        )
        result = Gower(cfg).fit(train).transform(test)
        assert isinstance(result, pd.DataFrame)
        assert np.isnan(result.to_numpy()[0, 0])


class TestDegenerateBinaryColumn:
    """Binary column with all NaN values should still fit."""

    @pytest.fixture(autouse=True, params=BINARY_TYPES)
    def setup_binary_type(self, request: pytest.FixtureRequest) -> None:
        self.binary_type: str = request.param

    def test_all_nan_fit_numpy(self) -> None:
        train = np.array([[np.nan, 1.0], [np.nan, 2.0]], dtype=object)
        cfg = _binary_config(self.binary_type, {0: self.binary_type, 1: "numeric"})
        with pytest.warns(UserWarning, match="no observed value in the fitted data"):
            result = Gower(cfg).fit(train).transform(train)
        assert result.shape == (2, 2)

    def test_all_nan_fit_pandas(self) -> None:
        train = pd.DataFrame({"flag": [np.nan, np.nan], "val": [1.0, 2.0]})
        cfg = _binary_config(
            self.binary_type,
            {"flag": self.binary_type, "val": "numeric"},
        )
        with pytest.warns(UserWarning, match="no observed value in the fitted data"):
            result = Gower(cfg).fit(train).transform(train)
        assert result.shape == (2, 2)

    def test_all_nan_with_close_labels(self) -> None:
        """Labels that float32 merges do not matter in a column nobody reads."""
        train = pd.DataFrame({"flag": [np.nan, np.nan], "val": [1.0, 2.0]})
        cfg = _binary_config(
            self.binary_type,
            {"flag": self.binary_type, "val": "numeric"},
            **{f"{self.binary_type}_value_order": {"flag": [2**24, 2**24 + 1]}},
        )
        with pytest.warns(UserWarning, match="no observed value in the fitted data"):
            assert Gower(cfg).fit(train).excluded_features == [0]


class TestColumnWithNoObservedValue:
    """A column of only missing values is excluded, and the warning says why."""

    KINDS: ClassVar[list[str]] = [
        *BINARY_TYPES,
        *CATEGORICAL_TYPES,
        "numeric",
        "ratio_scale_interval",
    ]

    @staticmethod
    def _config(kind: str, **extra: Any) -> Config:
        if kind == "categorical_ordinal":
            extra["categorical_ordinal_values_order"] = {"e": ["lo", "hi"]}
        return Config(feature_types={"x": "numeric", "e": kind}, **extra)

    @pytest.mark.parametrize("kind", KINDS)
    def test_is_excluded_as_empty_not_constant(self, kind: str) -> None:
        train = pd.DataFrame(
            {"x": [0.0, 1.0, 3.0], "e": pd.Series([np.nan] * 3, dtype=object)},
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            gower = Gower(self._config(kind)).fit(train)
        messages = [str(w.message) for w in caught]
        assert gower.excluded_features == [1]
        assert any("no observed value" in m and "'e'" in m for m in messages)
        assert not any("constant" in m for m in messages)

    @pytest.mark.parametrize("kind", KINDS)
    def test_counts_for_nothing_under_max_dist(self, kind: str) -> None:
        alone = pd.DataFrame({"x": [0.0, 1.0, 3.0]})
        train = alone.assign(e=pd.Series([np.nan] * 3, dtype=object))
        with pytest.warns(UserWarning, match="no observed value"):
            gower = Gower(self._config(kind, missing_strategy="max_dist")).fit(train)
        without = Gower(
            Config(feature_types={"x": "numeric"}, missing_strategy="max_dist"),
        ).fit(alone)
        np.testing.assert_array_equal(
            calculate_matrix(gower, train),
            calculate_matrix(without, alone),
        )

    def test_alone_it_leaves_nothing_to_compare(self) -> None:
        train = pd.DataFrame({"e": pd.Series([np.nan] * 3, dtype=object)})
        cfg = Config(feature_types={"e": "categorical_nominal"})
        with pytest.raises(ValueError, match="no observed value"):
            Gower(cfg).fit(train)


class TestExcludedColumnIsNotRead:
    """A column excluded at fit is never read, so results are those without it."""

    EMPTY: ClassVar[list[Any]] = [np.nan] * 4
    WORDS: ClassVar[list[Any]] = ["zz", np.nan, "hi", "lo"]
    NUMBERS: ClassVar[list[Any]] = [99.0, np.nan, -5.0, "text"]
    # kind, the column at fit, later values that no check of it would accept
    CASES: ClassVar[dict[str, tuple[str, list[Any], list[Any]]]] = {
        "empty nominal": ("categorical_nominal", EMPTY, ["zz", np.nan, 3, "u"]),
        "empty ordinal": ("categorical_ordinal", EMPTY, WORDS),
        "constant ordinal": ("categorical_ordinal", ["lo"] * 4, WORDS),
        "empty symmetric": ("binary_symmetric", EMPTY, [7, np.nan, 0, 1]),
        "empty asymmetric": ("binary_asymmetric", EMPTY, [7, np.nan, 0, 1]),
        "empty numeric": ("numeric", EMPTY, NUMBERS),
        "constant numeric": ("numeric", [2.0] * 4, NUMBERS),
        "empty ratio": ("ratio_scale_interval", EMPTY, NUMBERS),
        "constant ratio": ("ratio_scale_interval", [2.0] * 4, NUMBERS),
    }

    @staticmethod
    def _results(model: Gower, table: pd.DataFrame, codes: Any) -> list[Any]:
        rows = [table.iloc[i] for i in range(len(table))]
        native = codes.astype(model.data_type)
        return [
            calculate_matrix(model, table),
            calculate_matrix(model, table, Y=table.iloc[::-1]),
            calculate_matrix(model, codes),
            calculate_matrix(model, codes, Y=codes[::-1]),
            [model(a, b) for a in rows for b in rows],
            [model(a, b) for a in native for b in native],
        ]

    def _assert_same(self, case: str, dtype: type[np.floating], **extra: Any) -> None:
        kind, fitted, later = self.CASES[case]
        order = {"e": ["lo", "hi"]} if kind == "categorical_ordinal" else None
        train = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0, 4.0],
                "e": pd.Series(fitted, dtype=object),
                "c": ["u", "v", "u", "w"],
            },
        )
        new = pd.DataFrame(
            {
                "x": [0.5, 3.0, 1.0, 2.0],
                "e": pd.Series(later, dtype=object),
                "c": ["u", "w", "v", "u"],
            },
        )
        types = {"x": "numeric", "e": kind, "c": "categorical_nominal"}
        cfg = Config(
            feature_types=types,
            data_type=dtype,
            categorical_ordinal_values_order=order,
            **extra,
        )
        with pytest.warns(UserWarning, match="Excluded"):
            gower = Gower(cfg).fit(train)
        del types["e"]
        without = Gower(Config(feature_types=types, data_type=dtype, **extra))
        alone = new.drop(columns="e")
        without.fit(train.drop(columns="e"))
        encoded_alone = np.asarray(without.transform(alone), dtype=np.float64)
        encoded = np.insert(encoded_alone, 1, [7, np.nan, 0.1, -5], axis=1)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = self._results(gower, new, encoded)
            want = self._results(without, alone, encoded_alone)
            transformed = np.asarray(gower.transform(new))
        for one, other in zip(got, want, strict=True):
            np.testing.assert_array_equal(one, other)
        np.testing.assert_array_equal(transformed[:, [0, 2]], without.transform(alone))
        assert (transformed[:, 1] == 0).all()  # finite, so scikit-learn accepts it

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("unseen", ["error", "warning", "missing"])
    @pytest.mark.parametrize("strategy", ["ignore", "max_dist", "raise_error"])
    @pytest.mark.parametrize("case", CASES)
    def test_gives_the_results_without_it(
        self,
        case: str,
        strategy: str,
        unseen: str,
        dtype: type[np.floating],
    ) -> None:
        kinds = [*BINARY_TYPES, *CATEGORICAL_TYPES]
        handle = {f"handle_unseen_{kind}": unseen for kind in kinds}
        self._assert_same(case, dtype, missing_strategy=strategy, **handle)

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("case", CASES)
    def test_does_not_count_in_the_conditional_threshold(
        self,
        case: str,
        dtype: type[np.floating],
    ) -> None:
        self._assert_same(case, dtype, conditional_distances=True)


class TestCategoricalNaNTransform:
    """NaN in categorical columns produces NaN output."""

    @pytest.fixture(autouse=True, params=CATEGORICAL_TYPES)
    def setup_cat_type(self, request: pytest.FixtureRequest) -> None:
        self.cat_type: str = request.param

    def _train_data(self) -> npt.NDArray[np.generic]:
        if self.cat_type == "categorical_ordinal":
            return np.array([["low", 1.0], ["high", 2.0]], dtype=object)
        return np.array([["A", 1.0], ["B", 2.0]], dtype=object)

    def test_nan_transform_produces_nan(self) -> None:
        test = np.array([[np.nan, 3.0]], dtype=object)
        cfg = _categorical_config(self.cat_type)
        result = Gower(cfg).fit(self._train_data()).transform(test)
        assert np.isnan(float(result[0][0]))

    def test_no_unseen_warning_not_triggered(self) -> None:
        """Warning strategy configured but all values seen — no warning fired."""
        train = self._train_data()
        extra = (
            {"values_order": {0: ["low", "high"]}}
            if self.cat_type == "categorical_ordinal"
            else {}
        )
        cfg = _categorical_config(self.cat_type, **extra)
        result = Gower(cfg).fit(train).transform(train)
        assert not np.isnan(float(result[0][0]))

    def test_nan_transform_pandas(self) -> None:
        train = (
            pd.DataFrame({"cat": ["low", "high"], "val": [1.0, 2.0]})
            if self.cat_type == "categorical_ordinal"
            else pd.DataFrame({"cat": ["A", "B"], "val": [1.0, 2.0]})
        )
        test = pd.DataFrame({"cat": [np.nan], "val": [3.0]})
        cfg = _categorical_config_pandas(self.cat_type)
        result = Gower(cfg).fit(train).transform(test)
        assert isinstance(result, pd.DataFrame)
        assert np.isnan(result.to_numpy()[0, 0])


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
@pytest.mark.parametrize("feature", ["categorical_nominal", "binary_symmetric"])
def test_zero_in_nanoseconds_keeps_its_label_kind(kind: str, feature: str) -> None:
    data = np.array([[0], [10**9]], dtype=f"{kind}[ns]")
    other = "timedelta64" if kind == "datetime64" else "datetime64"
    options: dict[str, Any] = {f"handle_unseen_{feature}": "missing"}
    gower = Gower(Config(feature_types={0: feature}, **options)).fit(data)

    np.testing.assert_array_equal(gower.transform(pd.DataFrame(data)), [[0], [1]])
    numbers = data.astype(np.int64)
    objects = np.array([list(r) for r in numbers], dtype=object)
    for table in (numbers, pd.DataFrame(numbers), objects):
        np.testing.assert_array_equal(gower.transform(table), [[np.nan], [1]])
    nullable = pd.DataFrame({0: pd.Series([10**9, None], dtype="Int64")})
    assert calculate_matrix(gower, data, Y=nullable)[0, 0] == 1
    assert gower(data[0], data[1]) == 1
    assert np.isnan(gower(np.zeros(1, dtype=f"{other}[ns]"), data[1]))
    codes: Any = gower.transform(pd.DataFrame(data))
    for dtype in ("float64", "Float32", "Float64", "Int64"):
        copied = codes.astype(dtype)
        assert calculate_matrix(gower, data, Y=copied)[0, 1] == 1
        assert gower(data[0], copied.iloc[1]) == 1


@pytest.mark.parametrize("kind", ["datetime64[ns]", "timedelta64[ns]"])
def test_nanoseconds_round_directly_to_float32(kind: str) -> None:
    """The two integers lie just inside the midpoints around one float32."""
    middle = 2**53 + 2**30
    data = np.array([[0], [middle - 2**29 + 1], [middle + 2**29 - 1]], dtype=kind)
    gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float32)).fit(data)

    tables: list[Any] = [data, pd.DataFrame(data), list(data)]
    for table in tables:
        np.testing.assert_array_equal(gower.transform(table), [[0], [middle], [middle]])


@pytest.mark.parametrize("kind", ["datetime64", "timedelta64"])
def test_a_change_of_time_unit_keeps_the_same_float32(kind: str) -> None:
    data = np.array([[0], [72057856030933]], dtype=f"{kind}[us]")
    micros = pd.DataFrame(data)
    nanos = pd.DataFrame(data.astype(f"{kind}[ns]"))
    cfg = Config(
        feature_types={0: "numeric"},
        data_type=np.float32,
        out_of_range="error",
    )
    gower = Gower(cfg).fit(micros)
    np.testing.assert_array_equal(gower.transform(micros), gower.transform(nanos))
    assert calculate_matrix(gower, micros, Y=nanos)[1, 1] == 0


def test_transform_keeps_float32_values_beside_text() -> None:
    numbers = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    rows: Any = list(zip(numbers, "aba", strict=True))
    types = {0: "numeric", 1: "categorical_nominal"}
    model = Gower(Config(feature_types=types, data_type=np.float64)).fit(rows)
    np.testing.assert_array_equal(np.asarray(model.transform(rows))[:, 0], numbers)


@pytest.mark.parametrize("text", ["x", b"x"])
def test_a_long_label_does_not_pad_every_cell(text: str | bytes) -> None:
    rows = [(0.0, np.nan), (1.0, text * 1024)]
    values = as_array(rows)
    assert values.dtype == object
    assert values[1, 1] is rows[1][1]


def test_memoryview_rows_keep_their_numeric_dtype() -> None:
    data = np.arange(9, dtype=np.float16).reshape(3, 3)
    rows = [row.data for row in data]
    np.testing.assert_array_equal(as_array(rows), data, strict=True)


def test_threads_can_read_the_same_memoryview() -> None:
    data = np.arange(6, dtype=np.float32)[::-2, None]
    gower = Gower(Config(feature_types={0: "numeric"})).fit(data)
    expected = calculate_matrix(gower, data)
    start = Barrier(4)

    def read() -> None:
        start.wait(timeout=10)
        for _ in range(100):
            assert np.shares_memory(as_array(view), data)
            assert np.array_equal(calculate_matrix(gower, view), expected)

    with data.data.toreadonly() as view, ThreadPoolExecutor(4) as pool:
        futures = [pool.submit(read) for _ in range(4)]
        for future in futures:
            future.result()
        assert view.shape == data.shape

    with pytest.raises(ValueError, match="released memoryview"):
        gower.transform(view)


def test_numeric_memoryview_tables() -> None:
    data = np.arange(2).reshape(-1, 1)
    values = np.array([0.25, 1.0]).data.cast("B").cast("d", (2, 1))
    gower = Gower(Config(feature_types={0: "numeric"})).fit(data.data)
    encoded = assert_type(gower.transform(values), FloatArray)
    np.testing.assert_array_equal(encoded, [[0.25], [1]])
    np.testing.assert_array_equal(
        calculate_matrix(gower, values, Y=data[1:].data),
        [[0.75], [0]],
    )
    flags = memoryview(bytes([0, 1])).cast("?", (2, 1))
    np.testing.assert_array_equal(gower.fit_transform(flags), data)


class TestTransformDtypeVariants:
    """Transform output dtype matches configured data_type."""

    @pytest.fixture(autouse=True, params=[np.float32, np.float64])
    def setup_dtype(self, request: pytest.FixtureRequest) -> None:
        self.dtype = request.param

    def test_output_dtype_numpy(self) -> None:
        train = np.array([["A", 1.0], ["B", 2.0]], dtype=object)
        cfg = Config(
            feature_types={0: "categorical_nominal", 1: "numeric"},
            data_type=self.dtype,
        )
        result = Gower(cfg).fit(train).transform(train)
        assert result.dtype == self.dtype

    def test_output_dtype_pandas(self) -> None:
        train = pd.DataFrame({"cat": ["A", "B"], "val": [1.0, 2.0]})
        cfg = Config(
            feature_types={"cat": "categorical_nominal", "val": "numeric"},
            data_type=self.dtype,
        )
        result = Gower(cfg).fit(train).transform(train)
        assert isinstance(result, pd.DataFrame)
        assert (result.dtypes == self.dtype).all()


class TestEncodedTableInAnotherFloatType:
    """Encoded data with missing values gives the same result in any float type."""

    @pytest.mark.parametrize("unseen", ["error", "missing"])
    @pytest.mark.parametrize(
        ("data_type", "copy_type"),
        list(itertools.permutations(NUMPY_NUMERIC_TYPES, 2)),
        ids=lambda t: t.__name__,
    )
    def test_is_not_encoded_again(
        self,
        data_type: type[np.floating],
        copy_type: type[np.floating],
        unseen: Literal["error", "missing"],
    ) -> None:
        df = pd.DataFrame(
            {
                "x": [0.0, 1.0, 3.0, 4.0],
                "c": pd.Series(["a", None, "b", "a"], dtype=object),
                "b": pd.Series([1.0, 0.0, np.nan, 1.0], dtype=object),
            },
        )
        cfg = Config(
            feature_types={
                "x": "numeric",
                "c": "categorical_nominal",
                "b": "binary_symmetric",
            },
            data_type=data_type,
            handle_unseen_categorical_nominal=unseen,
        )
        gower = Gower(cfg).fit(df)
        encoded = np.asarray(gower.transform(df))
        copy = encoded.astype(copy_type)

        np.testing.assert_array_equal(
            calculate_matrix(gower, copy),
            calculate_matrix(gower, encoded),
        )
        np.testing.assert_array_equal(
            calculate_matrix(gower, copy, Y=copy[::-1]),
            calculate_matrix(gower, encoded, Y=encoded[::-1]),
        )
        np.testing.assert_array_equal(
            [[gower(a, b) for b in copy] for a in copy],
            [[gower(a, b) for b in encoded] for a in encoded],
        )
