# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for matrix calculation and sparse conversion edge cases."""

import copy
import pickle
from collections import UserList, deque
from collections.abc import Callable, Sequence
from contextlib import suppress
from enum import Flag, IntEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import scipy.sparse

from gower_metric import Config, Gower, IllegalStateError, SharedMemoryError
from gower_metric.utils.cpp_middleware.config_builder import publish
from gower_metric.utils.matrix import distance
from gower_metric.utils.matrix.distance import calculate_matrix


class TestMatrixCompute:
    def _get_fitted_gower(self) -> tuple["Gower", npt.NDArray[np.generic]]:
        data = np.array([[1.0], [5.0], [10.0]])
        cfg = Config(feature_types={0: "numeric"})
        return Gower(cfg).fit(data), data

    def _get_fitted_gower_pandas(self) -> tuple["Gower", pd.DataFrame]:
        data = pd.DataFrame({"value": [1.0, 5.0, 10.0]})
        cfg = Config(feature_types={"value": "numeric"})
        return Gower(cfg).fit(data), data

    def test_similarity_matrix_diagonal_ones(self) -> None:
        gower, data = self._get_fitted_gower()
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])
        assert mat[0, 1] == mat[1, 0]

    def test_distance_matrix_diagonal_zeros(self) -> None:
        gower, data = self._get_fitted_gower()
        mat = calculate_matrix(gower, data, matrix_type="distance")
        np.testing.assert_array_almost_equal(np.diag(mat), [0.0, 0.0, 0.0])

    def test_default_matrix(self) -> None:
        gower, data = self._get_fitted_gower()
        mat = calculate_matrix(gower, data)
        assert mat.shape == (3, 3)

    def test_similarity_matrix_pandas(self) -> None:
        """Matrix computation with pandas DataFrame."""
        gower, data = self._get_fitted_gower_pandas()
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])

    def test_distance_matrix_pandas(self) -> None:
        gower, data = self._get_fitted_gower_pandas()
        mat = calculate_matrix(gower, data, matrix_type="distance")
        np.testing.assert_array_almost_equal(np.diag(mat), [0.0, 0.0, 0.0])

    def test_matrix_float64_dtype(self) -> None:
        """Matrix with float64 output dtype."""
        data = np.array([[1.0], [5.0], [10.0]])
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float64)
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data)
        assert mat.dtype == np.float64
        assert mat.shape == (3, 3)

    def test_matrix_integer_dtype_is_refused(self) -> None:
        """Integers would cut the distances to 0 and 1."""
        gower, data = self._get_fitted_gower()
        with pytest.raises(TypeError, match="int32"):
            calculate_matrix(gower, data, data_type=np.int32)  # type: ignore[arg-type]

    def test_matrix_float64_pandas(self) -> None:
        """Matrix with float64 + pandas input."""
        data = pd.DataFrame({"x": [1.0, 5.0, 10.0]})
        cfg = Config(feature_types={"x": "numeric"}, data_type=np.float64)
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data)
        assert mat.dtype == np.float64

    @pytest.mark.parametrize("width", [1, 3])
    def test_a_table_of_another_width_is_refused(self, width: int) -> None:
        """A model of two columns does not leave out a third one."""
        config = Config(feature_types={0: "numeric", 1: "numeric"})
        gower = Gower(config).fit(np.eye(2))
        table = np.eye(3, dtype=object)[:, :width]
        with pytest.raises(ValueError, match="2 columns"):
            gower.transform(table)
        with pytest.raises(ValueError, match="2 columns"):
            calculate_matrix(gower, table)
        with pytest.raises(ValueError, match="2 columns"):
            gower(table[0], table[1])

    @pytest.mark.parametrize("dtype", [np.int64, np.float32])
    def test_a_short_record_reports_the_column_count(self, dtype: type) -> None:
        rows: npt.NDArray[np.generic] = np.eye(2, dtype=dtype)
        config = Config(feature_types={0: "numeric", 1: "categorical_nominal"})
        gower = Gower(config).fit(rows)
        with pytest.raises(ValueError, match=r"2 columns.*1"):
            gower(rows[0, :1], rows[1])
        with pytest.raises(ValueError, match=r"2 columns.*1"):
            gower(rows[0], rows[1, :1])

    @pytest.mark.parametrize("dtype", [np.int64, np.float32])
    def test_only_a_vector_or_a_single_row_is_a_record(self, dtype: type) -> None:
        X: npt.NDArray[np.generic] = np.eye(2, dtype=dtype)
        model = Gower(Config(feature_types={0: "numeric", 1: "categorical_nominal"}))
        model.fit(X)
        assert model(X[:1], X[1]) == model(X[0], X[1]) == 1
        for record in (X[:, :1], X[0].reshape(1, 2, 1), pd.DataFrame(X[:, :1])):
            with pytest.raises(ValueError, match=r"2 columns.*shape"):
                model(record, X[1])
            with pytest.raises(ValueError, match=r"2 columns.*shape"):
                model(X[0], record)

    def test_invalid_numeric_text_identifies_the_column(self) -> None:
        X = pd.DataFrame({"age": [1, 2], "city": ["a", "b"], "inc": [3, 4]})
        config = Config(
            feature_types={0: "numeric", 1: "categorical_nominal", 2: "numeric"},
        )
        bad = X.assign(age=pd.Series([pd.NA, 2], dtype=object), inc=["3", "?"])
        gower = Gower(config).fit(X)
        with pytest.raises(ValueError, match=r"inc.*\?"):
            gower.transform(bad)
        with pytest.raises(ValueError, match=r"inc.*\?"):
            gower.transform(bad.to_numpy())
        with pytest.raises(ValueError, match=r"inc.*\?"):
            calculate_matrix(gower, bad)
        with pytest.raises(ValueError, match=r"inc.*\?"):
            gower(bad.iloc[0], bad.iloc[1])
        with pytest.raises(ValueError, match=r"inc.*\?"):
            gower.fit(bad)
        with pytest.raises(ValueError, match=r"Column 2.*\?"):
            Gower(config).fit(X.to_numpy()).transform(bad.to_numpy())

    def test_a_row_as_x_beside_a_table_has_to_be_a_table(self) -> None:
        """A 1-D ``X`` is refused beside a table; ``iloc[[i]]`` gives its distances."""
        X = pd.DataFrame({"n": [0.0, 1.0, 4.0], "c": ["x", "y", "x"]})
        config = Config(feature_types={"n": "numeric", "c": "categorical_nominal"})
        gower = Gower(config).fit(X)
        square = calculate_matrix(gower, X)
        with pytest.raises(ValueError, match="2 columns"):
            calculate_matrix(gower, X.to_numpy()[2], Y=X)
        row = calculate_matrix(gower, X.iloc[[2]], Y=X)
        np.testing.assert_array_equal(row, square[[2]])
        column = calculate_matrix(gower, X, Y=X.to_numpy()[2])
        np.testing.assert_array_equal(column, square[:, [2]])

    @pytest.mark.parametrize("read", [np.asarray, pd.Series, list])
    def test_a_row_as_y_is_one_record(self, read: Callable[[object], Any]) -> None:
        """A 1-D ``Y`` of numbers works as one of text does."""
        X = np.array([[0.0, 1.0], [1.0, 3.0], [4.0, 2.0]])
        gower = Gower(Config(feature_types={0: "numeric", 1: "numeric"})).fit(X)
        square = calculate_matrix(gower, X)
        row: Any = read(X[2])
        np.testing.assert_array_equal(calculate_matrix(gower, X, Y=row), square[:, [2]])
        with pytest.raises(ValueError, match="2 columns"):
            calculate_matrix(gower, X, Y=X[2, :1])
        with pytest.raises(ValueError, match="2 columns"):
            calculate_matrix(gower, X[2])
        out = np.zeros((3, 1))
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, Y=out[:2, 0], out=out)

    @pytest.mark.parametrize(
        "table",
        [[], [1.0], ["a"], [["a"], ["b"]], [["a", 1, 2]], np.ones((2, 1))],
    )
    def test_a_table_with_the_wrong_number_of_columns(self, table: Any) -> None:
        """The error names the number of columns, also beside a table of text."""
        X = np.array([["a", 1.0], ["b", 2.0]], dtype=object)
        types = {0: "categorical_nominal", 1: "numeric"}
        gower = Gower(Config(feature_types=types)).fit(X)
        with pytest.raises(ValueError, match="2 columns"):
            calculate_matrix(gower, X, Y=table)
        if np.ndim(table) > 1:
            with pytest.raises(ValueError, match="2 columns"):
                calculate_matrix(gower, table, Y=X)

    def test_a_list_as_y(self) -> None:
        """A list of rows is a table and a list of values one record."""
        X = np.empty((3, 2), dtype=object)
        X[:, 0] = [("a", "b"), ("a", "b", "c"), ("a",)]
        X[:, 1] = [1.0, 3.0, 4.0]
        types = {0: "categorical_nominal", 1: "numeric"}
        gower = Gower(Config(feature_types=types)).fit(X)
        square = calculate_matrix(gower, X)
        rows: Any = X.tolist()
        tables: list[Any] = [rows, [*X], [*map(tuple, X)], [*map(pd.Series, X)]]
        for table in tables:
            np.testing.assert_array_equal(calculate_matrix(gower, X, Y=table), square)
        for i, row in enumerate(rows):
            column = calculate_matrix(gower, X, Y=row)
            np.testing.assert_array_equal(column, square[:, [i]])

        words = np.array([["a", "u"], ["b", "u"]])  # a text is a value, not a row
        config = Config(feature_types=dict.fromkeys(range(2), "categorical_nominal"))
        record: Any = ["a", "u"]
        column = calculate_matrix(Gower(config).fit(words), words, Y=record)
        np.testing.assert_array_equal(column, [[0.0], [0.5]])
        kinds: list[Any] = [IntEnum, Flag]  # the class or its members have a length
        for kind in kinds:
            size = kind("size", "S M")
            table = np.array([[size.S, size.M], [size.M, size.M]], dtype=object)
            types = dict.fromkeys(range(2), "binary_symmetric")
            order = {j: [size.S, size.M] for j in range(2)}
            config = Config(feature_types=types, binary_symmetric_value_order=order)
            record = [*table[0]]
            column = calculate_matrix(Gower(config).fit(table), table, Y=record)
            np.testing.assert_array_equal(column, [[0.0], [0.5]])

    @pytest.mark.parametrize("container", [UserList, deque])
    def test_row_sequences_keep_the_original_checks(self, container: type) -> None:
        """Check column order and shared buffers before combining rows."""

        @Sequence.register
        class ArrayRow(np.ndarray[tuple[int, ...], np.dtype[np.float64]]):
            pass

        frame = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 1.0]})
        gower = Gower(Config(feature_types={"a": "numeric", "b": "numeric"})).fit(frame)
        out = frame.to_numpy().copy()
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, container(out), out=out)
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, container(out.view(ArrayRow)), out=out)
        np.testing.assert_array_equal(out, frame)
        with pytest.raises(ValueError, match="order they had in fit"):
            gower.transform(container([frame.iloc[0, ::-1]]))

    def test_columns_in_another_order_are_refused(self) -> None:
        """A table with the columns of ``fit`` reordered is not read by position."""

        class Row(pd.Series):
            pass

        X = pd.DataFrame({"n": [0, 1, 0, 1], "b": [0, 0, 1, 1]})
        config = Config(feature_types={"n": "numeric", "b": "binary_asymmetric"})
        gower = Gower(config).fit(X)
        other = X[["b", "n"]]
        with pytest.raises(ValueError, match="order they had in fit"):
            gower.transform(other)
        with pytest.raises(ValueError, match="order they had in fit"):
            calculate_matrix(gower, other)
        with pytest.raises(ValueError, match="order they had in fit"):
            gower.transform([other.iloc[1]])
        rows: Any = [X.iloc[0].to_numpy(), Row(other.iloc[1])]
        with pytest.raises(ValueError, match="order they had in fit"):
            calculate_matrix(gower, X, Y=rows)
        with pytest.raises(ValueError, match="order they had in fit"):
            calculate_matrix(gower, X.to_numpy(), Y=other)
        with (
            pytest.warns(UserWarning, match="Calling"),
            pytest.raises(ValueError, match="order they had in fit"),
        ):
            calculate_matrix(Gower(config), X, Y=other)
        with pytest.raises(ValueError, match="order they had in fit"):
            gower(X.iloc[0], other.iloc[1])
        with pytest.raises(ValueError, match="order they had in fit"):
            gower(other.iloc[1], X.iloc[0])
        with pytest.raises(ValueError, match="2 columns"):
            gower.transform(X[["n", "b", "b"]])
        renamed = X.set_axis(["x", "y"], axis=1)  # still read by position
        np.testing.assert_array_equal(
            calculate_matrix(gower, renamed),
            calculate_matrix(gower, X),
        )
        equal = X.set_axis(["n", "b"], axis=1)  # the same names in another index
        assert gower.transform(equal).shape == equal.shape
        gower.fit(other)
        with pytest.raises(ValueError, match="order they had in fit"):
            gower.transform(equal)
        gower.fit(X.to_numpy())  # no names to compare with
        assert gower.transform(equal).shape == equal.shape

    def test_a_row_index_is_checked_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Rows of a table share one check, rows built one by one get one each."""
        X = pd.DataFrame({"n": range(20), "b": [0, 1] * 10})
        config = Config(feature_types={"n": "numeric", "b": "binary_asymmetric"})
        gower = Gower(config).fit(X)
        own = [pd.Series(record) for record in X.to_dict("records")]
        table = X.set_axis(["n", "b"], axis=1)
        views = [table.iloc[i] for i in range(20)]
        checked: list[object] = []
        equals = pd.Index.equals

        def counted(index: pd.Index, other: object) -> bool:
            checked.append(index)
            return equals(index, other)

        monkeypatch.setattr(pd.Index, "equals", counted)
        gower._row_cache.maxsize = 5  # far fewer than the rows
        for rows, indexes in ((own, 20), (views, 1)):
            checked.clear()
            for a in rows:
                for b in rows:
                    gower(a, b)
            assert len(checked) == indexes
        kept = len(gower._row_cache.passed)
        for record in own:
            gower(pd.Series(record.to_dict()), own[0])
        checked.clear()
        assert len(gower._row_cache.passed) <= kept + 8  # lost rows are forgotten

    @pytest.mark.parametrize(
        "names",
        [
            ["n", "b"],
            ["n", None],
            pd.Index([pd.NA, None], dtype=object),
            pd.Index([np.nan, None], dtype=object),
            pd.Index([pd.NaT, np.nan], dtype=object),
            pd.Index([float("nan"), np.datetime64("NaT", "ns")], dtype=object),
            pd.Index([pd.NA, np.nan], dtype=object),
            [2020.0, np.nan],
            pd.DatetimeIndex(["2020-01-01", None]),
            pd.to_datetime([0, 3600], unit="s", utc=True).tz_convert("Europe/Warsaw"),
            pd.to_datetime([1603584000, 1603587600], unit="s", utc=True).tz_convert(
                "Europe/Warsaw",  # the second one is in the hour that comes twice
            ),
            pd.MultiIndex.from_product([["n"], ["min", "max"]]),
            pd.MultiIndex.from_tuples([("n", np.nan), ("b", np.nan)]),
            pd.MultiIndex.from_tuples([("n", pd.NaT), ("b", pd.NaT)]),
        ],
    )
    def test_a_restored_model_knows_the_column_order(self, names: Any) -> None:
        """Every pandas can read the stored names, and a missing name counts."""
        X = pd.DataFrame([[0, 0], [1, 0], [0, 1]], columns=names)
        config = Config(feature_types={0: "numeric", 1: "binary_asymmetric"})
        gower = Gower(config).fit(X)
        pickled = pickle.dumps(gower)
        assert b"nat_unpickle" not in pickled  # its name depends on the pandas version
        assert b"Warsaw" not in pickled  # some versions need pytz to read it
        restored = pickle.loads(pickled)  # noqa: S301
        assert type(restored.fitted_columns) is pd.Index
        assert restored.fitted_columns.dtype == object
        for model in (gower, restored):
            assert model.transform(X).shape == X.shape
            with pytest.raises(ValueError, match="order they had in fit"):
                model.transform(X.iloc[:, ::-1])

    def test_previously_saved_nat_was_stored_as_nan(self) -> None:
        columns = pd.DatetimeIndex(["2020-01-01", None])
        X = pd.DataFrame([[0, 0], [1, 2]], columns=columns)
        gower = Gower(Config(feature_types={0: "numeric", 1: "numeric"})).fit(X)
        gower.fitted_columns = pd.Index([columns[0], np.nan], dtype=object)
        assert gower.transform(X).shape == X.shape
        with pytest.raises(ValueError, match="order they had in fit"):
            gower.transform(X.iloc[:, ::-1])

    def test_repeated_names_require_reordering_by_position(self) -> None:
        X = pd.DataFrame([[0, 0, 0], [1, 2, 3]], columns=["a", "a", "b"])
        gower = Gower(Config(feature_types=dict.fromkeys(range(3), "numeric"))).fit(X)
        with pytest.raises(ValueError, match="by position"):
            calculate_matrix(gower, X.iloc[:, ::-1])

    @pytest.mark.parametrize("change", ["position", "name", "order", "names", "types"])
    def test_a_second_fit_reads_the_column_names_again(self, change: str) -> None:
        """A refit on reordered columns is a fresh fit with the present settings."""
        X = pd.DataFrame(
            {"o": list("cab"), "s": list("yny"), "a": list("nyy"), "n": [1, 2, 4]},
        )

        def model(levels: list[str]) -> Gower:
            config = Config(
                feature_types={
                    "o": "categorical_ordinal",
                    "s": "binary_symmetric",
                    "a": "binary_asymmetric",
                    3: "numeric",
                },
                categorical_ordinal_values_order={"o": levels},
                binary_symmetric_value_order={"s": ["y", "n"]},
                binary_asymmetric_value_order={"a": ["y", "n"]},
            )
            return Gower(config)

        first = X[["s", "a", "o", "n"]]
        fitted = model(["a", "b", "c"]).fit(first).fit(first.to_numpy()).fit(X)
        other = X[["a", "o", "s", "n"]]
        for bad in (1j, "x"):  # a TypeError and a ValueError
            gower = pickle.loads(pickle.dumps(fitted))  # noqa: S301
            with pytest.raises((TypeError, ValueError), match=r"complex|convert"):
                gower.fit_transform(other.assign(n=bad))  # changes no setting
            assert not gower.is_fitted
        order = ["b", "a", "c"]
        if change == "types":
            gower.feature_types = {
                0: "binary_asymmetric",
                1: "categorical_ordinal",
                2: "binary_symmetric",
                3: "numeric",
            }
            gower.categorical_ordinal_values_order = {1: order}
        elif change == "position":
            gower.categorical_ordinal_values_order[0] = order
        elif change == "name":
            old = copy.deepcopy(gower.categorical_ordinal_values_order)
            gower.categorical_ordinal_values_order = {"o": order, **old}
        else:
            gower.categorical_ordinal_values_order = {0: order}
        if change == "names":
            gower.feature_types = model(order).feature_types
        np.testing.assert_array_equal(
            gower.fit(other).fit(other).transform(other),
            model(order).fit(other).transform(other),
        )
        gower.feature_types = {"n": "numeric"}  # the orders left over are not needed
        assert gower.fit(X[["n"]]).fit(X[["n"]]).n_feats == 1
        gower.feature_types = {0: "numeric"}
        gower.fit(X[["n"]].to_numpy())
        gower.feature_types = model(order).feature_types  # the order waited for "o"
        np.testing.assert_array_equal(
            gower.fit(other).transform(other),
            model(order).fit(other).transform(other),
        )

    @pytest.mark.parametrize("by_name", [False, True])
    @pytest.mark.parametrize("in_place", [False, True])
    def test_an_edited_order_uses_the_new_types(
        self,
        by_name: bool,
        in_place: bool,
    ) -> None:
        X = pd.DataFrame({"n": [1, 2, 4], "o": list("abc"), "q": list("abc")})
        ordinal = "categorical_ordinal"
        cfg = Config(
            feature_types={"n": "numeric", "o": ordinal, "q": ordinal},
            categorical_ordinal_values_order={"o": list("bca"), "q": list("abc")},
        )
        model: Any = Gower(cfg).fit(X)
        model.feature_types = {"n": "numeric", "o": ordinal}
        model.fit(X[["n", "o"]])
        model.feature_types = (
            {"n": "numeric", "q": ordinal} if by_name else {0: "numeric", 1: ordinal}
        )
        order = list("acb" if in_place else "bca")
        if in_place:
            model.categorical_ordinal_values_order[1][:] = order
        else:
            model.categorical_ordinal_values_order[1] = order
        model.fit(X[["n", "q"]])
        assert model.categorical_ordinal_values_order == {1: order}

    def test_clear_discards_orders_of_absent_columns(self) -> None:
        X = pd.DataFrame({"n": [1, 2, 4], "b": [0, 0, 1]})
        cfg = Config(
            feature_types={"n": "numeric", "b": "binary_asymmetric"},
            binary_asymmetric_value_order={"b": [1, 0]},
        )
        model: Any = Gower(cfg).fit(X)
        model.feature_types = {"n": "numeric"}
        model.fit(X[["n"]])
        model.binary_asymmetric_value_order.clear()
        model.feature_types = cfg.feature_types
        model.fit(X)
        assert model.binary_asymmetric_value_order == {}

    def test_an_order_returns_with_its_column_and_type(self) -> None:
        X = pd.DataFrame({"n": [1, 2, 4], "b": [0, 0, 1]})
        cfg = Config(
            feature_types={"n": "numeric", "b": "binary_asymmetric"},
            binary_asymmetric_value_order={"b": [1, 0]},
        )
        model: Any = Gower(cfg).fit(X)
        model.feature_types = {"n": "numeric"}
        model.fit(X[["n"]])
        model.feature_types = {"n": "numeric", "b": "binary_symmetric"}
        model.fit(X)
        model.feature_types = {0: "binary_asymmetric", 1: "numeric"}
        model.fit(X[["b", "n"]])
        assert model.binary_asymmetric_value_order == {0: [1, 0]}

    def test_conflicting_edits_by_name_and_position(self) -> None:
        X = pd.DataFrame({"o": list("abc")})
        cfg = Config(
            feature_types={"o": "categorical_ordinal"},
            categorical_ordinal_values_order={"o": list("abc")},
        )
        model: Any = Gower(cfg).fit(X)
        model.categorical_ordinal_values_order[0][:] = list("acb")
        model.categorical_ordinal_values_order["o"] = list("bac")
        with pytest.raises(ValueError, match="gives column 'o' two values"):
            model.fit(X)
        model.feature_types.update({0: "numeric", "o": "categorical_nominal"})
        with pytest.raises(
            ValueError,
            match="feature_types gives column 'o' two values",
        ):
            model.fit(X)

    def test_an_array_has_the_names_of_the_last_table(self) -> None:
        """A name in the weights or orders means the same column as in the types."""
        X = pd.DataFrame({"1": [0, 0, 1], "2": [1, 2, 4], "3": [1, 2, 4]})
        types = {"1": "binary_asymmetric", "2": "numeric", "3": "numeric"}
        gower = Gower(Config(feature_types=types, feature_weights={"1": 3.0})).fit(X)
        gower.binary_asymmetric_value_order = {"1": [1, 0]}
        gower.fit(X.to_numpy())
        np.testing.assert_array_equal(gower.weights, [3, 1, 1])
        assert gower.binary_asymmetric_value_order == {0: [1, 0]}
        gower.feature_weights = {"0": 3.0}  # no name, so the position
        assert gower.fit(X.to_numpy()).weights[0] == 3
        gower.feature_types = dict(enumerate(types.values()))
        gower.feature_weights = {"3": 3.0}
        assert gower.fit(X).fit(X.to_numpy()).weights[2] == 3

    def test_types_set_after_config_are_checked_at_fit(self) -> None:
        """They follow the rules of ``Config``, and each means one column."""
        X = pd.DataFrame({"a": [1, 2, 4], "b": [1, 2, 4]})
        gower = Gower(Config(feature_types={"a": "numeric", "b": "numeric"}))
        gower.feature_types = dict.fromkeys(np.arange(2), "numeric")
        assert gower.fit(X)(X.iloc[0], X.iloc[2]) == 1
        gower.feature_types = {**gower.feature_types, "a": "categorical_nominal"}
        assert gower.fit(X).feature_types == {0: "categorical_nominal", 1: "numeric"}
        gower.feature_types = {0: "numeric", "a": "binary_symmetric", "b": "numeric"}
        with pytest.raises(ValueError, match="gives column 'a' two values"):
            gower.fit(X)
        gower.feature_types = dict.fromkeys(range(-1, 2), "numeric")
        with pytest.raises(ValueError, match="column index -1"):
            gower.fit(X)
        gower.feature_types = {"a": "numeric", "b": "categorical_nominal"}
        gower.fit(X).feature_types[np.int64(2)] = "numeric"  # type: ignore[index]
        gower.fit(X[["b", "a"]].assign(c=[1, 2, 4]))
        assert gower.numeric_indices == [1, 2]

    def test_a_warning_at_fit_names_the_line_of_the_user(self) -> None:
        """An empty, a constant and a rounded column each point at the ``fit`` call."""
        X = np.array([[np.nan, 1, 2**25 + i] for i in range(3)])
        config = Config(feature_types=dict.fromkeys(range(3), "numeric"))
        with pytest.warns(UserWarning, match=r"observed|constant|one number") as record:
            Gower(config).fit(X)
        assert [w.filename for w in record] == [__file__] * 3

    def test_a_named_order_leaves_the_types_given_by_position(self) -> None:
        """The name of one setting says nothing about the columns of another."""
        X = pd.DataFrame({"s": [0, 1, 1], "a": [1, 0, 1], "n": [1, 2, 4]})
        types = {0: "binary_symmetric", 1: "binary_asymmetric", 2: "numeric"}
        gower = Gower(Config(feature_types=types))
        gower.binary_asymmetric_value_order = {"a": [0, 1]}
        assert gower.fit(X).fit(X[["a", "s", "n"]]).feature_types == types
        assert gower.binary_asymmetric_value_order == {0: [0, 1]}

    def test_an_order_given_by_position_after_a_fit(self) -> None:
        """The position means the column that had it in the last fitted table."""
        X = pd.DataFrame({"s": [0, 1, 1], "a": [1, 0, 1], "n": [1, 2, 4]})
        other = X[["a", "s", "n"]]
        names = {"s": "binary_asymmetric", "a": "binary_asymmetric", "n": "numeric"}
        gower = Gower(Config(feature_types=names)).fit(X)
        gower.binary_asymmetric_value_order = {1: [1, 0]}
        assert gower.fit(other).binary_asymmetric_value_order == {0: [1, 0]}
        gower.binary_asymmetric_value_order = {1: [1, 0]}
        gower.fit(other.to_numpy())  # a fit on an array uses the order as well
        gower.feature_types = {**gower.feature_types}
        assert gower.fit(X).binary_asymmetric_value_order == {0: [1, 0]}
        gower.binary_asymmetric_value_order = {"typo": [1, 0]}
        with pytest.raises(ValueError, match="'typo' specified for binary asymmetric"):
            gower.fit(X)

    def test_a_missing_column_name_before_a_named_column(self) -> None:
        cols = pd.Index([pd.NA, "x"], dtype=object)
        X = pd.DataFrame([[0, 1], [1, 0]], columns=cols)
        gower = Gower(Config(feature_types={0: "numeric", "x": "binary_symmetric"}))
        assert gower.fit(X).binary_symmetric_indices == [1]

    @pytest.mark.parametrize("restore_names", [False, True])
    @pytest.mark.parametrize("in_place", [False, True])
    def test_named_orders_survive_an_array_with_new_types(
        self,
        restore_names: bool,
        in_place: bool,
    ) -> None:
        """Only orders given anew by position belong to the array's positions."""
        X = pd.DataFrame(np.eye(4), columns=list("abcd"))
        types: dict[int | str, str] = dict.fromkeys(X.columns, "binary_asymmetric")
        orders = {"a": [1, 0], "b": [0, 1], "c": [1, 0], "d": [0, 1]}
        cfg = Config(feature_types=types, binary_asymmetric_value_order=orders)
        gower: Any = Gower(cfg).fit(X)
        gower.feature_types = dict.fromkeys(range(4), "binary_asymmetric")
        for i, order in ((2, [0, 1]), (3, [1, 0])):
            if in_place:
                gower.binary_asymmetric_value_order[i][:] = order
            else:
                gower.binary_asymmetric_value_order[i] = order
        gower.fit(X.to_numpy())
        if restore_names:
            gower.feature_types = types
        gower.fit(X[["b", "a", "d", "c"]])
        expected = {0: [0, 1], 1: [1, 0], 2: [0, 1], 3: [1, 0]}
        assert gower.binary_asymmetric_value_order == expected

    def test_mixed_keys_keep_both_named_orders(self) -> None:
        X = pd.DataFrame(np.eye(3), columns=list("abc"))
        cfg = Config(
            feature_types=dict.fromkeys(X.columns, "binary_asymmetric"),
            binary_asymmetric_value_order={"b": [0, 1], "a": [1, 0]},
        )
        gower: Any = Gower(cfg).fit(X)
        gower.feature_types = dict.fromkeys(range(3), "binary_asymmetric")
        gower.fit(X.to_numpy())
        gower.binary_asymmetric_value_order = gower.binary_asymmetric_value_order.copy()
        gower.feature_types = dict.fromkeys([0, "c", "a"], "binary_asymmetric")
        gower.fit(X[["b", "c", "a"]])
        assert gower.binary_asymmetric_value_order == {0: [0, 1], 2: [1, 0]}

    @pytest.mark.parametrize("via", ["array", "frame", "direct"])
    def test_replacing_one_order_does_not_drop_the_others(self, via: str) -> None:
        X = pd.DataFrame({"a": list("abcc"), "b": list("acba"), "c": list("bcaa")})
        types = dict.fromkeys(X.columns, "categorical_ordinal")
        orders = {"a": list("abc"), "b": list("cba"), "c": list("acb")}
        cfg = Config(feature_types=types, categorical_ordinal_values_order=orders)
        gower: Any = Gower(cfg).fit(X)
        gower.feature_types = dict(enumerate(types.values()))
        if via == "array":
            gower.fit(X.to_numpy())
        gower.categorical_ordinal_values_order[0] = list("bac")
        if via == "array":
            gower.feature_types = types
        if via == "frame":
            gower.fit(X)
        gower.fit(X[["b", "c", "a"]])
        assert gower.categorical_ordinal_values_order == {
            0: list("bac"),
            1: list("cba"),
            2: list("acb"),
        }

    def test_the_winning_order_stays_with_its_column(self) -> None:
        X = pd.DataFrame({"s": [1, 1, 0], "n": [1, 2, 3], "q": [1, 0, 1]})
        cfg = Config(
            feature_types={
                "s": "binary_asymmetric",
                "n": "numeric",
                "q": "binary_asymmetric",
            },
            binary_asymmetric_value_order={"s": [1, 0], "q": [0, 1]},
        )
        model: Any = Gower(cfg).fit(X)
        model.feature_types[1] = "categorical_nominal"
        model.binary_asymmetric_value_order[0] = [1, 0]
        model.fit(X[["q", "s", "n"]])
        assert model.binary_asymmetric_value_order == {0: [1, 0]}
        model.feature_types = cfg.feature_types
        model.fit(X)
        assert model.binary_asymmetric_value_order == {2: [1, 0]}

    def test_types_given_by_position_for_an_array(self) -> None:
        """They keep their positions, as new types drop the names of the last table."""
        X = pd.DataFrame({"s": [0, 1, 1], "a": [1, 0, 1], "n": [1, 2, 4]})
        names = {"s": "binary_symmetric", "a": "binary_asymmetric", "n": "numeric"}
        types: dict[int | str, str] = dict(enumerate(names.values()))
        gower = Gower(Config(feature_types=names)).fit(X)
        gower.feature_types = types
        gower.fit(X.to_numpy())
        assert gower.fit(X[["a", "s", "n"]]).feature_types == types

    def test_a_subclass_with_its_own_setattr_and_fit(self) -> None:
        """``fit`` sets the attributes of a subclass in the usual way."""

        class Model(Gower):
            def __init__(self, config: Config) -> None:
                self.changes: list[str] = []
                super().__init__(config)

            def __setattr__(self, name: str, value: object) -> None:
                super().__setattr__(name, value)
                self.changes.append(name)

            def fit(self, X: Any) -> "Model":
                self._fit(X)
                return self

            def _fit(self, X: Any) -> None:
                super().fit(X)

        X = pd.DataFrame({"n": [1, 2, 4]})
        config = Config(feature_types={"n": "numeric"})
        model = Model(config)
        model.changes.clear()
        assert model.fit(X)([1], [2]) == Gower(config).fit(X)([1], [2])
        assert "feature_types" in model.changes

    def test_a_fit_in_another_thread_and_a_fit_inside_a_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The fit of the user stays, and the call works with its own."""
        transform = Gower.transform

        def late(self: Gower, X: Any) -> Any:
            gower.fit(table)  # as if another thread did it now
            return transform(self, X)

        class Child(Gower):
            pass

        class Value(float):
            def __float__(self) -> float:
                if not gower.is_fitted:
                    gower.fit(table)
                return 1.0

        table = np.array([["a", 0], ["b", 5], ["c", 9]], dtype=object)
        config = Config(
            feature_types={0: "categorical_ordinal", 1: "numeric"},
            categorical_ordinal_values_order={0: list("abc")},
        )
        with monkeypatch.context() as patch:
            patch.setattr(Gower, "transform", late)
            for model in (Gower, Child):
                gower = model(config)
                codes = np.asarray(gower.fit_transform(table[::2]))
                np.testing.assert_array_equal(codes, [[0, 0], [1, 9]])
        X = np.array([["a", Value()], ["b", 3]], dtype=object)
        for model in (Gower, Child):
            gower = model(config)
            with pytest.warns(UserWarning, match="Calling"):
                assert calculate_matrix(gower, X)[0, 1] == 1
            assert gower.numeric_ranges == [9]

    def test_matrix_auto_fit_calls_the_wrapper(self) -> None:
        class Wrapper:
            def __init__(self) -> None:
                self.model = Gower(Config(feature_types={0: "numeric"}))

            def __getattr__(self, name: str) -> Any:
                return getattr(self.model, name)

            def fit(self, X: Any) -> None:
                self.model.fit(4 * X)

        wrapped: Any = Wrapper()
        with pytest.warns(UserWarning, match="calculate_matrix"):
            assert calculate_matrix(wrapped, np.array([[0.0], [1.0]]))[0, 1] == 0.25

    def test_matrix_can_fit_after_a_failed_refit(self) -> None:
        X = np.array([[0.0], [3.0]])

        class Model(Gower):
            @property
            def is_fitted(self) -> bool:
                fitted = super().is_fitted
                if fitted and self is gower:
                    with pytest.raises(ValueError, match="two-dimensional"):
                        gower.fit(X[0])  # another fit fails just after the check
                return fitted

        gower = Model(Config(feature_types={0: "numeric"})).fit(4 * X)
        with pytest.warns(UserWarning, match="calculate_matrix"):
            assert calculate_matrix(gower, X)[0, 1] == 1
        assert gower(*X) == 1

    def test_refusing_a_copy_does_not_refit_the_original(self) -> None:
        class Model(Gower):
            @property
            def is_fitted(self) -> bool:
                return self is gower and super().is_fitted

        X = np.array([[0.0], [3.0]])
        gower = Model(Config(feature_types={0: "numeric"}))
        gower.fit(4 * X)
        with pytest.raises(IllegalStateError):
            calculate_matrix(gower, X)
        np.testing.assert_array_equal(gower.numeric_ranges, [12.0])

    def test_auto_fit_keeps_a_fit_finished_just_before_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        X = np.array([[0.0], [3.0]])
        gower = Gower(Config(feature_types={0: "numeric"}))

        def late(*args: Any, **kwargs: Any) -> None:
            gower.fit(4 * X)
            publish(*args, **kwargs)

        monkeypatch.setattr(distance, "publish", late)
        with pytest.warns(UserWarning, match="calculate_matrix"):
            assert calculate_matrix(gower, X)[0, 1] == 1
        assert gower(*X) == 0.25

    @pytest.mark.parametrize("fitted", [False, True])
    def test_rejected_fit_transform_keeps_a_fit_finished_during_validation(
        self,
        monkeypatch: pytest.MonkeyPatch,
        fitted: bool,
    ) -> None:
        X = np.array([[0.0], [3.0]])
        gower = Gower(Config(feature_types={0: "numeric"}))
        if fitted:
            gower.fit(X)
        sparse = scipy.sparse.csr_matrix(X)
        issparse = scipy.sparse.issparse

        def check(data: object) -> bool:
            if data is sparse:
                gower.fit(4 * X)
            return issparse(data)

        monkeypatch.setattr(scipy.sparse, "issparse", check)
        with pytest.raises(ValueError, match="Sparse matrices"):
            gower.fit_transform(sparse)  # type: ignore[arg-type]
        assert gower(*X) == 0.25

    @pytest.mark.parametrize("bad", [False, True])
    @pytest.mark.parametrize("call", ["transform", "matrix", "pair"])
    def test_a_refit_in_another_thread_leaves_a_running_call_alone(
        self,
        call: str,
        bad: bool,
    ) -> None:
        """A call reads one model from start to end, not half of the next one."""
        rows = [["a", 0, "a"], ["b", 1, "b"], ["c", 9, "c"]]

        def result(query: list[list[object]]) -> npt.NDArray[np.floating]:
            gower.fit(np.array(rows, dtype=object))
            table = np.array(query, dtype=object)
            if call == "pair":
                return np.asarray(gower(table[0], table[1]))
            return np.asarray(
                gower.transform(table)
                if call == "transform"
                else calculate_matrix(gower, table),
            )

        class Refit(float):
            def __float__(self) -> float:
                with suppress(ValueError):  # a fit that fails must not show either
                    gower.fit(np.array([["a", "x", "a"]] if bad else rows[::2]))
                return 5.0

            def __hash__(self) -> int:  # the pair call looks into its cache first
                return hash(float(self))

        gower = Gower(
            Config(
                feature_types={
                    0: "categorical_ordinal",
                    1: "numeric",
                    2: "categorical_ordinal",
                },
                categorical_ordinal_values_order={0: list("abc"), 2: list("abc")},
            ),
        )
        expected = result([["b", 5.0, "b"], ["a", 5.0, "a"]])
        actual = result([["b", Refit(), "b"], ["a", 5.0, "a"]])
        np.testing.assert_array_equal(actual, expected)
