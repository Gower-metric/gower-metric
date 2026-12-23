# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for matrix calculation and sparse conversion edge cases."""

from collections.abc import Callable
from enum import Flag, IntEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower, SharedMemoryError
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
            order = dict.fromkeys(range(2), [size.S, size.M])
            config = Config(feature_types=types, binary_symmetric_value_order=order)
            record = [*table[0]]
            column = calculate_matrix(Gower(config).fit(table), table, Y=record)
            np.testing.assert_array_equal(column, [[0.0], [0.5]])
