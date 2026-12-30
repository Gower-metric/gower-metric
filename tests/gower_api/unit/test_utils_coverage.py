# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for utility functions — to_array, auxiliary, ranges, silverman, knn."""

import numpy as np
import pandas as pd
import pytest

from gower_metric.utils.auxiliary import all_ones_off_diagonal
from gower_metric.utils.discretization_types import knn, silverman
from gower_metric.utils.ranges import (
    check_out_of_range,
    get_numeric_bounds,
    scale_span,
)
from gower_metric.utils.to_array import to_array


class TestToArray:
    def test_list_input(self) -> None:
        result = to_array([1, 2, "a"])
        assert isinstance(result, np.ndarray)
        assert result.dtype == object


class TestAllOnesOffDiagonal:
    def test_with_dataframe(self) -> None:
        arr = np.ones((3, 3))
        np.fill_diagonal(arr, 0.0)
        df = pd.DataFrame(arr)
        assert all_ones_off_diagonal(df) is True

    def test_not_all_ones(self) -> None:
        arr = np.array([[0.0, 0.5], [0.5, 0.0]])
        assert all_ones_off_diagonal(arr) is False

    def test_with_ndarray(self) -> None:
        arr = np.ones((2, 2))
        np.fill_diagonal(arr, 0.0)
        assert all_ones_off_diagonal(arr) is True

    def test_invalid_type_raises(self) -> None:
        with pytest.raises(TypeError, match="Expected DataFrame or ndarray"):
            all_ones_off_diagonal([[1, 1], [1, 1]])  # type: ignore[arg-type]


class TestScaleMethod:
    def test_empty_array_returns_zero(self) -> None:
        assert scale_span(np.array([]), "range") == 0.0

    def test_iqr_method(self) -> None:
        arr = np.array([-100.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0])
        result = scale_span(arr, "iqr")
        # The quartiles, by linear interpolation, are 3.25 and 7.75.
        assert result == 4.5

    def test_iqr_rounds_only_the_final_difference(self) -> None:
        offset = np.longdouble(2) ** np.finfo(np.longdouble).nmant
        assert scale_span(offset + np.arange(4, dtype=np.longdouble), "iqr") == 1.5
        step = np.finfo(float).smallest_subnormal
        top = np.finfo(float).max
        with np.errstate(all="raise"):
            assert scale_span(np.array([0.0, 3 * step]), "iqr") == 2 * step
            assert scale_span(np.array([-top, top]), "iqr") == top
            assert scale_span(np.array([-top, -top, top, top, top]), "iqr") == np.inf

    def test_unknown_method_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown method"):
            scale_span(np.array([1.0, 2.0]), "bad_method")

    def test_constant_values_returns_zero(self) -> None:
        assert scale_span(np.array([5.0, 5.0, 5.0]), "range") == 0.0


class TestSilvermanBandwidth:
    def test_less_than_two_samples_returns_zero(self) -> None:
        assert silverman.bandwidth(np.array([1.0])) == 0.0

    def test_empty_after_nan_removal(self) -> None:
        assert silverman.bandwidth(np.array([np.nan])) == 0.0

    def test_normal_data(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(0, 1, 100)
        h = silverman.bandwidth(data)
        assert h > 0

    def test_width(self) -> None:
        """D'Orazio (2021): h = c * min(s, IQR / 1.34) / n^(1/5); here n^(1/5) = 2."""
        # Both have 32 values and IQR = 2; s, over n - 1, is below IQR / 1.34 in one.
        even = np.repeat([0.0, 2.0, np.nan], 16)
        outliers = np.repeat([-100.0, 0.0, 2.0, 100.0], [7, 9, 9, 7])
        s = np.sqrt(32 / 31)
        assert silverman.bandwidth(even) == pytest.approx(1.06 * s / 2)
        assert silverman.bandwidth(outliers, c=0.9) == pytest.approx(0.9 * 2 / 1.34 / 2)

    def test_width_of_tiny_values(self) -> None:
        """Their squares are too small for a float."""
        x = np.arange(1.0, 11.0)
        tiny = 2.0**-560
        assert silverman.bandwidth(x * tiny) == silverman.bandwidth(x) * tiny
        x, small = np.append(x, 1e300), np.append(x * tiny, 1e300)
        assert silverman.bandwidth(small) == silverman.bandwidth(x) * tiny


class TestKnnBandwidth:
    def test_single_point_returns_zero(self) -> None:
        assert knn.bandwidth(np.array([5.0])) == 0.0

    def test_empty_returns_zero(self) -> None:
        assert knn.bandwidth(np.array([])) == 0.0

    def test_normal_data(self) -> None:
        data = np.arange(100, dtype=float)
        h = knn.bandwidth(data)
        assert h > 0

    def test_with_explicit_k(self) -> None:
        data = np.arange(20, dtype=float)
        h = knn.bandwidth(data, k=3)
        assert h > 0

    def test_width(self) -> None:
        """The median distance between values k places apart in sorted order."""
        x = np.array([100.0, 3.0, np.nan, 0.0, 12.0, 1.0, np.nan, 20.0, 7.0])
        # Sorted: 0, 1, 3, 7, 12, 20, 100. One place apart: 1, 2, 4, 5, 8, 80.
        assert knn.bandwidth(x, k=1) == 4.5
        # By default k is 2, sqrt(7) rounded down. Two places apart: 3, 6, 9, 13, 88.
        assert knn.bandwidth(x) == 9.0
        assert knn.bandwidth(x, k=50) == 100.0  # k is at most 6

    def test_width_of_huge_gaps(self) -> None:
        """The sum of the two middle gaps is too large for a float."""
        x = np.array([0.0, 1e307, 1e308, 1.7e308])
        assert knn.bandwidth(x) == pytest.approx(1.3e308)
        x = np.array([-32752.0, 32752.0])  # 65504 apart, the largest float16
        assert knn.bandwidth(x, 1, np.float16) == 65504

    def test_width_where_numpy_raises_on_underflow(self) -> None:
        x = np.array([1e-310, 0.3, 0.55, 1.0])
        tiny = np.arange(1.0, 11.0) * 1e-310
        with np.errstate(under="raise"):
            assert knn.bandwidth(x, 1, np.float64) == pytest.approx(0.3)
            assert silverman.bandwidth(tiny) > 0


class TestNumericBoundsEdgeCases:
    def test_all_nan_column_yields_nan_bounds(self) -> None:
        """An unusable column must not poison the fitted bounds with a number."""
        X = np.array([[np.nan, 1.0], [np.nan, 2.0]], dtype=object)

        mins, maxs = get_numeric_bounds(X, [0, 1])

        assert np.isnan(mins[0])
        assert np.isnan(maxs[0])
        assert (mins[1], maxs[1]) == (1.0, 2.0)


class TestCheckOutOfRangeEdgeCases:
    def test_empty_input_reports_nothing(self) -> None:
        """A zero-row reduction has no identity, so it is short-circuited."""
        X = np.empty((0, 2), dtype=object)

        assert (
            check_out_of_range(
                X,
                [0],
                np.array([0.0]),
                np.array([1.0]),
                "numeric",
                np.float64,
            )
            == []
        )
