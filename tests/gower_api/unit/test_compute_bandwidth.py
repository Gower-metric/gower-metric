# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from typing import Any

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.discretization_types import knn, silverman
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.ranges import window_in_precision
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.precision.base import BaseTest


def _zeros(X: Any, data_type: Any, fitted: Any = None) -> Any:
    """Which pairs of X score 0 with a knn window of one neighbor."""
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=knn.NAME,
        k_neighbors=1,
        data_type=data_type,
    )
    return calculate_matrix(Gower(cfg).fit(X if fitted is None else fitted), X) == 0


class TestComputeBandwidth(BaseTest):
    def test_ratio_scale_knn_window_no_error(self) -> None:
        rng = np.random.default_rng(seed=42)
        data = rng.normal(size=(60, 2))

        cfg = Config(
            feature_types={0: "ratio_scale_interval", 1: "numeric"},
            discretization=knn.NAME,
            scale_method="range",
            data_type=self.dtype,
        )
        gs_knn = Gower(cfg).fit(data)

        assert isinstance(gs_knn._h_ratio, np.ndarray)
        assert (np.asarray(gs_knn._h_ratio) > 0).all()
        assert (np.asarray(gs_knn._h_numeric) > 0).all()

    def test_ratio_scale_knn_window_pandas(self) -> None:
        rng = np.random.default_rng(seed=42)
        arr = rng.normal(size=(60, 2))
        data = pd.DataFrame(arr, columns=["ratio_col", "num_col"])

        cfg = Config(
            feature_types={"ratio_col": "ratio_scale_interval", "num_col": "numeric"},
            discretization=knn.NAME,
            scale_method="range",
            data_type=self.dtype,
        )
        gs_knn = Gower(cfg).fit(data)

        assert isinstance(gs_knn._h_ratio, np.ndarray)
        assert (np.asarray(gs_knn._h_ratio) > 0).all()
        assert (np.asarray(gs_knn._h_numeric) > 0).all()

    def test_ratio_scale_discretization_multi(self) -> None:
        rng = np.random.default_rng(seed=123)
        data = rng.normal(size=(80, 2))

        cfg = Config(
            feature_types={0: "ratio_scale_interval", 1: "numeric"},
            discretization=silverman.NAME,
            scale_method="range",
            data_type=self.dtype,
        )
        gs_discret = Gower(cfg).fit(data)

        assert isinstance(gs_discret._h_ratio, np.ndarray)
        assert gs_discret._h_ratio.shape == (1,)
        assert isinstance(gs_discret._h_numeric, np.ndarray)
        assert gs_discret._h_numeric.shape == (1,)

        manual_h_ratio = silverman.bandwidth(data[:, 0], dtype=self.dtype)
        manual_h_numeric = silverman.bandwidth(data[:, 1], dtype=self.dtype)

        assert pytest.approx(gs_discret._h_ratio[0], rel=1e-12) == manual_h_ratio
        assert pytest.approx(gs_discret._h_numeric[0], rel=1e-12) == manual_h_numeric

    @pytest.mark.filterwarnings("ignore:.*stores its values in steps")
    @pytest.mark.parametrize(
        "given",
        [np.float16, np.float32, np.float64, "whole", "quarters"],
    )
    def test_a_gap_equal_to_the_knn_window_is_inside_it(self, given: Any) -> None:
        """Rounding must not put one of two equal gaps outside or let a wider one in."""
        steps = np.array([[2], [9], [16], [23], [31]])
        whole = 2 ** (np.finfo(self.dtype).nmant - 1) + steps
        exact = {"whole": whole, "quarters": -whole / 4}
        X = exact[given] if given in exact else (-steps / 10).astype(given)

        zeros = _zeros(X, self.dtype)

        np.testing.assert_array_equal(zeros, np.abs(steps - steps.T) <= 7)

    @pytest.mark.parametrize("given", [np.float16, np.float32, np.float64])
    def test_equal_gaps_of_new_rows_are_inside_the_knn_window(self, given: Any) -> None:
        tenths = np.arange(10, 41)[:, None]
        rows = (tenths / 10).astype(given)
        zeros = _zeros(rows, self.dtype, fitted=rows[::10])
        np.testing.assert_array_equal(zeros, np.abs(tenths - tenths.T) <= 10)

    @pytest.mark.filterwarnings("ignore:.*stores its values in steps")
    def test_the_gap_that_sets_the_knn_window_is_inside_it(self) -> None:
        """The float type cannot hold this gap and rounds it up."""
        far = 4 * 2.0 ** np.finfo(self.dtype).nmant
        assert _zeros(np.array([[-far - 100], [far + 200]]), self.dtype).all()

    @pytest.mark.parametrize("given", [np.float32, np.float64])
    def test_the_knn_window_of_large_decimals(self, given: Any) -> None:
        """The window holds all equal gaps, but none that is a step wider."""
        x = (np.arange(1234500, 1234540) / 100).astype(given).astype(float)
        window = knn.bandwidth(x, k=1, dtype=np.float64)
        gaps = np.diff(x)
        assert gaps.max() <= window <= 1.25 * np.median(gaps) + 1e-9
        window = knn.bandwidth(np.arange(6000000, 6000060) / 100, 20, np.float64)
        assert window == pytest.approx(0.2, abs=1e-6)

    @pytest.mark.parametrize("far", [[16.1], [16.1, 16.1], [1024.1, 1024.2]])
    def test_large_values_do_not_widen_the_knn_window(self, far: list[float]) -> None:
        """The rounding of values far from the rest says nothing about the rest."""
        x = np.arange(1, 21) / 10
        window = knn.bandwidth(x, k=1, dtype=np.float16)
        both = knn.bandwidth(np.append(x, far), k=1, dtype=np.float16)
        assert both == pytest.approx(window)

    @pytest.mark.parametrize("kind", ["numeric", "ratio_scale_interval"])
    def test_a_gap_just_above_the_silverman_window_is_outside_it(
        self,
        kind: Any,
    ) -> None:
        """Rounding the window to the float type must not let a wider gap in."""
        ages = np.array([[89.0], [28.0], [78.0], [48.0], [39.0]]) / 8
        cfg = Config(
            feature_types={0: kind},
            discretization=silverman.NAME,
            silverman_constant=11 / 8 * (1 - 1e-9) / silverman.bandwidth(ages[:, 0], 1),
            data_type=self.dtype,
        )

        matrix = calculate_matrix(Gower(cfg).fit(ages), ages)

        assert matrix[1, 4] == pytest.approx(11 / 61, rel=1e-3)

    @pytest.mark.parametrize(("iqr", "h"), [(268.0, 53.0), (26.8, 5.3)])
    def test_a_gap_equal_to_the_silverman_window_is_inside_it(
        self,
        iqr: float,
        h: float,
    ) -> None:
        """Here 1.06 * (IQR / 1.34) / 1024^(1/5) is h, which rounding must not cut."""
        X = np.repeat([-3000.0, 0.0, iqr, 3000.0], [250, 262, 262, 250])[:, None]
        cfg = Config(
            feature_types={0: "numeric"},
            discretization=silverman.NAME,
            data_type=self.dtype,
        )
        assert Gower(cfg).fit(X)([0.0], [h]) == 0

    def test_knn_bandwidth_values_and_effect(self) -> None:
        data = np.array(
            [
                [0.00, 0.00],
                [0.10, 0.05],
                [2.00, 1.00],
            ],
            dtype=self.dtype,
        )

        k = 1
        cfg = Config(
            feature_types={0: "ratio_scale_interval", 1: "numeric"},
            discretization=knn.NAME,
            k_neighbors=k,
            scale_method="range",
            data_type=self.dtype,
        )
        gower = Gower(cfg).fit(data)

        expected_h_ratio = knn.bandwidth(data[:, 0], k=k, dtype=self.dtype)
        expected_h_numeric = knn.bandwidth(data[:, 1], k=k, dtype=self.dtype)

        assert pytest.approx(gower._h_ratio[0], rel=1e-12) == expected_h_ratio
        assert pytest.approx(gower._h_numeric[0], rel=1e-12) == expected_h_numeric

        d_AB = gower(data[0], data[1])
        assert pytest.approx(d_AB, abs=1e-12) == 0.0

        d_AC = gower(data[0], data[2])
        d_BC = gower(data[1], data[2])
        assert 0.0 < d_AC <= 1.0
        assert 0.0 < d_BC <= 1.0

        assert pytest.approx(d_AC, rel=1e-12) == gower(data[2], data[0])
        assert pytest.approx(d_BC, rel=1e-12) == gower(data[2], data[1])


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize(
    ("given", "data_type", "first", "unit"),
    [
        (np.float32, np.float32, 1234567, 100),
        (np.int64, np.float64, 1766570000123, 10**6),
        (np.float64, np.float32, 490001, 12.25),
    ],
)
def test_equal_gaps_of_large_numbers_are_inside_the_knn_window(
    given: Any,
    data_type: Any,
    first: int,
    unit: float,
) -> None:
    """A float cannot hold most of these numbers exactly."""
    steps = np.array([0, 1, 2, 4, 6, 8])
    X = np.append([0, 1], (first + steps) * unit)[:, None]
    zeros = _zeros(pd.DataFrame(X.astype(given)), data_type)
    np.testing.assert_array_equal(zeros, np.abs(X - X.T) <= 2 * unit)


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize(
    ("given", "steps", "unit"),
    [
        (np.float32, 2000000 + np.array([0, 20000, 40000, 60001]), 0.01),
        (np.float32, 9000000 + np.array([0, 100, 200, 301]), 1),
        (np.int64, np.array([1, 2, 3, 4, 5, 6, 150000003, 150000004]), 1),
    ],
)
def test_a_gap_just_above_the_knn_window_is_outside_it(
    given: Any,
    steps: Any,
    unit: float,
) -> None:
    gaps = np.abs(steps[:, None] - steps)
    zeros = _zeros((steps[:, None] * unit).astype(given), np.float32)
    np.testing.assert_array_equal(zeros, gaps <= np.median(np.diff(steps)))


NARROW_TYPES = [t for t in NUMPY_NUMERIC_TYPES if t is not np.float64]


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize("dtype", NARROW_TYPES)
def test_rounded_tenths_stay_inside_the_knn_window(dtype: Any) -> None:
    """Some gaps of 0.1 become 0.125, just what the window rounds to."""
    first = 366 if dtype is np.float16 else 5000000
    x = np.arange(first, first + 3 if dtype is np.float16 else first + 60) / 10
    assert _zeros(x[:, None], dtype).diagonal(1).all()


@pytest.mark.parametrize("dtype", NARROW_TYPES)
def test_the_window_of_rounded_data_is_all_that_rounds_to_it(dtype: Any) -> None:
    rounded, exact = np.array([0.1, 3]), np.array([0.125, 3])
    top = float(np.finfo(dtype).max)
    with np.errstate(over="ignore"):
        for h in (0.1, 5.75, 8.19816, 36.65, 1e4 / 3, top):
            widest = window_in_precision(h, rounded, dtype)
            assert dtype(widest) == dtype(h) < dtype(np.nextafter(widest, np.inf))
            assert window_in_precision(h, exact, dtype) == h


@pytest.mark.parametrize("dtype", NARROW_TYPES)
def test_the_float_type_does_not_round_a_gap_into_the_window(dtype: Any) -> None:
    """The window is 2 * top, and the type cannot hold the gap 2 * top + 1."""
    top = 2.0 ** np.finfo(dtype).nmant
    X = np.array([[-top], [1 - top], [top], [top + 1]])
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=knn.NAME,
        data_type=dtype,
    )
    gower = Gower(cfg).fit(X)

    assert calculate_matrix(gower, X)[0].tolist() == [0, 0, 0, 1]
    assert gower(X[0], X[3]) == 1


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize(
    ("given", "x", "c"),
    [
        (np.float32, [3000, 3145.9, 7270, 10339.1, 15999.9], 1.06),
        (np.int64, [0, 102091000, 106631500, 111000000, 120000000], 0.9422668),
    ],
)
def test_a_gap_that_float32_rounds_up_is_inside_the_silverman_window(
    given: Any,
    x: list[float],
    c: float,
) -> None:
    """The gap of the second and third value is a little below the window."""
    X = np.array(x, given)[:, None]
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=silverman.NAME,
        silverman_constant=c,
    )
    assert Gower(cfg).fit(X)(X[1], X[2]) == 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_silverman_window_fits_even_when_twice_the_deviation_does_not() -> None:
    X = np.array([[0.0], [0.0], [1.55e308], [1.75e308]])
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=silverman.NAME,
        silverman_constant=2,
        data_type=np.float64,
    )
    gower = Gower(cfg).fit(X)
    assert gower(X[0], X[2]) == pytest.approx(1.55 / 1.75)
    assert gower(X[2], X[3]) == 0


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_silverman_window_with_a_large_constant() -> None:
    step = np.finfo(float).smallest_subnormal
    expected = 1e308 * step / (2 * 1.34 * 2**0.2)  # IQR is half a step
    h = silverman.bandwidth(np.array([0.0, step]), 1e308)
    assert h == pytest.approx(expected, rel=2e-15, abs=0)
    assert silverman.bandwidth(np.array([1.0, 2.0, 4.0, 9.0]), 1e308) == np.inf


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES)
def test_silverman_window_between_opposite_extremes(dtype: Any) -> None:
    top = float(np.finfo(dtype).max)
    h = silverman.bandwidth(np.array([-top, top], dtype))
    assert h == pytest.approx(top / 1.34 * 1.06 / 2**0.2)


@pytest.mark.parametrize("steps", [1, 25])
@pytest.mark.parametrize("offset", [1e6, 1e20])
def test_silverman_window_preserves_a_quarter_step_at_a_large_offset(
    steps: int,
    offset: float,
) -> None:
    step = np.spacing(offset)
    x = offset + step * np.array([-256, 0, 0, 0, 0, 0, steps, 256])
    expected = 10 * step * steps / (4 * 1.34 * 8**0.2)
    assert silverman.bandwidth(x, 10, np.float64) == pytest.approx(
        expected,
        rel=2e-12,
        abs=0,
    )


def test_silverman_preserves_a_large_iqr_after_translation() -> None:
    # IQR is 1,668,057,170,223. The window exceeds the middle gap by 0.397.
    x = np.array([0.0, 2.0, 1_000_000_000_002.0, 3_672_228_680_892.0])
    for offset in (0, 2**52):
        assert silverman.bandwidth(x + offset, dtype=np.float64) > x[2] - x[1]


@pytest.mark.parametrize("kind", ["numeric", "ratio_scale_interval"])
def test_translation_does_not_widen_the_silverman_window(kind: str) -> None:
    # IQR = 268, n = 32, so the window is exactly 106.
    gap = 106 + np.spacing(1e5)
    x = np.repeat([0.0, gap, 268.0, 1000.0], [9, 1, 15, 7])[:, None]
    cfg = Config(
        feature_types={0: kind},
        scale_method="iqr",
        discretization="silverman",
        data_type=np.float64,
    )
    for offset in (0.0, 1e5):
        X = x + offset
        gower = Gower(cfg).fit(X)
        assert gower(X[0], [offset + 106]) == 0
        assert calculate_matrix(gower, X)[0, 9] == gower(X[0], X[9]) == gap / 268


@pytest.mark.parametrize("dtype", NARROW_TYPES)
def test_exact_eighths_keep_their_gaps_after_a_shift(dtype: Any) -> None:
    span, edge = (28.125, 60) if dtype is np.float16 else (53628.125, 120000)
    gap = np.ceil(1.06 * span / 1.34 / 2 * 8) / 8
    x = np.repeat([-edge, 0, gap, span, edge], [7, 2, 1, 15, 7])[:, None]
    cfg = Config(
        feature_types={0: "numeric"},
        scale_method="iqr",
        discretization="silverman",
        data_type=dtype,
    )
    for offset in (0, 1 / 16):
        X = x + offset
        gower = Gower(cfg).fit(X)
        assert (
            calculate_matrix(gower, X)[7, 9] == gower(X[7], X[9]) == dtype(gap / span)
        )


def test_tiny_negative_values_do_not_look_like_exact_eighths() -> None:
    step = 2.0**-70
    x = np.array([-1024, -918, -756, -24]) * step
    h = 106 * step * (1 - 1e-8)
    assert window_in_precision(h, x, np.float32) >= 106 * step


def test_silverman_keeps_a_tie_when_the_constant_magnifies_rounding() -> None:
    gap = 4_000_000_000_005 * 2.0**-12
    x = np.repeat([-20 * gap, 0.0, gap, 20 * gap], [7, 17, 1, 7])
    # IQR = gap / 4 and n ** (1/5) = 2.
    for offset in (0, 2**40):
        assert silverman.bandwidth(x + offset, 85.76, np.float64) >= 8 * gap


@pytest.mark.parametrize("dtype", NARROW_TYPES)
def test_silverman_avoids_rounding_to_a_subnormal_in_the_input_type(dtype: Any) -> None:
    step = float(np.finfo(dtype).smallest_subnormal)
    x = np.array([0, 0, 1, 1], dtype)
    expected = step / np.sqrt(3) / 4**0.2
    assert silverman.bandwidth(x * step) == pytest.approx(
        1.06 * expected,
        rel=2e-12,
        abs=0,
    )
    assert silverman.bandwidth(x, 2 * step) == pytest.approx(
        2 * expected,
        rel=2e-12,
        abs=0,
    )


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_tiny_iqr_between_distant_outliers() -> None:
    step = np.finfo(float).smallest_subnormal
    x = np.array([-1, 0, 0, 0, step, step, step, 1])
    h = silverman.bandwidth(x, 1e308, np.float64)
    assert h == pytest.approx((1e308 * step) / 1.34 / 8**0.2, rel=2e-15, abs=0)


def test_gaps_on_either_side_of_a_subnormal_silverman_window() -> None:
    step = np.finfo(float).smallest_subnormal
    x = np.array([-256, 0, 1, 1, 1, 256]) * step + np.finfo(float).tiny
    # IQR is 3/4 of a step, so the window is about 0.86 of a step.
    assert silverman.bandwidth(x, 2.2, np.float64) == 0
    x = np.repeat([-3000.0, 0.0, 268.0, 3000.0], [250, 262, 262, 250])
    assert silverman.bandwidth(x * step, dtype=np.float64) == 53 * step


@pytest.mark.parametrize(
    ("iqr", "h"),
    [(268e12, 53e12), (71361537181181.0, 14112542800755.0), (2814e12, 556.5e12)],
)
def test_the_silverman_window_of_large_whole_numbers(iqr: float, h: float) -> None:
    X = np.repeat([-3e15, 0.0, iqr, 3e15], [250, 262, 262, 250])[:, None]
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=silverman.NAME,
        data_type=np.float64,
    )
    gower = Gower(cfg).fit(X)
    assert gower([0.0], [h]) == 0 < gower([0.0], [h + 1])


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize(("first", "unit"), [(1766815200, 3600), (23626838, 17)])
def test_equal_gaps_of_new_large_rows_are_inside_the_knn_window(
    first: int,
    unit: int,
) -> None:
    """The model's float32 holds these whole numbers in steps of 128 and 2."""
    steps = np.arange(9)[:, None]
    rows = first + unit * steps
    zeros = _zeros(rows, np.float32, fitted=rows[[0, 2, 4, 8]])
    np.testing.assert_array_equal(zeros, np.abs(steps - steps.T) <= 2)


@pytest.mark.parametrize("given", ["float32", "Float32", ">f4"])
def test_equal_gaps_of_large_computed_values_are_inside_the_knn_window(
    given: Any,
) -> None:
    """In float32 all of these are multiples of 1/8, though not exact ones."""
    steps = np.arange(60)[:, None]
    X = pd.DataFrame((2000000 + 100 * steps) * 1.0837, dtype=given)
    zeros = _zeros(X, np.float32)
    np.testing.assert_array_equal(zeros, np.abs(steps - steps.T) <= 1)


@pytest.mark.parametrize("kind", ["numeric", "ratio_scale_interval"])
@pytest.mark.parametrize("given", [np.float32, np.float64])
def test_translating_exact_gaps_keeps_them_outside_the_knn_window(
    kind: str,
    given: Any,
) -> None:
    config = Config(feature_types={0: kind}, discretization="knn", data_type=np.float64)
    for shift in (0, 1_000_000, 2**20 - 3):
        X = np.array([[0], [1.0625], [2.5]], dtype=given) + shift
        # The median is 1.25, so only the first gap is inside the window.
        gower = Gower(config).fit(X)
        assert gower(X[0], X[1]) == 0
        assert calculate_matrix(gower, X)[1, 2] == gower(X[1], X[2]) == 0.575
        Y = np.array([[0], [0.0625], [1.0625], [1.1875]], dtype=given) + shift
        assert gower.fit(Y)(Y[0], Y[-1]) == 1


@pytest.mark.filterwarnings("ignore:.*stores its values in steps")
@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES)
def test_knn_uses_exact_eighths_between_values(dtype: Any) -> None:
    start = 2 ** (np.finfo(dtype).nmant - 4)
    X = np.array([0, 2, 4, 6, 8.125], dtype)[:, None]
    cfg = Config(
        feature_types={0: "numeric"},
        discretization="knn",
        data_type=dtype,
        k_neighbors=1,
    )
    for offset in (start, start + 1 / 16, 2 * start):
        data = X + dtype(offset)
        gower = Gower(cfg).fit(data)
        assert gower(data[3], data[4]) == dtype(2.125 / 8.125)
        assert calculate_matrix(gower, data)[3, 4] == gower(data[3], data[4])


def test_distant_duplicates_do_not_widen_the_knn_window() -> None:
    X = np.array([1e6, 1e6 + 1.0625, 1e6 + 2.5, 2e6, 2e6])[:, None]
    assert not _zeros(X, np.float64)[1, 2]


def test_knn_keeps_equal_gaps_rounded_in_opposite_directions() -> None:
    # Ties to even turn gaps of 17 steps into 16 and 18.
    for steps in ([-0.5, 16.5, 33.5, 50.5], [-0.5, 16.5, 33.5, 44, 61]):
        X = 10000 + np.array(steps) / 1024
        rounded = X.astype(np.float32).astype(np.float64)
        assert _zeros(rounded[:, None], np.float64).diagonal(1).all()


def test_knn_keeps_a_rounded_gap_in_later_rows() -> None:
    fitted = np.array([-4.3, -1, -0.7, 0.2, 0.5, 0.8], np.float32)
    X = np.array([[-4.3], [-4.0]], np.float32)
    assert _zeros(X, np.float32, fitted=fitted[:, None])[0, 1]
    fitted = (np.array([-42, -25, -10, -2, 4, 8, 9]) / 3).astype(np.float32)
    X = (np.array([[-41], [-34]]) / 3).astype(np.float32)
    assert _zeros(X, np.float32, fitted=fitted[:, None])[0, 1]


def test_knn_does_not_turn_the_whole_range_into_a_tie() -> None:
    X = 2.0**48 + np.array([[0], [1], [16], [17]]) / 16
    cfg = Config(
        feature_types={0: "numeric"},
        discretization=knn.NAME,
        data_type=np.float64,
    )
    with pytest.warns(UserWarning, match="stores its values in steps"):
        assert Gower(cfg).fit(X)(X[0], X[-1]) == 1


def test_knn_keeps_a_gap_equal_to_the_average_of_two_gaps() -> None:
    # The median of 0.12 and 0.22 is 0.17 before rounding to float32.
    X = np.array([100.15, 100.16, 100.27, 100.38], np.float32)[:, None]
    Y = np.array([[100.20], [100.37]], np.float32)
    cfg = Config(feature_types={0: "numeric"}, discretization=knn.NAME)
    assert Gower(cfg).fit(X)(Y[0], Y[1]) == 0


def test_knn_keeps_the_smallest_positive_gap() -> None:
    unit = np.finfo(float).smallest_subnormal
    X = np.array([[0.0], [0.0], [1.0], [1.0], [256.0]]) * unit
    config = Config(
        feature_types={0: "numeric"},
        discretization="knn",
        data_type=np.float64,
    )
    gower = Gower(config).fit(X)
    assert knn.bandwidth(X[:, 0]) == unit
    assert calculate_matrix(gower, X)[0, 2] == gower(X[0], X[2]) == 0
    # A gap of two units is above the median of one and two units.
    uneven = np.array([[0.0], [1.0], [3.0]]) * unit
    with pytest.warns(UserWarning, match="stores its values in steps"):
        assert not _zeros(uneven, np.float64)[1, 2]


def test_knn_can_average_huge_gaps() -> None:
    with np.errstate(all="raise"):
        assert knn.bandwidth(np.array([0.0, 0.0, 1.7e308, 1.7e308])) == 1.7e308
        assert knn.bandwidth(np.array([-1e308, 0.0, 1e308, 1e308]), k=2) == 1.5e308
