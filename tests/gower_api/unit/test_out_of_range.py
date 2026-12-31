# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for Config.out_of_range parameter — clip, warning, error."""

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.core.config import FeatureType, OutOfRangeStrategy
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.similarity import calculate_similarity

NUMERIC_TYPES = ["numeric", "ratio_scale_interval"]


def _config(
    feat_type: FeatureType,
    strategy: OutOfRangeStrategy,
    **extra: Any,
) -> Config:
    """Build a Config with one numeric-like + one categorical column."""
    kw: dict[str, Any] = {
        "feature_types": {0: feat_type, 1: "categorical_nominal"},
        "out_of_range": strategy,
    }
    kw.update(extra)
    return Config(**kw)


class TestOutOfRangeTransform:
    """out_of_range behaviour during transform()."""

    @pytest.fixture(autouse=True, params=NUMERIC_TYPES)
    def setup_feat_type(self, request: pytest.FixtureRequest) -> None:
        self.feat_type: FeatureType = request.param

    def _label(self) -> str:
        return "numeric" if self.feat_type == "numeric" else "ratio_scale"

    def test_warning_emitted_on_oor(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[6.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "warning")).fit(train)

        with pytest.warns(UserWarning, match="Out-of-range.*clipped") as seen:
            gower.transform(test)
        assert [w.filename for w in seen] == [__file__]

    def test_error_raised_on_oor(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[6.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "error")).fit(train)

        with pytest.raises(ValueError, match="Out-of-range") as error:
            gower.transform(test)
        assert "clip" not in str(error.value)

    def test_clip_silent_on_oor(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[6.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "clip")).fit(train)

        result = gower.transform(test)
        assert result.shape == (1, 2)

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize(
        ("strategy", "skip"),
        [("clip", False), ("warning", False), ("error", False), ("error", True)],
    )
    def test_refuses_infinity_even_when_clipping(
        self,
        strategy: OutOfRangeStrategy,
        skip: bool,
    ) -> None:
        cfg = Config(
            feature_types={0: "numeric", 1: self.feat_type},
            out_of_range=strategy,
            skip_out_of_range_validation=skip,
        )
        gower = Gower(cfg).fit(np.array([[0, 0], [1, 1]]))
        message = rf"{self.feat_type} column 1 holds"
        if strategy == "error" and not skip:
            message = "Out-of-range"
        for value in (1e39, -np.inf):
            rows = np.array([[np.nan, 0.0], [1.0, value]])
            for table in (rows, pd.DataFrame(rows)):
                with np.errstate(all="raise"), pytest.raises(ValueError, match=message):
                    gower.transform(table)

    def test_overflow_in_a_mixed_table_reaches_the_kernel(self) -> None:
        rows = np.array([[0, "a"], [1, "b"]], dtype=object)
        cfg = Config(feature_types={0: self.feat_type, 1: "categorical_nominal"})
        gower = Gower(cfg).fit(rows)
        rows[1, 0] = 1e39
        with np.errstate(over="raise"):
            with pytest.raises(ValueError, match="Out-of-range"):
                calculate_matrix(gower, rows)
            with pytest.raises(ValueError, match="Out-of-range"):
                gower(rows[0], rows[1])

    def test_integer_just_below_float32_overflow_still_fits(self) -> None:
        edge = 2**128 - 2**103
        top = np.finfo(np.float32).max
        cfg = Config(feature_types={0: self.feat_type}, data_type=np.float32)
        gower = Gower(cfg).fit(np.array([[0.0], [top]]))
        with np.errstate(over="raise"):
            assert gower.transform(np.array([[edge - 1]], dtype=object))[0, 0] == top
            with pytest.raises(ValueError, match="offset"):
                gower.fit(np.array([[edge - 1], [edge + 1]], dtype=object))

    def test_in_range_no_warning(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[3.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "warning")).fit(train)

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gower.transform(test)

    def test_below_min_triggers_oor(self) -> None:
        train = np.array([[2.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[0.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "error")).fit(train)

        with pytest.raises(ValueError, match=r"Out-of-range"):
            gower.transform(test)

    def test_nan_does_not_trigger_oor(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[np.nan, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "error")).fit(train)

        result = gower.transform(test)
        assert result.shape == (1, 2)

    def test_compare_in_the_precision_of_the_model(self) -> None:
        rows = np.array([[-1.0], [1.0]])
        gower = Gower(Config(feature_types={0: self.feat_type})).fit(rows)
        near = np.nextafter(rows, 2 * rows)
        np.testing.assert_array_equal(gower.transform(near), rows)
        assert calculate_matrix(gower, near)[0, 1] == 1
        outside = np.nextafter(rows.astype(np.float32), np.float32(np.inf))
        with pytest.raises(ValueError, match="Out-of-range"):
            gower.transform(outside)

    def test_warning_message_contains_column_details(self) -> None:
        train = np.array([[1.0, "A"], [5.0, "B"]], dtype=object)
        test = np.array([[10.0, "A"]], dtype=object)
        gower = Gower(_config(self.feat_type, "warning")).fit(train)

        with pytest.warns(UserWarning, match=rf"{self._label()} column 0"):
            gower.transform(test)

    def test_pandas_input(self) -> None:
        train = pd.DataFrame({"val": [1.0, 5.0], "cat": ["A", "B"]})
        test = pd.DataFrame({"val": [6.0], "cat": ["A"]})
        cfg = Config(
            feature_types={"val": self.feat_type, "cat": "categorical_nominal"},
            out_of_range="warning",
        )
        gower = Gower(cfg).fit(train)

        with pytest.warns(UserWarning, match=r"Out-of-range"):
            gower.transform(test)


class TestOutOfRangeCall:
    """out_of_range behaviour during __call__()."""

    def test_warning_on_call(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="warning")
        gower = Gower(cfg).fit(train)

        with pytest.warns(UserWarning, match=r"Out-of-range"):
            gower(np.array([6.0], dtype=object), np.array([3.0], dtype=object))

    def test_an_adjacent_double_is_distinguishable_from_the_limit(self) -> None:
        train = np.array([[0.0], [1.0]])
        row = np.array([np.nextafter(1.0, 2.0)])
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float64)
        with pytest.raises(ValueError, match=r"1\.0000000000000002") as error:
            Gower(cfg).fit(train)(row, train[0])
        assert "clip" not in str(error.value)

        cfg.out_of_range = "warning"
        with pytest.warns(UserWarning, match=r"1\.0000000000000002") as seen:
            calculate_similarity(Gower(cfg).fit(train), row, train[0])
        assert [w.filename for w in seen] == [__file__]
        assert "clipped" in str(seen[0].message)

    def test_error_on_call(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="error")
        gower = Gower(cfg).fit(train)

        with pytest.raises(ValueError, match=r"Out-of-range"):
            gower(np.array([6.0], dtype=object), np.array([3.0], dtype=object))

    def test_clip_on_call(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="clip")
        gower = Gower(cfg).fit(train)

        result = gower(np.array([6.0], dtype=object), np.array([3.0], dtype=object))
        assert not np.isnan(result)


class TestOutOfRangeMatrix:
    """out_of_range behaviour during matrix()."""

    def test_fitted_int64_extremes_round_directly_to_float32(self) -> None:
        tie = 2**60 + 2**36
        rows = pd.DataFrame({"x": [-tie - 1, 0, tie + 1]})
        cfg = Config(feature_types={"x": "numeric"})
        gower = Gower(cfg).fit(rows)
        assert gower(rows.iloc[0], rows.iloc[2]) == 1
        assert calculate_matrix(gower, rows)[0, 2] == 1
        encoded = gower.transform(rows)
        assert np.asarray(encoded)[2, 0] == 2**60 + 2**37
        assert calculate_matrix(gower, encoded)[0, 2] == 1

        # A true halfway value rounds inward and must not admit the next float.
        with pytest.raises(ValueError, match="Out-of-range"):
            calculate_matrix(Gower(cfg).fit(rows.astype(float)), encoded)

    def test_transform_preserves_direct_rounding_of_integers(self) -> None:
        tie = 2**60 + 2**36
        rows = np.array([[0], [tie + 1], [2 * tie]])
        gower = Gower(Config(feature_types={0: "numeric"})).fit(rows)
        expected = rows.astype(np.float32)
        for table in (rows, rows.tolist()):
            np.testing.assert_array_equal(gower.transform(table), expected)

    @pytest.mark.parametrize("kind", ["Int64", "category"])
    def test_integer_rounds_inward_beside_dates(self, kind: Any) -> None:
        tie = 2**60 + 3 * 2**36
        rows = pd.DataFrame(
            {
                "x": pd.array([0, tie - 1, pd.NA], dtype=kind),
                "d": pd.date_range("2020", periods=3),
            },
        )
        cfg = Config(feature_types={"x": "numeric", "d": "numeric"})
        gower = Gower(cfg).fit(rows)
        expected = calculate_matrix(gower, rows)
        np.testing.assert_array_equal(
            calculate_matrix(gower, gower.transform(rows)),
            expected,
        )
        rows["x"] = pd.array([0, tie + 1, pd.NA], dtype=kind)
        with pytest.raises(ValueError, match="Out-of-range"):
            gower.transform(rows)

    def test_mixed_rows_round_like_their_integer_column(self) -> None:
        tie = 2**60 + 2**36
        rows: Any = [[0, 0.0], [tie + 1, 0.0], [2 * tie, 1.0]]
        gower = Gower(Config(feature_types={0: "numeric", 1: "numeric"})).fit(rows)
        expected = calculate_matrix(gower, gower.transform(rows))
        np.testing.assert_array_equal(calculate_matrix(gower, rows), expected)
        assert gower(rows[0], rows[1]) == expected[0, 1]

    def test_integer_in_a_nullable_record_rounds_like_a_table(self) -> None:
        tie = 2**60 + 3 * 2**36
        rows = pd.DataFrame(
            {0: [0, tie - 1, tie - 2048], 1: [0, None, 1]},
            dtype="Int64",
        )
        gower = Gower(Config(feature_types={0: "numeric", 1: "numeric"})).fit(rows)
        row: Any = rows.iloc[1]
        np.testing.assert_array_equal(
            calculate_matrix(gower, rows, Y=row),
            calculate_matrix(gower, rows, Y=rows.iloc[[1]]),
        )
        row = pd.Series([tie + 1, None], dtype="Int64")
        with pytest.raises(ValueError, match="Out-of-range"):
            calculate_matrix(gower, rows, Y=row)

    def test_tiny_values_with_underflow_set_to_raise(self) -> None:
        rows = pd.DataFrame({"x": [1e-40, 1.0], "b": [1e-40, 1.0]})
        cfg = Config(feature_types={"x": "numeric", "b": "binary_symmetric"})
        with np.errstate(under="raise"):
            gower = Gower(cfg).fit(rows)
            encoded = gower.transform(rows)
            assert calculate_matrix(gower, rows)[0, 1] == 1
            assert gower(rows.iloc[0], rows.iloc[1]) == 1
            assert calculate_matrix(gower, encoded)[0, 1] == 1
            np.testing.assert_array_equal(gower.transform(encoded), encoded)
            with pytest.raises(ValueError, match="unseen"):
                gower.transform(rows.assign(b=0.2))
            assert np.geterr()["under"] == "raise"

    @pytest.mark.parametrize("kind", NUMERIC_TYPES)
    def test_iqr_keeps_quarter_steps_after_translation(self, kind: FeatureType) -> None:
        cfg = Config(
            feature_types={0: kind},
            data_type=np.float64,
            scale_method="iqr",
        )
        # In steps from the minimum the quartiles are 1.5 and 5.75.
        rows = 1e20 + np.spacing(1e20) * np.array([[8], [2], [5], [0], [np.nan]])
        with pytest.warns(UserWarning, match="stores its values in steps"):
            gower = Gower(cfg).fit(rows)
        assert gower(rows[1], rows[2]) == 3 / 4.25
        assert calculate_matrix(gower, rows)[1, 2] == 3 / 4.25

    def test_subnormal_quartiles_with_underflow_set_to_raise(self) -> None:
        rows = np.arange(6.0).reshape(-1, 1) * 1e-310
        cfg = Config(
            feature_types={0: "numeric"},
            data_type=np.float64,
            scale_method="iqr",
        )
        with np.errstate(under="raise"):
            gower = Gower(cfg).fit(rows)
            assert calculate_matrix(gower, rows)[0, -1] == 1

    def test_warning_on_matrix(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        test = np.array([[1.0], [5.0], [10.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="warning")
        gower = Gower(cfg).fit(train)

        with pytest.warns(UserWarning, match=r"Out-of-range"):
            calculate_matrix(gower, test)

    def test_error_on_matrix(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        test = np.array([[1.0], [5.0], [10.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="error")
        gower = Gower(cfg).fit(train)

        with pytest.raises(ValueError, match=r"Out-of-range"):
            calculate_matrix(gower, test)

    def test_clip_on_matrix(self) -> None:
        train = np.array([[1.0], [5.0]], dtype=object)
        test = np.array([[1.0], [5.0], [10.0]], dtype=object)
        cfg = Config(feature_types={0: "numeric"}, out_of_range="clip")
        gower = Gower(cfg).fit(train)

        result = calculate_matrix(gower, test)
        assert result.shape == (3, 3)
