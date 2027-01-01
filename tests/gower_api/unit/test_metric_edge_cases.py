# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for Gower metric edge cases — error branches, call-before-fit, conditional distances."""

import warnings
from decimal import Decimal
from enum import Enum
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from pydantic import ValidationError

from gower_metric import Config, Gower, PrecisionLossError
from gower_metric.core.exceptions import IllegalStateError
from gower_metric.cpp import HAS_FLOAT16
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.similarity import calculate_similarity
from tests.conftest import NUMPY_NUMERIC_TYPES


class TestFitErrors:
    def test_fit_reports_the_position_for_an_integer_column_label(self) -> None:
        rows = pd.DataFrame({1: ["yes", "no"], 2: [1, 1]})
        cfg = Config(feature_types={0: "binary_asymmetric", 1: "numeric"})
        with pytest.raises(ValueError, match="feature 0 is coded"):
            Gower(cfg).fit(rows)
        cfg.binary_asymmetric_value_order = {0: ["no", "yes"]}
        with pytest.warns(UserWarning, match=r"constant.*: 1\."):
            Gower(cfg).fit(rows)

    def test_infinity_cannot_be_fixed_by_a_wider_type(self) -> None:
        config = Config(feature_types={0: "numeric"})
        with pytest.raises(ValueError, match="finite values"):
            Gower(config).fit(np.array([[0.0], [np.inf]]))

    def test_precision_warning_does_not_bound_a_score_across_a_window(self) -> None:
        X = 1.7e9 + np.arange(6)[:, None] * 1000
        config = Config(feature_types={0: "numeric"}, discretization="knn")
        with pytest.warns(UserWarning, match="steps of 128") as caught:
            Gower(config).fit(X)
        assert "up to" not in str(caught[0].message)

    def test_a_value_just_beyond_the_limit_is_distinguishable(self) -> None:
        limit = float(np.finfo(np.float32).max)
        larger = np.nextafter(limit, np.inf)
        config = Config(feature_types={0: "numeric"}, data_type=np.float32)
        with pytest.raises(ValueError, match="float32 cannot hold") as caught:
            Gower(config).fit(np.array([[0.0], [larger]]))
        assert str(larger) in str(caught.value)
        assert str(limit) in str(caught.value)

    def test_float64_has_no_wider_data_type(self) -> None:
        config = Config(feature_types={0: "numeric"}, data_type=np.float64)
        with pytest.warns(UserWarning, match="steps of") as caught:
            Gower(config).fit(np.array([[1.0], [np.nextafter(1.0, 2.0)]]))
        assert "wider" not in str(caught[0].message)
        assert "offset" not in str(caught[0].message)
        for dtype in (np.float32, np.float64):
            config = Config(feature_types={0: "categorical_nominal"}, data_type=dtype)
            with pytest.raises(ValueError, match="same number") as exc:
                Gower(config).fit(np.array([[2**53], [2**53 + 1]], dtype=object))
            assert "wider" not in str(exc.value)

    def test_colliding_labels_may_come_from_the_declared_order(self) -> None:
        config = Config(
            feature_types={0: "binary_symmetric"},
            binary_symmetric_value_order={0: [1.0, 1.00000001]},
        )
        with pytest.raises(ValueError, match="labels 1"):
            Gower(config).fit(np.ones((2, 1)))

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize(
        ("lo", "hi"),
        [
            (-np.finfo(float).max, np.finfo(float).max),
            (-1, 2**1024 - 2**970 - 1),
            (-1, Decimal(2**1024 - 2**970 - 1)),
        ],
    )
    @pytest.mark.parametrize("kind", ["numeric", "ratio_scale_interval"])
    @pytest.mark.parametrize("method", ["range", "iqr"])
    def test_fit_reports_the_column_when_its_span_overflows(
        self,
        lo: object,
        hi: object,
        kind: str,
        method: Literal["range", "iqr"],
    ) -> None:
        rows = pd.DataFrame({"value": [lo, lo, hi, hi, hi]})
        cfg = Config(
            feature_types={"value": kind},
            data_type=np.float64,
            scale_method=method,
        )
        gower = Gower(cfg)
        with np.errstate(all="raise"):
            message = r"'value'.*float64 cannot hold.*Rescale"
            with pytest.raises(ValueError, match=message):
                gower.fit(rows)
            assert np.geterr()["over"] == "raise"
        assert not gower.is_fitted

    @pytest.mark.parametrize("shape", [(), (2,), (2, 1, 2)])
    def test_fit_requires_a_table(self, shape: tuple[int, ...]) -> None:
        gower = Gower(Config(feature_types={0: "numeric"}))
        with pytest.raises(ValueError, match="two-dimensional"):
            gower.fit(np.arange(np.prod(shape)).reshape(shape))
        assert not gower.is_fitted

    def test_fit_with_missing_column_name_raises(self) -> None:
        df = pd.DataFrame({"age": [1, 2], "income": [100, 200]})
        cfg = Config(feature_types={"age": "numeric", "nonexistent": "numeric"})
        gower = Gower(cfg)
        with pytest.raises(ValueError, match=r"Column name .* not found"):
            gower.fit(df)

    def test_fit_with_sparse_matrix_raises(self) -> None:
        data = scipy.sparse.csr_matrix([[1.0, 0], [0, 1.0]])
        cfg = Config(feature_types={0: "numeric", 1: "numeric"})
        gower = Gower(cfg)
        with pytest.raises(
            ValueError,
            match="Sparse matrices are currently not supported",
        ):
            gower.fit(data)  # type: ignore[arg-type]


class TestCallBeforeFit:
    def test_call_before_fit_raises(self) -> None:
        cfg = Config(feature_types={0: "numeric"})
        gower = Gower(cfg)
        with pytest.raises(IllegalStateError, match=r"Must call .fit"):
            gower(np.array([1.0]), np.array([2.0]))

    def test_transform_before_fit_raises(self) -> None:
        cfg = Config(feature_types={0: "numeric"})
        gower = Gower(cfg)
        with pytest.raises(IllegalStateError):
            gower.transform(np.array([[1.0]]))

    def test_calculate_similarity_before_fit_raises(self) -> None:
        gower = Gower(Config(feature_types={0: "numeric"}))
        with pytest.raises(IllegalStateError, match=r"Must call .fit"):
            calculate_similarity(gower, np.array([1.0]), np.array([2.0]))


class TestMatrixAutoFit:
    def test_auto_fit_warns_once_for_each_table(self) -> None:
        cfg = Config(
            feature_types={0: "categorical_ordinal"},
            categorical_ordinal_values_order={0: ["low", "high"]},
            handle_unseen_categorical_ordinal="warning",
        )
        rows = np.array([["low"], ["hgih"], ["high"]], dtype=object)
        with pytest.warns(UserWarning, match=r"Calling \.fit|Unseen values") as caught:
            calculate_matrix(Gower(cfg), rows, Y=np.array([["other"]], dtype=object))
        messages = [str(w.message) for w in caught]
        assert sum("hgih" in msg for msg in messages) == 1
        assert sum("other" in msg for msg in messages) == 1

    def test_matrix_without_fit_raises_warning(self) -> None:
        data = np.array([[1.0, 0], [2.0, 1], [3.0, 0]])
        cfg = Config(feature_types={0: "numeric", 1: "binary_symmetric"})
        gower = Gower(cfg)
        with pytest.warns(UserWarning, match=r"Calling .fit"):
            calculate_matrix(gower, data)

    def test_matrix_without_fit_raises_warning_pandas(self) -> None:
        data = pd.DataFrame({"val": [1.0, 2.0, 3.0], "flag": [0, 1, 0]})
        cfg = Config(feature_types={"val": "numeric", "flag": "binary_symmetric"})
        gower = Gower(cfg)
        with pytest.warns(UserWarning, match=r"Calling .fit"):
            calculate_matrix(gower, data)


class TestMatrixWithoutFitIntegration:
    """BUG 1: matrix() without fit() should warn, not crash."""

    def test_matrix_without_fit_warns(self) -> None:
        data = np.array(
            [["A", 1.0], ["B", 2.0], ["A", 3.0]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "categorical_nominal", 1: "numeric"},
        )
        gower = Gower(cfg)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            result = calculate_matrix(gower, data)
            user_warnings = [x for x in w if issubclass(x.category, UserWarning)]
            assert any("fit" in str(x.message).lower() for x in user_warnings)

        assert result.shape == (3, 3)
        assert np.allclose(np.diag(result), 0.0)

    def test_matrix_without_fit_produces_valid_distances(self) -> None:
        data = np.array(
            [["A", 1.0], ["B", 2.0]],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "categorical_nominal", 1: "numeric"},
        )
        gower = Gower(cfg)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            result = calculate_matrix(gower, data)

        assert result[0, 1] == result[1, 0]
        assert 0.0 <= result[0, 1] <= 1.0


class TestMatrixWithDataType:
    def test_matrix_with_explicit_data_type(self) -> None:
        data = np.array([[1.0, 0], [2.0, 1], [3.0, 0]])
        cfg = Config(feature_types={0: "numeric", 1: "binary_symmetric"})
        gower = Gower(cfg).fit(data)
        result = calculate_matrix(gower, data, data_type=np.float64)
        assert result.dtype == np.float64

    def test_matrix_with_n_jobs_1(self) -> None:
        """Matrix over a small mixed-type input."""
        data = np.array([[1.0, 0], [2.0, 1], [3.0, 0]])
        cfg = Config(feature_types={0: "numeric", 1: "binary_symmetric"})
        gower = Gower(cfg).fit(data)
        result = calculate_matrix(gower, data)
        assert result.shape == (3, 3)
        np.testing.assert_almost_equal(result[0, 0], 0.0)

    def test_matrix_similarity_n_jobs_1(self) -> None:
        """Similarity matrix has a unit diagonal."""
        data = np.array([[1.0], [5.0], [10.0]])
        cfg = Config(feature_types={0: "numeric"})
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])

    def test_matrix_with_n_jobs_1_pandas(self) -> None:
        """Matrix with pandas input."""
        data = pd.DataFrame({"val": [1.0, 2.0, 3.0], "flag": [0, 1, 0]})
        cfg = Config(feature_types={"val": "numeric", "flag": "binary_symmetric"})
        gower = Gower(cfg).fit(data)
        result = calculate_matrix(gower, data)
        assert result.shape == (3, 3)

    def test_matrix_similarity_n_jobs_1_pandas(self) -> None:
        """Similarity with pandas input."""
        data = pd.DataFrame({"x": [1.0, 5.0, 10.0]})
        cfg = Config(feature_types={"x": "numeric"})
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])


class TestConditionalDistancesEdgeCases:
    def test_conditional_with_binary_symmetric_indices(self) -> None:
        data = np.array(
            [
                [1.0, 0, "A"],
                [2.0, 1, "B"],
                [3.0, 0, "A"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={
                0: "numeric",
                1: "binary_symmetric",
                2: "categorical_nominal",
            },
            conditional_distances=True,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert not np.isnan(dist)

    def test_conditional_with_cat_nominal_indices(self) -> None:
        data = np.array(
            [
                [1.0, "A"],
                [2.0, "B"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            conditional_distances=True,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert not np.isnan(dist)

    def test_conditional_with_cat_ordinal_indices(self) -> None:
        """Numeric and ordinal alone leave D'Orazio's first step empty."""
        with pytest.raises(ValueError, match="first step"):
            Config(
                feature_types={0: "numeric", 1: "categorical_ordinal"},
                categorical_ordinal_values_order={1: ["low", "medium", "high"]},
                conditional_distances=True,
            )

    def test_conditional_all_categorical_nan_returns_nan(self) -> None:
        """When all categorical features are NaN, cat_cnt==0 → return NaN."""
        data = np.array(
            [
                [1.0, "A"],
                [2.0, "B"],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            conditional_distances=True,
            missing_strategy="ignore",
        )
        gower = Gower(cfg).fit(data)
        a = np.array([1.0, np.nan], dtype=object)
        b = np.array([2.0, np.nan], dtype=object)
        dist = gower(a, b)
        assert np.isnan(dist)

    def test_conditional_with_binary_asymmetric(self) -> None:
        data = np.array(
            [
                [1.0, 0],
                [2.0, 1],
                [3.0, 0],
            ],
            dtype=object,
        )
        cfg = Config(
            feature_types={0: "numeric", 1: "binary_asymmetric"},
            conditional_distances=True,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert not np.isnan(dist)

    def test_conditional_with_cat_nominal_pandas(self) -> None:
        """Conditional distances with pandas input."""
        data = pd.DataFrame({"val": [1.0, 2.0], "cat": ["A", "B"]})
        cfg = Config(
            feature_types={"val": "numeric", "cat": "categorical_nominal"},
            conditional_distances=True,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[1])
        assert not np.isnan(dist)

    def test_conditional_with_binary_pandas(self) -> None:
        """Binary conditional distances with pandas."""
        data = pd.DataFrame({"val": [1.0, 2.0, 3.0], "flag": [0, 1, 0]})
        cfg = Config(
            feature_types={"val": "numeric", "flag": "binary_symmetric"},
            conditional_distances=True,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[1])
        assert not np.isnan(dist)

    def test_calculate_similarity(self) -> None:
        data = np.array([[1.0], [2.0], [3.0]])
        cfg = Config(feature_types={0: "numeric"})
        gower = Gower(cfg).fit(data)
        sim = calculate_similarity(gower, data[0], data[1])
        dist = gower(data[0], data[1])
        assert np.isclose(float(sim), 1.0 - float(dist))

    def test_calculate_similarity_pandas(self) -> None:
        """Similarity with pandas Series input."""
        data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        cfg = Config(feature_types={"x": "numeric"})
        gower = Gower(cfg).fit(data)
        sim = calculate_similarity(gower, data.iloc[0], data.iloc[1])
        dist = gower(data.iloc[0], data.iloc[1])
        assert np.isclose(float(sim), 1.0 - float(dist))

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES)
    def test_calculate_similarity_is_one_minus_distance(
        self,
        dtype: type[np.floating],
    ) -> None:
        data = np.array([[1.0, 0.0], [2.0, 0.0], [4.0, 1.0]])  # d(0, 1) = 1/6
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            data_type=dtype,
        )
        gower = Gower(cfg).fit(data)
        sim = calculate_similarity(gower, data[0], data[1])
        assert type(sim) is dtype
        assert sim == dtype(1.0 - gower(data[0], data[1]))


class TestMatrixSimilarity:
    def test_similarity_matrix_diagonal_is_one(self) -> None:
        data = np.array([[1.0], [2.0], [3.0]])
        cfg = Config(feature_types={0: "numeric"})
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])

    def test_similarity_matrix_diagonal_pandas(self) -> None:
        data = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
        cfg = Config(feature_types={"x": "numeric"})
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data, matrix_type="similarity")
        np.testing.assert_array_almost_equal(np.diag(mat), [1.0, 1.0, 1.0])


class TestDtypeEdgeCases:
    class _Amount(float, Enum):
        TENTH = 0.1

    exact_tenth = Decimal.from_float(0.1)  # noqa: FURB164 - leave decimal flags unchanged

    @pytest.mark.parametrize(
        "values",
        [
            [
                np.datetime64("2024-01-01"),
                np.datetime64("2024-01-01T00:00:00.000000001"),
            ],
            [np.timedelta64(1, "Y"), np.timedelta64(31556952000000001, "ns")],
            [np.timedelta64(2**60, "ps"), np.timedelta64(2**60 + 1, "ps")],
            [Decimal("0.1"), Decimal("0.100000000000000000001")],
            [0.1, Decimal("0.1"), exact_tenth],
            [Decimal(1152921504606847000), float(2**60)],
            [Decimal("1.00000000000000001"), "1"],
            [Decimal("1e-500"), "0e99999999999999999999"],
        ],
    )
    def test_fit_refuses_to_lose_all_time_or_decimal_variation(
        self,
        values: list[object],
    ) -> None:
        rows = pd.DataFrame(
            {
                "x": pd.Series([None, *values], dtype=object),
                "y": range(len(values) + 1),
            },
        )
        cfg = Config(
            feature_types={"x": "ratio_scale_interval", "y": "numeric"},
            scale_method="iqr",
            data_type=np.float64,
        )
        with pytest.raises(
            PrecisionLossError,
            match=r"'x'.*float64.*[Ss]ubtract.*offset",
        ):
            Gower(cfg).fit(rows)

    @pytest.mark.parametrize("kind", ["M8", "m8"])
    @pytest.mark.parametrize("start", [2**24, 2**53 + 2**29 + 1, 2**60])
    def test_time_values_collapsing_in_float32(self, kind: str, start: int) -> None:
        rows = np.array([[start], [start + 1], ["NaT"]], dtype=f"{kind}[ns]")
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        with pytest.raises(
            PrecisionLossError,
            match=r"Column 0.*float32.*[Ss]ubtract.*offset",
        ):
            Gower(cfg).fit(rows)

    def test_partial_decimal_rounding_keeps_the_column(self) -> None:
        rows = [[Decimal("0.1")], [Decimal("0.100000000000000000001")], [Decimal(1)]]
        gower = Gower(Config(feature_types={0: "numeric"})).fit(rows)
        assert calculate_matrix(gower, rows)[0].tolist() == [0, 0, 1]

    @pytest.mark.parametrize(
        "values",
        [
            [np.timedelta64(1, "Y"), np.timedelta64(31556952, "s")],
            [np.datetime64("2024-01-01"), pd.Timestamp("2024-01-01", tz="UTC")],
            [np.datetime64(10**12, "Y"), np.datetime64(10**12 // 400 * 146097, "D")],
            [
                pd.Timestamp("2024-01-01", tz="UTC"),
                pd.Timestamp("2024-01-01 02:00:00+02:00"),
            ],
            [Decimal("1.0"), Decimal("1.00")],
            [0.1, exact_tenth],
            [Decimal(2**60), float(2**60)],
            [Decimal(1), b"NaN"],
            [Decimal(0), "1e-99999999999999999999"],
            [Decimal("0.1"), 0.1],
            [Decimal("0.1"), _Amount.TENTH],
        ],
    )
    def test_equal_values_in_different_units_are_constant(
        self,
        values: list[object],
    ) -> None:
        rows = pd.DataFrame(
            {"x": pd.Series([*values, None], dtype=object), "y": [0, 1, 2]},
        )
        cfg = Config(feature_types={"x": "numeric", "y": "numeric"})
        with pytest.warns(UserWarning, match="constant"):
            gower = Gower(cfg).fit(rows)
        assert gower.excluded_features == [0]

    @pytest.mark.parametrize("missing", [pd.NaT, Decimal("NaN")])
    def test_missing_time_or_decimal_keeps_float_warning(self, missing: object) -> None:
        rows = np.array([[1.0], [1.000000001], [missing]], dtype=object)
        with pytest.warns(UserWarning, match="as one number"):
            Gower(Config(feature_types={0: "numeric"})).fit(rows)

    @pytest.mark.parametrize("kind", ["M8", "m8"])
    def test_time_values_distinct_in_float32_survive_a_float64_tie(
        self,
        kind: str,
    ) -> None:
        tie = 2**60 + 2**36
        rows = np.array([[tie - 1], [tie + 1]], dtype=f"{kind}[ns]")
        gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float32)).fit(
            rows,
        )
        assert calculate_matrix(gower, rows)[0, 1] == 1

    @pytest.mark.parametrize(("power", "sign"), [(60, 1), (64, 1), (63, -1)])
    def test_float32_distinguishes_integers_that_round_to_one_float64(
        self,
        power: int,
        sign: int,
    ) -> None:
        half = 2 ** (power - 24)
        tie = sign * (2**power + half)
        rows = np.array([[tie - 1], [tie + 1]])
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        with pytest.warns(UserWarning, match="in steps"):
            gower = Gower(cfg).fit(rows)
        assert gower.numeric_ranges.tolist() == [2]
        assert calculate_matrix(gower, rows)[0, 1] == 1
        expected = np.array([[tie - half], [tie + half]], dtype=np.float32)
        np.testing.assert_array_equal(gower.transform(rows), expected)

    @pytest.mark.parametrize(("method", "span"), [("range", 513), ("iqr", 256.5)])
    def test_integer_span_is_rounded_only_after_subtraction(
        self,
        method: Literal["range", "iqr"],
        span: float,
    ) -> None:
        tie = 2**63 + 2**39
        values = pd.array([tie - 1, None, tie + 1, tie + 512], dtype="UInt64")
        rows = pd.DataFrame({"x": values})
        cfg = Config(feature_types={"x": "ratio_scale_interval"}, scale_method=method)
        with pytest.warns(UserWarning, match="in steps"):
            gower = Gower(cfg).fit(rows)
        assert gower.ratio_ranges.tolist() == [span]

    @pytest.mark.parametrize("sign", [-1, 1])
    @pytest.mark.parametrize("power", [53, 60, 64])
    def test_whole_decimal_rounds_like_an_integer(self, sign: int, power: int) -> None:
        step = 2 ** (power - 23)
        middle = 2**power + step
        low = sign * (middle - step // 2 + 1)
        high = sign * (middle + step // 2 - 1)
        rows: list[list[object]] = [
            [0],
            [Decimal(f"{low}.00")],
            [low],
            [Decimal(high)],
            [high],
        ]
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        gower = Gower(cfg).fit(rows)
        codes = np.asarray(gower.transform(rows))
        np.testing.assert_array_equal(codes[1:], sign * middle)
        assert gower(rows[1], rows[2]) == calculate_matrix(gower, rows)[1, 2] == 0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(("method", "span"), [("range", 513), ("iqr", 256.5)])
    def test_whole_decimal_span_survives_a_float64_tie(
        self,
        dtype: type[np.floating],
        method: Literal["range", "iqr"],
        span: float,
    ) -> None:
        tie = 2**60 + 2**36
        rows = pd.DataFrame(
            {"x": [Decimal(tie - 1), None, np.uint64(tie + 1), Decimal(tie + 512)]},
        )
        cfg = Config(
            feature_types={"x": "ratio_scale_interval"},
            scale_method=method,
            data_type=dtype,
        )
        with pytest.warns(UserWarning, match="in steps"):
            gower = Gower(cfg).fit(rows)
        assert gower.ratio_ranges.tolist() == [span]
        expected = 512 / 513 if dtype is np.float64 and method == "range" else 1
        assert calculate_matrix(gower, rows)[0, 3] == expected

    def test_whole_decimal_keeps_a_finite_float32_scale(self) -> None:
        top = int(np.finfo(np.float32).max)
        lo = -(2**75 + 2**74)
        hi = top - 2**75 + 1
        rows = [[Decimal(lo)], [Decimal(hi)]]
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        gower = Gower(cfg).fit(rows)
        assert gower.numeric_ranges.tolist() == [float(hi - lo)]
        assert calculate_matrix(gower, rows)[0, 1] == 1

    def test_whole_decimal_distinguishes_a_constant_from_lost_variation(self) -> None:
        start = 2**53 + 2**29 + 1
        cfg = Config(feature_types={0: "numeric", 1: "numeric"}, data_type=np.float32)
        rows: list[list[object]] = [[Decimal(start), 0], [start, 0], [None, 1]]
        with pytest.warns(UserWarning, match="constant"):
            gower = Gower(cfg).fit(rows)
        assert gower.excluded_features == [0]
        assert calculate_matrix(gower, rows)[0, 1] == 0
        with pytest.raises(PrecisionLossError, match=r"Column 0.*float32"):
            gower.fit([[Decimal(start), 0], [start + 1, 1]])

    def test_fit_refuses_to_lose_all_integer_variation(self) -> None:
        rows = pd.DataFrame({"x": [2**53, 2**53 + 1]})
        cfg = Config(feature_types={"x": "numeric"}, data_type=np.float64)
        with pytest.raises(
            PrecisionLossError,
            match=r"'x'.*float64.*[Ss]ubtract.*offset",
        ):
            Gower(cfg).fit(rows)

        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        with pytest.raises(ValueError, match=r"Column 0.*float32.*[Ss]ubtract.*offset"):
            Gower(cfg).fit(np.array([[2**24], [2**24 + 1]]))

    def test_call_float64(self) -> None:
        """__call__ with float64 data type."""
        data = np.array([[1.0, "A"], [2.0, "B"]], dtype=object)
        cfg = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            data_type=np.float64,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data[0], data[1])
        assert 0.0 <= float(dist) <= 1.0

    def test_call_float64_pandas(self) -> None:
        data = pd.DataFrame({"val": [1.0, 2.0], "cat": ["A", "B"]})
        cfg = Config(
            feature_types={"val": "numeric", "cat": "categorical_nominal"},
            data_type=np.float64,
        )
        gower = Gower(cfg).fit(data)
        dist = gower(data.iloc[0], data.iloc[1])
        assert 0.0 <= float(dist) <= 1.0

    def test_matrix_float64_n_jobs_1(self) -> None:
        """Matrix honours a float64 data_type."""
        data = np.array([[1.0], [5.0], [10.0]])
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float64)
        gower = Gower(cfg).fit(data)
        mat = calculate_matrix(gower, data)
        assert mat.dtype == np.float64

    @pytest.mark.parametrize(
        ("column", "scale_method"),
        [([1e-180, 4e-60, 8e-60], "range"), ([1.7e9] * 4 + [1.7e9 + 60], "iqr")],
    )
    def test_a_column_lost_in_float32_gives_a_warning(
        self,
        column: list[float],
        scale_method: Literal["range", "iqr"],
    ) -> None:
        """All values of the column are the same number in float32."""
        config = Config(feature_types={0: "numeric"}, scale_method=scale_method)
        with pytest.warns(UserWarning, match="as one number"):
            Gower(config).fit(np.array(column).reshape(-1, 1))

    @pytest.mark.filterwarnings("error")
    def test_an_exact_column_with_an_iqr_of_zero_gives_no_warning(self) -> None:
        config = Config(feature_types={0: "numeric"}, scale_method="iqr")
        Gower(config).fit(np.array([[0.0]] * 5 + [[1.0]]))

    @pytest.mark.skipif(not HAS_FLOAT16, reason="the build lacks float16")
    @pytest.mark.parametrize("calculation", ["kaufman", "podani"])
    def test_float16_tells_2049_ordinal_levels_apart(
        self,
        calculation: Literal["kaufman", "podani"],
    ) -> None:
        """One level more would share its code with another, so fit refuses it."""
        X = pd.DataFrame({"day": [f"{i:04}" for i in range(2050)], "x": range(2050)})
        few, many = (
            Config(
                feature_types={"day": "categorical_ordinal", "x": "numeric"},
                categorical_ordinal_values_order={"day": [*X["day"][:n]]},
                categorical_ordinal_calculation_type=calculation,
                feature_weights={"day": 1.0, "x": 0.0},
                data_type=np.float16,
            )
            for n in (2049, 2050)
        )
        gower = Gower(few).fit(X[:2049])
        assert gower(X.iloc[2047], X.iloc[2048]) > 0
        nominal = Config(feature_types={0: "categorical_nominal"}, data_type=np.float16)
        for config, table in ((many, X), (nominal, X[["day"]])):
            with pytest.raises(ValueError, match="2048 and 2049, whose codes float"):
                Gower(config).fit(table)
        with pytest.warns(UserWarning, match="constant"):  # and drops the column
            Gower(many).fit(X.assign(day="0000"))


class TestTransformDoesNotMutateFitMetadata:
    """Regression tests: transform() must not corrupt metadata used by __call__()."""

    def test_call_after_transform_ordinal(self) -> None:
        """Distance via __call__ must be identical before and after transform."""
        data = np.array([["low", 1.0], ["medium", 2.0], ["high", 3.0]], dtype=object)
        cfg = Config(
            feature_types={0: "categorical_ordinal", 1: "numeric"},
            categorical_ordinal_values_order={0: ["low", "medium", "high"]},
        )
        gower = Gower(cfg).fit(data)

        dist_before = gower(data[0], data[2])
        _ = gower.transform(data)
        dist_after = gower(data[0], data[2])

        assert not np.isnan(dist_after), "transform() corrupted ordinal metadata"
        assert pytest.approx(float(dist_before), rel=1e-12) == float(dist_after)

    def test_call_after_transform_ordinal_pandas(self) -> None:
        data = pd.DataFrame({"grade": ["low", "med", "high"], "val": [1.0, 2.0, 3.0]})
        cfg = Config(
            feature_types={"grade": "categorical_ordinal", "val": "numeric"},
            categorical_ordinal_values_order={"grade": ["low", "med", "high"]},
        )
        gower = Gower(cfg).fit(data)

        dist_before = gower(data.iloc[0], data.iloc[2])
        _ = gower.transform(data)
        dist_after = gower(data.iloc[0], data.iloc[2])

        assert not np.isnan(dist_after)
        assert pytest.approx(float(dist_before), rel=1e-12) == float(dist_after)

    def test_multiple_transforms_idempotent(self) -> None:
        """Calling transform() N times must not accumulate corruption."""
        data = np.array([["a", 1.0], ["b", 2.0], ["c", 3.0]], dtype=object)
        cfg = Config(
            feature_types={0: "categorical_ordinal", 1: "numeric"},
            categorical_ordinal_values_order={0: ["a", "b", "c"]},
        )
        gower = Gower(cfg).fit(data)

        dist_baseline = gower(data[0], data[2])
        for _ in range(5):
            _ = gower.transform(data)
            dist = gower(data[0], data[2])
            assert pytest.approx(float(dist_baseline), rel=1e-12) == float(dist)


class TestIntegerDtypeRejected:
    """Config must reject integer data_type since NaN cannot be represented."""

    def test_config_rejects_int32(self) -> None:
        with pytest.raises(ValidationError):
            Config(feature_types={0: "numeric"}, data_type=np.int32)  # type: ignore[arg-type]

    def test_config_rejects_int64(self) -> None:
        with pytest.raises(ValidationError):
            Config(feature_types={0: "numeric"}, data_type=np.int64)  # type: ignore[arg-type]

    def test_config_accepts_float32(self) -> None:
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float32)
        assert cfg.data_type is np.float32

    def test_config_accepts_float64(self) -> None:
        cfg = Config(feature_types={0: "numeric"}, data_type=np.float64)
        assert cfg.data_type is np.float64


class TestFitValidation:
    def test_feature_type_beyond_the_data_is_rejected(self) -> None:
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        cfg = Config(feature_types={0: "numeric", 5: "numeric"})

        with pytest.raises(ValueError, match=r"references column index 5"):
            Gower(cfg).fit(data)

    def test_missing_ordinal_order_is_rejected(self) -> None:
        """Config guarantees the order exists; fit still refuses to guess."""
        data = np.array([["low"], ["high"]], dtype=object)
        cfg = Config(
            feature_types={0: "categorical_ordinal"},
            categorical_ordinal_values_order={0: ["low", "high"]},
        )
        gower = Gower(cfg)
        gower.categorical_ordinal_values_order = None

        with pytest.raises(ValueError, match=r"values order is missing"):
            gower.fit(data)

    @pytest.mark.parametrize("positions", [False, True])
    def test_named_feature_types_need_a_dataframe(self, positions: bool) -> None:
        """A bare array has no names, even if every position has a type too."""
        data = np.array([[1.0, 2.0], [3.0, 4.0]])
        cfg = Config(
            feature_types={0: "numeric", 1: "numeric", "a": "categorical_nominal"}
            if positions
            else {"a": "numeric", "b": "numeric"},
        )

        with pytest.raises(ValueError, match=r"feature_types.*DataFrame"):
            Gower(cfg).fit(data)
