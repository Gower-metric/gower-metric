# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for build_cpp_config - picks the native config class by data dtype."""

from collections.abc import Callable
from typing import Any, ClassVar, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.cpp_middleware import config_builder
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import EDUCATION_LEVELS, generate_mixed_df
from tests.cpp.conftest import (
    FEATURE_TYPES,
    MISSING_STRATEGIES,
    MIXED_FEATURE_TYPES,
    NativeConfig,
    NativeConfigData,
)

N_MIXED_FEATURES = len(MIXED_FEATURE_TYPES)


def _cpp(gower: Gower) -> NativeConfig:
    """Return the built native config, narrowed from None for the type checker."""
    cfg = gower.cpp_config
    assert cfg is not None
    return cfg


def _encoded_rows(
    gower: Gower,
    df: pd.DataFrame,
    dtype: type[np.floating],
) -> npt.NDArray[np.floating]:
    """transform(df) as a C-contiguous array the native engine accepts."""
    return np.ascontiguousarray(np.asarray(gower.transform(df)), dtype=dtype)


class TestBuiltFromFittedGower:
    def test_built_after_fit(
        self,
        make_gower: Callable[..., Gower],
        expected_config_cls: type,
    ) -> None:
        cfg = make_gower().cpp_config
        assert cfg is not None
        assert isinstance(cfg, expected_config_cls)

    def test_n_features(self, make_gower: Callable[..., Gower]) -> None:
        gower = make_gower()
        assert _cpp(gower).n_features == gower.n_feats == N_MIXED_FEATURES

    def test_feature_weights_match_gower(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        gower = make_gower()
        np.testing.assert_allclose(
            np.asarray(_cpp(gower).feature_weights),
            gower.weights,
            rtol=1e-2,
        )


class TestRangesAndBandwidths:
    def test_ranges_only_on_numeric_and_ratio(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        gower = make_gower()
        ranges = np.asarray(_cpp(gower).ranges)
        scaled = sorted({*gower.numeric_indices, *gower.ratio_scale_indices})
        assert np.flatnonzero(ranges).tolist() == scaled

    def test_no_bandwidths_without_discretization(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        assert not np.any(np.asarray(_cpp(make_gower()).bandwidths))

    def test_bandwidths_only_on_numeric_and_ratio_with_silverman(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        gower = make_gower(discretization="silverman")
        bandwidths = np.asarray(_cpp(gower).bandwidths)
        scaled = sorted({*gower.numeric_indices, *gower.ratio_scale_indices})
        assert np.flatnonzero(bandwidths).tolist() == scaled


class TestCoverageValidation:
    def test_partial_feature_types_raises(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(32, rng)
        feature_types = {k: v for k, v in MIXED_FEATURE_TYPES.items() if k != "Birth"}
        gower = Gower(
            Config(
                feature_types=feature_types,
                data_type=dtype,
                categorical_ordinal_values_order={"Education": EDUCATION_LEVELS},
            ),
        )
        with pytest.raises(ValueError, match="no type for column"):
            gower.fit(df)


class TestNativeValidation:
    """configure_arguments / string_to_* guards."""

    @pytest.mark.parametrize("feature_type", FEATURE_TYPES)
    def test_each_feature_type_accepted(
        self,
        feature_type: str,
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        cfg = expected_config_cls()
        cfg.configure_arguments(make_config_data((feature_type,)))
        assert cfg.n_features == 1

    def test_invalid_feature_type_raises(
        self,
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        data = make_config_data(("numeric", "not_a_feature_type"))
        with pytest.raises(ValueError, match="Invalid feature type"):
            expected_config_cls().configure_arguments(data)

    @pytest.mark.parametrize("strategy", MISSING_STRATEGIES)
    def test_valid_missing_strategies(
        self,
        strategy: str,
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        data = make_config_data()
        data.missing_strategy = strategy
        cfg = expected_config_cls()
        cfg.configure_arguments(data)
        assert cfg.n_features == 2

    def test_invalid_missing_strategy_raises(
        self,
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        data = make_config_data()
        data.missing_strategy = "bogus"
        with pytest.raises(ValueError, match="Invalid missing strategy"):
            expected_config_cls().configure_arguments(data)

    def test_failed_configure_leaves_no_half_written_config(
        self,
        dtype: type[np.floating],
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        data = make_config_data()
        data.missing_strategy = "bogus"  # raised after the feature types are set
        cfg = expected_config_cls()
        with pytest.raises(ValueError, match="Invalid missing strategy"):
            cfg.configure_arguments(data)

        assert cfg.n_features == 0
        assert (cfg.feature_weights, cfg.ranges, cfg.bandwidths) == ([], [], [])
        with pytest.raises(ValueError, match="n_features"):
            cfg.calculate_distance(np.zeros(2, dtype=dtype), np.ones(2, dtype=dtype))

    @pytest.mark.parametrize(
        ("field", "message"),
        [
            ("feature_weights", "feature_weights length"),
            ("step_one_weights", "step_one_weights length"),
            ("ranges", "ranges length"),
            ("bandwidths", "bandwidths length"),
            ("lower", "lower and upper"),
            ("upper", "lower and upper"),
            ("conditional_distances_threshold_coeff", "at least 1"),
        ],
    )
    def test_failed_early_check_keeps_the_config(
        self,
        field: str,
        message: str,
        dtype: type[np.floating],
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        good = make_config_data()
        good.ranges = np.full(2, 2.0, dtype=dtype)  # so a partial write would show
        cfg = expected_config_cls()
        cfg.configure_arguments(good)
        bad = make_config_data()  # rejected by validate(), before the try that resets
        if field == "conditional_distances_threshold_coeff":
            bad.conditional_distances_threshold_coeff = 0
        else:
            setattr(bad, field, np.ones(3, dtype=dtype))  # wrong length
        with pytest.raises(ValueError, match=message):
            cfg.configure_arguments(bad)

        assert cfg.n_features == 2
        x, y = np.zeros(2, dtype=dtype), np.ones(2, dtype=dtype)
        assert cfg.calculate_distance(x, y) == 0.5

    def test_weights_length_mismatch_raises(
        self,
        dtype: type[np.floating],
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        data = make_config_data()
        data.feature_weights = np.ones(1, dtype=dtype)
        with pytest.raises(ValueError, match="feature_weights length"):
            expected_config_cls().configure_arguments(data)


class TestRangeAndBandwidthValues:
    """build_cpp_config copies the fitted scale params into the right slots."""

    def test_ranges_values_match_fitted(self, make_gower: Callable[..., Gower]) -> None:
        gower = make_gower()
        ranges = np.asarray(_cpp(gower).ranges)
        for pos, j in enumerate(gower.numeric_indices):
            assert ranges[j] == pytest.approx(gower.numeric_ranges[pos], rel=1e-2)
        for pos, j in enumerate(gower.ratio_scale_indices):
            assert ranges[j] == pytest.approx(gower.ratio_ranges[pos], rel=1e-2)

    def test_bandwidths_values_match_fitted_silverman(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        gower = make_gower(discretization="silverman")
        bandwidths = np.asarray(_cpp(gower).bandwidths)
        for pos, j in enumerate(gower.numeric_indices):
            assert bandwidths[j] == pytest.approx(gower._h_numeric[pos], rel=1e-2)
        for pos, j in enumerate(gower.ratio_scale_indices):
            assert bandwidths[j] == pytest.approx(gower._h_ratio[pos], rel=1e-2)

    def test_bandwidths_present_with_knn(
        self,
        make_gower: Callable[..., Gower],
    ) -> None:
        gower = make_gower(discretization="knn")
        bandwidths = np.asarray(_cpp(gower).bandwidths)
        scaled = sorted({*gower.numeric_indices, *gower.ratio_scale_indices})
        assert np.flatnonzero(bandwidths).tolist() == scaled


class TestFeatureWeights:
    def test_uniform_weights_all_ones(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(16, rng)
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                feature_weights="uniform",
                data_type=dtype,
                categorical_ordinal_values_order={"Education": EDUCATION_LEVELS},
            ),
        ).fit(df)
        weights = np.asarray(_cpp(gower).feature_weights)
        assert weights.tolist() == [1.0] * N_MIXED_FEATURES

    def test_custom_weights_carried(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(16, rng)
        weights = {i: float(i + 2) for i in range(N_MIXED_FEATURES)}
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                feature_weights=weights,
                data_type=dtype,
                categorical_ordinal_values_order={"Education": EDUCATION_LEVELS},
            ),
        ).fit(df)
        np.testing.assert_allclose(
            np.asarray(_cpp(gower).feature_weights),
            np.asarray([weights[i] for i in range(N_MIXED_FEATURES)]),
            rtol=1e-2,
        )


class TestExcludedColumnsNotSent:
    """C++ gets no codes, counts or bounds of a column it never reads."""

    def test_no_codes_counts_or_bounds_of_an_excluded_column(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        df = pd.DataFrame(
            {
                "x": [0.0, 1.0, 2.0],
                "b": pd.Series([np.nan] * 3, dtype=object),
                "o": ["lo"] * 3,
                "c": [2.0] * 3,
            },
        )
        cfg = Config(
            feature_types={
                "x": "numeric",
                "b": "binary_symmetric",
                "o": "categorical_ordinal",
                "c": "numeric",
            },
            categorical_ordinal_values_order={"o": ["lo", "hi"]},
        )
        with pytest.warns(UserWarning, match="Excluded"):
            gower = Gower(cfg).fit(df)
        sent: list[Any] = []

        class Capture:
            def configure_arguments(self, data: Any) -> None:
                sent.append(data)

        size = np.dtype(gower.data_type).itemsize
        pair = (Capture, config_builder.CLASSES_BY_ITEMSIZE[size][1])
        monkeypatch.setitem(config_builder.CLASSES_BY_ITEMSIZE, size, pair)
        config_builder.build_cpp_config(gower)
        assert gower.excluded_features == [1, 2, 3]
        assert not {*sent[0].category_values, *sent[0].ordinal_counts} & {1, 2}
        assert (sent[0].lower[3], sent[0].upper[3]) == (-np.inf, np.inf)


class TestConfigFieldsCarried:
    """Engine-relevant Config fields reach the native config via build_cpp_config."""

    def test_conditional_distances_carried(self, dtype: type[np.floating]) -> None:
        df = pd.DataFrame(
            {"n": [0.0, 1.0, 5.0], "c1": ["a", "b", "a"], "c2": ["p", "q", "p"]},
        )
        ft: dict[int | str, str] = {
            "n": "numeric",
            "c1": "categorical_nominal",
            "c2": "categorical_nominal",
        }
        plain = Gower(Config(feature_types=ft, data_type=dtype)).fit(df)
        cond = Gower(
            Config(feature_types=ft, data_type=dtype, conditional_distances=True),
        ).fit(df)
        rows = _encoded_rows(plain, df, dtype)
        assert _cpp(cond).calculate_distance(rows[0], rows[1]) == pytest.approx(1.0)
        assert _cpp(plain).calculate_distance(rows[0], rows[1]) != pytest.approx(1.0)

    def test_calc_type_podani_carried(self, dtype: type[np.floating]) -> None:
        df = pd.DataFrame({"g": ["a", "b", "b", "b", "c"]})
        order: dict[int | str, list[str]] = {"g": ["a", "b", "c"]}
        ft: dict[int | str, str] = {"g": "categorical_ordinal"}
        kauf = Gower(
            Config(
                feature_types=ft,
                categorical_ordinal_values_order=order,
                categorical_ordinal_calculation_type="kaufman",
                data_type=dtype,
            ),
        ).fit(df)
        pod = Gower(
            Config(
                feature_types=ft,
                categorical_ordinal_values_order=order,
                categorical_ordinal_calculation_type="podani",
                data_type=dtype,
            ),
        ).fit(df)
        rows = _encoded_rows(kauf, df, dtype)
        assert _cpp(kauf).calculate_distance(rows[0], rows[1]) == pytest.approx(0.5)
        assert _cpp(pod).calculate_distance(rows[0], rows[1]) == pytest.approx(0.25)

    def test_missing_strategy_carried(self, dtype: type[np.floating]) -> None:
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", "x", "z"]})
        ft: dict[int | str, str] = {"a": "numeric", "b": "categorical_nominal"}
        ignore = Gower(
            Config(feature_types=ft, data_type=dtype, missing_strategy="ignore"),
        ).fit(df)
        max_dist = Gower(
            Config(feature_types=ft, data_type=dtype, missing_strategy="max_dist"),
        ).fit(df)
        rows = _encoded_rows(ignore, df, dtype)
        x = rows[0].copy()
        x[0] = np.nan
        assert _cpp(ignore).calculate_distance(x, rows[1]) == pytest.approx(0.0)
        assert _cpp(max_dist).calculate_distance(x, rows[1]) == pytest.approx(0.5)


class TestDiscretizationConfigCarried:
    """Discretization fields introduced in the scale_window refactor reach the engine."""

    def _fit(
        self,
        df: pd.DataFrame,
        dtype: type[np.floating],
        **cfg_kwargs: Any,
    ) -> Gower:
        cfg = Config(
            feature_types=dict(MIXED_FEATURE_TYPES),
            data_type=dtype,
            categorical_ordinal_values_order={"Education": EDUCATION_LEVELS},
            **cfg_kwargs,
        )
        return Gower(cfg).fit(df)

    def test_silverman_constant_scales_bandwidths(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(64, rng)
        base = self._fit(df, dtype, discretization="silverman")
        doubled = self._fit(
            df,
            dtype,
            discretization="silverman",
            silverman_constant=2.12,
        )
        b_base = np.asarray(_cpp(base).bandwidths, dtype=np.float64)
        b_doubled = np.asarray(_cpp(doubled).bandwidths, dtype=np.float64)
        nonzero = b_base != 0
        assert nonzero.any()
        np.testing.assert_allclose(b_doubled[nonzero] / b_base[nonzero], 2.0, rtol=1e-2)

    def test_k_neighbors_changes_knn_bandwidths(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(64, rng)
        small_k = self._fit(df, dtype, discretization="knn", k_neighbors=2)
        large_k = self._fit(df, dtype, discretization="knn", k_neighbors=32)
        b_small = np.asarray(_cpp(small_k).bandwidths, dtype=np.float64)
        b_large = np.asarray(_cpp(large_k).bandwidths, dtype=np.float64)
        nonzero = b_large != 0
        assert nonzero.any()
        assert np.all(b_large[nonzero] > b_small[nonzero])

    def test_knn_default_k_matches_sqrt_n(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(64, rng)
        default_k = self._fit(df, dtype, discretization="knn")
        explicit_k = self._fit(df, dtype, discretization="knn", k_neighbors=8)
        np.testing.assert_allclose(
            np.asarray(_cpp(default_k).bandwidths, dtype=np.float64),
            np.asarray(_cpp(explicit_k).bandwidths, dtype=np.float64),
            rtol=1e-6,
        )


class TestGroupedKernelSemantics:
    """Corners the type-grouped kernel has to preserve."""

    def test_raise_error_wins_over_conditional_short_circuit(
        self,
        dtype: type[np.floating],
    ) -> None:
        df = pd.DataFrame(
            {
                "n": [0.0, 1.0, 5.0, 9.0],
                "c1": ["a", "b", "a", "b"],
                "c2": ["p", "q", "p", "q"],
            },
        )
        ft: dict[int | str, str] = {
            "n": "numeric",
            "c1": "categorical_nominal",
            "c2": "categorical_nominal",
        }
        gower = Gower(
            Config(
                feature_types=ft,
                data_type=dtype,
                conditional_distances=True,
                missing_strategy="raise_error",
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        x = rows[0].copy()
        x[0] = np.nan
        with pytest.raises(ValueError, match="Missing values detected"):
            _cpp(gower).calculate_distance(x, rows[1])

    @pytest.mark.parametrize("change", ["empty weights", "excluded"])
    def test_p_cat_of_a_hand_built_config(
        self,
        change: str,
        dtype: type[np.floating],
        make_config_data: Callable[..., NativeConfigData],
        expected_config_cls: type,
    ) -> None:
        """Empty weights count every step-one variable; excluded ones do not count."""
        grid = np.mgrid[0:2, 0:2, 0:2, 0:2].reshape(4, -1).T / [1, 1, 1, 2]
        rows = grid.astype(dtype)

        def distances(n_nominal: int, columns: list[int], **fields: Any) -> list[float]:
            types = ("categorical_nominal",) * n_nominal + ("numeric",)
            data = make_config_data(types, conditional_distances=True)
            for name, value in fields.items():
                setattr(data, name, value)
            cfg = expected_config_cls()
            cfg.configure_arguments(data)
            x = rows[0, columns]
            return [float(cfg.calculate_distance(x, y[columns])) for y in rows]

        if change == "empty weights":
            got = distances(3, [0, 1, 2, 3], feature_weights=np.empty(0, dtype=dtype))
            assert got == distances(3, [0, 1, 2, 3])
        else:
            got = distances(3, [0, 1, 2, 3], excluded_features=[2])
            assert got == distances(2, [0, 1, 3])
        # A pair that differs on more than one counted nominal variable gets 1.
        assert got.count(1.0) == (8 if change == "empty weights" else 4)

    @pytest.mark.parametrize("strategy", ["ignore", "max_dist"])
    def test_joint_absence_excluded_under_every_missing_strategy(
        self,
        strategy: Literal["ignore", "max_dist"],
        dtype: type[np.floating],
    ) -> None:
        df = pd.DataFrame({"a": [1.0, 0.0, 1.0, 0.0], "b": [0, 1, 0, 1]})
        ft: dict[int | str, str] = {"a": "numeric", "b": "binary_asymmetric"}
        gower = Gower(
            Config(feature_types=ft, data_type=dtype, missing_strategy=strategy),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        both_absent = rows[0].copy()
        both_absent[1] = 0.0
        other_absent = rows[0].copy()
        other_absent[1] = 0.0
        other_absent[0] = rows[2][0]
        numeric_only = abs(float(both_absent[0]) - float(other_absent[0])) / 1.0
        assert _cpp(gower).calculate_distance(
            both_absent,
            other_absent,
        ) == pytest.approx(numeric_only, abs=1e-3)


class TestBlockedMatrixMatchesScalarKernel:
    """matrix() runs a blocked column-major kernel, calculate_distance a scalar one."""

    ORDER: ClassVar[dict[int | str, list[str]]] = {"Education": EDUCATION_LEVELS}

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param({}, id="defaults"),
            pytest.param({"feature_weights": "uniform"}, id="uniform_weights"),
            pytest.param(
                {"feature_weights": {i: float(i + 1) for i in range(6)}},
                id="custom_weights",
            ),
            pytest.param({"missing_strategy": "max_dist"}, id="max_dist"),
            pytest.param({"discretization": "silverman"}, id="silverman"),
            pytest.param({"discretization": "knn"}, id="knn"),
            pytest.param(
                {"categorical_ordinal_calculation_type": "podani"},
                id="podani",
            ),
            pytest.param({"conditional_distances": True}, id="conditional"),
        ],
    )
    def test_matrix_matches_pairwise_distance(
        self,
        extra: dict[str, object],
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(48, rng)
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                data_type=dtype,
                out_of_range="clip",
                categorical_ordinal_values_order=dict(self.ORDER),
                # A parametrised kwargs bag cannot carry Config's per-field
                # literal types; the values themselves are all valid.
                **extra,  # type: ignore[arg-type]
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        matrix = np.asarray(calculate_matrix(gower, rows))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[calc(a, b) for b in rows] for a in rows],
            dtype=np.float64,
        )
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)

    def test_missing_values_match_pairwise_distance(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(40, rng)
        df.loc[df.index[::3], "Age"] = np.nan
        df.loc[df.index[::5], "Salary"] = np.nan
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                data_type=dtype,
                out_of_range="clip",
                missing_strategy="ignore",
                categorical_ordinal_values_order=dict(self.ORDER),
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        matrix = np.asarray(calculate_matrix(gower, rows))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[calc(a, b) for b in rows] for a in rows],
            dtype=np.float64,
        )
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)

    def test_live_podani_matches_pairwise_distance(
        self,
        dtype: type[np.floating],
    ) -> None:
        levels = ["a", "b", "c", "d", "e"]
        g = ["a", *["b"] * 3, *["c"] * 3, *["d"] * 3, "e"]
        df = pd.DataFrame({"g": g, "n": np.arange(len(g), dtype=float)})

        def fit(calc_type: Literal["kaufman", "podani"]) -> Gower:
            return Gower(
                Config(
                    feature_types={"g": "categorical_ordinal", "n": "numeric"},
                    categorical_ordinal_values_order={"g": levels},
                    categorical_ordinal_calculation_type=calc_type,
                    data_type=dtype,
                    out_of_range="clip",
                ),
            ).fit(df)

        gower = fit("podani")
        rows = _encoded_rows(gower, df, dtype)
        matrix = np.asarray(calculate_matrix(gower, rows))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[calc(a, b) for b in rows] for a in rows],
            dtype=np.float64,
        )
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)

        kaufman = np.asarray(calculate_matrix(fit("kaufman"), rows))
        assert not np.array_equal(matrix, kaufman)

    def test_cross_matrix_matches_pairwise_distance(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(60, rng)
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                data_type=dtype,
                out_of_range="clip",
                categorical_ordinal_values_order=dict(self.ORDER),
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        x_rows, y_rows = rows[:20], rows[20:]
        matrix = np.asarray(calculate_matrix(gower, x_rows, Y=y_rows))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[calc(a, b) for b in y_rows] for a in x_rows],
            dtype=np.float64,
        )
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)

    NO_ASYM: ClassVar[dict[int | str, str]] = {
        k: v for k, v in MIXED_FEATURE_TYPES.items() if v != "binary_asymmetric"
    }

    @pytest.mark.parametrize("poison", [False, True], ids=["nan_free", "with_nan"])
    def test_constant_denominator_matches_pairwise_distance(
        self,
        poison: bool,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(48, rng)[list(self.NO_ASYM)]
        gower = Gower(
            Config(
                feature_types=dict(self.NO_ASYM),
                data_type=dtype,
                out_of_range="clip",
                feature_weights={i: float(i + 1) for i in range(len(self.NO_ASYM))},
                categorical_ordinal_values_order=dict(self.ORDER),
            ),
        ).fit(df)
        rows = np.array(_encoded_rows(gower, df, dtype), copy=True)
        if poison:
            rows[0, 0] = np.nan
        matrix = np.asarray(calculate_matrix(gower, rows))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[calc(a, b) for b in rows] for a in rows],
            dtype=np.float64,
        )
        np.fill_diagonal(expected, 0.0)
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)

    def test_all_zero_weights_stay_undefined(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(16, rng)[list(self.NO_ASYM)]
        gower = Gower(
            Config(
                feature_types=dict(self.NO_ASYM),
                data_type=dtype,
                out_of_range="clip",
                feature_weights=dict.fromkeys(range(len(self.NO_ASYM)), 0.0),
                categorical_ordinal_values_order=dict(self.ORDER),
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        matrix = np.asarray(calculate_matrix(gower, rows))
        off_diagonal = ~np.eye(len(rows), dtype=bool)
        assert np.isnan(matrix[off_diagonal]).all()

    def test_similarity_matches_pairwise_distance(
        self,
        dtype: type[np.floating],
        rng: np.random.Generator,
    ) -> None:
        df = generate_mixed_df(40, rng)
        gower = Gower(
            Config(
                feature_types=dict(MIXED_FEATURE_TYPES),
                data_type=dtype,
                out_of_range="clip",
                categorical_ordinal_values_order=dict(self.ORDER),
            ),
        ).fit(df)
        rows = _encoded_rows(gower, df, dtype)
        matrix = np.asarray(calculate_matrix(gower, rows, matrix_type="similarity"))
        calc = _cpp(gower).calculate_distance
        expected = np.array(
            [[dtype(1.0 - calc(a, b)) for b in rows] for a in rows],
            dtype=np.float64,
        )
        np.fill_diagonal(expected, 1.0)
        np.testing.assert_array_equal(matrix.astype(np.float64), expected)


class TestBuilderEdgeCases:
    def test_all_categorical_ranges_all_zero(self, dtype: type[np.floating]) -> None:
        df = pd.DataFrame({"a": ["x", "y", "x"], "b": ["p", "q", "p"]})
        ft: dict[int | str, str] = {
            "a": "categorical_nominal",
            "b": "categorical_nominal",
        }
        gower = Gower(Config(feature_types=ft, data_type=dtype)).fit(df)
        assert not np.any(np.asarray(_cpp(gower).ranges))
        assert _cpp(gower).n_features == 2

    def test_builds_without_ordinal_feature(self, dtype: type[np.floating]) -> None:
        df = pd.DataFrame({"n": [1.0, 2.0], "c": ["a", "b"]})
        ft: dict[int | str, str] = {"n": "numeric", "c": "categorical_nominal"}
        gower = Gower(Config(feature_types=ft, data_type=dtype)).fit(df)
        assert _cpp(gower).n_features == 2
