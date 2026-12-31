# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for weights.py and for how fit and later calls treat the weights."""

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.weights.weights import get_weights


def test_weights_none_returns_ones() -> None:
    w = get_weights(5, config=None)
    np.testing.assert_array_equal(w, np.ones(5))


def test_weights_uniform_string_returns_ones() -> None:
    w = get_weights(3, config="uniform")
    np.testing.assert_array_equal(w, np.ones(3))


def test_weights_dict_applies_values() -> None:
    w = get_weights(4, config={0: 2.0, 2.0: 0.5})
    assert w[0] == 2.0
    assert w[1] == 1.0
    assert w[2] == 0.5
    assert w[3] == 1.0


def test_weights_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="config must be None"):
        get_weights(3, config=42)  # type: ignore[arg-type]


def test_weights_index_out_of_bounds_raises() -> None:
    with pytest.raises(ValueError, match=r"out of bounds for 3 features"):
        get_weights(3, config={5: 2.0})


def test_a_text_key_is_a_column_name() -> None:
    """A weight goes to the column its key names, also when the name is a number."""
    data = pd.DataFrame({"1": [0, 1], "0": [0, 2], "b": [0, 3]})
    config = Config(
        feature_types=dict.fromkeys(data, "numeric"),
        feature_weights={"0": 3.0, "b": 2.0},
    )
    gower = Gower(config).fit(data)
    np.testing.assert_array_equal(gower.weights, [1, 3, 2])
    gower.fit(data[["b", "1", "0"]])
    np.testing.assert_array_equal(gower.weights, [2, 1, 3])


def test_a_text_key_finds_a_column_named_by_a_number() -> None:
    """Weights read from JSON have text keys, an array or a plain table has numbers."""
    np.testing.assert_array_equal(get_weights(2, {"0": 3.0}), [3, 1])
    np.testing.assert_array_equal(get_weights(2, {"0": 3.0}, [1, 0]), [1, 3])


@pytest.mark.parametrize(
    ("weights", "names", "message"),
    [
        ({"a": 1.0}, ["1", "0"], "'a' is the name of 0 columns"),
        ({"0": 1.0}, ["0", 0], "'0' is the name of 2 columns"),
        ({"0": 1.0, 1: 2.0}, ["1", "0"], "column 1 two weights"),
        ({None: 1.0}, None, "Invalid key None"),
    ],
)
def test_weights_key_without_a_column_of_its_own_raises(
    weights: dict[object, float],
    names: list[object] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        get_weights(2, config=weights, col_names=names)


@pytest.mark.parametrize("target", ["Config", "Gower"])
def test_weight_set_after_config_is_refused(target: str) -> None:
    """Check a changed weight when building the model or fitting it."""
    cfg = Config(feature_types={0: "numeric", 1: "numeric"})
    if target == "Config":
        cfg.feature_weights = {0: 1.0, 1: -1.0}
        with pytest.raises(ValueError, match="finite and non-negative"):
            Gower(cfg)
        return
    gower = Gower(cfg)
    gower.feature_weights = {0: 1.0, 1: -1.0}
    with pytest.raises(ValueError, match="finite and non-negative"):
        gower.fit(np.array([[0.0, 0.0], [1.0, 2.0]]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_small_weight_preserves_the_distance(dtype: type[np.floating]) -> None:
    """In D'Orazio (2021), [5], a single positive weight cancels out."""
    weight = float(np.finfo(dtype).tiny)
    X = np.array([0, weight, 1], dtype)[:, None]
    cfg = Config(
        feature_types={0: "numeric"},
        data_type=dtype,
        feature_weights={0: weight},
    )
    model = Gower(cfg).fit(X)

    assert model.weights[0] == weight
    assert model(X[0], X[1]) == X[1, 0]
    assert calculate_matrix(model, X)[0, 1] == X[1, 0]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_missing_large_weight_leaves_the_smaller_weights_in_proportion(
    dtype: type[np.floating],
) -> None:
    """The observed columns have weights in ratio 1:3. Only the first differs."""
    info = np.finfo(dtype)
    tiny = float(info.tiny)
    X = np.array([[0, 0, np.nan], [tiny, 0, 0], [1, 1, 1]], dtype)
    cfg = Config(
        feature_types=dict.fromkeys(range(3), "numeric"),
        feature_weights={0: tiny, 1: 3 * tiny, 2: float(info.max) / 2},
        data_type=dtype,
    )
    model = Gower(cfg).fit(X)

    assert model(X[0], X[1]) == tiny / 4
    assert calculate_matrix(model, X, Y=X[1:])[0, 0] == tiny / 4


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("n", [3, 4])
def test_two_products_together_round_up_to_the_smallest_distance(
    dtype: type[np.floating],
    n: int,
) -> None:
    """The numerator is just over 2*tiny, the denominator about 4/eps."""
    info = np.finfo(dtype)
    tiny, eps = float(info.tiny), float(info.eps)
    weights = [tiny, 2 * tiny, 4 / eps, float(info.max) / 2]
    X = np.array(
        [[0, 0, 0, np.nan], [1 / 8 + 3 * eps / 8, 15 / 16 + eps / 2, 0, 0], [1] * 4],
        dtype,
    )[:, :n]
    cfg = Config(
        feature_types=dict.fromkeys(range(n), "numeric"),
        feature_weights=dict(enumerate(weights[:n])),
        data_type=dtype,
    )
    model = Gower(cfg).fit(X)

    assert model(X[0], X[1]) == info.smallest_subnormal
    assert calculate_matrix(model, X)[0, 1] == info.smallest_subnormal
