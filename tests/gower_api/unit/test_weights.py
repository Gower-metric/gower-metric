# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Tests for weights.py and for how fit and later calls treat the weights."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.weights.weights import get_weights
from tests.conftest import NUMPY_NUMERIC_TYPES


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
def test_weight_set_after_config_is_refused_at_fit(target: str) -> None:
    """Fit refuses a bad weight set on the model, or on the Config before the model."""
    cfg = Config(feature_types={0: "numeric", 1: "numeric"})
    if target == "Config":
        cfg.feature_weights = {0: 1.0, 1: -1.0}
    gower = Gower(cfg)
    if target == "Gower":
        gower.feature_weights = {0: 1.0, 1: -1.0}
    with pytest.raises(ValueError, match="finite and non-negative"):
        gower.fit(np.array([[0.0, 0.0], [1.0, 2.0]]))


@pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
@pytest.mark.parametrize("missing_strategy", ["ignore", "max_dist"])
def test_step_one_variables_of_weight_zero_count_as_removed(
    dtype: type[np.floating],
    missing_strategy: Literal["ignore", "max_dist"],
) -> None:
    """Step-one variables of weight 0 give the distances of the table without them."""
    step_one = ["categorical_nominal", "binary_symmetric", "binary_asymmetric"]
    types = dict(enumerate([*step_one, "categorical_nominal", *step_one, "numeric"]))
    rng = np.random.default_rng(0)
    raw = np.empty((12, 8), dtype=object)
    raw[:, [0, 3, 4]] = rng.choice(np.array(["A", "B"], dtype=object), size=(12, 3))
    raw[:, [1, 2, 5, 6]] = rng.integers(0, 2, size=(12, 4))
    raw[rng.random(raw.shape) < 0.1] = None
    raw[:, 7] = np.arange(12.0)
    # Missing values in each weight-0 column of row 2 and a shared absence of the
    # weight-0 binary asymmetric variable in rows 0, 1 and 5; rows 2 and 5 tie.
    raw[2, 4:7] = None
    raw[[0, 1, 5], 6] = 0
    # Row 0 against rows 1-5 and 8, step one against 1/4: 0.3, 0.25, 0.1, 0 or 0.3
    # (max_dist) with a kept value missing, 0.25, and likewise 1.25 / 4.5 or 0.35.
    raw[[0, 1, 2, 3, 4, 5, 8], :4] = [
        ["A", 0, 1, "A"],
        ["A", 0, 1, "B"],
        ["A", 0, 0, "A"],
        ["B", 0, 1, "A"],
        ["A", 0, 1, None],
        ["A", 0, 0, "A"],
        [None, 0, 0, "A"],
    ]
    weights = {0: 0.5, 1: 1.75, 2: 1.25, 3: 1.5}

    def fitted(columns: list[int], feature_weights: dict[int, float]) -> Gower:
        cfg = Config(
            feature_types={i: types[c] for i, c in enumerate(columns)},
            feature_weights=feature_weights,
            conditional_distances=True,
            missing_strategy=missing_strategy,
            data_type=dtype,
        )
        return Gower(cfg).fit(raw[:, columns])

    weighted = fitted(list(range(8)), weights | dict.fromkeys([4, 5, 6], 0.0))
    kept = [0, 1, 2, 3, 7]
    expected = calculate_matrix(fitted(kept, weights), raw[:, kept])
    at_one = [True, False, False, missing_strategy == "max_dist", False, True]
    assert list(expected[0, [1, 2, 3, 4, 5, 8]] == 1) == at_one
    np.testing.assert_array_equal(calculate_matrix(weighted, raw), expected)
