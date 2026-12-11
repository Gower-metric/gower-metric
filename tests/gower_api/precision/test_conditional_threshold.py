# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""D'Orazio (2021), https://arxiv.org/abs/2101.02481.

Step one of conditional distances: the variables its threshold counts, and the
pairs that go on to step two.
"""

from typing import Literal

import numpy as np
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from tests.conftest import NUMPY_NUMERIC_TYPES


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
