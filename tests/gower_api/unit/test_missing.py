# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.similarity import calculate_similarity


def test_missing_values_skip_nan() -> None:
    """Test that missing values are handled correctly (ignored) in Gower similarity."""
    data = [
        [np.nan, "A"],
        [10.0, "A"],
        [np.nan, None],
    ]
    df = pd.DataFrame(data, columns=["num", "cat"])
    feature_types: dict[int | str, str] = {
        "num": "numeric",
        "cat": "categorical_nominal",
    }

    cfg = Config(
        feature_types=feature_types,
    )
    gower = Gower(cfg).fit(df)

    assert pytest.approx(gower(df.iloc[0], df.iloc[1]), rel=1e-6) == 0.0
    assert np.isnan(gower(df.iloc[0], df.iloc[2]))


@pytest.mark.parametrize("given_as", ["object", "boolean", "array"])
@pytest.mark.parametrize("kind", ["binary_asymmetric", "binary_symmetric"])
def test_pd_na_is_a_missing_binary_value(kind: str, given_as: str) -> None:
    """Gower (1971), https://doi.org/10.2307/2528823: the missing value as pd.NA."""
    df = pd.DataFrame(
        [
            [False, False, True, True],
            [True, True, True, pd.NA],
            [True, True, True, True],
        ],
        dtype="boolean" if given_as == "boolean" else object,
    )
    data = df.to_numpy() if given_as == "array" else df
    gower = Gower(Config(feature_types=dict.fromkeys(range(4), kind))).fit(data)
    # The similarities Gower prints for this table, for either binary kind.
    want = np.array([[1, 1 / 3, 1 / 2], [1 / 3, 1, 1], [1 / 2, 1, 1]])
    eps = float(np.finfo(np.float32).eps)
    similarity = calculate_matrix(gower, data, matrix_type="similarity")
    np.testing.assert_allclose(similarity, want, rtol=0, atol=eps)
    rows = [data[i] if given_as == "array" else df.iloc[i] for i in range(3)]
    pairs = [[calculate_similarity(gower, a, b) for b in rows] for a in rows]
    np.testing.assert_allclose(pairs, want, rtol=0, atol=eps)
