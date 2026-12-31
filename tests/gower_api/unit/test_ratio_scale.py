# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import itertools

import numpy as np
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.discretization_types import silverman


def test_ratio_scale_range_ndarray() -> None:
    data = np.array([[1.0], [2.0], [3.0], [1.0]], dtype=float)

    cfg = Config(
        feature_types={0: "ratio_scale_interval"},
        scale_method="range",
    )
    gower = Gower(cfg).fit(data)

    expected = np.array(
        [
            [0.0, 0.5, 1.0, 0.0],
            [0.5, 0.0, 0.5, 0.5],
            [1.0, 0.5, 0.0, 1.0],
            [0.0, 0.5, 1.0, 0.0],
        ],
        dtype=float,
    )

    for i in range(data.shape[0]):
        for j in range(data.shape[0]):
            dist = gower(data[i], data[j])
            assert pytest.approx(dist, rel=1e-6) == expected[i, j]


def test_ratio_scale_uses_the_interquartile_range() -> None:
    data = np.arange(9.0).reshape(-1, 1)
    cfg = Config(feature_types={0: "ratio_scale_interval"}, scale_method="iqr")
    gower = Gower(cfg).fit(data)
    assert gower.ratio_ranges[0] == 4
    assert gower(data[0], data[2]) == 0.5


def test_ratio_scale_range_pandas() -> None:
    data = pd.DataFrame({"value": [1.0, 2.0, 3.0, 1.0]})

    cfg = Config(
        feature_types={"value": "ratio_scale_interval"},
        scale_method="range",
    )
    gower = Gower(cfg).fit(data)

    assert pytest.approx(gower(data.iloc[0], data.iloc[1]), rel=1e-6) == 0.5
    assert pytest.approx(gower(data.iloc[0], data.iloc[2]), rel=1e-6) == 1.0
    assert pytest.approx(gower(data.iloc[0], data.iloc[3]), rel=1e-6) == 0.0


def test_ratio_scale_discretization() -> None:
    # result >> h
    data = np.array([[0.0], [100.0], [200.0]], dtype=float)

    col = data[:, 0]
    manual_h = silverman.bandwidth(col)

    cfg = Config(
        feature_types={0: "ratio_scale_interval"},
        scale_method="range",
        discretization=silverman.NAME,
    )
    gs_discret = Gower(cfg).fit(data)

    assert isinstance(gs_discret._h_ratio, np.ndarray)
    assert gs_discret._h_ratio.shape == (1,)
    assert pytest.approx(gs_discret._h_ratio[0], rel=1e-6) == manual_h

    cfg2 = Config(
        feature_types={0: "ratio_scale_interval"},
        scale_method="range",
    )
    gs_plain = Gower(cfg2).fit(data)

    for xi, xj in itertools.product(data, data):
        d1 = gs_plain(xi, xj)
        d2 = gs_discret(xi, xj)
        assert pytest.approx(d2, rel=1e-6) == d1
