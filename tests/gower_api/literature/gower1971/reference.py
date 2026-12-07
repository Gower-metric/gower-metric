# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Exact reference for Gower (1971), https://doi.org/10.2307/2528823."""

from fractions import Fraction
from typing import Any

import numpy as np

Column = list[Any]

PACKAGE_TYPE = {
    "dichotomous": "binary_asymmetric",
    "alternative": "binary_symmetric",
    "qualitative": "categorical_nominal",
    "quantitative": "numeric",
}


def gower_literal(
    columns: list[Column], kinds: list[str], weights: list[float] | None = None
) -> list[list[Fraction | None]]:
    """Return exact S_ij of every pair, weighted by w_k if given, None if undefined."""
    w = [Fraction(v) for v in weights or [1] * len(kinds)]
    exact = [
        [None if v is None else Fraction(v) for v in column]
        if kind == "quantitative"
        else column
        for column, kind in zip(columns, kinds, strict=True)
    ]
    ranges = {}  # R_k: range of the observed values, must be > 0
    for k, kind in enumerate(kinds):
        present = [v for v in exact[k] if v is not None]
        if kind == "quantitative" and present:
            ranges[k] = max(present) - min(present)

    n = len(columns[0])
    out: list[list[Fraction | None]] = [[None] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            scores, validity = Fraction(0), Fraction(0)
            for k, kind in enumerate(kinds):
                x_i, x_j = exact[k][i], exact[k][j]
                if x_i is None or x_j is None:
                    continue  # missing: cannot be compared
                if kind == "dichotomous":
                    if not (x_i or x_j):
                        continue  # absent in both: cannot be compared
                    s = Fraction(int(x_i and x_j))
                elif kind == "quantitative":
                    s = 1 - abs(x_i - x_j) / ranges[k]
                else:
                    s = Fraction(int(x_i == x_j))
                scores += s * w[k]
                validity += w[k]
            if validity:  # else 0/0: nothing compared, or only at weight 0
                out[i][j] = out[j][i] = scores / validity  # scores are symmetric
    return out


def random_table(
    rng: np.random.Generator,
    dtype: type[np.floating],
    n: int | None = None,
    kinds: list[str] | None = None,
    missing_rates: tuple[float, ...] = (0.0, 0.0, 0.1, 0.5),
) -> tuple[list[Column], list[str]]:
    """Draw a mixed table with missing values, ties and values rounded to `dtype`."""
    while True:
        size = int(rng.integers(2, 30)) if n is None else n
        drawn = kinds or (
            ["dichotomous"] * int(rng.integers(0, 3))
            + ["alternative"] * int(rng.integers(0, 3))
            + ["qualitative"] * int(rng.integers(0, 3))
            + ["quantitative"] * int(rng.integers(0, 3))
        )
        if not drawn:
            continue
        if kinds is None:
            rng.shuffle(drawn)
        columns: list[Column] = []
        for kind in drawn:
            values: Column
            if kind == "dichotomous":
                values = (rng.random(size) < rng.choice([0.1, 0.5, 0.9])).tolist()
            elif kind == "alternative":
                values = rng.choice(["left", "right"], size).tolist()
            elif kind == "qualitative":
                levels = ["a", "b", "c", "d", "e", "f"]
                values = rng.choice(levels[: rng.integers(1, 7)], size).tolist()
            else:
                sign = rng.choice([-1, 1], size)
                if (style := rng.integers(4)) == 0:
                    numbers = rng.integers(-200, 200, size) / 8
                elif style == 1:
                    tied = rng.integers(-200, 200, int(rng.integers(2, 4))) / 8
                    numbers = rng.choice(tied, size)
                elif style == 2:
                    scale = 2.0 ** rng.integers(-10, 5, size)
                    numbers = sign * rng.integers(1, 1024, size) * scale
                else:
                    numbers = sign * 10.0 ** rng.uniform(-4, 4, size)
                values = numbers.astype(dtype).astype(float).tolist()
            rate = rng.choice(missing_rates)
            columns.append([None if rng.random() < rate else v for v in values])
        # Every character observed, quantitative ones varying (R_k > 0).
        observed = [{v for v in column if v is not None} for column in columns]
        if all(
            len(values) >= (2 if kind == "quantitative" else 1)
            for values, kind in zip(observed, drawn, strict=True)
        ):
            return columns, drawn


def random_weights(
    rng: np.random.Generator, dtype: type[np.floating], count: int
) -> list[float]:
    """Draw w_k >= 0 rounded to `dtype`, with signed zeros, ties and wide ratios."""
    while True:
        if (style := rng.integers(4)) == 0:
            weights = np.full(count, rng.uniform(0.1, 10))
        else:
            if style == 1:
                weights = rng.integers(1, 4, count).astype(float)
            elif style == 2:
                weights = 2.0 ** rng.integers(-24, 10, count)
            else:
                weights = rng.uniform(0, 10, count)
            weights[rng.random(count) < 0.4] = rng.choice([0.0, -0.0])
        rounded = weights.astype(dtype)
        if rounded.any():  # at least one weight counts
            return [float(w) for w in rounded]
