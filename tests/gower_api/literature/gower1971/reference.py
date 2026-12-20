# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Exact reference for Gower (1971), https://doi.org/10.2307/2528823."""

from fractions import Fraction
from typing import Any

Column = list[Any]

PACKAGE_TYPE = {
    "dichotomous": "binary_asymmetric",
    "alternative": "binary_symmetric",
    "qualitative": "categorical_nominal",
    "quantitative": "numeric",
}


def gower_literal(
    columns: list[Column],
    kinds: list[str],
    weights: list[float] | None = None,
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
