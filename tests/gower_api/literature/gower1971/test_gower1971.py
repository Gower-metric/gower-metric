# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Gower (1971), https://doi.org/10.2307/2528823.

Not checked, as the package does not implement them: weights that depend on
the values compared, and the hierarchic coefficients.
"""

import functools
import itertools
from fractions import Fraction

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import calculate_matrix
from gower_metric.utils.similarity import calculate_similarity
from tests.conftest import NUMPY_NUMERIC_TYPES
from tests.gower_api.literature.gower1971.reference import (
    PACKAGE_TYPE,
    Column,
    gower_literal,
)

FloatTable = npt.NDArray[np.float64]


class TestGower1971LiteralCoefficient:
    """The kernel against the coefficient as Gower describes it."""

    @staticmethod
    def _exact(
        columns: list[Column],
        kinds: list[str],
        weights: list[float] | None = None,
    ) -> FloatTable:
        """Return Gower's S_ij for every pair, NaN where it is undefined."""
        return np.array(gower_literal(columns, kinds, weights), dtype=np.float64)

    @staticmethod
    def _primary_and_secondary(m: int, n: int, s: int, k: int) -> list[Column]:
        """Return one primary, m secondary and n other characters of X, Y, Z and W."""
        # X and Y agree on s secondary characters, X and Z on k of the others.
        secondary: list[Column] = [[True, i < s, None, None] for i in range(m)]
        others: list[Column] = [[True, i < k, i < k, True] for i in range(n)]
        return [[True, True, False, False], *secondary, *others]

    @staticmethod
    def _check(
        columns: list[Column],
        kinds: list[str],
        want: FloatTable,
        dtype: type[np.floating],
        *,
        pairs: bool,
        weights: list[float] | None = None,
        numbers: bool = False,
    ) -> npt.NDArray[np.floating]:
        """Compare the package's outputs with `want`; return its similarity matrix."""
        # Names count down and types come in reverse, so they must match by name.
        names = [f"c{len(kinds) - k}" for k in range(len(kinds))]
        # As numbers, + (True) is 1 and - (False) is 0.
        df = pd.DataFrame(
            {
                name: pd.Series(
                    [np.nan if v is None else v for v in column],
                    dtype=float if kind == "quantitative" or numbers else object,
                )
                for name, column, kind in zip(names, columns, kinds, strict=True)
            },
        )
        feature_types: dict[int | str, str] = {
            name: PACKAGE_TYPE[kind]
            for name, kind in reversed(list(zip(names, kinds, strict=True)))
        }
        # Weights go by column position, rotated: a third order from three columns on.
        positions = list(enumerate(weights or []))
        config = Config(
            feature_types=feature_types,
            feature_weights=dict(positions[1:] + positions[:1]),
            data_type=dtype,
        )
        gower = Gower(config).fit(df)
        v = len(kinds)
        eps = float(np.finfo(dtype).eps)
        sums = float(np.finfo(np.float32 if dtype is np.float16 else dtype).eps)
        close = functools.partial(
            np.testing.assert_allclose,
            rtol=0,
            atol=3 * eps + (v if weights else v / 4) * sums,
            equal_nan=True,
        )

        n = len(df)
        k = max(1, n // 3)
        encoded = np.ascontiguousarray(gower.transform(df), dtype=dtype)
        got = calculate_matrix(gower, df, matrix_type="similarity")
        close(got, want)
        close(calculate_matrix(gower, encoded, matrix_type="similarity"), want)
        # The package's distance is 1 minus the similarity.
        close(calculate_matrix(gower, df), 1 - want)
        close(
            calculate_matrix(gower, df.iloc[::-1], Y=df, matrix_type="similarity"),
            want[::-1],
        )
        # Ranges come from the fitted table, even when only some rows are compared.
        close(
            calculate_matrix(
                gower,
                df.iloc[:k],
                Y=df.iloc[k : 2 * k + 1],
                matrix_type="similarity",
            ),
            want[:k, k : 2 * k + 1],
        )
        # A tall X against a short Y and back.
        close(
            calculate_matrix(gower, df, Y=df.iloc[:k], matrix_type="similarity"),
            want[:, :k],
        )
        close(
            calculate_matrix(gower, df.iloc[:k], Y=df, matrix_type="similarity"),
            want[:k],
        )
        if pairs:
            records = df.to_numpy()
            tuples = list(df.itertuples(index=False))
            series = [df.iloc[i] for i in range(n)]
            for rows in (records, encoded, tuples, series):
                fresh = Gower(config).fit(df)
                close([[fresh(a, b) for b in rows] for a in rows], 1 - want)
            close(
                [[calculate_similarity(gower, a, b) for b in records] for a in records],
                want,
            )
        return got

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_the_published_primary_and_secondary_characters(
        self,
        dtype: type[np.floating],
    ) -> None:
        for m, n in itertools.product(range(4), range(1, 4)):
            for s, k in itertools.product(range(m + 1), range(n + 1)):
                columns = self._primary_and_secondary(m, n, s, k)
                kinds = ["alternative"] * len(columns)
                want = self._exact(columns, kinds)
                x, y, z, w = range(4)
                assert want[x, y] == (1 + s + k) / (1 + m + n)
                assert want[w, y] == want[x, z] == k / (1 + n)
                assert want[w, z] == (1 + k) / (1 + n)
                got = self._check(columns, kinds, want, dtype, pairs=True)
                assert got[w, z] > got[w, y] == got[x, z]
                if m == 0:
                    assert got[x, y] == got[w, z]
                else:
                    margin = Fraction(1 + s, m) - Fraction(k, n + 1)
                    assert np.sign(got[x, y] - got[x, z]) == np.sign(float(margin))

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("unit", ["one", "smallest", "largest"])
    def test_the_published_weight_of_a_primary_character(
        self,
        unit: str,
        dtype: type[np.floating],
    ) -> None:
        """Weight m + 1 against 1, also in units at either end of the float range."""
        info = np.finfo(dtype)
        scale = {
            "one": 1.0,
            "smallest": float(info.smallest_subnormal),
            "largest": 2.0 ** (info.maxexp - 3),
        }[unit]
        for m, n in itertools.product(range(4), range(1, 4)):
            for s, k in itertools.product(range(m + 1), range(n + 1)):
                columns = self._primary_and_secondary(m, n, s, k)
                kinds = ["alternative"] * len(columns)
                weights = [m + 1.0, *[1.0] * (m + n)]
                want = self._exact(columns, kinds, weights)
                x, y, z, w = range(4)
                assert want[x, y] == (m + 1 + s + k) / (2 * m + 1 + n)
                assert want[w, y] == want[x, z] == k / (m + 1 + n)
                assert want[w, z] == (m + 1 + k) / (m + 1 + n)
                scaled = [weight * scale for weight in weights]
                got = self._check(
                    columns,
                    kinds,
                    want,
                    dtype,
                    pairs=True,
                    weights=scaled,
                )
                assert got[w, z] > got[w, y] == got[x, z]
                assert got[x, y] > got[x, z]
                if m == 0:
                    assert got[x, y] == got[w, z]
                else:
                    margin = Fraction(m + 1 + k, m + 1 + n) - Fraction(s, m)
                    assert np.sign(got[w, z] - got[x, y]) == np.sign(float(margin))

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("numbers", [False, True], ids=["bools", "numbers"])
    def test_a_dichotomous_character_alone_gives_its_published_scores(
        self,
        numbers: bool,
        dtype: type[np.floating],
    ) -> None:
        """Absent in both is not compared, so S is undefined for any such pair."""
        first, second = [True, True, False, False], [True, False, True, False]
        score, validity = np.array([1, 0, 0, 0]), np.array([1, 1, 1, 0])
        column = second + first
        by_values = dict(
            zip(
                zip(first, second, strict=True),
                np.where(validity, score, np.nan),
                strict=True,
            ),
        )
        want = np.array([[by_values[a, b] for b in column] for a in column])
        columns: list[Column] = [column]
        np.testing.assert_array_equal(self._exact(columns, ["dichotomous"]), want)
        self._check(columns, ["dichotomous"], want, dtype, pairs=True, numbers=numbers)

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("numbers", [False, True], ids=["bools", "numbers"])
    @pytest.mark.parametrize("kind", ["dichotomous", "alternative"])
    @pytest.mark.parametrize(
        ("value", "matrix"),
        [
            (None, [[1, 1 / 3, 1 / 2], [1 / 3, 1, 1], [1 / 2, 1, 1]]),
            (True, [[1, 1 / 2, 1 / 2], [1 / 2, 1, 1], [1 / 2, 1, 1]]),
            (False, [[1, 1 / 4, 1 / 2], [1 / 4, 1, 3 / 4], [1 / 2, 3 / 4, 1]]),
        ],
        ids=["missing", "present", "absent"],
    )
    def test_the_published_example_with_a_missing_value(
        self,
        value: bool | None,
        matrix: list[list[float]],
        kind: str,
        numbers: bool,
        dtype: type[np.floating],
    ) -> None:
        """Three individuals, with one value missing and then filled in either way."""
        individuals = [
            [False, False, True, True],
            [True, True, True, value],
            [True, True, True, True],
        ]
        columns: list[Column] = [list(c) for c in zip(*individuals, strict=True)]
        want = np.array(matrix)
        np.testing.assert_array_equal(self._exact(columns, [kind] * 4), want)
        self._check(columns, [kind] * 4, want, dtype, pairs=True, numbers=numbers)
