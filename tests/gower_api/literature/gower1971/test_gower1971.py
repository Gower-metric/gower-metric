# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Gower (1971), https://doi.org/10.2307/2528823.

Not checked, as the package does not implement them: weights that depend on
the values compared, and the hierarchic coefficients.
"""

import functools
import itertools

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
    random_table,
    random_weights,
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
    def _path(columns: list[Column], kinds: list[str]) -> tuple[bool, bool]:
        """Return (has missing values, has dichotomous columns) for the table."""
        return any(None in column for column in columns), "dichotomous" in kinds

    @classmethod
    def _draw(
        cls,
        rng: np.random.Generator,
        dtype: type[np.floating],
        loop: tuple[bool, ...],
    ) -> tuple[list[Column], list[str]]:
        """Draw a small random table with the given `_path` flags."""
        while True:
            columns, kinds = random_table(rng, dtype)
            if cls._path(columns, kinds) == loop:
                return columns, kinds

    @staticmethod
    def _check(
        columns: list[Column],
        kinds: list[str],
        want: FloatTable,
        dtype: type[np.floating],
        *,
        pairs: bool,
        weights: list[float] | None = None,
    ) -> None:
        """Compare the package's matrices and single-pair calls with `want`."""
        # Names count down and types come in reverse, so they must match by name.
        names = [f"c{len(kinds) - k}" for k in range(len(kinds))]
        df = pd.DataFrame(
            {
                name: pd.Series(
                    [np.nan if v is None else v for v in column],
                    dtype=float if kind == "quantitative" else object,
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
        close(calculate_matrix(gower, df, matrix_type="similarity"), want)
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
        # A tall X against a short Y and back: these check how the matrix is tiled.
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

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_unweighted_coefficient_matches_the_reference(
        self,
        dtype: type[np.floating],
    ) -> None:
        rng = np.random.default_rng(1971)
        paths = set()
        defined = undefined = 0
        for _ in range(40):
            columns, kinds = random_table(rng, dtype)
            want = self._exact(columns, kinds)
            self._check(columns, kinds, want, dtype, pairs=True)
            paths.add(self._path(columns, kinds))
            undefined += int(np.isnan(want).sum())
            defined += want.size - int(np.isnan(want).sum())
        assert paths == {(False, False), (False, True), (True, False), (True, True)}
        assert defined > 5_000
        assert undefined > 500

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_weighted_coefficient_matches_the_reference(
        self,
        dtype: type[np.floating],
    ) -> None:
        rng = np.random.default_rng(6)
        for loop in itertools.product([False, True], repeat=2):
            unequal = 0
            for _ in range(10):
                columns, kinds = self._draw(rng, dtype, loop)
                weights = random_weights(rng, dtype, len(kinds))
                want = self._exact(columns, kinds, weights)
                self._check(columns, kinds, want, dtype, pairs=True, weights=weights)
                if 0 in weights and len(set(weights)) > 2:
                    unequal += 1
            # Every pair of `_path` flags needs unequal weights with a zero among them.
            assert unequal

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("end", ["smallest", "largest"])
    def test_only_the_ratios_of_the_weights_matter(
        self,
        end: str,
        dtype: type[np.floating],
    ) -> None:
        """Same S at either end of the float range: only ratios count in the formula."""
        rng = np.random.default_rng(3)
        info = np.finfo(dtype)
        # Scaling whole weights 0-7 by a power of two is exact: 1 lands on the
        # smallest float, 7 just under the largest.
        scale = {
            "smallest": float(info.smallest_subnormal),
            "largest": 2.0 ** (info.maxexp - 3),
        }[end]
        for loop in itertools.product([False, True], repeat=2):
            for _ in range(5):
                columns, kinds = self._draw(rng, dtype, loop)
                weights = [0.0]
                while not any(weights):
                    weights = rng.integers(0, 8, len(kinds)).astype(float).tolist()
                want = self._exact(columns, kinds, weights)
                scaled = [w * scale for w in weights]
                self._check(columns, kinds, want, dtype, pairs=True, weights=scaled)

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    @pytest.mark.parametrize("kind", list(PACKAGE_TYPE))
    def test_a_character_never_observed_drops_out(
        self,
        kind: str,
        dtype: type[np.floating],
    ) -> None:
        """No pair can be compared on it, so it adds nothing."""
        rng = np.random.default_rng(1)
        for _ in range(10):
            columns, kinds = random_table(rng, dtype)
            never: Column = [None] * len(columns[0])
            want = self._exact([*columns, never], [*kinds, kind])
            np.testing.assert_array_equal(want, self._exact(columns, kinds))
            self._check([*columns, never], [*kinds, kind], want, dtype, pairs=True)

    @pytest.fixture(
        scope="class",
        params=[
            # Rows, column kinds, missing rates, and whether some pairs have
            # nothing to compare.
            (
                257,
                ["dichotomous", "alternative", "qualitative", "quantitative"] * 2,
                (0.0, 0.5),
                False,
            ),
            (
                257,
                ["dichotomous", "dichotomous", "dichotomous", "quantitative"] * 2,
                (0.5,),
                True,
            ),
            (
                257,
                ["dichotomous", "alternative", "qualitative", "quantitative"] * 2,
                (0.0,),
                False,
            ),
            (
                257,
                ["alternative", "qualitative", "quantitative", "quantitative"] * 2,
                (0.0,),
                False,
            ),
            (513, ["dichotomous"] * 2, (0.0,), True),
        ],
        ids=[
            "missing",
            "undefined-pairs",
            "dichotomous-no-missing",
            "no-dichotomous-no-missing",
            "dichotomous-only-no-missing",
        ],
    )
    @classmethod
    def large_table(
        cls,
        request: pytest.FixtureRequest,
    ) -> tuple[list[Column], list[str], FloatTable]:
        """Draw a large table with its exact S, sized for threads and tile edges."""
        n, kinds, missing_rates, undefined = request.param
        # Big enough for the kernel to use threads, and one row past the
        # edge of its blocks.
        assert n**2 * len(kinds) >= 2**19
        assert n % 128 == 1
        rng = np.random.default_rng(257)
        # float16 values are exact in every float type, so one exact matrix
        # serves all three.
        columns, kinds = random_table(rng, np.float16, n, kinds, missing_rates)
        # Complete columns, columns with gaps, or both, as the rates ask.
        clean = {None not in column for column in columns}
        assert clean == {rate == 0 for rate in missing_rates}
        want = cls._exact(columns, kinds)
        assert np.isnan(want).any() == undefined
        return columns, kinds, want

    @pytest.mark.parametrize("dtype", NUMPY_NUMERIC_TYPES, ids=lambda t: t.__name__)
    def test_unweighted_coefficient_holds_on_large_tables(
        self,
        large_table: tuple[list[Column], list[str], FloatTable],
        dtype: type[np.floating],
    ) -> None:
        columns, kinds, want = large_table
        self._check(columns, kinds, want, dtype, pairs=False)
