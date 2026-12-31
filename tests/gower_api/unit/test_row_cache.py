# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Behaviour tests for the per-record encode cache used by ``Gower.__call__``."""

import copy
import multiprocessing
import os
import pickle
import signal
import warnings
import weakref
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from gower_metric import Config, Gower
from gower_metric.utils.matrix.distance import _NUMERIC_DTYPE_KINDS, calculate_matrix
from gower_metric.utils.row_cache import MAXSIZE_WIDTH, RowEncodeCache, _record_key
from gower_metric.utils.similarity import calculate_similarity
from gower_metric.utils.to_array import to_array

FEATURE_TYPES: dict[int | str, str] = {
    0: "numeric",
    1: "categorical_nominal",
    2: "binary_symmetric",
}


def _data(n: int = 12) -> npt.NDArray[np.generic]:
    rng = np.random.default_rng(seed=7)
    arr = np.empty((n, 3), dtype=object)
    arr[:, 0] = rng.random(n)
    arr[:, 1] = rng.choice(list("abc"), n)
    arr[:, 2] = rng.integers(0, 2, n)
    return arr


def _object_array(values: list[object]) -> npt.NDArray[np.object_]:
    """Build a record array preserving mixed types."""
    return np.array(values, dtype=object)


def _fitted(data: npt.NDArray[np.generic]) -> Gower:
    return Gower(Config(feature_types=FEATURE_TYPES)).fit(data)


def _call_in_forked_child() -> None:
    data = _data()
    gower = Gower(Config(feature_types=FEATURE_TYPES)).fit(data)
    for model in (gower, pickle.loads(pickle.dumps(gower))):  # noqa: S301
        cache = model._row_cache
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(cache._busy.setdefault, None, object()).result()
            pid = os.fork()
            if pid == 0:
                signal.alarm(20)  # ends a child that hangs
                model(data[0], data[1])
                os._exit(0 if len(cache) == 2 else 1)
            worker.submit(cache._busy.clear).result()
        assert os.waitpid(pid, 0)[1] == 0


@pytest.mark.parametrize("method", ["fit", "fit_transform"])
def test_refit_releases_the_old_cache(method: str) -> None:
    data = _data()
    model = _fitted(data)
    old = weakref.ref(model._row_cache)
    getattr(model, method)(data)
    assert old() is None


class _WithProperty(Gower):
    @property
    def missing_strategy(self) -> str:
        return self._missing

    @missing_strategy.setter
    def missing_strategy(self, value: str) -> None:
        self._missing = value


def test_copy_of_read_only_model_rebuilds_its_kernel() -> None:
    class Frozen(_WithProperty):
        def __setattr__(self, key: str, value: object) -> None:
            if self.is_fitted:
                raise AttributeError(key)
            super().__setattr__(key, value)

    data = _data()
    model = Frozen(Config(feature_types=FEATURE_TYPES)).fit(data)
    assert copy.deepcopy(model)(*data[:2]) == model(*data[:2])


def test_fitted_setting_backed_by_a_property() -> None:
    data = np.array([[0, 0], [1, np.nan], [1, 1]], dtype=np.float32)
    cfg = Config(
        feature_types={0: "numeric", 1: "numeric"},
        missing_strategy="max_dist",
    )
    model = _WithProperty(cfg).fit(data)
    model.missing_strategy = "ignore"
    assert model(data[1], data[1]) == 0
    assert copy.deepcopy(model)(*data[1:]) == 0.5


def test_changes_wait_for_the_next_fit_even_after_pickle() -> None:
    data = np.array([[0, 0], [1, np.nan], [1, 1]], dtype=np.float32)
    model = Gower(Config(feature_types={0: "numeric", 1: "numeric"})).fit(data)
    model.missing_strategy = "max_dist"
    model.data_type = np.float64
    model.skip_oor = True
    del model.feature_types[1]
    for gower in (model, pickle.loads(pickle.dumps(model))):  # noqa: S301
        np.testing.assert_array_equal(gower.transform(data), data)
        with pytest.raises(ValueError, match="Out-of-range"):
            gower.transform(data + 2)
        a, b = data[1:]
        assert gower(a, b) == 0
        assert isinstance(calculate_similarity(gower, a, b), np.float32)
        assert calculate_matrix(gower, data)[1, 2] == 0
        gower.feature_types[1] = "numeric"
        gower.fit(data)
        assert gower(a, b) == 0.5
        assert np.asarray(gower.transform(data + 2)).dtype == np.float64


class TestCacheIsInvisible:
    def test_repeated_calls_are_stable(self) -> None:
        data = _data()
        gower = _fitted(data)

        first = float(gower(data[0], data[1]))
        again = float(gower(data[0], data[1]))

        assert first == again

    def test_warm_cache_matches_cold_instance(self) -> None:
        data = _data()
        warm = _fitted(data)
        cold = _fitted(data)

        for i in range(len(data)):
            warm(data[i], data[(i + 1) % len(data)])

        for i in range(len(data)):
            for j in range(len(data)):
                assert float(warm(data[i], data[j])) == float(
                    cold(data[i], data[j]),
                )

    def test_pairwise_loop_matches_matrix(self) -> None:
        data = _data()
        gower = _fitted(data)

        n = len(data)
        looped = np.array(
            [[float(gower(data[i], data[j])) for j in range(n)] for i in range(n)],
        )

        np.testing.assert_array_equal(looped, calculate_matrix(gower, data))

    def test_records_with_nan_are_supported(self) -> None:
        data = _data()
        gower = _fitted(data)
        row = data[0].copy()
        row[0] = np.nan

        first = float(gower(row, data[1]))
        again = float(gower(row, data[1]))

        assert first == again
        assert not np.isnan(first)
        assert len(gower._row_cache) == 2

    def test_a_date_beside_its_code_is_right_before_and_after_other_calls(self) -> None:
        X = np.array([[np.datetime64(day, "D")] for day in range(1, 6)], dtype=object)
        gower = Gower(Config(feature_types={0: "numeric"}, data_type=np.float64)).fit(X)
        code: Any = gower.transform(X)[1]
        assert gower(X[0], code) == 0.25
        assert gower(X[0], X[0]) == gower(code, code) == 0
        assert gower(X[0], code) == 0.25

    def test_an_hour_that_repeats_is_two_instants(self) -> None:
        """Python calls both readings of 02:00 on the night of a clock change equal."""
        zone, night = ZoneInfo("Europe/Warsaw"), [(0, 0), (2, 0), (2, 1), (5, 0)]
        X: Any = [[datetime(2020, 10, 25, h, tzinfo=zone, fold=f)] for h, f in night]
        config = Config(feature_types={0: "numeric"}, data_type=np.float64)
        gower: Any = Gower(config).fit(X)
        want = [1, 4 / 6, 0.5, 0]
        assert [gower(X[3], row) for row in X] == want
        assert [gower(row, X[3]) for row in X] == want

    def test_self_distance_is_zero(self) -> None:
        """Both keys are identical, exercising the duplicate-key store path."""
        data = _data()
        gower = _fitted(data)

        assert float(gower(data[0], data[0])) == pytest.approx(0.0)


class TestFastPathsStayEquivalent:
    """The hot path trades library calls for cheaper equivalents."""

    @pytest.mark.parametrize(
        "dtype",
        [
            np.int32,
            np.uint8,
            np.float16,
            np.float64,
            np.complex128,
            np.bool_,
            object,
            np.str_,
            np.bytes_,
            "datetime64[s]",
            "timedelta64[s]",
            "V8",
        ],
    )
    def test_numeric_kinds_are_real_numbers(self, dtype: Any) -> None:
        """``timedelta64`` is the trap: NumPy files it under ``signedinteger``."""
        resolved = np.dtype(dtype)
        real = np.can_cast(resolved, float, "same_kind") and resolved.kind != "b"

        assert (resolved.kind in _NUMERIC_DTYPE_KINDS) == real

    @pytest.mark.parametrize("wrap", [list, pd.Series, _object_array])
    def test_record_key_matches_the_converted_record(
        self,
        wrap: Callable[[list[Any]], Any],
    ) -> None:
        """The key matches what the encoder reads from the raw record."""
        values = [1.0, "a", 0]
        record = wrap(values)

        via_conversion = tuple(to_array(record).reshape(1, -1)[0].tolist())

        assert _record_key(record) == via_conversion

    @pytest.mark.parametrize("wrap", [list, pd.Series, _object_array])
    def test_input_container_does_not_change_the_distance(
        self,
        wrap: Callable[[list[Any]], Any],
    ) -> None:
        data = _data()
        gower = _fitted(data)
        expected = float(gower(data[0], data[1]))

        wrapped_a = wrap(list(data[0]))
        wrapped_b = wrap(list(data[1]))

        assert float(gower(wrapped_a, wrapped_b)) == expected

    def test_one_row_frames_give_the_distances_of_their_rows(self) -> None:
        """Frames of one row differ in their values, not in their labels."""
        data = _data()
        data[1::2, 0] = data[::2, 0]  # the first value alone is not enough either
        frame = pd.DataFrame(data)
        gower = Gower(Config(feature_types=FEATURE_TYPES)).fit(frame)
        rows: list[Any] = [
            frame.iloc[[i]].reset_index(drop=True) for i in range(len(frame))
        ]

        pairs = [[gower(a, b) for b in rows] for a in rows]

        np.testing.assert_array_equal(pairs, calculate_matrix(gower, frame))
        assert len(gower._row_cache) > 0

    @pytest.mark.parametrize("read", [list, tuple])
    def test_a_label_in_a_list_may_be_a_tuple(self, read: Callable[..., Any]) -> None:
        """A record given as a list works like the same object array."""
        rows: list[object] = [[("a", "b"), 1.0], [("a", "b", "c"), 3.0]]
        table = _object_array(rows)
        types = {0: "categorical_nominal", 1: "numeric"}
        gower = Gower(Config(feature_types=types)).fit(table)

        assert gower(read(rows[0]), read(rows[1])) == gower(table[0], table[1]) == 1.0
        assert gower(read(rows[0]), table[0]) == 0.0


class TestCacheLifecycle:
    def test_a_busy_cache_does_not_block_another_thread(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        data = _data()
        model = _fitted(data)
        expected = model(*data[:2])
        entries = model._row_cache._entries
        move = entries.move_to_end

        def nested(key: Any) -> None:
            monkeypatch.setattr(entries, "move_to_end", move)
            assert worker.submit(model, *data[:2]).result(timeout=5) == expected
            assert model(*data[2:4]) == _fitted(data)(*data[2:4])
            move(key)

        monkeypatch.setattr(entries, "move_to_end", nested)
        with ThreadPoolExecutor(max_workers=1) as worker:
            assert model(*data[:2]) == expected
        assert len(entries) == 2

    @pytest.mark.parametrize("interrupt_at", [1, 2])
    def test_interrupt_while_claiming_the_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        interrupt_at: int,
    ) -> None:
        data = _data()
        model = _fitted(data)

        class Interrupt(dict[None, object]):
            calls = 0

            def setdefault(self, key: None, default: object = None, /) -> object:
                owner = super().setdefault(key, default)
                self.calls += 1
                if self.calls == interrupt_at:
                    raise KeyboardInterrupt
                return owner

        monkeypatch.setattr(model._row_cache, "_busy", Interrupt())
        with pytest.raises(KeyboardInterrupt):
            model(*data[:2])
        model(*data[:2])
        assert len(model._row_cache) == 2

    def test_interrupt_during_insertion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        data = _data()
        model = _fitted(data)
        cache = model._row_cache
        cache.maxsize = 2
        model(*data[:2])

        class Interrupted(OrderedDict[Any, Any]):
            def __setitem__(self, key: Any, value: Any) -> None:
                super().__setitem__(key, value)
                if self.armed:
                    raise KeyboardInterrupt

            armed = False

        entries = Interrupted(cache._entries)
        entries.armed = True
        monkeypatch.setattr(cache, "_entries", entries)
        with pytest.raises(KeyboardInterrupt):
            model(*data[2:4])
        assert len(cache) <= cache.maxsize
        entries.armed = False
        with ThreadPoolExecutor(max_workers=1) as worker:
            worker.submit(model, *data[4:6]).result(timeout=5)
        np.testing.assert_array_equal(
            list(entries.values()),
            model.transform(data[4:6]),
        )

    def test_cache_populates(self) -> None:
        data = _data()
        gower = _fitted(data)

        assert len(gower._row_cache) == 0
        gower(data[0], data[1])
        assert len(gower._row_cache) == 2

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
    def test_a_forked_child_does_not_wait_for_a_lost_thread(self) -> None:
        """A lock that a thread held during the fork is free in the child."""
        process = multiprocessing.get_context("spawn").Process(
            target=_call_in_forked_child,
        )
        process.start()
        process.join()
        assert process.exitcode == 0

    def test_refit_clears_cache(self) -> None:
        data = _data()
        gower = _fitted(data)
        gower(data[0], data[1])
        assert len(gower._row_cache) > 0

        gower.fit(data)

        assert len(gower._row_cache) == 0

    def test_refit_changes_results_rather_than_serving_stale_rows(self) -> None:
        """A refit on different data must not be masked by cached encodings."""
        train = _data()
        gower = _fitted(train)
        probe_a, probe_b = train[0], train[1]
        before = float(gower(probe_a, probe_b))

        widened = train.copy()
        widened[:, 0] = widened[:, 0].astype(float) * 100.0
        gower.fit(widened)

        after = float(gower(probe_a, probe_b))

        assert before != after

    def test_shallow_copy_has_its_own_empty_cache(self) -> None:
        data = _data()
        gower = _fitted(data)
        gower._row_cache.maxsize = 3
        expected = gower(data[0], data[1])

        other = copy.copy(gower)
        assert other._row_cache.maxsize == 3
        assert len(other._row_cache) == 0
        assert other(data[0], data[1]) == expected
        other(data[1], data[2])
        assert len(gower._row_cache) == 2

    def test_pickle_drops_cache_but_keeps_results(self) -> None:
        data = _data()
        gower = _fitted(data)
        expected = float(gower(data[0], data[1]))

        restored = pickle.loads(pickle.dumps(gower))  # noqa: S301

        assert len(restored._row_cache) == 0
        assert float(restored(data[0], data[1])) == expected

    @pytest.mark.parametrize(
        "missing",
        ["cpp_config", "fitted_columns", "_names", "_placed", "_row_cache"],
    )
    def test_state_predating_a_derived_field_is_restored(self, missing: str) -> None:
        """A pickle from before a derived field existed must still be usable."""
        data = _data()
        gower = _fitted(data)
        expected = float(gower(data[0], data[1]))

        legacy_state = {k: v for k, v in gower.__dict__.items() if k != missing}
        restored = Gower.__new__(Gower)
        restored.__setstate__(legacy_state)

        assert float(restored(data[0], data[1])) == expected
        assert float(restored.fit(pd.DataFrame(data))(data[0], data[1])) == expected

    def test_cache_is_bounded(self) -> None:
        data = _data(n=40)
        gower = _fitted(data)
        gower._row_cache.maxsize = 6

        for i in range(len(data)):
            gower(data[i], data[(i + 1) % len(data)])

        assert len(gower._row_cache) == 6

    def test_cached_row_does_not_keep_its_evicted_partner_alive(self) -> None:
        cache = RowEncodeCache(maxsize=1)
        a = np.arange(MAXSIZE_WIDTH)
        first, _ = cache.encode_pair(
            a,
            a + 1,
            lambda rows: rows.astype(float),
            np.float64,
        )

        assert first.flags.owndata
        (row,) = cache._entries.values()
        np.testing.assert_array_equal(row, a + 1)
        assert row.flags.owndata

    def test_shorter_rows_do_not_raise_the_value_limit(self) -> None:
        cache = RowEncodeCache(maxsize=4)
        for width in (2 * MAXSIZE_WIDTH, MAXSIZE_WIDTH):
            a = np.arange(width)
            cache.encode_pair(a, a + 1, lambda rows: rows.astype(float), np.float64)
        assert sum(row.size for row in cache._entries.values()) <= 4 * MAXSIZE_WIDTH

    def test_an_oversized_row_does_not_disable_caching(self) -> None:
        cache = RowEncodeCache(maxsize=2)
        for width in (2, 2 * MAXSIZE_WIDTH + 1, 3):
            a = np.arange(width)
            cache.encode_pair(a, a + 1, lambda rows: rows.astype(float), np.float64)
        assert [row.size for row in cache._entries.values()] == [3, 3]


class TestOutOfRangeStillReported:
    def test_error_fires_on_every_call(self) -> None:
        """An uncacheable outcome must not be silently swallowed on retry."""
        train = np.array([[1.0, "a", 0], [5.0, "b", 1]], dtype=object)
        cfg = Config(feature_types=FEATURE_TYPES, out_of_range="error")
        gower = Gower(cfg).fit(train)
        offending = np.array([99.0, "a", 0], dtype=object)

        for _ in range(2):
            with pytest.raises(ValueError, match=r"Out-of-range"):
                gower(offending, train[0])

    def test_matrix_reports_out_of_range_once(self) -> None:
        """matrix() checks up front, then suppresses the per-transform recheck."""
        train = np.array([[1.0, "a", 0], [5.0, "b", 1]], dtype=object)
        probe = np.array([[1.0, "a", 0], [5.0, "b", 1], [99.0, "a", 0]], dtype=object)
        cfg = Config(feature_types=FEATURE_TYPES, out_of_range="warning")
        gower = Gower(cfg).fit(train)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            calculate_matrix(gower, probe)

        oor = [w for w in caught if "Out-of-range" in str(w.message)]
        assert len(oor) == 1

    def test_matrix_restores_skip_oor_afterwards(self) -> None:
        train = np.array([[1.0, "a", 0], [5.0, "b", 1]], dtype=object)
        cfg = Config(feature_types=FEATURE_TYPES, out_of_range="warning")
        gower = Gower(cfg).fit(train)
        before = gower.skip_oor

        calculate_matrix(gower, train)

        assert gower.skip_oor == before


class TestUncacheableRecords:
    def test_categorical_series_and_object_array_use_the_values_read(self) -> None:
        rows = np.array([[2**60 + 1, "a"], [7, "b"]], dtype=object)
        config = Config(
            feature_types={0: "categorical_nominal", 1: "categorical_nominal"},
        )
        gower = Gower(config).fit(rows)
        x = pd.Series([2**60 + 2, None], dtype=object).astype("category")
        y = np.array(x.tolist(), dtype=object)
        for row in (x, y):
            with pytest.raises(ValueError, match="unknown categories"):
                gower(row, rows[0])

    @pytest.mark.parametrize("dtype", ["category", "Int64"])
    def test_a_gap_in_a_row_does_not_round_a_label(self, dtype: Any) -> None:
        rows = np.array([[2**53, 0], [7, 1]])
        config = Config(
            feature_types={0: "categorical_nominal", 1: "numeric"},
            data_type=np.float64,
        )
        gower = Gower(config).fit(rows)
        pair_rows: Any = [
            pd.Series([n, None], dtype=object).astype(dtype) for n in (2**53, 2**53 + 1)
        ]
        known, unseen = pair_rows
        assert gower(known, rows[0]) == 0
        for pair in ((known, unseen), (unseen, known)):
            with pytest.raises(ValueError, match="unknown categories"):
                gower(*pair)
        with pytest.raises(ValueError, match="unknown categories"):
            gower.transform(pair_rows)
        for table in (rows, gower.transform(rows)):
            with pytest.raises(ValueError, match="unknown categories"):
                calculate_matrix(gower, table, Y=unseen)

    def test_overflow_is_checked_again(self) -> None:
        rows = np.array([[0, "a"], [1, "b"]], dtype=object)
        config = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            data_type=np.float32,
        )
        gower = Gower(config).fit(rows)
        for _ in range(2):
            with (
                pytest.warns(RuntimeWarning, match="overflow"),
                pytest.raises(ValueError, match="Out-of-range"),
            ):
                gower([1e40, "a"], rows[0])

    def test_an_ignored_warning_does_not_silence_later_calls(self) -> None:
        rows = np.array([[0, "a"], [1, "b"]], dtype=object)
        config = Config(
            feature_types={0: "numeric", 1: "categorical_nominal"},
            handle_unseen_categorical_nominal="warning",
        )
        gower = Gower(config).fit(rows)
        unseen = [1, "unknown"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gower(unseen, rows[0])
            warnings.simplefilter("error")
            with pytest.raises(UserWarning, match="Unseen values"):
                gower(unseen, rows[0])

    def test_a_reused_flat_iterator_still_represents_the_whole_row(self) -> None:
        rows = np.array([[0, "a"], [1, "a"]], dtype=object)
        config = Config(feature_types={0: "numeric", 1: "categorical_nominal"})
        gower = Gower(config).fit(rows)
        a: Any = rows[0].flat
        b: Any = rows[1].flat
        next(a)
        next(b)
        for _ in range(3):
            assert gower(a, b) == gower(rows[0], rows[1])

    def test_a_mapping_view_cannot_spoil_the_cache(self) -> None:
        rows = np.array([["a"], ["b"]], dtype=object)
        config = Config(
            feature_types={0: "categorical_nominal"},
            handle_unseen_categorical_nominal="missing",
        )
        gower = Gower(config).fit(rows)
        a: Any = {"value": "a"}.values()
        b: Any = {"value": "b"}.values()
        with pytest.raises(ValueError, match="vector or a single row"):
            gower(a, b)  # NumPy treats a bare mapping view as a scalar
        assert np.isnan(gower([a], [b]))
        assert gower(rows[0], rows[1]) == 1
        assert np.isnan(gower([a], [b]))

    def test_a_nested_row_cannot_bypass_the_column_count_check(self) -> None:
        rows = np.empty((2, 1), dtype=object)
        rows[:, 0] = [("a", "b"), ("c", "d")]
        gower = Gower(Config(feature_types={0: "categorical_nominal"})).fit(rows)
        assert gower(rows[0], rows[1]) == 1
        with pytest.raises(ValueError, match="got shape"):
            gower(rows[0].tolist(), rows[1].tolist())

    def test_equal_rows_whose_values_do_not_compare(self) -> None:
        """``Decimal(1)`` and ``np.int64(1)`` have one hash, but ``==`` raises."""
        config = Config(feature_types={0: "numeric", 1: "categorical_nominal"})
        gower = Gower(config).fit(np.array([[1, "a"], [2, "b"]], dtype=object))
        a, b = [Decimal(1), "a"], [np.int64(1), "a"]

        assert gower(a, b) == gower(b, a) == 0.0

    def test_unhashable_record_is_encoded_every_time(self) -> None:
        """A list inside a record cannot be keyed; that must not raise."""
        cache = RowEncodeCache()
        calls = []

        def transform(rows: npt.NDArray[np.object_]) -> npt.NDArray[np.floating]:
            calls.append(rows.shape)
            return np.zeros((rows.shape[0], rows.shape[1]), dtype=np.float64)

        record = np.array([1.0, ["unhashable"], 0], dtype=object)

        for _ in range(2):
            cache.encode_pair(record, record, transform, np.float64)

        assert len(calls) == 2
        assert len(cache) == 0
