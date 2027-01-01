# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

"""Compatibility tests for the ``calculate_matrix`` entry point."""

import mmap
import sys
import threading
from contextvars import ContextVar
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import scipy.sparse as sp
from numpy.testing import assert_array_equal

from gower_metric import Config, Gower, SharedMemoryError
from gower_metric._typing import MatrixType
from gower_metric.cpp import CppConfigF
from gower_metric.utils.matrix import distance
from gower_metric.utils.matrix.distance import calculate_matrix, temporary_skip_oor
from gower_metric.utils.similarity import calculate_similarity
from gower_metric.utils.to_array import as_array

FEATURE_TYPES: dict[int | str, str] = {
    0: "ratio_scale_interval",
    1: "categorical_nominal",
    2: "binary_symmetric",
}


def _data() -> npt.NDArray[np.object_]:
    return np.array(
        [
            [1.0, "a", 0],
            [2.0, "b", 1],
            [3.0, "a", 0],
            [4.0, "c", 1],
            [5.0, "b", 0],
        ],
        dtype=object,
    )


def _fitted() -> Gower:
    data = _data()
    return Gower(Config(feature_types=FEATURE_TYPES)).fit(data)


def _pairwise(
    gower: Gower,
    rows: npt.NDArray[np.object_],
    *,
    similarity: bool = False,
) -> npt.NDArray[np.floating]:
    call = partial(calculate_similarity, gower) if similarity else gower
    n = len(rows)
    return np.array(
        [[float(call(rows[i], rows[j])) for j in range(n)] for i in range(n)],
        dtype=gower.data_type,
    )


class TestMatchesScalarPath:
    @pytest.mark.parametrize("matrix_type", ["distance", "similarity"])
    def test_matches_pairwise_distances(self, matrix_type: MatrixType) -> None:
        gower = _fitted()
        data = _data()

        matrix = calculate_matrix(gower, data, matrix_type=matrix_type)
        expected = _pairwise(gower, data, similarity=matrix_type == "similarity")

        np.testing.assert_allclose(matrix, expected, rtol=0, atol=1e-6)

    def test_data_type_override_is_applied(self) -> None:
        gower = _fitted()

        result = calculate_matrix(gower, _data(), data_type=np.float64)

        assert result.dtype == np.float64

    def test_out_buffer_is_written_in_place(self) -> None:
        gower = _fitted()
        data = _data()
        buffer = np.empty((5, 5), dtype=gower.data_type)

        returned = calculate_matrix(gower, data, out=buffer)

        assert returned is buffer
        np.testing.assert_allclose(buffer, _pairwise(gower, data), rtol=0, atol=1e-6)

    def test_cross_matrix(self) -> None:
        gower = _fitted()
        data = _data()
        query = data[:2]

        cross = calculate_matrix(gower, data, Y=query)

        assert cross.shape == (5, 2)
        expected = np.array(
            [[float(gower(row, other)) for other in query] for row in data],
        )
        np.testing.assert_allclose(cross, expected, rtol=0, atol=1e-6)


class TestValidation:
    def test_unknown_matrix_type_is_rejected(self) -> None:
        gower = _fitted()

        with pytest.raises(ValueError, match=r"Unknown matrix_type"):
            calculate_matrix(gower, _data(), matrix_type="nonsense")  # type: ignore[arg-type]

    def test_sparse_input_is_rejected(self) -> None:
        gower = _fitted()
        sparse: Any = sp.csr_matrix(np.eye(3))
        with pytest.raises(ValueError, match=r"Sparse matrices"):
            calculate_matrix(gower, sparse)
        with pytest.raises(ValueError, match=r"Sparse matrices"):
            calculate_matrix(gower, _data(), Y=sparse)
        with pytest.raises(ValueError, match=r"Sparse matrices"):
            gower.transform(sparse)

    def test_unfitted_model_is_fitted_with_warning(self) -> None:
        gower = Gower(Config(feature_types=FEATURE_TYPES))

        with pytest.warns(UserWarning, match=r"Calling \.fit\(X\)"):
            result = calculate_matrix(gower, _data())

        assert gower.is_fitted
        assert result.shape == (5, 5)


def test_nullable_integer_label_keeps_its_meaning_beside_codes() -> None:
    rows = pd.DataFrame({"a": [1, "no", 1], "b": [0.0, 1.0, 2.0]})
    cfg = Config(
        feature_types={"a": "binary_symmetric", "b": "numeric"},
        binary_symmetric_value_order={"a": [1, "no"]},
    )
    gower = Gower(cfg).fit(rows)
    codes = gower.transform(rows)
    other: Any = pd.Series([1, None], index=rows.columns, dtype="Int64")
    assert_array_equal(calculate_matrix(gower, codes, Y=other).ravel(), [0, 1, 0])


class TestTemporarySkipOor:
    @pytest.mark.parametrize("operation", ["pair", "matrix"])
    def test_interrupt_when_skipping_the_range_check(
        self,
        monkeypatch: pytest.MonkeyPatch,
        operation: str,
    ) -> None:
        current: ContextVar[Gower | None] = ContextVar("current", default=None)

        class Interrupt:
            @staticmethod
            def set(model: Gower) -> None:
                current.set(model)
                raise KeyboardInterrupt

        monkeypatch.setattr(distance, "SKIPPING_OOR", Interrupt)
        gower, data = _fitted(), _data()
        call = (
            partial(gower, data[0], data[1])
            if operation == "pair"
            else partial(calculate_matrix, gower, data)
        )
        with pytest.raises(KeyboardInterrupt):
            call()
        assert current.get() is None

    def test_skips_the_check_without_touching_the_model(self) -> None:
        gower = _fitted()
        out_of_range = np.array([[99.0, "a", 0]], dtype=object)

        with temporary_skip_oor(gower):
            gower.transform(out_of_range)
            assert gower.skip_oor is False
            with pytest.raises(ValueError, match="cannot store"):
                gower.transform(np.array([[np.inf, "a", 0]], dtype=object))

        with pytest.raises(ValueError, match="Out-of-range"):
            gower.transform(out_of_range)

    def test_skips_only_in_its_own_thread(self) -> None:
        gower = _fitted()
        out_of_range = np.array([[99.0, "a", 0]], dtype=object)
        opened, checked = threading.Event(), threading.Event()
        raised: list[bool] = []

        def transform_while_open() -> None:
            opened.wait()
            try:
                gower.transform(out_of_range)
            except ValueError:
                raised.append(True)
            checked.set()

        other = threading.Thread(target=transform_while_open)
        other.start()
        with temporary_skip_oor(gower):
            opened.set()
            checked.wait()
        other.join()

        assert raised == [True]

    def test_restores_after_exception(self) -> None:
        gower = _fitted()
        gower.skip_oor = False

        with pytest.raises(RuntimeError), temporary_skip_oor(gower):
            raise RuntimeError

        assert gower.skip_oor is False


class TestOutBufferValidation:
    """A mismatched buffer must fail loudly, never be silently reallocated."""

    def test_single_record_uses_the_range_of_x_and_dtype_of_out(self) -> None:
        gower = Gower(Config(feature_types={0: "numeric"}, out_of_range="clip"))
        X = [[0], [1], [2]]
        out = np.full((3, 1), np.nan, dtype=np.float64)

        with pytest.warns(UserWarning, match=r"Calling \.fit\(X\)") as seen:
            result = calculate_matrix(gower, X, Y=[3], data_type=np.float32, out=out)

        assert [w.filename for w in seen] == [__file__]
        assert result is out
        assert result.dtype == np.float64
        assert_array_equal(out, [[1], [1], [0.5]])

    def test_data_type_is_parsed_before_out_is_checked(self) -> None:
        invalid: Any = "not-a-dtype"
        out = np.empty((1, 1))
        with pytest.raises(TypeError, match="not-a-dtype"):
            calculate_matrix(_fitted(), _data(), data_type=invalid, out=out)

    def test_non_array_is_rejected(self) -> None:
        gower = _fitted()

        with pytest.raises(TypeError, match=r"out must be a numpy ndarray"):
            calculate_matrix(gower, _data(), out=[[0.0] * 5] * 5)  # type: ignore[arg-type]

    def test_wrong_shape_is_rejected(self) -> None:
        gower = _fitted()
        buffer = np.empty((4, 5), dtype=gower.data_type)

        with pytest.raises(ValueError, match=r"out must have shape \(5, 5\)"):
            calculate_matrix(gower, _data(), out=buffer)

    def test_wrong_dtype_is_rejected(self) -> None:
        """Only a width the kernel can write is accepted."""
        gower = _fitted()
        buffer = np.empty((5, 5), dtype=np.int64)

        with pytest.raises(ValueError, match=r"out must have dtype"):
            calculate_matrix(gower, _data(), out=cast("Any", buffer))

    def test_non_contiguous_is_rejected(self) -> None:
        gower = _fitted()
        buffer = np.empty((5, 10), dtype=gower.data_type)[:, ::2]

        with pytest.raises(ValueError, match=r"out must be C-contiguous"):
            calculate_matrix(gower, _data(), out=buffer)

    def test_read_only_is_rejected(self) -> None:
        gower = _fitted()
        buffer = np.empty((5, 5), dtype=gower.data_type)
        buffer.flags.writeable = False

        with pytest.raises(ValueError, match=r"out must be writable"):
            calculate_matrix(gower, _data(), out=buffer)

    @pytest.mark.parametrize(
        ("matrix_type", "cross"),
        [("distance", False), ("similarity", True)],
    )
    def test_active_out_mask_is_rejected_before_writing(
        self,
        matrix_type: MatrixType,
        cross: bool,
    ) -> None:
        X = _data()
        Y = X[:2] if cross else None
        mask = np.zeros((5, 2 if cross else 5), dtype=bool)
        mask[-1, -1] = True
        out = np.ma.array(np.full(mask.shape, -1.0), mask=mask.copy(), hard_mask=cross)

        with pytest.raises(ValueError, match=r"out.*masked") as exc:
            calculate_matrix(_fitted(), X, Y=Y, matrix_type=matrix_type, out=out)

        assert exc.type is ValueError
        assert_array_equal(out.data, -1)
        assert_array_equal(out.mask, mask)

    @pytest.mark.parametrize("mapped", [False, True])
    def test_out_mask_overlaps_the_result(self, tmp_path: Path, mapped: bool) -> None:
        shape = (5, 5)
        if not mapped:
            data = np.zeros(shape, dtype=np.float32)
            mask = data.view(bool)[:, :: data.itemsize]
            mask[0, 0] = True  # Overlap takes precedence over masked entries.
        else:
            path = tmp_path / "out"
            data = np.memmap(path, np.float32, "w+", shape=shape)
            data.fill(0)
            mask = np.memmap(path, bool, "r", shape=shape)
        out = np.ma.array(data, mask=mask, copy=False)
        before = data.copy()

        with pytest.raises(SharedMemoryError, match=r"out.*mask"):
            calculate_matrix(_fitted(), _data(), out=out)

        assert_array_equal(data, before)

    @pytest.mark.parametrize("mask", [np.ma.nomask, False])
    def test_inactive_out_mask_keeps_the_buffer(self, mask: Any) -> None:
        out = np.ma.array(np.empty((5, 5), dtype=np.float32), mask=mask)
        gower = _fitted()
        X = _data()

        assert calculate_matrix(gower, X, out=out) is out
        assert_array_equal(out.data, calculate_matrix(gower, X))
        assert not out.mask.any()

    def test_memory_of_the_data_is_rejected(self) -> None:
        """Writing the matrix over the rows it is computed from would spoil it."""
        assert issubclass(SharedMemoryError, ValueError)
        memory = np.arange(18.0)  # the model computes on a float32 copy of it
        X, Y = memory[:9].reshape(3, 3), memory[9:].reshape(3, 3)
        gower = Gower(Config(feature_types=dict.fromkeys(range(3), "numeric"))).fit(X)
        expected = calculate_matrix(gower, X)

        shifted, narrow = memory[5:14], memory.view(np.float32)[:9]
        for Z, out in ((None, X), (Y, X), (Y, Y), (None, shifted), (None, narrow)):
            with pytest.raises(SharedMemoryError, match=r"out shares memory with"):
                calculate_matrix(gower, X, Y=Z, out=out.reshape(3, 3))

        assert_array_equal(memory, np.arange(18))
        assert_array_equal(calculate_matrix(gower, X, out=Y), expected)

    def test_out_over_an_array_in_an_object_cell(self) -> None:
        X = np.array([[0.0], [3.0]])
        out = np.arange(4.0).reshape(2, 2)
        Y = X.astype(object)
        Y[1, 0] = out[1:, 1:].reshape(())
        gower = Gower(Config(feature_types={0: "numeric"})).fit(X)

        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, Y=Y, out=out)
        assert_array_equal(out, np.arange(4.0).reshape(2, 2))

    def test_cyclic_index_still_checks_the_next_cell(self) -> None:
        X = pd.DataFrame({"a": [0.0, 3.0]})
        out = np.arange(4.0).reshape(2, 2)
        index = np.empty(2, dtype=object)
        index[0] = index
        index[1] = out[1:, 1:].reshape(())
        X.index = np.array([index, 0.0], dtype=object)
        gower = Gower(Config(feature_types={"a": "numeric"})).fit(X)

        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, out=out)
        assert_array_equal(out, np.arange(4.0).reshape(2, 2))

    def test_out_in_a_second_mapping_of_the_same_file(self, tmp_path: Path) -> None:
        path = tmp_path / "shared"
        data = np.memmap(path, np.float64, "w+", offset=8, shape=8)
        X = np.asarray(data[6:0:-5, None])  # bytes 56:64 and 16:24
        X[:] = [[1], [0]]
        gower = Gower(Config(feature_types={0: "numeric"})).fit(X)
        other = np.asarray(np.memmap(path, np.float32, "r+", offset=4))
        single = data.data[::10]
        assert as_array(single).strides == single.strides

        for start in (1, 10):  # bytes 8:24 and 44:60
            overlap = other[start : start + 4].reshape(2, 2)
            with pytest.raises(SharedMemoryError):
                calculate_matrix(gower, X, out=overlap)
            with pytest.raises(SharedMemoryError), X.data as view:
                calculate_matrix(gower, view, out=overlap)
            with pytest.raises(SharedMemoryError):
                calculate_matrix(gower, as_array(X.data), out=overlap)
        out = other[9:13].reshape(2, 2)  # bytes 40:56, between the rows
        assert calculate_matrix(gower, X, out=out) is out
        assert_array_equal(out, [[0, 1], [1, 0]])
        assert_array_equal(X, [[1], [0]])

    @pytest.mark.parametrize("side", ["X", "Y", "view", "mask"])
    def test_out_overlaps_another_mmap(self, tmp_path: Path, side: str) -> None:
        clean = np.arange(3.0).reshape(3, 1)
        gower = Gower(Config(feature_types={0: "numeric"})).fit(clean)
        page = mmap.ALLOCATIONGRANULARITY
        with (tmp_path / "data").open("w+b") as file:
            file.truncate(2 * page)
            with (
                mmap.mmap(file.fileno(), page, offset=page) as src,
                mmap.mmap(file.fileno(), 0) as dest,
                memoryview(src)[:24].cast("d", shape=(3, 1)) as view,
            ):
                out = np.ndarray((3, 3), np.float64, buffer=dest, offset=page)
                data = np.ndarray(clean.shape, np.float64, buffer=src)
                if side == "mask":
                    mask = np.ndarray(out.shape, bool, src, 7, (24, 8))
                    out = np.ma.array(out, mask=mask, copy=False)
                else:
                    data[:] = clean
                X = data if side == "X" else clean
                Y = data if side == "Y" else clean
                before = src[:]
                with pytest.raises(SharedMemoryError):
                    calculate_matrix(gower, view if side == "view" else X, Y=Y, out=out)
                assert src[:] == before

    @pytest.mark.skipif(
        sys.platform not in {"darwin", "linux", "win32"},
        reason="needs mapping metadata",
    )
    def test_mmap_output_in_a_gap_or_private_copy(self, tmp_path: Path) -> None:
        with (tmp_path / "data").open("w+b") as file:
            file.truncate(64)
            with (
                mmap.mmap(file.fileno(), 0) as src,
                mmap.mmap(file.fileno(), 0) as dest,
                mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as private,
            ):
                X = np.ndarray(
                    (2, 1),
                    np.float64,
                    buffer=src,
                    offset=48,
                    strides=(-48, 8),
                )
                X[:] = [[1], [0]]
                gower = Gower(Config(feature_types={0: "numeric"})).fit(X)
                if sys.platform != "win32":  # Windows cannot verify file offsets.
                    gap = np.ndarray((2, 2), np.float64, dest, 8)
                    assert calculate_matrix(gower, X, out=gap) is gap
                    assert_array_equal(gap, [[0, 1], [1, 0]])
                out = np.ndarray((2, 2), np.float64, private, 24)
                for _ in range(2):  # Reuse the mapping after a private write.
                    assert calculate_matrix(gower, X, out=out) is out
                    assert_array_equal(out, [[0, 1], [1, 0]])
                    assert_array_equal(X, [[1], [0]])
                overlap = np.ndarray((2, 2), np.float64, dest, 24)
                with pytest.raises(SharedMemoryError):
                    calculate_matrix(gower, X, out=overlap)

    def test_unknown_mmap_identity(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(distance, "_mapped_file", lambda _: (None, None, False))
        with (tmp_path / "data").open("w+b") as file:
            file.truncate(80)
            with (
                mmap.mmap(file.fileno(), 0) as src,
                mmap.mmap(file.fileno(), 0) as dest,
            ):
                X = np.ndarray((2, 1), np.float64, buffer=src)
                X[:] = [[1], [0]]
                gower = Gower(Config(feature_types={0: "numeric"})).fit(X)
                out = np.ndarray((2, 2), np.float64, buffer=dest, offset=16)
                with pytest.raises(SharedMemoryError, match=r"np\.empty"):
                    calculate_matrix(gower, X, out=out)
                same = np.ndarray(out.shape, out.dtype, buffer=src, offset=16)
                assert calculate_matrix(gower, X, out=same) is same
                assert_array_equal(same, [[0, 1], [1, 0]])

    @pytest.mark.skipif(
        sys.platform not in {"darwin", "linux"},
        reason="needs live file identity",
    )
    @pytest.mark.parametrize("side", ["X", "Y"])
    def test_out_after_renaming_a_mapped_file(self, tmp_path: Path, side: str) -> None:
        path = tmp_path / "table"
        moved = tmp_path / "moved"
        data = np.memmap(path, np.float64, "w+", shape=(3, 3))
        data[:] = np.arange(data.size).reshape(data.shape)
        clean = np.array(data)
        config = Config(feature_types=dict.fromkeys(range(3), "numeric"))
        gower = Gower(config).fit(data)
        X, Y = (data, clean) if side == "X" else (clean, data)
        path.rename(moved)
        other = np.memmap(path, np.float64, "w+", shape=data.shape)
        other[:] = data
        out = np.memmap(moved, np.float64, "r+", shape=data.shape)
        moved.unlink()
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, Y=Y, out=out)
        assert_array_equal(data, clean)
        expected = calculate_matrix(gower, clean)
        assert calculate_matrix(gower, X, Y=Y, out=other) is other
        assert_array_equal(other, expected)
        assert_array_equal(data, clean)

    @pytest.mark.parametrize("nullable", [False, True])
    def test_out_over_one_column_of_a_mixed_frame(self, nullable: bool) -> None:
        out = np.arange(9.0).reshape(3, 3)
        column: Any = out[:, 1]
        if nullable:
            column = pd.arrays.FloatingArray(column, np.array([False, True, False]))
        X = pd.DataFrame({"c": ["a", "b", "a"], "n": column}, copy=False)
        types = {"c": "categorical_nominal", "n": "numeric"}
        gower = Gower(Config(feature_types=types)).fit(X)
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, out=out)
        assert_array_equal(out, np.arange(9.0).reshape(3, 3))

    def test_out_over_period_index(self) -> None:
        dates = pd.period_range("2026-01-01", periods=9, freq="D")
        out = dates.asi8.view(np.float64).reshape(3, 3)
        X = pd.DataFrame({"n": [0.0, 1.0, 2.0]}, index=dates[:3])
        gower = Gower(Config(feature_types={"n": "numeric"})).fit(X)
        before = dates.asi8.copy()
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, out=out)
        assert_array_equal(dates.asi8, before)

    def test_out_over_interval_endpoints(self) -> None:
        out = np.arange(9.0).reshape(3, 3)
        edges = out[:, 0]
        intervals = pd.arrays.IntervalArray.from_arrays(edges, edges + 1, copy=False)
        X = pd.DataFrame({"c": intervals}, copy=False)
        gower = Gower(Config(feature_types={"c": "categorical_nominal"})).fit(X)
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, out=out)
        assert_array_equal(out, np.arange(9.0).reshape(3, 3))

    @pytest.mark.parametrize("rows", [list, tuple])
    def test_out_over_one_row_of_y(self, rows: Any) -> None:
        X = np.arange(9.0).reshape(3, 3)
        out = X.copy()
        Y = rows([X[0], X[1], out[-1]])
        gower = Gower(Config(feature_types=dict.fromkeys(range(3), "numeric"))).fit(X)
        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, Y=Y, out=out)
        assert_array_equal(out, X)


class TestNativeConfigLifecycle:
    def test_missing_native_config_is_rebuilt(self) -> None:
        """Unpickling drops the handle, so the matrix path must restore it."""
        gower = _fitted()
        gower.cpp_config = None

        result = calculate_matrix(gower, _data())

        assert gower.cpp_config is not None
        assert result.shape == (5, 5)

    def test_skip_oor_bypasses_the_range_check(self) -> None:
        train = np.array([[1.0, "a", 0], [5.0, "b", 1]], dtype=object)
        probe = np.array([[99.0, "a", 0], [5.0, "b", 1]], dtype=object)
        cfg = Config(
            feature_types=FEATURE_TYPES,
            out_of_range="error",
            skip_out_of_range_validation=True,
        )
        gower = Gower(cfg).fit(train)

        assert calculate_matrix(gower, probe).shape == (2, 2)


class TestRaiseErrorStrategyReachesPython:
    """``missing_strategy='raise_error'`` must raise, not abort the process."""

    N_ROWS = 400
    N_FEATURES = 20

    def _fitted_with_missing(self) -> tuple[Gower, npt.NDArray[np.floating]]:
        rng = np.random.default_rng(0)
        data = np.ascontiguousarray(
            rng.normal(size=(self.N_ROWS, self.N_FEATURES)),
            dtype=np.float32,
        )
        data[7, 3] = np.nan
        cfg = Config(
            feature_types=dict.fromkeys(range(self.N_FEATURES), "numeric"),
            missing_strategy="raise_error",
        )
        return Gower(cfg).fit(data), data

    def test_square_path_raises(self) -> None:
        gower, data = self._fitted_with_missing()
        data[7, 4] = data[8, 0] = np.nan

        with pytest.raises(ValueError, match=r"after encoding at X\[7, 3\]"):
            calculate_matrix(gower, data)

    def test_cross_path_raises(self) -> None:
        gower, data = self._fitted_with_missing()
        out = np.full((len(data), 50), 7, dtype=np.float32)

        with pytest.raises(ValueError, match=r"after encoding at X\[7, 3\]"):
            calculate_matrix(gower, data, Y=data[7:57], out=out)
        assert_array_equal(out, 7)

    @pytest.mark.filterwarnings("error::UserWarning")
    @pytest.mark.parametrize("value", [np.nan, 2])
    def test_missing_in_y_even_with_zero_weight(self, value: float) -> None:
        X = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)
        Y = np.array([[0, 0, 0], [1, 1, value], [1, 1, 1]], dtype=np.float32)
        cfg = Config(
            feature_types={0: "numeric", 1: "numeric", 2: "categorical_nominal"},
            feature_weights={2: 0.0},
            handle_unseen_categorical_nominal="missing",
            missing_strategy="raise_error",
        )
        gower = Gower(cfg).fit(X)
        out = np.full((len(X), len(Y)), 7, dtype=np.float32)

        message = r"Missing values detected after encoding at Y\[1, 2\] \(zero-based\)"
        with pytest.raises(ValueError, match=message):
            calculate_matrix(gower, X, Y=Y, out=out)
        assert_array_equal(out, 7)

    def test_range_error_in_y_precedes_missing_value_in_x(self) -> None:
        gower, data = self._fitted_with_missing()
        Y = data[:1].copy()
        Y[0, 0] = data[:, 0].max() + 1
        out = np.full((len(data), 1), 7, dtype=np.float32)

        with pytest.raises(ValueError, match="Out-of-range"):
            calculate_matrix(gower, data, Y=Y, out=out)
        assert_array_equal(out, 7)

    @pytest.mark.parametrize("rows", [1, 2])
    def test_a_missing_value_raises_and_leaves_out_alone(self, rows: int) -> None:
        gower, data = self._fitted_with_missing()
        out = np.full((rows, rows), 7, dtype=np.float32)

        with pytest.raises(ValueError, match=rf"after encoding at X\[{rows - 1}, 3\]"):
            calculate_matrix(gower, data[8 - rows : 8], out=out)

        assert (out == 7).all()

    @pytest.mark.parametrize("given_as", ["X", "X of two", "Y"])
    def test_a_value_lost_during_the_calculation_raises(
        self,
        given_as: str,
        tmp_path: Path,
    ) -> None:
        """The table and out share a file, so the last cell puts a NaN in the table."""
        shared = np.memmap(tmp_path / "shared", np.float32, "w+", shape=23)
        table = shared[15:].reshape(4, 2)
        table[:] = [[1, 0], [1, 1], [1, 2], [0, 3]]
        out = np.memmap(tmp_path / "shared", np.float32, "r+")[:16].reshape(4, 4)
        cfg = Config(
            feature_types={0: "binary_asymmetric", 1: "numeric"},
            conditional_distances=True,
            missing_strategy="raise_error",
        )
        clean = np.array(table)
        gower = Gower(cfg).fit(clean)
        X, Y = {"X": (table, None), "X of two": (table, clean), "Y": (clean, table)}[
            given_as
        ]

        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, X, Y=Y, out=out)
        assert_array_equal(table, clean)

        # Call the kernel directly to simulate a change during the calculation.
        assert isinstance(gower.cpp_config, CppConfigF)
        message = rf"after encoding at {given_as[0]}\[0, 0\]"
        if Y is None:
            with pytest.raises(ValueError, match=message):
                gower.cpp_config.calculate_matrix(X, out, similarity=False)
        else:
            with pytest.raises(ValueError, match=message):
                gower.cpp_config.calculate_matrix_xy(X, Y, out, similarity=False)

    def test_a_value_lost_to_the_diagonal_raises(self, tmp_path: Path) -> None:
        """The same for a table that the matrix copies: out[1, 1] is table[2, 0]."""
        shared = np.memmap(tmp_path / "shared", np.float32, "w+", shape=17)
        table = shared[1:9].reshape(4, 2)
        table[:] = [[1, 1], [0, 0], [0, 1], [1, 0]]
        out = np.memmap(tmp_path / "shared", np.float32, "r+")[:16].reshape(4, 4)
        kinds: dict[int | str, str] = dict.fromkeys(range(2), "binary_asymmetric")
        config = Config(feature_types=kinds, missing_strategy="raise_error")
        gower = Gower(config).fit(np.array(table))

        with pytest.raises(SharedMemoryError):
            calculate_matrix(gower, table, out=out)

        assert isinstance(gower.cpp_config, CppConfigF)
        with pytest.raises(ValueError, match=r"after encoding at X\[2, 0\]"):
            gower.cpp_config.calculate_matrix(table, out, similarity=False)

    def test_clean_data_still_computes(self) -> None:
        gower, data = self._fitted_with_missing()
        clean = np.nan_to_num(data)

        result = calculate_matrix(gower, clean)

        assert result.shape == (self.N_ROWS, self.N_ROWS)
        assert np.isfinite(np.asarray(result)).all()
