# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
import sys
import warnings
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from enum import Enum
from itertools import chain
from mmap import mmap
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from numpy.ma import MaskedArray

import gower_metric  # noqa: TC001  # Resolve Gower after the package finishes importing.
from gower_metric._typing import (
    _FLOAT32,
    AnyArray,
    DataFrameOrArray,
    FloatArray,
    FloatDType,
    MatrixType,
    NativeKernel,
    ObjectArray,
    Record,
)
from gower_metric.core.exceptions import SharedMemoryError
from gower_metric.cpp.cpp_engine import _mapped_file
from gower_metric.utils.cpp_middleware.config_builder import (
    CLASSES_BY_ITEMSIZE,
    as_fitted,
    fitted_view,
    publish,
    unshared,
)
from gower_metric.utils.fit_checks import check_column_order
from gower_metric.utils.ranges import as_floats
from gower_metric.utils.to_array import (
    as_array,
    buffer_array,
    column_values,
    is_row_array,
    is_same,
    is_sequence,
    row_buffers,
    row_name,
)
from gower_metric.utils.transforms.categorical import _transform_column
from gower_metric.utils.transforms.encoding import restore_fractions

if TYPE_CHECKING:
    _RealArray = np.typing.NDArray[np.integer | np.floating]

_NUMERIC_DTYPE_KINDS = "iuf"
"""Dtype kind codes of real numbers."""

_OUT_DTYPES = [np.dtype(f"f{size}") for size in sorted(CLASSES_BY_ITEMSIZE)]

SKIPPING_OOR: ContextVar[tuple["gower_metric.Gower | None", bool]] = ContextVar(
    "SKIPPING_OOR",
    default=(None, False),
)
"""The model skipping its range check and whether the kernel will check it."""


def categories_survive(
    model: "gower_metric.Gower",
    arr: AnyArray,
    *,
    file: bool = False,
) -> bool:
    """Whether the nominal and binary columns of ``arr`` survive the cast to data_type.

    With ``file`` a number may also be the short text that a file holds for its code.

    """
    cols = [
        *model.categorical_nominal_indices,
        *model.binary_symmetric_indices,
        *model.binary_asymmetric_indices,
    ]
    if model.excluded_features:
        drop = set(model.excluded_features)
        cols = [j for j in cols if j not in drop]
    if not cols or arr.dtype == np.dtype(model.data_type):
        return True
    part = cast("_RealArray", arr[..., cols])
    with np.errstate(over="ignore", under="ignore"):
        if part.dtype.kind in "iu" and part.itemsize == np.dtype(np.int64).itemsize:
            # NumPy would round both sides to float64 before comparing.
            converted = part.astype(model.data_type)
            return bool((part.astype(object) == converted.astype(object)).all())
        kept = part == part.astype(model.data_type)
        kept |= np.isnan(part) & (part.dtype.kind == "f")  # a missing value survives
        if kept.all() or not file:
            return bool(kept.all())
        lost = part[~kept]
        return bool(
            (lost == lost.astype(model.data_type).astype(str).astype(float)).all(),
        )


def _may_round_integers(arr: AnyArray, X: DataFrameOrArray | Record) -> bool | np.bool_:
    """Tell whether a common dtype could have rounded an integer in X."""
    return (
        arr.dtype == np.float64
        and (not isinstance(X, np.ndarray) or isinstance(X, MaskedArray))
        and (
            np.fmax.reduce(cast("FloatArray", arr), axis=None, initial=0) >= 2**53
            or np.fmin.reduce(cast("FloatArray", arr), axis=None, initial=0) <= -(2**53)
        )
    )


def as_encoded(
    model: "gower_metric.Gower",
    X: DataFrameOrArray | Record,
    arr: AnyArray,
    *,
    beside: AnyArray | None = None,
    alike: bool = False,
) -> AnyArray | None:
    """Give ``X`` as numbers for the kernel, or None if ``transform`` has to encode it.

    Args:
        model (gower_metric.Gower): fitted Gower instance.
        X (DataFrameOrArray | Record): a table or a record.
        arr (AnyArray): ``X`` as an array.
        beside (AnyArray | None): another record that may still hold raw labels.
        alike (bool): the record beside this one surely holds codes.

    Returns:
        AnyArray | None: the codes, or None if ``X`` is raw.

    """
    nullable = arr.dtype == object
    identifiers = model.recoded + model.integer_labels
    types = None
    if isinstance(X, pd.DataFrame) and (nullable or identifiers):
        types = [getattr(getattr(t, "categories", t), "dtype", t) for t in X.dtypes]
        if nullable and all(
            t.kind in "iuf"
            or (
                t.kind == "b"
                and j not in model.text_columns
                and j not in model.text_labels
            )
            for j, t in enumerate(types)
        ):
            arr = X.to_numpy(dtype=float, na_value=np.nan)
    raw = arr.dtype.kind not in _NUMERIC_DTYPE_KINDS
    if identifiers and not raw and arr.shape[-1:] == (model.n_feats,):
        # Inspect the original column before a gap or another column widens it.
        if types is not None:
            raw = any(types[j].kind in "iub" for j in identifiers)
        elif isinstance(X, pd.Series):
            raw = getattr(X.dtype, "categories", X).dtype.kind in "iu"
        elif isinstance(X, memoryview):
            raw = arr.dtype.kind != "f"
        elif isinstance(X, np.ndarray):
            raw = np.asarray(X).dtype.kind != "f"
        else:
            original = cast("ObjectArray", as_array(X, object)).reshape(arr.shape)
            raw = any(
                isinstance(v, (int, np.integer, np.bool_))
                for v in original[..., identifiers].flat
            )
    if raw:
        return None
    arr = cast("_RealArray", arr)
    if (
        model.text_columns
        and arr.shape[-1:] == (model.n_feats,)
        and not np.isnan(arr[..., model.text_columns]).all()
    ):
        # NumPy's tolist turns dates and durations in nanoseconds into integers.
        raw = any(
            np.fmin.reduce(arr[..., j], axis=None) < 0
            or np.fmax.reduce(arr[..., j], axis=None) >= count
            for j, count in model.time_code_counts.items()
        )
        return arr if not raw and categories_survive(model, arr, file=True) else None

    if beside is not None and not isinstance(X, pd.DataFrame):
        own = np.dtype(model.data_type)
        if arr.dtype == own != np.dtype(np.float64):
            return arr
        if model.only_numbers:
            raw = (
                beside.dtype.kind not in _NUMERIC_DTYPE_KINDS
                or not categories_survive(model, beside)
            )
        else:  # a float can be a code for "1", but is not the text itself
            raw = (
                arr.dtype.kind != "f"
                or (beside.dtype.kind in "iuf" and arr.dtype != own)
                or arr.shape[-1:] != (model.n_feats,)
                or not any(
                    not np.isnan(v) and v not in labels
                    for j, labels in model.text_labels.items()
                    for v in arr[..., j].flat
                )
            )
        if raw:
            return None
    if (
        not alike
        and (beside is None or model.only_numbers)
        and any(j not in model.integer_labels for j in model.recoded)
    ):
        # pandas can turn a row of raw IDs into floats.
        raw = isinstance(X, pd.Series) and arr.dtype != np.dtype(model.data_type)
        if not raw and is_sequence(X):
            raw = any(
                isinstance(row, pd.Series)
                and row.to_numpy().dtype != np.dtype(model.data_type)
                for row in X
            )
        if raw:
            return None
    return arr if categories_survive(model, arr) else None


def check_dense(X: object) -> None:
    """Reject SciPy sparse inputs before interpreting their shape."""
    sparse = sys.modules.get("scipy.sparse")
    if sparse is not None and sparse.issparse(X):
        msg = (
            "Sparse matrices are currently not supported as direct input. "
            "Please provide a dense matrix."
        )
        raise ValueError(msg)


def _as_table(model: "gower_metric.Gower", X: DataFrameOrArray) -> AnyArray:
    """Return ``X`` as an array, which has to have the columns of ``fit``."""
    arr = as_array(X)
    if arr.shape[1:] != (model.n_feats,):
        msg = f"The model was fitted on {model.n_feats} columns, got shape {arr.shape}."
        raise ValueError(msg)
    return arr


def _is_record(Y: Record | None) -> bool:
    """Whether ``Y`` is one record; a sequence is a table if each of its items is a row."""
    if is_sequence(Y):  # converting it to find out would cost too much
        return any(
            issubclass(t, (str, bytes, Enum, type(np.ma.masked)))
            or not hasattr(t, "__len__")
            for t in {*map(type, Y)}
        )
    return np.ndim(Y) == 1  # type: ignore[arg-type]


def transform_for_kernel(
    model: "gower_metric.Gower",
    X: DataFrameOrArray,
) -> pd.DataFrame | FloatArray:
    """Let the kernel check the range without changing the caller's context."""
    context = copy_context()
    context.run(SKIPPING_OOR.set, (model, True))
    transform = cast(
        "Callable[[DataFrameOrArray], pd.DataFrame | FloatArray]",
        model.transform,
    )
    return context.run(transform, X)


def as_native(
    arr: AnyArray,
    X: DataFrameOrArray | Record,
    model: "gower_metric.Gower",
) -> FloatArray:
    """Round integers directly and never round an unknown code to a valid rank."""
    dtype = model.data_type
    before = arr
    if issubclass(dtype, _FLOAT32) and _may_round_integers(arr, X):
        values = (
            column_values(X, keep_integers=True)
            if isinstance(X, pd.Series)
            else as_array(X, object)
        )
        arr = as_floats(values, dtype).reshape(arr.shape)
    result = np.ascontiguousarray(arr, dtype=dtype)
    if before.shape[-1:] != (model.n_feats,):
        return result
    if (
        isinstance(X, pd.DataFrame)
        or is_sequence(X)
        or before.itemsize < result.itemsize
    ):
        source = None
        for j in chain(
            model.nominal_metadata,
            model.binary_symmetric_metadata,
            model.binary_asymmetric_metadata,
        ):
            if j in model.excluded_features:
                continue
            if isinstance(X, pd.DataFrame):
                col = column_values(X.iloc[:, j], keep_integers=False)
            elif is_sequence(X):
                if source is None:
                    source = as_array(X, object).reshape(-1, model.n_feats)
                col = source[:, j]
            else:
                col = before[..., j].reshape(-1)
            if col.dtype != object and (
                col.dtype.kind != "f" or col.itemsize >= result.itemsize
            ):
                continue
            known = restore_fractions(model, j, col)
            if known is not None:
                if np.may_share_memory(result, before):
                    result = result.copy()
                dest = result.reshape(-1, model.n_feats)[:, j]
                np.copyto(dest, known, where=~np.isnan(known))
    if before.dtype.kind == "f" and before.itemsize > result.itemsize:
        before = cast("FloatArray", before)
        for j in model.categorical_ordinal_indices:
            if j in model.excluded_features:
                continue
            col = before[..., j].reshape(-1)
            codes = result[..., j].reshape(-1)
            lost = (col != codes) & ~np.isnan(col)
            if lost.any():
                codes[lost] = _transform_column(
                    col[lost],
                    j,
                    model.ordinal_metadata[j],
                    model.handle_unseen_categorical_ordinal,
                    dtype,
                    "encoded ordinal",
                )
    return result


def _as_native_matrix(
    model: "gower_metric.Gower",
    X: DataFrameOrArray,
    record: pd.Series | None = None,
) -> FloatArray:
    """Return a C-contiguous ``(n, n_features)`` array of ``model.data_type``.

    Args:
        model (gower_metric.Gower): fitted Gower instance.
        X (DataFrameOrArray): input data of shape (n_samples, n_features).
        record (pd.Series | None): original row before conversion to a table.

    Returns:
        FloatArray: contiguous numeric array ready for the native kernel.

    """
    arr = as_encoded(model, X, _as_table(model, X))
    if arr is None:
        transformed = transform_for_kernel(model, X)
        arr = (
            transformed.to_numpy()
            if isinstance(transformed, pd.DataFrame)
            else np.asarray(transformed)
        )

    with np.errstate(over="ignore", under="ignore"):
        return as_native(arr, X if record is None else record, model)


def _file_mapping(array: AnyArray) -> AnyArray | None:
    """Find the original mapping, even under a view or a memoryview."""
    if not array.size:
        return None
    while True:
        base = array.base
        if isinstance(base, memoryview):
            base = base.obj
        elif not isinstance(base, (np.ndarray, mmap)):  # as_strided wraps the base
            base = getattr(base, "base", None)
        if not isinstance(base, np.ndarray) or base is array:
            break
        array = base
    if isinstance(array, np.memmap) and array.offset is not None:
        return array
    if isinstance(base, mmap):
        return np.ndarray(len(base), dtype=np.uint8, buffer=base)
    return None


def _shares_file(out: FloatArray, table: AnyArray) -> bool:
    """Check the bytes of a second mapping that the contiguous output would write."""
    target = _file_mapping(out)
    if target is None or (isinstance(target, np.memmap) and target.mode == "c"):
        return False
    source = _file_mapping(table)
    if source is None or source.base is target.base:
        return False
    target_id, target_offset, private = _mapped_file(target.ctypes.data)
    if private:
        return False
    source_id, source_offset, _ = _mapped_file(source.ctypes.data)
    unknown = "Cannot rule out overlapping file mappings. Use np.empty for out."
    if source_id is not None and target_id is not None:
        same = source_id == target_id
    elif not isinstance(source, np.memmap) or not isinstance(target, np.memmap):
        raise SharedMemoryError(unknown)
    elif source.filename is None or target.filename is None:
        return False
    elif source.filename == target.filename:
        same = True
    else:
        try:
            path = Path(os.fsdecode(source.filename))
            same = path.samefile(os.fsdecode(target.filename))
        except OSError:  # the file may no longer have its original name
            same = False
    if not same:
        return False

    if isinstance(source, np.memmap):
        source_offset = source.offset
        source = np.ndarray(source.nbytes, dtype=np.uint8, buffer=source)
    if isinstance(target, np.memmap):
        target_offset = target.offset
    if source_offset is None or target_offset is None:
        raise SharedMemoryError(unknown)
    start = (
        int(target_offset) + out.ctypes.data - target.ctypes.data - int(source_offset)
    )
    return np.shares_memory(table, source[max(0, start) : max(0, start + out.nbytes)])


def _shares_memory(
    out: FloatArray,
    table: object,
    seen: set[int] | None = None,
) -> bool:
    """Check the original buffers before columns or rows are combined into a copy."""
    parts: Iterable[object]
    if isinstance(table, memoryview):
        table = buffer_array(table)
    if type(table) is np.ndarray:
        shared = np.shares_memory(out, table) or (
            out.base is not None and table.base is not None and _shares_file(out, table)
        )
        if shared or table.dtype.kind != "O":
            return shared
        if seen is None:
            seen = set()
        table = cast("ObjectArray", table)
        parts = (v for v in table.flat if isinstance(v, (np.ndarray, memoryview)))
    elif is_sequence(table):
        # A sequence can expose an array as well as the individual row buffers.
        if (
            type(table) not in (list, tuple)
            and any(
                hasattr(table, name)
                for name in ("__array__", "__array_interface__", "__array_struct__")
            )
            and _shares_memory(out, np.asarray(table), seen)
        ):
            return True
        parts = (
            row
            for row in table
            if hasattr(row, "__len__") and not isinstance(row, (str, bytes))
        )
    elif isinstance(table, pd.DataFrame):
        # Use whole blocks where available, without building a Series per column.
        blocks = getattr(getattr(table, "_mgr", None), "arrays", None)
        if blocks is None:
            blocks = (col.array for _, col in table.items())
        parts = chain(table.axes, blocks)
    elif isinstance(table, pd.Series):
        parts = (table.index, table.array)
    elif isinstance(table, pd.MultiIndex):
        parts = chain(table.levels, table.codes)
    elif isinstance(table, pd.Index):
        return not isinstance(table, pd.RangeIndex) and _shares_memory(
            out,
            table.array,
        )
    elif isinstance(table, pd.arrays.IntervalArray):
        parts = (table.left, table.right)
    elif isinstance(table, pd.arrays.SparseArray):
        parts = (table.sp_values,)
    elif isinstance(table, pd.Categorical):
        parts = (table.codes, table.categories)
    elif isinstance(
        table,
        (
            MaskedArray,
            pd.arrays.BooleanArray,
            pd.arrays.IntegerArray,
            pd.arrays.FloatingArray,
        ),
    ):
        parts = (np.ma.getdata(table), np.ma.getmask(table))
    else:
        return _shares_memory(out, np.asarray(getattr(table, "asi8", table)), seen)
    for part in parts:
        if seen is not None and type(table) is np.ndarray:
            if id(part) in seen:
                continue
            seen.add(id(part))
        if _shares_memory(out, part, seen):
            return True
    return False


def _validate_out(
    out: FloatArray,
    shape: tuple[int, ...],
    *tables: DataFrameOrArray | Record | None,
) -> FloatArray:
    """Validate a user-supplied output buffer for zero-copy native writes.

    Args:
        out (FloatArray): user-supplied output buffer.
        shape (tuple[int, ...]): expected shape ``(rows, cols)``.
        *tables (DataFrameOrArray | Record | None): the caller's ``X`` and ``Y``.

    Returns:
        FloatArray: the validated ``out`` (unchanged).

    Raises:
        TypeError: If ``out`` is not a NumPy array.
        ValueError: If the buffer is invalid or has masked entries.
        SharedMemoryError: If ``out`` may overlap ``X``, ``Y`` or its own mask.

    """
    if not isinstance(out, np.ndarray):
        msg = "out must be a numpy ndarray"
        raise TypeError(msg)
    if out.shape != shape:
        msg = f"out must have shape {shape}, got {out.shape}"
        raise ValueError(msg)
    if out.dtype not in _OUT_DTYPES:
        msg = f"out must have dtype {', '.join(map(str, _OUT_DTYPES))}, got {out.dtype}"
        raise ValueError(msg)
    if not out.flags["C_CONTIGUOUS"]:
        msg = "out must be C-contiguous"
        raise ValueError(msg)
    if not out.flags["WRITEABLE"]:
        msg = "out must be writable"
        raise ValueError(msg)
    if any(t is not None and _shares_memory(out, t) for t in tables):
        msg = "out shares memory with X or Y, pass a separate buffer"
        raise SharedMemoryError(msg)
    if isinstance(out, MaskedArray) and (mask := out.mask) is not np.ma.nomask:
        if _shares_memory(out, mask):
            msg = "out shares memory with its mask, pass a separate buffer"
            raise SharedMemoryError(msg)
        if mask.any():
            msg = "out must not contain masked entries"
            raise ValueError(msg)
    return out


@contextmanager
def temporary_skip_oor(gower: "gower_metric.Gower") -> Generator[None]:
    """Temporarily skip the out-of-range check in ``gower.transform``.

    Only the innermost model skips the check in the current context. Exiting
    restores the previous setting. The model itself is unchanged.

    Args:
        gower (gower_metric.Gower): Fitted Gower instance.

    Yields:
        None

    Notes:
        A task or thread that inherits a copy of this context keeps its own
        setting even after the parent exits.

    """
    token = SKIPPING_OOR.set((gower, False))
    try:
        yield
    finally:
        SKIPPING_OOR.reset(token)


def _positions(rows: Iterable[object]) -> dict[object, int]:
    """Locate unique records in a sequence that may contain array views."""
    positions: dict[object, int] = {}
    for i, row in enumerate(rows):
        key: object = id(row)
        values = buffer_array(row) if isinstance(row, memoryview) else row
        if type(row) is pd.Series and isinstance(row.dtype, np.dtype):
            values = row.to_numpy()  # extension types can allocate a temporary array
        if is_row_array(values):
            key = (
                values.ctypes.data,
                values.shape,
                values.squeeze().strides,
                # StringDType can have an unhashable missing value.
                values.dtype.type if values.dtype.kind == "T" else values.dtype,
            )
            if isinstance(row, MaskedArray):
                mask = row.mask
                key = (
                    (key, mask.ctypes.data, mask.squeeze().strides)
                    if isinstance(mask, np.ndarray)
                    else (key, None)
                )
            elif isinstance(row, pd.Series):
                key = key, row_name(row.name)
        positions[key] = -1 if key in positions else i
    return positions


def _shared_rows(
    X: DataFrameOrArray,
    Y: DataFrameOrArray | Record,
) -> Iterable[tuple[int, int]]:
    """Locate a record on both sides of a cross matrix before encoding loses its identity."""
    if isinstance(X, memoryview):
        X = buffer_array(X)
    if isinstance(Y, memoryview):
        Y = buffer_array(Y)
    if is_sequence(X) or is_sequence(Y):
        if isinstance(Y, pd.DataFrame):
            for j, i in _shared_rows(Y, X):
                yield i, j
            return
        rows = [Y] if _is_record(Y) else Y
        if isinstance(X, pd.DataFrame):
            for j in _positions(rows).values():
                if j >= 0 and isinstance(series := rows[j], pd.Series):
                    for i, _ in _shared_array_rows(X, series):
                        yield i, j
            return
        positions = _positions(X)
        for key, j in _positions(rows).items():
            i = positions.get(key, -1)
            if i >= 0 and j >= 0 and is_same(X[i], rows[j], record=True):
                yield i, j
        return
    yield from _shared_array_rows(X, Y)


def _shared_array_rows(
    X: DataFrameOrArray,
    Y: DataFrameOrArray | Record,
) -> Iterable[tuple[int, int]]:
    """Find matching rows by their offsets in NumPy or pandas buffers."""
    columns: list[tuple[AnyArray, AnyArray]] = []
    if isinstance(X, pd.DataFrame) and isinstance(Y, pd.DataFrame):
        columns = row_buffers(X, Y)
        if not columns:
            return
        x, y = columns[0]
    elif isinstance(X, pd.DataFrame) and isinstance(Y, pd.Series) and X.shape[1]:
        x, y = X.iloc[:, 0].to_numpy(), Y.to_numpy()[:1]
    elif is_row_array(X) and is_row_array(Y):
        x, y = X, Y[np.newaxis] if Y.ndim == 1 else Y
    else:
        return

    if not np.may_share_memory(x, y):
        return
    # Use the first cell to find a candidate, then check the whole row.
    step = x.strides[0]
    if (not step and len(x) > 1) or (not y.strides[0] and len(y) > 1):
        return
    offset = y.ctypes.data - x.ctypes.data
    for j in range(len(y)):
        i, remainder = divmod(offset + j * y.strides[0], step or 1)
        if remainder or not 0 <= i < len(x):
            continue
        if isinstance(X, pd.DataFrame) and isinstance(Y, pd.DataFrame):
            same = row_name(X.index[i]) == row_name(Y.index[j]) and all(
                is_same(a[i : i + 1], b[j : j + 1]) for a, b in columns
            )
        elif isinstance(X, pd.DataFrame):
            same = is_same(X.iloc[i : i + 1], Y, record=True)
        else:
            same = is_same(x[i], y[j])
        if same:
            yield i, j


def calculate_matrix(
    gower: "gower_metric.Gower",
    X: DataFrameOrArray,
    *,
    data_type: FloatDType | None = None,
    matrix_type: MatrixType = "distance",
    out: FloatArray | None = None,
    Y: DataFrameOrArray | Record | None = None,
) -> FloatArray:
    """Compute a dense matrix of pairwise distances or similarities.

    Keep the fitted column order for raw or encoded inputs. Numeric
    values may be read as codes. Use ``gower.transform`` to check raw labels
    before comparing them. To convert the result to a sparse matrix, use
    ``scipy.sparse.csr_matrix`` (cast float16 to float32 first).

    Args:
        gower (gower_metric.Gower): Model to use. If unfitted, it fits on
            ``X`` alone before comparing rows.
        X (DataFrameOrArray): Dense table of shape ``(n, n_features)``.
        data_type (FloatDType | None): Output precision without ``out``.
            Defaults to the model's precision, which always determines
            the calculation precision.
        matrix_type (str): ``"distance"`` (default) or ``"similarity"``.
        out (FloatArray | None): Optional writable, C-contiguous NumPy array
            of the result shape. Use native-endian float32 or float64, or
            float16 on builds with native half precision. The buffer must
            not overlap ``X``, ``Y`` or its own mask. A mask must be all False.
            Its dtype determines the output dtype.
            NumPy still parses ``data_type`` before the buffer is checked.
        Y (DataFrameOrArray | Record | None): Optional second table of shape
            ``(m, n_features)`` or a single record. A vector or Series counts
            as one record. When omitted, each row of ``X`` is compared with
            every row of ``X``.

    Returns:
        FloatArray: Shape ``(n, n)`` without ``Y``, ``(n, m)`` with a second
        table or ``(n, 1)`` with one record. The function writes directly
        into ``out`` and returns that same object when supplied.

    Raises:
        ValueError: For SciPy sparse inputs, invalid columns, an unknown
            matrix type, rejected values, masked entries in ``out``, a read-only
            buffer or an invalid buffer shape, dtype or layout.
        SharedMemoryError: If ``out`` overlaps an input or its own mask, or if
            overlap with a separate ``mmap`` cannot be ruled out.
        TypeError: If ``out`` is not a NumPy array, NumPy cannot parse
            ``data_type``, or an active numeric column holds complex numbers or an
            incompatible mix of dates, durations and numbers. Without ``out``,
            requesting an integer or boolean result also raises this error.
        NotImplementedError: If automatic fitting requires unavailable
            native half precision.

    Warns:
        UserWarning: After automatic fitting on ``X``. The usual fitting
            and comparison warnings also apply.

    Note:
        With ``"max_dist"``, a shared row view that can be identified
        uniquely on both sides counts as the record itself.

        On POSIX builds with OpenMP, a child forked after the engine was
        imported computes matrices on one thread, even if the parent never
        computed one. This does not guarantee general fork safety.

    Example:
        >>> import numpy as np
        >>> from gower_metric import Config, Gower
        >>> from gower_metric.utils.matrix.distance import calculate_matrix
        >>> data = np.array([[0], [1], [2]])
        >>> gower = Gower(Config(feature_types={0: "numeric"})).fit(data)
        >>> out = np.empty((3, 1), dtype=np.float32)
        >>> calculate_matrix(gower, data, Y=[1], out=out) is out
        True
        >>> out.ravel().tolist()
        [0.5, 0.0, 0.5]
        >>> calculate_matrix(gower, data, matrix_type="similarity").shape
        (3, 3)

    """
    check_dense(X)

    # A subclass may decide on the original instance. A refit can fail after that.
    fitted = fitted_view(gower) if gower.is_fitted else None
    if fitted is None:
        own = unshared(gower)
        # A wrapper may delegate the warning context but implement its own fit.
        own._fit_for_transform(own.fit, X)  # noqa: SLF001
        if own is not gower:
            publish(gower, own, only_if_unfitted=True)
        msg = "Calling .fit(X) inside calculate_matrix."
        warnings.warn(msg, UserWarning, stacklevel=2)
        fitted = as_fitted(own)

    gower = fitted
    check_column_order(gower, X, Y)

    if data_type is None:
        data_type = gower.data_type

    if matrix_type not in ("distance", "similarity"):
        msg = (
            f"Unknown matrix_type '{matrix_type}'. Must be 'distance' or 'similarity'."
        )
        raise ValueError(msg)
    similarity = matrix_type == "similarity"

    if is_same(X, Y):  # each record meets itself on the diagonal
        Y = None
    if Y is not None:
        check_dense(Y)
    others = cast("AnyArray", [Y] if _is_record(Y) else Y)
    record = None
    if isinstance(Y, pd.Series):
        table = _as_table(gower, X)
        alike = as_encoded(gower, X, table) is not None
        values = as_array(Y)
        if (
            values.shape == (gower.n_feats,)
            and as_encoded(
                gower,
                Y,
                values,
                beside=None if alike else table,
                alike=alike,
            )
            is not None
        ):
            record = Y
            others = values[np.newaxis]
    data = _as_native_matrix(gower, X)
    data_y = None if Y is None else _as_native_matrix(gower, others, record)
    shape = (len(data), len(data) if data_y is None else len(data_y))

    target = np.dtype(data_type)
    if target not in _OUT_DTYPES:
        target = np.dtype(gower.data_type)

    result = (
        np.empty(shape, dtype=target)
        if out is None
        else _validate_out(out, shape, X, Y)
    )

    kernel = cast("NativeKernel", gower.cpp_config)
    if data_y is None:
        kernel.calculate_matrix(data, result, similarity)
    else:
        kernel.calculate_matrix_xy(data, data_y, result, similarity)
        if gower.missing_strategy == "max_dist" and Y is not None and result.size:
            cells = np.asarray(result)
            for i, j in _shared_rows(X, Y):
                if not np.isnan(cells[i, j]):
                    cells[i, j] = int(similarity)

    if out is None and result.dtype != np.dtype(data_type):
        return result.astype(data_type, casting="same_kind")

    return result
