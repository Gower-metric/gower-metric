# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
import threading
import weakref
from collections import OrderedDict
from contextlib import suppress
from datetime import datetime
from typing import cast

import numpy as np
import pandas as pd

from gower_metric._typing import (
    FloatArray,
    FloatDType,
    Record,
    RecordKey,
    Transform,
)
from gower_metric.utils.to_array import to_array

DEFAULT_MAXSIZE = 4096
MAXSIZE_WIDTH = 256


def _record_key(record: Record) -> RecordKey:
    """Build a hashable key from a raw record, converting only a DataFrame.

    Args:
        record (Record): Raw record: array, Series, one-row DataFrame, or sequence
            of feature values.

    Returns:
        RecordKey: Key identifying the record by value.

    Raises:
        TypeError: If the record is not iterable. Callers treat that as
            "uncacheable" rather than as a failure.

    """
    if isinstance(record, np.ndarray):
        flat = record if record.ndim == 1 else record.ravel()
        return tuple(flat.tolist())
    if isinstance(record, pd.Series):
        return tuple(record.tolist())
    if isinstance(record, pd.DataFrame):
        return tuple(to_array(record).tolist())
    return tuple(record)


class RowEncodeCache:
    """Bounded LRU turning raw records into native rows.

    It holds at most ``maxsize`` records, and for rows wider than
    ``MAXSIZE_WIDTH`` features at most ``maxsize * MAXSIZE_WIDTH`` encoded
    values.
    """

    def __init__(self, maxsize: int = DEFAULT_MAXSIZE) -> None:
        """Initialize an empty cache.

        Args:
            maxsize (int): Maximum number of encoded records retained, fewer
                for rows wider than ``MAXSIZE_WIDTH`` features.

        """
        self.maxsize: int = maxsize
        self.columns: tuple[object, ...] = ()  # the last ones that passed the check
        # and all of them that are still in use, by their id
        self.passed = weakref.WeakValueDictionary[int, object]()
        self._entries: OrderedDict[RecordKey, FloatArray] = OrderedDict()
        self._lock = threading.Lock()
        _caches.add(self)

    def __len__(self) -> int:
        """Return the number of memorized records.

        Returns:
            int: Current entry count.

        """
        return len(self._entries)

    def __getstate__(self) -> dict[str, object]:
        """Return the picklable state without the entries.

        Returns:
            dict[str, object]: Configuration needed to restore an empty cache.

        """
        return {"maxsize": self.maxsize}

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore an empty cache with the stored capacity.

        Args:
            state (dict[str, object]): State produced by ``__getstate__``.

        """
        self.maxsize = int(cast("int", state["maxsize"]))
        self.columns = ()
        self.passed = weakref.WeakValueDictionary()
        self._entries = OrderedDict()
        self._lock = threading.Lock()
        _caches.add(self)

    def encode_pair(
        self,
        a: Record,
        b: Record,
        transform: Transform,
        data_type: FloatDType,
    ) -> tuple[FloatArray, FloatArray]:
        """Return both records encoded.

        Args:
            a (Record): First raw record.
            b (Record): Second raw record.
            transform (Transform): Encoder mapping a ``(n, n_features)`` block of
                raw values to its numeric representation.
            data_type (FloatDType): Native compute precision of the result.

        Returns:
            tuple[FloatArray, FloatArray]: Contiguous encoded records.

        """
        try:
            key_a = _record_key(a)
            key_b = _record_key(b)
            # an hour that repeats in autumn is equal to the one before
            key_a += tuple(v.fold for v in key_a if isinstance(v, datetime))
            key_b += tuple(v.fold for v in key_b if isinstance(v, datetime))
            key_a += tuple(map(type, key_a))  # an equal float may be another label
            key_b += tuple(map(type, key_b))
            with self._lock:
                hit_a, hit_b = self._entries.get(key_a), self._entries.get(key_b)
                if hit_a is not None and hit_b is not None:
                    self._entries.move_to_end(key_a)
                    self._entries.move_to_end(key_b)
                    return hit_a, hit_b
        except (TypeError, ValueError):  # not every value has a hash
            return self._encode(a, b, transform, data_type)

        encoded_a, encoded_b = self._encode(a, b, transform, data_type)
        with suppress(TypeError), self._lock:  # some values refuse ==
            self._store(key_a, encoded_a)
            self._store(key_b, encoded_b)
        return encoded_a, encoded_b

    @staticmethod
    def _encode(
        a: Record,
        b: Record,
        transform: Transform,
        data_type: FloatDType,
    ) -> tuple[FloatArray, FloatArray]:
        """Encode both records in a single ``transform`` call if they can be.

        Args:
            a (Record): First raw record.
            b (Record): Second raw record.
            transform (Transform): Encoder to apply.
            data_type (FloatDType): Native compute precision of the result.

        Returns:
            tuple[FloatArray, FloatArray]: Contiguous encoded records.

        """
        rows = np.vstack((to_array(a).reshape(1, -1), to_array(b).reshape(1, -1)))
        try:
            encoded = np.asarray(transform(rows))
        except TypeError:  # dates beside the numbers they are encoded to
            encoded = np.vstack([transform(row[np.newaxis]) for row in rows])
        pair = np.ascontiguousarray(encoded, dtype=data_type)
        return pair[0], pair[1]

    def _store(self, key: RecordKey, row: FloatArray) -> None:
        """Insert one encoded record as most-recently-used and evict if needed.

        Args:
            key (RecordKey): Hashable key built from the raw record.
            row (FloatArray): The encoded record.

        """
        self._entries[key] = row
        self._entries.move_to_end(key)
        width = max(row.size, MAXSIZE_WIDTH)
        while len(self._entries) * width > self.maxsize * MAXSIZE_WIDTH:
            self._entries.popitem(last=False)


_caches: weakref.WeakSet[RowEncodeCache] = weakref.WeakSet()


def _renew_locks() -> None:
    """Renew the locks in a forked child: a thread that held one is gone there."""
    for cache in _caches:
        cache._lock = threading.Lock()  # noqa: SLF001


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_renew_locks)
