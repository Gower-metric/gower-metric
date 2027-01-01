# Copyright (c) 2027 the gower-metric developers
# SPDX-License-Identifier: MIT

import os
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
    ObjectArray,
    Record,
    RecordKey,
    Transform,
)
from gower_metric.utils.to_array import as_array, loses_type, to_array

DEFAULT_MAXSIZE = 4096
MAXSIZE_WIDTH = 256
_TIME = object()  # a tuple can itself be a label


def _record_key(record: Record) -> RecordKey:
    """Build a key from the values the encoder sees.

    Args:
        record (Record): Raw record: array, Series, one-row DataFrame, or sequence
            of feature values.

    Returns:
        RecordKey: Key identifying the record by value.

    Raises:
        TypeError: If NumPy sees a scalar. The caller skips the cache.

    """
    if isinstance(record, np.ndarray):
        flat = record if record.ndim == 1 else record.ravel()
        if flat.dtype.kind not in "mMO":
            return tuple(flat if loses_type(flat.dtype) else flat.tolist())
    elif isinstance(record, (pd.Series, pd.DataFrame)):
        flat = to_array(record)
    else:
        # Iterating a flatiter would consume it, but NumPy sees the whole row.
        flat = as_array(record, object)
    # Comparing times in different units can overflow even when hashing succeeds.
    return tuple(
        (_TIME, v.dtype, v.astype(np.int64))
        if isinstance(v, (np.datetime64, np.timedelta64)) and not np.isnat(v)
        else v
        for v in flat
    )


class RowEncodeCache:
    """Bounded LRU turning raw records into native rows.

    It holds at most ``maxsize`` records, and for rows wider than
    ``MAXSIZE_WIDTH`` features at most ``maxsize * MAXSIZE_WIDTH`` encoded
    values.
    """

    _width = MAXSIZE_WIDTH
    passed: weakref.WeakValueDictionary[int, object]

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
        self._busy: dict[None, object] = {}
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
        self._busy = {}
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
            hit = self._access(key_a, key_b)
            if hit is not None:
                return hit
        except (TypeError, ValueError):  # not every value has a hash
            return self._encode(a, b, transform, data_type)

        pair = self._encode(a, b, transform, data_type)
        with suppress(TypeError, ValueError):  # some values refuse ==
            self._access(key_a, key_b, pair)
        return pair

    def _access(
        self,
        key_a: RecordKey,
        key_b: RecordKey,
        pair: tuple[FloatArray, FloatArray] | None = None,
    ) -> tuple[FloatArray, FloatArray] | None:
        """Look up or store both rows without making a signal handler wait."""
        # Only the call that claimed the slot may empty it, even on interruption.
        busy = self._busy
        token = object()
        held = None
        try:
            held = busy.setdefault(None, token) is token
            if not held:
                return None
            if pair is None:
                hit_a, hit_b = self._entries.get(key_a), self._entries.get(key_b)
                if hit_a is not None and hit_b is not None:
                    self._entries.move_to_end(key_a)
                    self._entries.move_to_end(key_b)
                    return hit_a, hit_b
            else:
                self._store(key_a, pair[0])
                self._store(key_b, pair[1])
        finally:
            if held or (held is None and busy.get(None) is token):
                del busy[None]
        return None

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
        rows = cast("ObjectArray", as_array([to_array(a), to_array(b)], object))
        try:
            encoded = np.asarray(transform(rows))
        except TypeError:  # dates beside the numbers they are encoded to
            encoded = np.vstack([transform(row[np.newaxis]) for row in rows])
        # A cached row must not keep its evicted partner alive.
        return encoded[0].astype(data_type), encoded[1].astype(data_type)

    def _store(self, key: RecordKey, row: FloatArray) -> None:
        """Insert one encoded record as most-recently-used and evict if needed.

        Args:
            key (RecordKey): Hashable key built from the raw record.
            row (FloatArray): The encoded record.

        """
        # An unseen value encoded as missing may need to warn again.
        for i in np.flatnonzero(~np.isfinite(row)):
            if not bool(pd.isna(key[i])):
                return
        # A shorter row does not shrink the rows already in the cache.
        width = max(self._width if self._entries else MAXSIZE_WIDTH, row.size)
        capacity = self.maxsize * MAXSIZE_WIDTH // width
        if capacity <= 0:
            return
        self._width = width
        # Evict before insertion so an interrupt cannot leave us over budget.
        self._entries.pop(key, None)
        while len(self._entries) >= capacity:
            self._entries.popitem(last=False)
        self._entries[key] = row


_caches: weakref.WeakSet[RowEncodeCache] = weakref.WeakSet()


def _renew_locks() -> None:
    """Release the caches held by other threads in the parent."""
    for cache in _caches:
        cache._busy = {}  # noqa: SLF001


if hasattr(os, "register_at_fork"):  # not on Windows
    os.register_at_fork(after_in_child=_renew_locks)
