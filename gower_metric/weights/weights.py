# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from gower_metric._typing import FloatArray
from gower_metric.core.config import Config


def get_weights(
    n_features: int,
    config: Mapping[Any, float] | str | None = None,
    col_names: Sequence[object] | None = None,
) -> FloatArray:
    """Get weights for features based on the provided configuration.

    Args:
        n_features (int): Number of features.
        config (Mapping[int | str, float] | str | None): Configuration for weights. If None or "uniform", all features will have equal weight of 1.
            If a dictionary, keys are feature indices or column names and values are weights.
        col_names (Sequence[object] | None): Column names of the data. If None, the
            positions are the names.

    Returns:
        FloatArray: Array of weights for each feature.

    Raises:
        ValueError: If config is not None, "uniform", or a dictionary, if
            a key does not mean exactly one column, if two keys mean the same
            column, or if a weight is negative or not finite.

    """
    w = np.ones(n_features, dtype=float)

    if isinstance(config, Mapping):
        # Config checks weights only when built; they may be set later. Read them
        # once, so that the weights stored are the weights checked.
        config = {k: float(v) for k, v in config.items()}
        config = cast("Mapping[Any, float]", Config.check_feature_weights(config))
        named: dict[str, list[int]] = {}
        for i, name in enumerate(range(n_features) if col_names is None else col_names):
            named.setdefault(name if isinstance(name, str) else str(name), []).append(i)
        weighted: set[int] = set()
        for key, val in config.items():
            columns = named.get(key, []) if isinstance(key, str) else [key]
            if len(columns) != 1:
                msg = (
                    f"feature_weights key {key!r} is the name of {len(columns)} "
                    "columns, not of one."
                )
                raise ValueError(msg)
            idx = columns[0]
            if not 0 <= idx < n_features:
                msg = f"feature_weights index {idx} is out of bounds for {n_features} features."
                raise ValueError(msg)
            if idx in weighted:
                msg = f"feature_weights gives column {idx} two weights."
                raise ValueError(msg)
            weighted.add(idx)
            w[idx] = val

    elif config is None or config == "uniform":
        pass

    else:
        msg = (
            "config must be None, 'uniform', or a dictionary mapping feature "
            f"indices to weights, got {type(config).__name__}"
        )
        raise ValueError(
            msg,
        )

    return w
