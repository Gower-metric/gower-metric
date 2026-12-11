# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

from collections.abc import Mapping

import numpy as np

from gower_metric._typing import FloatArray
from gower_metric.core.config import Config


def get_weights(
    n_features: int,
    config: Mapping[int, float] | str | None = None,
) -> FloatArray:
    """Get weights for features based on the provided configuration.

    Args:
        n_features (int): Number of features.
        config (Mapping[int, float] | str | None): Configuration for weights. If None or "uniform", all features will have equal weight of 1.
            If a dictionary, keys are feature indices and values are weights.

    Returns:
        FloatArray: Array of weights for each feature.

    Raises:
        ValueError: If config is not None, "uniform", or a dictionary, if
            a key is negative or not below n_features, or if a weight is
            negative or not finite.

    """
    w = np.ones(n_features, dtype=float)

    if isinstance(config, Mapping):
        # Config checks weights only when built; they may be set later. Read them
        # once, so that the weights stored are the weights checked.
        config = {k: float(v) for k, v in config.items()}
        Config.check_feature_weights(config)
        for idx, val in config.items():
            if not 0 <= idx < n_features:
                msg = f"feature_weights index {idx} is out of bounds for {n_features} features."
                raise ValueError(msg)
            w[idx] = float(val)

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
