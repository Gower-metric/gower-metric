# Copyright (c) 2025 - 2026 the gower-metric developers
# SPDX-License-Identifier: MIT

import math
from typing import TYPE_CHECKING

import numpy as np

from gower_metric._typing import FloatArray, FloatDType

if TYPE_CHECKING:
    from gower_metric.core.metric import Gower


def _size(weights: FloatArray, data_type: FloatDType) -> float:
    """Return what the type must hold: the largest weight in float16, else the sum."""
    return float(weights.max() if data_type is np.float16 else weights.sum())


def _too_small(held: FloatArray, data_type: FloatDType) -> bool:
    """Tell whether any of ``held`` is below the smallest normal ``data_type`` value."""
    if data_type is np.float16:
        held = held[(held == 0) | (held != held.astype(np.float16))]
    return bool((held < np.finfo(data_type).tiny).any())


def _scale_to_precision(weights: FloatArray, data_type: FloatDType) -> FloatArray:
    """Shift the weights by a power of two if ``data_type`` cannot hold them.

    Args:
        weights (FloatArray): Weights that are weighed against each other.
        data_type (FloatDType): The type the distances are computed in.

    Returns:
        FloatArray: The weights, shifted by one power of two if needed.

    Raises:
        ValueError: If the weights are too far apart for ``data_type``.

    """
    positive = weights > 0
    if not positive.any():
        return weights
    info = np.finfo(data_type)
    float16 = data_type is np.float16
    room = 1.0 if float16 else (1 + float(info.eps)) ** -int(positive.sum())
    limit = float(info.max) * room

    with np.errstate(over="ignore", under="ignore"):
        if _size(weights, data_type) <= limit and not _too_small(
            weights[positive],
            data_type,
        ):
            return weights
        top = math.frexp(float(weights.max()))[1]
        unit = _size(np.ldexp(weights, -top), data_type)
        shift = math.frexp(limit)[1] - math.frexp(unit)[1] - top
        if math.ldexp(unit, top + shift) > limit:
            shift -= 1
        scaled = np.ldexp(weights, shift)
        if _too_small(scaled[positive], data_type):
            name = np.dtype(data_type).name
            smallest = float(weights[positive].min())
            apart = math.log10(float(weights.max())) - math.log10(smallest)
            wider = "" if name == "float64" else ", or use a wider data_type"
            msg = (
                f"feature_weights are too far apart for {name}: the largest is "
                f"about 1e{apart:.0f} times the smallest positive one, which "
                f"{name} would round or lose beside it. Bring them closer "
                f"together{wider}."
            )
            raise ValueError(msg)
    return scaled


def scale_model_weights(model: "Gower") -> FloatArray:
    """Return the weights the coefficient uses, shifted to fit ``model.data_type``.

    Args:
        model (Gower): A model whose excluded features are known.

    Returns:
        FloatArray: The weights of each mean, shifted if needed, and 0 elsewhere.

    """
    weights: FloatArray = np.zeros_like(model.weights)
    excluded = set(model.excluded_features)
    one = {
        *model.binary_symmetric_indices,
        *model.binary_asymmetric_indices,
        *model.categorical_nominal_indices,
    } - excluded
    two = {
        *model.numeric_indices,
        *model.ratio_scale_indices,
        *model.categorical_ordinal_indices,
    } - excluded
    groups = [one, two] if model.conditional_distances else [one | two]
    for group in map(sorted, groups):
        weights[group] = _scale_to_precision(model.weights[group], model.data_type)
    return weights
