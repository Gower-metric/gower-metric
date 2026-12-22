// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

/// Measurement scale of a feature.
enum class FeatureTypes : std::uint8_t {
  CATEGORICAL_ORDINAL,
  CATEGORICAL_NOMINAL,
  BINARY_SYMMETRIC,
  BINARY_ASYMMETRIC,
  NUMERIC,
  RATIO_SCALE_INTERVAL,
};

/// What a missing value does to a pair: the feature is left out, it counts as
/// distance 1, or the call fails.
enum class MissingStrategy : std::uint8_t {
  IGNORE,
  MAX_DISTANCE,
  RAISE_ERROR,
};

/// How two ordinal levels are compared.
enum class CategoricalOrdinalCalculationTypes : std::uint8_t {
  KAUFMAN,
  PODANI,
};

/// What happens to a category that was not known at fit.
enum class UnseenStrategy : std::uint8_t {
  WARNING,
  ERROR,
  MISSING,
};

/// What happens to a numeric value outside the fitted range.
enum class OutOfRangeStrategy : std::uint8_t {
  CLIP,
  WARNING,
  ERROR,
};

// EOF