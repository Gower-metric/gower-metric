// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "components/binary_asymmetric.hpp"
#include "components/binary_symmetric.hpp"
#include "components/categorical_nominal.hpp"
#include "components/categorical_ordinal.hpp"
#include "components/numeric.hpp"
#include "config/gower_config.hpp"
#include "utils/nan.hpp"

namespace gower_detail {

// Compare (p_cat - coeff) * different with coeff * same. A tie is
// possible if the smallest difference allowed by binary64 rounding is <= 0.
struct StepOne {
  // A binary64 midpoint starts in words 0..63. Each product uses four.
  std::array<std::int64_t, 67> sum;
  int first = 67;
  int end = 0;
  bool open = false;

  void add(const StepWeight& w, bool different) {
    if (w.first < 0) return;
    if (end == 0) sum.fill(0);
    first = std::min(first, w.first);
    end = std::max(end, w.first + 4);
    open |= w.open;
    const auto& parts = different ? w.different : w.same;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      const std::int64_t part = parts[i];
      sum[w.first + i] += different ? part : -part;
    }
  }

  [[nodiscard]] auto above() const -> bool {
    constexpr auto base = std::int64_t{1} << 32;
    std::int64_t carry = 0;
    bool positive = open;  // odd significands exclude the midpoint
    for (int i = first; i < end; ++i) {
      carry += sum[i];
      if (carry % base != 0) positive = carry > 0;
      carry /= base;
    }
    return carry == 0 ? positive : carry > 0;
  }
};

template <typename T>
struct WeightedSum {
  T scale;
  Acc<T> diff = 0;
  Acc<T> weight = 0;

  void add(T w, const T d) {
    if constexpr (sizeof(T) >= sizeof(float)) w = w * scale * scale;
    diff += static_cast<Acc<T>>(w) * static_cast<Acc<T>>(d);
    weight += w;
  }
};

}  // namespace gower_detail

template <typename T>
auto CppConfig<T>::calculate_distance(const T* x, const T* y) const -> T {
  return scaled_distance(x, y, weight_scale);
}

template <typename T>
auto CppConfig<T>::scaled_distance(const T* x, const T* y, T scale) const -> T {
  using gower_detail::is_missing;
  using gower_detail::WeightedSum;

  WeightedSum<T> cat{scale};
  WeightedSum<T> num{scale};
  gower_detail::StepOne step_one;

  const T* weights = feature_weights.data();
  const auto weight_of = [&](const int i) -> T {
    return uniform_weights ? T(1) : weights[i];
  };
  const auto add_cat = [&](const int i, const T d) -> void {
    if (conditional_distances) {
      step_one.add(step_weights[i], d != T(0));
    } else {
      cat.add(weight_of(i), d);
    }
  };
  // "raise_error" is left to raise_if_missing(): an OpenMP loop must not throw
  const bool max_dist = missing_strategy == MissingStrategy::MAX_DISTANCE;

  for (const int i : nominal_group) {
    if (is_missing(x[i], y[i])) {
      if (max_dist) add_cat(i, T(1));
      continue;
    }
    add_cat(i, compute_categorical_nominal_diff(
                   CategoricalNominalParams<T>{x, y, i}));
  }

  WeightedSum<T>& ordinal_acc = conditional_distances ? num : cat;
  for (const int i : ordinal_group) {
    const T w = weight_of(i);
    if (is_missing(x[i], y[i])) {
      if (max_dist) ordinal_acc.add(w, T(1));
      continue;
    }
    const OrdinalRankMeta<T>& meta = ordinal_meta[i];
    ordinal_acc.add(
        w, compute_categorical_ordinal_diff(CategoricalOrdinalParams<T>{
               x, y, i, meta.cum.data(), meta.levels, meta.denom,
               meta.podani_denom, categorical_ordinal_calculation_type}));
  }

  for (const int i : binary_symmetric_group) {
    if (is_missing(x[i], y[i])) {
      if (max_dist) add_cat(i, T(1));
      continue;
    }
    add_cat(i, compute_binary_symmetric_diff(
                   BinarySymmetricParams<T>{x, y, i, domains[i].positive}));
  }

  for (const int i : binary_asymmetric_group) {
    if (is_missing(x[i], y[i])) {
      if (max_dist) add_cat(i, T(1));
      continue;
    }
    const auto result = compute_binary_asymmetric_diff(
        BinaryAsymmetricParams<T>{x, y, i, domains[i].positive});
    if (!result.present) continue;
    add_cat(i, result.diff);
  }

  const T nan = static_cast<T>(std::numeric_limits<double>::quiet_NaN());

  if (conditional_distances) {
    if (step_one.end == 0) return nan;
    if (conditional_distances_threshold_coeff < p_cat && step_one.above())
      return T(1);
  }

  for (const int i : numeric_group) {
    const T w = weight_of(i);
    if (is_missing(x[i], y[i])) {
      if (max_dist) num.add(w, T(1));
      continue;
    }
    num.add(w, compute_numeric_diff(NumericParams<T>{x, y, ranges.data(),
                                                     bandwidths.data(), i}));
  }

  const gower_detail::Acc<T> total_w = cat.weight + num.weight;
  if constexpr (sizeof(T) >= sizeof(float)) {
    // Missing values and shared absences can leave only the light weights.
    using Limits = std::numeric_limits<T>;
    if (scale_per_pair && scale == weight_scale && total_w > 0 &&
        std::isfinite(total_w)) {
      // Keep both the factor and the scaled sum finite.
      const int shift = std::min(Limits::max_exponent - 1 - std::ilogb(scale),
                                 (Limits::max_exponent - 2 - std::ilogb(total_w)) / 2);
      if (shift > 0) return scaled_distance(x, y, std::ldexp(scale, shift));
    }
  }
  return total_w > T(0) ? static_cast<T>((cat.diff + num.diff) / total_w) : nan;
}

// EOF
