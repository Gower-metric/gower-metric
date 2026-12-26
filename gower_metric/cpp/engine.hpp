// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>

#include "components/binary_asymmetric.hpp"
#include "components/binary_symmetric.hpp"
#include "components/categorical_nominal.hpp"
#include "components/categorical_ordinal.hpp"
#include "components/numeric.hpp"
#include "config/gower_config.hpp"
#include "utils/nan.hpp"

namespace gower_detail {

template <typename T>
struct WeightedSum {
  Acc<T> diff = 0;
  Acc<T> weight = 0;

  void add(const T w, const T d) {
    diff += static_cast<Acc<T>>(w) * static_cast<Acc<T>>(d);
    weight += w;
  }
};

}  // namespace gower_detail

template <typename T>
auto CppConfig<T>::calculate_distance(const T* x, const T* y) const -> T {
  using gower_detail::is_missing;
  using gower_detail::WeightedSum;

  WeightedSum<T> cat;
  WeightedSum<T> num;
  // in double, so that rounding cannot push a tie over the threshold
  WeightedSum<double> step_one;

  const T* weights = feature_weights.data();
  const auto weight_of = [&](const int i) -> T {
    return uniform_weights ? T(1) : weights[i];
  };
  const auto add_cat = [&](const int i, const T d) -> void {
    if (conditional_distances) {
      step_one.add(uniform_weights ? 1.0 : exact_weights[i], d);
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
    if (step_one.weight <= 0) return nan;
    const double threshold =
        static_cast<double>(conditional_distances_threshold_coeff) / p_cat;
    // room for the rounding of decimal weights and their sums
    const double epsilon = std::numeric_limits<double>::epsilon();
    const double room = uniform_weights ? 0 : 4 * p_cat * epsilon;
    if (step_one.diff / step_one.weight > threshold * (1 + room)) return T(1);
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

  if (conditional_distances) {
    return num.weight > T(0) ? static_cast<T>(num.diff / num.weight) : nan;
  }

  const gower_detail::Acc<T> total_w = cat.weight + num.weight;
  return total_w > T(0) ? static_cast<T>((cat.diff + num.diff) / total_w) : nan;
}

// EOF
