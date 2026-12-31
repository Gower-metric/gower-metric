// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#include "gower_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "../utils/config_converter.hpp"

namespace {

// Split a binary64 midpoint times a column count into base-2^32 digits.
auto digits(std::uint64_t midpoint, int offset, unsigned count)
    -> std::array<std::uint32_t, 4> {
  const std::uint64_t low = midpoint << offset;
  const std::uint64_t high = (midpoint >> 32) >> (32 - offset);
  std::array<std::uint32_t, 4> parts = {static_cast<std::uint32_t>(low),
                                        static_cast<std::uint32_t>(low >> 32),
                                        static_cast<std::uint32_t>(high), 0};
  std::uint64_t carry = 0;
  for (auto& part : parts) {
    carry += static_cast<std::uint64_t>(part) * count;
    part = static_cast<std::uint32_t>(carry);
    carry >>= 32;
  }
  return parts;
}

auto step_weight(double w, int n, int coeff, bool equal_weights) -> StepWeight {
  if (!(w > 0) || !std::isfinite(w)) return {};
  if (equal_weights) w = 1;  // A common factor cancels before rounding.
  int exponent = 0;
  std::frexp(w, &exponent);
  int shift = std::max(0, exponent + 1021);
  const auto m = static_cast<std::uint64_t>(std::ldexp(w, 1074 - shift));
  // At a power of two the preceding gap can be half the following one.
  const bool boundary = shift > 0 && m == (std::uint64_t{1} << 52);
  if (boundary) --shift;
  const auto lower = (boundary ? 4 : 2) * m - 1;
  const auto upper = (boundary ? 2 : 1) * (2 * m + 1);
  return {digits(lower, shift % 32, std::max(0, n - coeff)),
          digits(upper, shift % 32, coeff), shift / 32, (m & 1) != 0};
}

template <typename T>
auto view_size(const ConfigVector<T>& v) -> std::size_t {
  return v.is_valid() ? static_cast<std::size_t>(v.shape(0)) : 0;
}

template <typename T>
void validate(const CppConfigData<T>& data) {
  const auto n = data.feature_types.size();

  const auto weights_size = view_size(data.feature_weights);
  const auto step_size = view_size(data.step_one_weights);
  const auto ranges_size = view_size(data.ranges);
  const auto bandwidths_size = view_size(data.bandwidths);

  if (weights_size != 0 && weights_size != n) {
    throw std::invalid_argument(
        "feature_weights length (" + std::to_string(weights_size) +
        ") does not match feature_types length (" + std::to_string(n) + ")");
  }
  if (step_size != 0 && step_size != n) {
    throw std::invalid_argument(
        "step_one_weights length does not match feature_types length");
  }
  if (ranges_size != n) {
    throw std::invalid_argument(
        "ranges length (" + std::to_string(ranges_size) +
        ") does not match feature_types length (" + std::to_string(n) + ")");
  }
  if (bandwidths_size != n) {
    throw std::invalid_argument(
        "bandwidths length (" + std::to_string(bandwidths_size) +
        ") does not match feature_types length (" + std::to_string(n) + ")");
  }
  if (view_size(data.lower) != n || view_size(data.upper) != n) {
    throw std::invalid_argument(
        "lower and upper must have feature_types length");
  }
  if (data.conditional_distances_threshold_coeff < 1) {
    throw std::invalid_argument(
        "conditional_distances_threshold_coeff must be at least 1, got " +
        std::to_string(data.conditional_distances_threshold_coeff));
  }
}

}  // namespace

template <typename T>
void CppConfig<T>::configure_arguments(const CppConfigData<T>& data) {
  validate(data);
  const std::scoped_lock lock(configuring);
  try {
    configure_locked(data);
  } catch (...) {  // a throw halfway must not leave a half-written config
    n_features = 0;
    for (auto* group : {&numeric_group, &nominal_group, &ordinal_group,
                        &binary_symmetric_group, &binary_asymmetric_group,
                        &checked_features}) {
      group->clear();
    }
    for (auto* values : {&feature_weights, &ranges}) values->clear();
    step_weights.clear();
    bandwidths.clear();
    throw;
  }
}

template <typename T>
void CppConfig<T>::configure_locked(const CppConfigData<T>& data) {
  const auto n = data.feature_types.size();

  const auto weights_size = view_size(data.feature_weights);
  const auto ranges_size = view_size(data.ranges);
  const auto bandwidths_size = view_size(data.bandwidths);

  n_features = static_cast<int>(n);

  feature_types.clear();
  feature_types.reserve(n);
  for (const auto& t : data.feature_types) {
    feature_types.push_back(string_to_feature_type(t));
  }

  numeric_group.clear();
  nominal_group.clear();
  ordinal_group.clear();
  binary_symmetric_group.clear();
  binary_asymmetric_group.clear();
  for (std::size_t i = 0; i < n; ++i) {
    const auto idx = static_cast<int>(i);
    switch (feature_types[i]) {
      case FeatureTypes::NUMERIC:
      case FeatureTypes::RATIO_SCALE_INTERVAL:
        numeric_group.push_back(idx);
        break;
      case FeatureTypes::CATEGORICAL_NOMINAL:
        nominal_group.push_back(idx);
        break;
      case FeatureTypes::CATEGORICAL_ORDINAL:
        ordinal_group.push_back(idx);
        break;
      case FeatureTypes::BINARY_SYMMETRIC:
        binary_symmetric_group.push_back(idx);
        break;
      case FeatureTypes::BINARY_ASYMMETRIC:
        binary_asymmetric_group.push_back(idx);
        break;
    }
  }

  feature_weights.clear();
  uniform_weights = true;
  T smallest = 0;
  T largest = 0;
  for (std::size_t i = 0; i < weights_size; ++i) {
    const double w = data.feature_weights.data()[i];
    feature_weights.push_back(static_cast<T>(w));
    if (w != 1) uniform_weights = false;
    const T stored = feature_weights.back();
    if (stored > 0 && (!smallest || stored < smallest)) smallest = stored;
    largest = std::max(largest, stored);
  }
  if constexpr (sizeof(T) >= sizeof(float)) {
    weight_scale = 1;
    scale_per_pair = false;
    if (!uniform_weights && smallest && std::isfinite(largest)) {
      // Keep w * d normal even at the smallest positive d, if the sum fits.
      using Limits = std::numeric_limits<T>;
      const int shift = (Limits::digits - std::ilogb(smallest)) / 2;
      const int top = std::ilogb(largest) + std::ilogb(n) + 2;
      const int room = std::max(0, (Limits::max_exponent - top - 1) / 2);
      weight_scale = std::ldexp(T(1), std::clamp(shift, 0, room));
      scale_per_pair = shift > room;
    }
  }

  const T* r_ptr = data.ranges.data();
  ranges.assign(r_ptr, r_ptr + ranges_size);
  const double* b_ptr = data.bandwidths.data();
  bandwidths.assign(b_ptr, b_ptr + bandwidths_size);
  lower.assign(data.lower.data(), data.lower.data() + n);
  upper.assign(data.upper.data(), data.upper.data() + n);
  out_of_range = string_to_out_of_range_strategy(data.out_of_range);
  missing_strategy = string_to_missing_strategy(data.missing_strategy);
  categorical_ordinal_calculation_type =
      string_to_categorical_ordinal_calculation_type(
          data.categorical_ordinal_calculation_type);
  conditional_distances = data.conditional_distances;
  conditional_distances_threshold_coeff =
      data.conditional_distances_threshold_coeff;
  const auto handle_unseen_binary_asymmetric =
      string_to_handle_unseen(data.handle_unseen_binary_asymmetric);
  const auto handle_unseen_binary_symmetric =
      string_to_handle_unseen(data.handle_unseen_binary_symmetric);
  const auto handle_unseen_categorical_nominal =
      string_to_handle_unseen(data.handle_unseen_categorical_nominal);
  const auto handle_unseen_categorical_ordinal =
      string_to_handle_unseen(data.handle_unseen_categorical_ordinal);

  ordinal_meta.assign(n, OrdinalRankMeta<T>{});
  for (const auto& [j, counts] : data.ordinal_counts) {
    if (j < 0 || static_cast<std::size_t>(j) >= n) {
      throw std::invalid_argument("ordinal_counts feature index " +
                                  std::to_string(j) + " out of range [0, " +
                                  std::to_string(n) + ")");
    }
    if (counts.empty()) continue;

    OrdinalRankMeta<T>& meta = ordinal_meta[j];
    const std::size_t c = counts.size();
    meta.levels = c;
    meta.cum.assign(c + 1, 0.0);
    for (std::size_t r = 0; r < c; ++r) {
      meta.cum[r + 1] = meta.cum[r] + counts[r];
    }

    std::size_t lo = 0;
    while (lo < c && counts[lo] <= 0.0) ++lo;
    std::size_t hi = c - 1;
    while (hi > lo && counts[hi] <= 0.0) --hi;
    meta.varies = lo < c && hi > lo;
    if (!meta.varies) continue;

    meta.denom = static_cast<T>(hi - lo);
    meta.podani_denom = 1.0 + (meta.cum[hi] - meta.cum[lo + 1]);
  }

  domains.assign(n, FeatureDomain<T>{});
  checked_features.clear();
  for (std::size_t f = 0; f < n; ++f) {
    FeatureDomain<T>& domain = domains[f];
    const FeatureTypes type = feature_types[f];
    const auto fitted = data.category_values.find(static_cast<int>(f));
    if (type == FeatureTypes::CATEGORICAL_ORDINAL) {
      if (ordinal_meta[f].levels == 0) continue;
      for (std::size_t l = 0; l < ordinal_meta[f].levels; ++l) {
        domain.values.push_back(static_cast<T>(l));
      }
      domain.strategy = handle_unseen_categorical_ordinal;
    } else if (fitted == data.category_values.end()) {
      continue;
    } else {
      for (const double v : fitted->second) {
        domain.values.push_back(static_cast<T>(v));
      }
      domain.strategy = type == FeatureTypes::CATEGORICAL_NOMINAL
                            ? handle_unseen_categorical_nominal
                        : type == FeatureTypes::BINARY_SYMMETRIC
                            ? handle_unseen_binary_symmetric
                            : handle_unseen_binary_asymmetric;
      if (type != FeatureTypes::CATEGORICAL_NOMINAL) {
        domain.room = 2 - domain.values.size();
        if (domain.room == 0) domain.positive = domain.values[1];
      }
      std::sort(domain.values.begin(), domain.values.end());
    }
    for (std::size_t i = 0; i < domain.values.size(); ++i) {
      domain.positions &= domain.values[i] == static_cast<T>(i);
    }
    checked_features.push_back(static_cast<int>(f));
  }

  excluded.assign(n, 0);
  for (const int f : data.excluded_features) {
    if (f < 0 || static_cast<std::size_t>(f) >= n) {
      throw std::invalid_argument("excluded_features index " +
                                  std::to_string(f) + " out of range [0, " +
                                  std::to_string(n) + ")");
    }
    excluded[static_cast<std::size_t>(f)] = 1;
  }
  const auto drop = [this](std::vector<int>& group) -> void {
    group.erase(std::remove_if(group.begin(), group.end(),
                               [this](const int f) -> bool {
                                 return excluded[static_cast<std::size_t>(f)] !=
                                        0;
                               }),
                group.end());
  };
  drop(numeric_group);
  drop(nominal_group);
  drop(ordinal_group);
  drop(binary_symmetric_group);
  drop(binary_asymmetric_group);
  p_cat = 0;
  step_weights.clear();
  if (conditional_distances) {
    const auto& original = view_size(data.step_one_weights)
                               ? data.step_one_weights
                               : data.feature_weights;
    const double* weights = view_size(original) ? original.data() : nullptr;
    step_weights.resize(n);
    double first_weight = 0;
    bool equal_weights = true;
    for (std::size_t i = 0; i < n; ++i) {
      if (in_conditional_first_step(feature_types[i]) && !excluded[i] &&
          (!weights || weights[i] > 0)) {
        const double w = weights ? weights[i] : 1;
        if (p_cat == 0) first_weight = w;
        if (w != first_weight) equal_weights = false;
        ++p_cat;
      }
    }
    for (std::size_t i = 0; i < n; ++i) {
      if (!in_conditional_first_step(feature_types[i]) || excluded[i]) continue;
      step_weights[i] = step_weight(weights ? weights[i] : 1, p_cat,
                                    conditional_distances_threshold_coeff,
                                    equal_weights);
    }
  }
  ordinal_group.erase(std::remove_if(ordinal_group.begin(), ordinal_group.end(),
                                     [this](const int f) -> bool {
                                       return !ordinal_meta[f].varies;
                                     }),
                      ordinal_group.end());
}

template struct CppConfig<double>;
template struct CppConfig<float>;
#ifdef GOWER_HAS_FLOAT16
template struct CppConfig<float16>;
#endif
