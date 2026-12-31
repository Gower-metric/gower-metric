// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <nanobind/ndarray.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <vector>

#include "../utils/enums.hpp"
#include "../utils/half_float.hpp"

/// Records counted at fit on each coded level, by feature index.
using OrdinalCounts = std::map<int, std::vector<double>>;
/// Codes known at fit, by feature index.
using CategoryValues = std::map<int, std::vector<double>>;

/// Read-only view of a NumPy vector with one entry per feature.
template <typename T>
using ConfigVector =
    nanobind::ndarray<const T, nanobind::ndim<1>, nanobind::c_contig,
                      nanobind::device::cpu>;

/// The fitted model as Python hands it over, before CppConfig copies it.
template <typename T>
struct CppConfigData {
  std::vector<std::string> feature_types;
  ConfigVector<double> feature_weights;
  ConfigVector<T> ranges;
  ConfigVector<double> bandwidths;

  // out-of-range bounds
  ConfigVector<T> lower;
  ConfigVector<T> upper;

  std::string out_of_range;
  std::string missing_strategy;
  std::string categorical_ordinal_calculation_type;
  bool conditional_distances = false;
  int conditional_distances_threshold_coeff = 1;
  ConfigVector<double> step_one_weights;
  std::string handle_unseen_binary_asymmetric;
  std::string handle_unseen_binary_symmetric;
  std::string handle_unseen_categorical_nominal;
  std::string handle_unseen_categorical_ordinal;
  OrdinalCounts ordinal_counts;
  std::vector<int> excluded_features;
  CategoryValues category_values;
};

/// What fit knows about the ranks of one ordinal feature.
template <typename T>
struct OrdinalRankMeta {
  /// Records counted below each level, levels + 1 entries.
  std::vector<double> cum;
  /// Number of coded levels.
  std::size_t levels = 0;
  /// True when at least two levels were observed.
  bool varies = false;
  /// Steps from the lowest to the highest observed level.
  T denom = 0;
  /// 1 + the records strictly between those two levels.
  double podani_denom = 1;
};

/// The codes a categorical or binary feature may hold.
template <typename T>
struct FeatureDomain {
  /// Known codes, sorted.
  std::vector<T> values;
  /// True when the codes are 0, 1, 2, ..., so no search is needed.
  bool positions = true;
  /// What to do with any other code.
  UnseenStrategy strategy = UnseenStrategy::ERROR;
  /// Binary features: the code that means present.
  T positive = 1;
  /// Binary features: how many new codes still fit; -1 means no limit.
  std::size_t room = static_cast<std::size_t>(-1);
};

/// The two contributions to the threshold test, in units of 2^-1075.
struct StepWeight {
  std::array<std::uint32_t, 4> different{};
  std::array<std::uint32_t, 4> same{};
  int first = -1;
  bool open = false;
};

/// The fitted model the kernel reads.
/// configure_arguments() fills it once, then any number of threads may compute.
template <typename T>
struct CppConfig {
  std::vector<FeatureTypes> feature_types;
  std::vector<T> feature_weights;
  std::vector<StepWeight> step_weights;
  std::vector<T> ranges;
  std::vector<double> bandwidths;
  std::vector<T> lower;
  std::vector<T> upper;

  // grouped features based on apperance, better for speed
  std::vector<int> numeric_group;
  std::vector<int> nominal_group;
  std::vector<int> ordinal_group;
  std::vector<int> binary_symmetric_group;
  std::vector<int> binary_asymmetric_group;

  int n_features = 0;
  /// Features in step one of the conditional distance: not excluded and with a
  /// weight above 0.
  int p_cat = 0;
  /// True when every weight is 1.
  bool uniform_weights = false;
  /// Multiply twice: the required power of two can exceed the type's range.
  T weight_scale = 1;
  bool scale_per_pair = false;
  MissingStrategy missing_strategy = MissingStrategy::IGNORE;
  OutOfRangeStrategy out_of_range = OutOfRangeStrategy::CLIP;
  CategoricalOrdinalCalculationTypes categorical_ordinal_calculation_type =
      CategoricalOrdinalCalculationTypes::KAUFMAN;
  bool conditional_distances = false;
  int conditional_distances_threshold_coeff = 1;
  std::vector<OrdinalRankMeta<T>> ordinal_meta;
  std::vector<FeatureDomain<T>> domains;
  /// Features whose codes are checked against their domain.
  std::vector<int> checked_features;

  // 1 for a column removed at fit
  std::vector<unsigned char> excluded;

  /// Held exclusively while configuring and shared while computing.
  mutable std::shared_mutex configuring;

  /// Checks and copies a fitted model. Arrays of the wrong length are refused
  /// and change nothing; a later failure leaves the config empty.
  void configure_arguments(const CppConfigData<T>& data);
  /// The copying part of configure_arguments(), which holds the lock.
  void configure_locked(const CppConfigData<T>& data);

  /// Gower distance of two records, NaN when there is nothing to compare; with
  /// conditional distances, when a step it needs has nothing to compare.
  auto calculate_distance(const T* x, const T* y) const -> T;

 private:
  auto scaled_distance(const T* x, const T* y, T scale) const -> T;
};

// EOF
