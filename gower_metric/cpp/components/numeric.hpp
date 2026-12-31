// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include "../utils/arith.hpp"

/// Two records and the numeric or ratio-scale feature to compare.
template <typename T>
struct NumericParams {
  const T* x;
  const T* y;
  /// Fitted range or IQR of every feature.
  const T* ranges;
  /// Window of every feature: a difference this small counts as 0.
  const double* bandwidths;
  int i;
};

/// 0 inside the window, else the difference divided by the range, at most 1.
/// With a range of 0, any difference above the window counts as 1.
template <typename T>
auto compute_numeric_diff(const NumericParams<T>& params) -> T {
  const int i = params.i;
  const T abs_diff = gower_detail::abs_diff(params.x[i], params.y[i]);
  const double gap = gower_detail::exact_gap(params.x[i], params.y[i]);

  if (params.ranges[i] > 0) {
    T diff = static_cast<T>(abs_diff / params.ranges[i]);

    if (params.bandwidths[i] > 0 && gap <= params.bandwidths[i]) {
      return T(0.0);
    }

    if (diff > T(1.0)) return T(1.0);
    return diff;
  }

  return gap > params.bandwidths[i] ? T(1.0) : T(0.0);
}

// EOF
