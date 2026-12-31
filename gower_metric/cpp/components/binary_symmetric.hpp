// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

/// Two records and the binary symmetric feature to compare.
template <typename T>
struct BinarySymmetricParams {
  const T* x;
  const T* y;
  int i;
  /// One of the two codes; which one does not change the result.
  T positive;
};

/// 0 if the two records agree, 1 if they differ.
template <typename T>
auto compute_binary_symmetric_diff(const BinarySymmetricParams<T>& params)
    -> T {
  const int i = params.i;
  const bool x_positive = params.x[i] == params.positive;
  const bool y_positive = params.y[i] == params.positive;

  return x_positive == y_positive ? T(0) : T(1);
}

// EOF
