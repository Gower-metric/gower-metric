// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

/// Two records and the binary asymmetric feature to compare.
template <typename T>
struct BinaryAsymmetricParams {
  const T* x;
  const T* y;
  int i;
  /// Code that means the characteristic is present.
  T positive;
};

/// Difference of one pair, and whether the feature counts for it.
template <typename T>
struct BinaryAsymmetricDiff {
  T diff;
  /// False when both records lack the characteristic: the pair is left out.
  bool present;
};

/// 0 if both records have the characteristic, 1 if only one of them has it.
template <typename T>
auto compute_binary_asymmetric_diff(const BinaryAsymmetricParams<T>& params)
    -> BinaryAsymmetricDiff<T> {
  const int i = params.i;
  const bool x_positive = params.x[i] == params.positive;
  const bool y_positive = params.y[i] == params.positive;

  const bool present = x_positive || y_positive;

  return {x_positive != y_positive ? T(1) : T(0), present};
}

// EOF
