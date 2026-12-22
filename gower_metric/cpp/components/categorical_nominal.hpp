// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

/// Two records and the nominal feature to compare.
template <typename T>
struct CategoricalNominalParams {
  const T* x;
  const T* y;
  int i;
};

/// 0 if the two records share the category, 1 if they do not.
template <typename T>
auto compute_categorical_nominal_diff(const CategoricalNominalParams<T>& params)
    -> T {
  const int i = params.i;

  return params.x[i] == params.y[i] ? T(0) : T(1);
}

// EOF
