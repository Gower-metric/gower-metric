// Copyright (c) 2025 - 2026 the gower-metric developers
// SPDX-License-Identifier: MIT

#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

namespace gower_detail {

template <typename T>
using Acc = std::conditional_t<(sizeof(T) < sizeof(float)), float, T>;

// Type the kernel computes T in
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
template <typename T>
using Calc = T;
#else
template <typename T>
using Calc = Acc<T>;
#endif

template <typename T>
inline auto rounded(const Calc<T> v) -> Calc<T> {
  return static_cast<Calc<T>>(static_cast<T>(v));
}

template <typename T>
inline auto abs_diff(const T a, const T b) -> T {
  if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    return std::fabs(a - b);
  } else {
    const T d = a - b;
    return d < T(0) ? static_cast<T>(-d) : d;
  }
}

/// The difference in double, not rounded to T, to compare with a window.
template <typename T>
inline auto exact_gap(const T a, const T b) -> double {
  return std::fabs(static_cast<double>(a) - static_cast<double>(b));
}

template <typename T>
inline auto level_index(const T code, const std::size_t levels) -> std::size_t {
  const auto c = static_cast<double>(code);
  const bool in_range = c >= 0.0 && c < static_cast<double>(levels);
  const auto idx = static_cast<std::size_t>(in_range ? c : 0.0);
  return (in_range && static_cast<double>(idx) == c) ? idx : levels;
}

}  // namespace gower_detail

// EOF
