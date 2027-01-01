// Copyright (c) 2027 the gower-metric developers
// SPDX-License-Identifier: MIT

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#if defined(_OPENMP) && !defined(_WIN32)
#include <pthread.h>
#endif

#include <algorithm>
#include <climits>
#include <limits>
#include <shared_mutex>
#include <sstream>
#include <type_traits>

#include "engine.hpp"
#include "matrix/matrix.hpp"
#include "utils/config_converter.hpp"
#include "utils/half_float.hpp"
#include "utils/mapped_file.hpp"

// Source
// https://nanobind.readthedocs.io/en/latest/classes.html#classes

namespace nb = nanobind;
using namespace nb::literals;

template <typename T>
struct RegisterConfigParams {
  nb::module_& m;
  const char* config_name;
  const char* data_name;
};

struct Unseen {
  std::vector<std::string> warnings;
  size_t outside = -1;

  void warn() const {
    if (warnings.empty()) return;
    const nb::gil_scoped_acquire gil;
    const nb::object warn_user =
        nb::module_::import_("gower_metric.core.exceptions").attr("_warn_user");
    for (const std::string& text : warnings) warn_user(text);
  }
};

template <typename T>
auto check_rows(const CppConfig<T>& cfg, const T* data, const size_t n_rows,
                std::vector<T>& fixed, Unseen& unseen, const char input = 'X')
    -> const T* {
  const auto nf = static_cast<size_t>(cfg.n_features);
  const T inf = static_cast<T>(std::numeric_limits<double>::infinity());
  std::string outside;
  int unstorable = -1;
  for (const int f : cfg.numeric_group) {
    T lo = inf;
    T hi = -inf;
    for (size_t r = 0; r < n_rows; ++r) {
      const T v = data[(r * nf) + f];
      lo = v < lo ? v : lo;
      hi = v > hi ? v : hi;
    }
    if (cfg.out_of_range != OutOfRangeStrategy::CLIP &&
        (lo < cfg.lower[f] || hi > cfg.upper[f])) {
      std::ostringstream text;
      text.precision(std::numeric_limits<double>::max_digits10);
      text << '\n'
           << input << ": " << feature_type_name(cfg.feature_types[f])
           << " column " << f << ": values in [" << static_cast<double>(lo)
           << ", " << static_cast<double>(hi) << "], float"
           << sizeof(T) * CHAR_BIT << " bounds ["
           << static_cast<double>(cfg.lower[f]) << ", "
           << static_cast<double>(cfg.upper[f]) << "]";
      outside += text.str();
    }
    if (unstorable < 0 && (lo == -inf || hi == inf)) unstorable = f;
  }
  if (!outside.empty()) {
    const std::string head = "Out-of-range values detected";
    if (cfg.out_of_range == OutOfRangeStrategy::ERROR) {
      throw std::invalid_argument(head + ":" + outside);
    }
    if (unseen.outside == static_cast<size_t>(-1)) {
      unseen.outside = unseen.warnings.size();
      unseen.warnings.push_back(head +
                                " (distances will be clipped to [0, 1]):");
    }
    unseen.warnings[unseen.outside] += outside;
  }
  if (unstorable >= 0) {
    throw std::invalid_argument(
        std::string(1, input) + ": " +
        feature_type_name(cfg.feature_types[unstorable]) + " column " +
        std::to_string(unstorable) +
        " holds a value this precision cannot store.");
  }
  for (const int f : cfg.checked_features) {
    const FeatureDomain<T>& domain = cfg.domains[f];
    bool warned = false;
    for (size_t r = 0; r < n_rows; ++r) {
      const T v = data[(r * nf) + f];
      const size_t count = domain.values.size();
      if (!gower_detail::is_present(v) ||
          (domain.positions ? gower_detail::level_index(v, count) != count
                            : std::binary_search(domain.values.begin(),
                                                 domain.values.end(), v))) {
        continue;
      }
      if (domain.strategy != UnseenStrategy::MISSING && !warned) {
        std::ostringstream text;
        text.precision(std::numeric_limits<double>::max_digits10);
        text << "Unseen value " << static_cast<double>(v) << " in "
             << feature_type_name(cfg.feature_types[f]) << " column " << f;
        if (domain.room == 0) {
          text << ". Valid codes: [" << static_cast<double>(domain.values[0])
               << ", " << static_cast<double>(domain.values[1]) << "].";
        } else if (cfg.feature_types[f] == FeatureTypes::CATEGORICAL_ORDINAL) {
          text << ". Expected an integer code from 0 to " << count - 1 << ".";
        } else {
          text << ": it is not one of the values the column was fitted with.";
        }
        if (domain.strategy == UnseenStrategy::ERROR) {
          throw std::invalid_argument(text.str());
        }
        warned = true;
        unseen.warnings.push_back(
            text.str() +
            " Only the first unseen value is shown. "
            "Treating all unseen values as missing (np.nan).");
      }
      if (fixed.empty()) fixed.assign(data, data + (n_rows * nf));
      fixed[(r * nf) + f] =
          static_cast<T>(std::numeric_limits<double>::quiet_NaN());
    }
  }
  return fixed.empty() ? data : fixed.data();
}

template <typename T, typename Field>
auto locked(Field CppConfig<T>::* field) {
  return [field](const CppConfig<T>& self) -> Field {
    const nb::gil_scoped_release release;
    const std::shared_lock lock(self.configuring);
    return self.*field;
  };
}

template <typename T, typename TOut>
void register_matrix_methods(nb::class_<CppConfig<T>>& cls) {
  using Matrix =
      nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
  using OutMatrix =
      nb::ndarray<TOut, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

  cls.def(
      "calculate_matrix",
      [](const CppConfig<T>& self, const Matrix& data, const OutMatrix& out,
         const bool similarity) -> void {
        nb::gil_scoped_release release;
        const std::shared_lock lock(self.configuring);
        const size_t n = data.shape(0);
        if (data.shape(1) != static_cast<size_t>(self.n_features)) {
          throw std::invalid_argument("data must have n_features columns");
        }
        if (out.shape(0) != n || out.shape(1) != n) {
          throw std::invalid_argument("out must have shape (n_rows, n_rows)");
        }
        std::vector<T> fixed;
        Unseen unseen;
        const T* rows = check_rows(self, data.data(), n, fixed, unseen);
        unseen.warn();
        compute_gower_matrix<T, TOut>(self, rows, out.data(), n, similarity);
      },
      "data"_a.noconvert(), "out"_a.noconvert(), "similarity"_a = false,
      "Fill a pre-allocated (n, n) matrix with pairwise Gower distances. "
      "`out` may be any supported float width; narrower than the model's own "
      "precision rounds each cell on the way out.");

  cls.def(
      "calculate_matrix_xy",
      [](const CppConfig<T>& self, const Matrix& x_data, const Matrix& y_data,
         const OutMatrix& out, const bool similarity) -> void {
        nb::gil_scoped_release release;
        const std::shared_lock lock(self.configuring);
        const size_t n_x = x_data.shape(0);
        const size_t n_y = y_data.shape(0);
        if (x_data.shape(1) != static_cast<size_t>(self.n_features) ||
            y_data.shape(1) != static_cast<size_t>(self.n_features)) {
          throw std::invalid_argument("x and y must have n_features columns");
        }
        if (out.shape(0) != n_x || out.shape(1) != n_y) {
          throw std::invalid_argument("out must have shape (n_x, n_y)");
        }
        std::vector<T> fixed_x;
        std::vector<T> fixed_y;
        Unseen unseen;
        const T* x_rows = check_rows(self, x_data.data(), n_x, fixed_x, unseen);
        const T* y_rows =
            check_rows(self, y_data.data(), n_y, fixed_y, unseen, 'Y');
        unseen.warn();
        compute_gower_matrix_xy<T, TOut>(self, x_rows, n_x, y_rows, n_y,
                                         out.data(), similarity);
      },
      "x_data"_a.noconvert(), "y_data"_a.noconvert(), "out"_a.noconvert(),
      "similarity"_a = false,
      "Fill a pre-allocated (n_x, n_y) matrix with cross pairwise Gower.");
}

template <typename T>
void register_matrix_overloads(nb::class_<CppConfig<T>>& cls) {
  register_matrix_methods<T, T>(cls);
  if constexpr (!std::is_same_v<T, double>) {
    register_matrix_methods<T, double>(cls);
  }
  if constexpr (!std::is_same_v<T, float>) {
    register_matrix_methods<T, float>(cls);
  }
#ifdef GOWER_HAS_FLOAT16
  if constexpr (!std::is_same_v<T, float16>) {
    register_matrix_methods<T, float16>(cls);
  }
#endif
}

template <typename T>
void register_config(const RegisterConfigParams<T>& params) {
  using Row = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

  nb::class_<CppConfigData<T>>(params.m, params.data_name)
      .def(nb::init<>())
      .def_rw("feature_types", &CppConfigData<T>::feature_types,
              nb::lock_self())
      .def_rw("feature_weights", &CppConfigData<T>::feature_weights,
              nb::lock_self())
      .def_rw("ranges", &CppConfigData<T>::ranges, nb::lock_self())
      .def_rw("bandwidths", &CppConfigData<T>::bandwidths, nb::lock_self())
      .def_rw("lower", &CppConfigData<T>::lower, nb::lock_self())
      .def_rw("upper", &CppConfigData<T>::upper, nb::lock_self())
      .def_rw("out_of_range", &CppConfigData<T>::out_of_range, nb::lock_self())
      .def_rw("missing_strategy", &CppConfigData<T>::missing_strategy,
              nb::lock_self())
      .def_rw("categorical_ordinal_calculation_type",
              &CppConfigData<T>::categorical_ordinal_calculation_type,
              nb::lock_self())
      .def_rw("conditional_distances", &CppConfigData<T>::conditional_distances,
              nb::lock_self())
      .def_rw("conditional_distances_threshold_coeff",
              &CppConfigData<T>::conditional_distances_threshold_coeff,
              nb::lock_self())
      .def_rw("step_one_weights", &CppConfigData<T>::step_one_weights,
              nb::lock_self())
      .def_rw("handle_unseen_binary_asymmetric",
              &CppConfigData<T>::handle_unseen_binary_asymmetric,
              nb::lock_self())
      .def_rw("handle_unseen_binary_symmetric",
              &CppConfigData<T>::handle_unseen_binary_symmetric,
              nb::lock_self())
      .def_rw("handle_unseen_categorical_nominal",
              &CppConfigData<T>::handle_unseen_categorical_nominal,
              nb::lock_self())
      .def_rw("handle_unseen_categorical_ordinal",
              &CppConfigData<T>::handle_unseen_categorical_ordinal,
              nb::lock_self())
      .def_rw("ordinal_counts", &CppConfigData<T>::ordinal_counts,
              nb::lock_self())
      .def_rw("excluded_features", &CppConfigData<T>::excluded_features,
              nb::lock_self())
      .def_rw("category_values", &CppConfigData<T>::category_values,
              nb::lock_self());

  auto config =
      nb::class_<CppConfig<T>>(params.m, params.config_name)
          .def(nb::init<>())
          .def(
              "configure_arguments",
              [](CppConfig<T>& self, const CppConfigData<T>& data) -> void {
                // Copy first: once the GIL is released, setters may free data.
                // NOLINTNEXTLINE(performance-unnecessary-copy-initialization)
                const CppConfigData<T> copy = data;
                const nb::gil_scoped_release release;
                self.configure_arguments(copy);
              },
              "data"_a.lock(),
              "Populate the config from a ConfigData.\n\n"
              "Safe while other threads compute with this object: it waits "
              "for their running calls to finish, and on Linux it can wait "
              "indefinitely while their calls keep overlapping. In a process "
              "forked while another thread was using or configuring this "
              "object, calls on it may hang. Using this object from a "
              "warnings hook during a call on it can deadlock. To change "
              "settings, build a new config and swap the reference, as "
              "Gower.fit does.")
          .def_prop_ro("n_features", locked(&CppConfig<T>::n_features))
          .def_prop_ro("feature_weights",
                       locked(&CppConfig<T>::feature_weights))
          .def_prop_ro("ranges", locked(&CppConfig<T>::ranges))
          .def_prop_ro("bandwidths", locked(&CppConfig<T>::bandwidths))
          .def(
              "calculate_distance",
              [](const CppConfig<T>& self, const Row& x, const Row& y) -> T {
                const std::shared_lock lock(self.configuring);
                if (x.shape(0) != static_cast<size_t>(self.n_features) ||
                    y.shape(0) != static_cast<size_t>(self.n_features)) {
                  throw std::invalid_argument(
                      "x and y must have length n_features");
                }
                std::vector<T> fixed_x;
                std::vector<T> fixed_y;
                Unseen unseen;
                const T* a =
                    check_rows(self, x.data(), 1, fixed_x, unseen, 'a');
                const T* b =
                    check_rows(self, y.data(), 1, fixed_y, unseen, 'b');
                unseen.warn();
                const T distance = self.calculate_distance(a, b);
                gower_detail::raise_if_missing(self, a, x.shape(0), 'a');
                gower_detail::raise_if_missing(self, b, y.shape(0), 'b');
                return distance;
              },
              "x"_a.noconvert(), "y"_a.noconvert(),
              nb::call_guard<nb::gil_scoped_release>(),
              "Gower distance between two 1-D feature vectors.");

  register_matrix_overloads<T>(config);
}

// NOLINTNEXTLINE(modernize-avoid-c-arrays,modernize-use-trailing-return-type)
NB_MODULE(cpp_engine, m) {
  m.doc() = "Gower metric C++ core (nanobind bindings)";
  m.def("_mapped_file", &gower_detail::mapped_file,
        nb::call_guard<nb::gil_scoped_release>());
#if defined(_OPENMP) && !defined(_WIN32)
  // Only OpenMP builds start a team. Registered once per process.
  static const int error = pthread_atfork(
      nullptr, nullptr, []() -> void { gower_detail::forked_child = true; });
  // Without the handler a forked child cannot tell, so never start a team.
  if (error != 0) gower_detail::forked_child = true;
#endif

  register_config<double>(
      RegisterConfigParams<double>{m, "CppConfig", "CppConfigData"});
  register_config<float>(
      RegisterConfigParams<float>{m, "CppConfigF", "CppConfigDataF"});
#ifdef GOWER_HAS_FLOAT16
  register_config<float16>(
      RegisterConfigParams<float16>{m, "CppConfigH", "CppConfigDataH"});
#endif
}
