// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: analyze/analyzer.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ANALYZE_ANALYZER_H_
#define MDECPP_ANALYZE_ANALYZER_H_

#include <cmath>

#include "generic/array/marray.h"
#include "generic/core/error.h"

namespace mdecpp {

template <FloatingPoint T>
class ConvergenceAnalyzer {
 public:
  ConvergenceAnalyzer() = default;

  ConvergenceAnalyzer(int n_levels, int n_quantities) {
    Reset(n_levels, n_quantities);
  }

  void Reset(int n_levels, int n_quantities) {
    MDECPP_VERIFY(n_levels > 0, "Convergence level count must be positive");
    MDECPP_VERIFY(n_quantities > 0,
                  "Convergence quantity count must be positive");
    resolutions_.SetShape(DShape<1>(n_levels));
    errors_.SetShape(DShape<2>(n_levels, n_quantities));
    resolutions_ = T(0);
    errors_ = T(0);
    current_level_ = 0;
  }

  int GetNLevels() const { return resolutions_.GetSize(); }
  int GetNQuantities() const { return errors_.GetExtent(1); }
  int GetCurrentLevel() const { return current_level_; }

  const DVector<T>& GetResolutions() const { return resolutions_; }
  const DMatrix<T>& GetErrors() const { return errors_; }

  void AddLevel(T resolution, const DVector<T>& errors) {
    MDECPP_VERIFY(current_level_ < GetNLevels(),
                  "Too many convergence levels have been added");
    MDECPP_VERIFY(errors.GetSize() == GetNQuantities(),
                  "Convergence error count mismatch");
    resolutions_.HostReadWrite()[current_level_] = resolution;
    T* out = errors_.HostReadWrite();
    const auto& out_map = errors_.GetMap();
    const T* src = errors.HostRead();
    for (int q = 0; q < errors.GetSize(); ++q) {
      out[out_map(current_level_, q)] = src[q];
    }
    ++current_level_;
  }

  DMatrix<T> Analyze() const {
    MDECPP_VERIFY(current_level_ == GetNLevels(),
                  "Convergence analyzer has incomplete levels");
    return CalcOrders(resolutions_, errors_);
  }

  static DMatrix<T> CalcOrders(const DVector<T>& resolutions,
                               const DMatrix<T>& errors) {
    MDECPP_VERIFY(resolutions.GetSize() == errors.GetExtent(0),
                  "Convergence resolution and error level counts mismatch");
    DMatrix<T> orders(errors.GetShape());
    orders = T(0);
    T* out = orders.HostReadWrite();
    const auto& out_map = orders.GetMap();
    const T* h = resolutions.HostRead();
    const T* e = errors.HostRead();
    const auto& e_map = errors.GetMap();
    for (int level = 1; level < errors.GetExtent(0); ++level) {
      for (int q = 0; q < errors.GetExtent(1); ++q) {
        const T previous_error = e[e_map(level - 1, q)];
        const T current_error = e[e_map(level, q)];
        const T previous_h = h[level - 1];
        const T current_h = h[level];
        if (previous_error > T(0) && current_error > T(0) &&
            previous_h > T(0) && current_h > T(0) &&
            previous_h != current_h) {
          out[out_map(level, q)] =
              std::log(previous_error / current_error) /
              std::log(previous_h / current_h);
        }
      }
    }
    return orders;
  }

 private:
  DVector<T> resolutions_;
  DMatrix<T> errors_;
  int current_level_ = 0;
};

}  // namespace mdecpp

#endif  // MDECPP_ANALYZE_ANALYZER_H_
