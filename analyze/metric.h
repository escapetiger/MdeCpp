// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: analyze/metric.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ANALYZE_METRIC_H_
#define MDECPP_ANALYZE_METRIC_H_

#include <initializer_list>
#include <string_view>

#include "generic/array/marray.h"

namespace mdecpp {

enum class MetricReduction {
  kNone = 0,
  kL1 = 1,
  kL2 = 2,
  kMax = 3,
};

MetricReduction MetricReductionFromName(std::string_view name);

std::string_view MetricReductionName(MetricReduction reduction);

class Metric {
 public:
  Metric() = default;

  explicit Metric(std::initializer_list<MetricReduction> reductions);

  explicit Metric(std::initializer_list<std::string_view> reductions);

  int GetNReductions() const { return reductions_.GetSize(); }

  bool HasReductions() const { return GetNReductions() > 0; }

  MetricReduction GetReduction(int index) const;

  DVector<int> GetReductionCodes() const;

  void ClearReductions() { reductions_.SetShape(DShape<1>(0)); }

  void AddReduction(MetricReduction reduction);

  void AddReduction(std::string_view reduction);

  void SetReductions(std::initializer_list<MetricReduction> reductions);

  void SetReductions(std::initializer_list<std::string_view> reductions);

  void SetReductionCodes(const DVector<int>& reductions);

 protected:
  static int ReductionCode(MetricReduction reduction);

  static void ValidateReductionCode(int code);

 private:
  DVector<int> reductions_;
};

}  // namespace mdecpp

#endif  // MDECPP_ANALYZE_METRIC_H_
