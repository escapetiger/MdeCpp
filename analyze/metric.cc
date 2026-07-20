// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: analyze/metric.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "analyze/metric.h"

#include "generic/core/error.h"
#include "generic/core/string.h"

namespace mdecpp {

MetricReduction MetricReductionFromName(std::string_view name) {
  if (name.empty() || EqualsIgnoreCase(name, "none") ||
      EqualsIgnoreCase(name, "raw")) {
    return MetricReduction::kNone;
  }
  if (EqualsIgnoreCase(name, "l1")) {
    return MetricReduction::kL1;
  }
  if (EqualsIgnoreCase(name, "l2")) {
    return MetricReduction::kL2;
  }
  if (EqualsIgnoreCase(name, "max") || EqualsIgnoreCase(name, "linf")) {
    return MetricReduction::kMax;
  }
  MDECPP_VERIFY(false, "Unknown metric reduction name");
  return MetricReduction::kNone;
}

std::string_view MetricReductionName(MetricReduction reduction) {
  switch (reduction) {
    case MetricReduction::kNone:
      return "none";
    case MetricReduction::kL1:
      return "L1";
    case MetricReduction::kL2:
      return "L2";
    case MetricReduction::kMax:
      return "max";
  }
  MDECPP_VERIFY(false, "Unknown metric reduction");
  return "none";
}

Metric::Metric(std::initializer_list<MetricReduction> reductions) {
  SetReductions(reductions);
}

Metric::Metric(std::initializer_list<std::string_view> reductions) {
  SetReductions(reductions);
}

MetricReduction Metric::GetReduction(int index) const {
  MDECPP_VERIFY(index >= 0 && index < GetNReductions(),
                "Metric reduction index out of range");
  return static_cast<MetricReduction>(reductions_.HostRead()[index]);
}

DVector<int> Metric::GetReductionCodes() const {
  DVector<int> result(reductions_.GetSize());
  result = reductions_;
  return result;
}

void Metric::AddReduction(MetricReduction reduction) {
  const int old_size = reductions_.GetSize();
  DVector<int> next(old_size + 1);
  int* dst = next.HostWrite();
  const int* src = reductions_.HostRead();
  for (int i = 0; i < old_size; ++i) {
    dst[i] = src[i];
  }
  dst[old_size] = ReductionCode(reduction);
  reductions_.SetShape(next.GetShape());
  reductions_ = next;
}

void Metric::AddReduction(std::string_view reduction) {
  AddReduction(MetricReductionFromName(reduction));
}

void Metric::SetReductions(std::initializer_list<MetricReduction> reductions) {
  reductions_.SetShape(DShape<1>(static_cast<int>(reductions.size())));
  int* data = reductions_.HostWrite();
  int i = 0;
  for (MetricReduction reduction : reductions) {
    data[i++] = ReductionCode(reduction);
  }
}

void Metric::SetReductions(std::initializer_list<std::string_view> reductions) {
  reductions_.SetShape(DShape<1>(static_cast<int>(reductions.size())));
  int* data = reductions_.HostWrite();
  int i = 0;
  for (std::string_view reduction : reductions) {
    data[i++] = ReductionCode(MetricReductionFromName(reduction));
  }
}

void Metric::SetReductionCodes(const DVector<int>& reductions) {
  const int* data = reductions.HostRead();
  for (int i = 0; i < reductions.GetSize(); ++i) {
    ValidateReductionCode(data[i]);
  }
  reductions_.SetShape(reductions.GetShape());
  reductions_ = reductions;
}

int Metric::ReductionCode(MetricReduction reduction) {
  const int code = static_cast<int>(reduction);
  ValidateReductionCode(code);
  return code;
}

void Metric::ValidateReductionCode(int code) {
  MDECPP_VERIFY(code >= static_cast<int>(MetricReduction::kNone) &&
                    code <= static_cast<int>(MetricReduction::kMax),
                "Invalid metric reduction code");
}

}  // namespace mdecpp
