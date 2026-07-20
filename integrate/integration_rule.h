// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/integration_rule.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_INTEGRATION_RULE_H_
#define MDECPP_INTEGRATE_INTEGRATION_RULE_H_

#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "geometry/gobject.h"

namespace mdecpp {

template <FloatingPoint T>
class IntegrationRuleBase {
 public:
  explicit IntegrationRuleBase(int n_dims) : n_dims_(n_dims) {
    MDECPP_VERIFY(n_dims > 0, "Integration rule dimension must be positive");
  }

  int GetNDims() const { return n_dims_; }

 protected:
  int n_dims_;

  void ValidateGeometry(const GObject<T>& geometry) const {
    MDECPP_VERIFY(geometry.GetNDims() == n_dims_,
                  "Integration rule supports "
                      << n_dims_ << " dimensions, but geometry has "
                      << geometry.GetNDims() << " dimensions");
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_INTEGRATION_RULE_H_
