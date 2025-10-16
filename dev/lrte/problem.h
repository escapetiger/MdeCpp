// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: lrte/problem.h
// Author: Yi Cai
// Date: 2025-07-05
// ============================================================================

#ifndef MINIAPPS_LRTE_PROBLEM_H_
#define MINIAPPS_LRTE_PROBLEM_H_

#include <vector>
#include "config.h"

enum ProblemType {
  kLrte1x1vAccuracyTest,  ///<
};

enum InitialConditionType {
  kSmooth = 1,    ///< Smooth IC
  kNonSmooth = 2  ///< Non-smooth IC
};

enum BoundaryConditionType {
  kZero = 1,     ///< Zero BC
  kPeriodic = 2  ///< Perioidic BC
};

class Lrte {
 public:
  Lrte(const mde::Orthotope &domain_x, const mde::Hypersphere &domain_v)
      : domain_x_(domain_x), domain_v_(domain_v) {}

  mde::Orthotope &SpatialDomain() { return domain_x_; }
  const mde::Orthotope &SpatialDomain() const { return domain_x_; }

  mde::Hypersphere &VelocityDomain() { return domain_v_; }
  const mde::Hypersphere &VelocityDomain() const { return domain_v_; }

 protected:
  mde::Orthotope domain_x_;
  mde::Hypersphere domain_v_;
};

class Lrte1x0v : public Lrte {
 public:
  explicit Lrte1x0v(const std::vector<mde::real_t> &bbox)
      : Lrte(mde::Orthotope(bbox), mde::Hypersphere::Unit(1)) {}
};

class Lrte1x0vAccuracyTest : public Lrte1x0v {
 public:
  Lrte1x0vAccuracyTest() : Lrte1x0v({-1., 1.}) {}
};

class Lrte2x1v : public Lrte {
 public:
  explicit Lrte2x1v(const std::vector<mde::real_t> &bbox)
      : Lrte(mde::Orthotope(bbox), mde::Hypersphere::Unit(2)) {}
};

class Lrte3x2v : public Lrte {
 public:
  explicit Lrte3x2v(const std::vector<mde::real_t> &bbox)
      : Lrte(mde::Orthotope(bbox), mde::Hypersphere::Unit(3)) {}
};

#endif  // MINIAPPS_LRTE_PROBLEM_H_
