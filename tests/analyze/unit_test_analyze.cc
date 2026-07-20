// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/analyze/unit_test_analyze.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "analyze/analyze.h"
#include "common/common.h"
#include "fem/fem.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "integrate/orthotope_rule.h"
#include "mesh/mesh.h"

namespace mdecpp {
namespace {

real_t TestTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-11_r;
#else
  return 1e-5_r;
#endif
}

DVector<real_t> MakeVector(std::initializer_list<real_t> values) {
  DVector<real_t> result(static_cast<int>(values.size()));
  real_t* data = result.HostWrite();
  int i = 0;
  for (real_t value : values) data[i++] = value;
  return result;
}

DVector<int> MakeIntVector(std::initializer_list<int> values) {
  DVector<int> result(static_cast<int>(values.size()));
  int* data = result.HostWrite();
  int i = 0;
  for (int value : values) data[i++] = value;
  return result;
}

DMatrix<real_t> MakeMatrix(int rows, int cols,
                           std::initializer_list<real_t> values) {
  DMatrix<real_t> result(rows, cols);
  EXPECT_EQ(static_cast<int>(values.size()), rows * cols);
  real_t* data = result.HostWrite();
  const auto& map = result.GetMap();
  int i = 0;
  for (real_t value : values) {
    data[map(i % rows, i / rows)] = value;
    ++i;
  }
  return result;
}

Quadrature<real_t> MakeUnitLineQuadrature(int n_points) {
  Orthotope<real_t> interval = Orthotope<real_t>::Unit(1);
  GaussLegendreRule<real_t> rule(1);
  return rule.Generate(interval, n_points);
}

auto MakeUnitModalLineSpace(int n_elements) {
  UniformGrid<real_t> mesh(MakeVector({0.0_r}),
                           MakeVector({static_cast<real_t>(n_elements)}),
                           MakeIntVector({n_elements}));
  Orthotope<real_t> reference = Orthotope<real_t>::Unit(1);
  Quadrature<real_t> quadrature = MakeUnitLineQuadrature(1);
  LegendreBasis<real_t> basis(1, 0.0_r, 1.0_r);
  ModalApproximator<real_t, LegendreBasis<real_t>> approximator(basis);
  L2Element<Orthotope<real_t>,
            ModalApproximator<real_t, LegendreBasis<real_t>>>
      element(reference, approximator, quadrature);
  return FiniteElementSpace<UniformGrid<real_t>, decltype(element)>(mesh,
                                                                    element);
}

}  // namespace

TEST(AnalyzeMetricTest, ParsesReductionNames) {
  EXPECT_EQ(MetricReductionFromName("L1"), MetricReduction::kL1);
  EXPECT_EQ(MetricReductionFromName("l2"), MetricReduction::kL2);
  EXPECT_EQ(MetricReductionFromName("max"), MetricReduction::kMax);
  EXPECT_EQ(MetricReductionFromName(""), MetricReduction::kNone);
  EXPECT_EQ(MetricReductionName(MetricReduction::kL2), "L2");
}

TEST(AnalyzeMetricTest, ReducesFiniteElementPointValues) {
  auto space = MakeUnitModalLineSpace(2);
  FiniteElementAbsoluteMetric<decltype(space)> metric(
      space, {MetricReduction::kL1, MetricReduction::kL2,
              MetricReduction::kMax});

  DMatrix<real_t> values =
      MakeMatrix(2, 2, {1.0_r, 2.0_r, 3.0_r, 4.0_r});
  DMatrix<real_t> exact =
      MakeMatrix(2, 2, {2.0_r, 4.0_r, 6.0_r, 8.0_r});

  DMatrix<real_t> error = metric.EvaluatePointValues(values, exact);
  const real_t* data = error.HostRead();
  const auto& map = error.GetMap();

  EXPECT_NEAR(data[map(0, 0)], 4.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 1)], 6.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 0)], std::sqrt(10.0_r), TestTol());
  EXPECT_NEAR(data[map(1, 1)], std::sqrt(20.0_r), TestTol());
  EXPECT_NEAR(data[map(2, 0)], 3.0_r, TestTol());
  EXPECT_NEAR(data[map(2, 1)], 4.0_r, TestTol());
}

TEST(AnalyzeMetricTest, ReturnsRawResidualWhenUnreduced) {
  auto space = MakeUnitModalLineSpace(2);
  FiniteElementAbsoluteMetric<decltype(space)> metric(space);

  DMatrix<real_t> values =
      MakeMatrix(1, 2, {1.0_r, -2.0_r});
  DMatrix<real_t> exact =
      MakeMatrix(1, 2, {3.0_r, 1.0_r});

  DMatrix<real_t> residual = metric.EvaluatePointValues(values, exact);
  const real_t* data = residual.HostRead();
  const auto& map = residual.GetMap();
  EXPECT_NEAR(data[map(0, 0)], 2.0_r, TestTol());
  EXPECT_NEAR(data[map(0, 1)], 3.0_r, TestTol());
}

TEST(AnalyzeMetricTest, ReducesAlignedRichardsonPointValues) {
  auto coarse = MakeUnitModalLineSpace(2);
  auto fine = MakeUnitModalLineSpace(4);
  FiniteElementRichardsonMetric<decltype(fine), decltype(coarse)> metric(
      fine, coarse, {"L1", "max"});

  DMatrix<real_t> fine_values = MakeMatrix(1, 2, {2.0_r, 5.0_r});
  DMatrix<real_t> coarse_values = MakeMatrix(1, 2, {1.0_r, 1.0_r});
  DMatrix<real_t> error =
      metric.EvaluateAlignedPointValues(fine_values, coarse_values);

  const real_t* data = error.HostRead();
  const auto& map = error.GetMap();
  EXPECT_NEAR(data[map(0, 0)], 5.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 0)], 4.0_r, TestTol());
}

TEST(ConvergenceAnalyzerTest, ComputesObservedOrders) {
  ConvergenceAnalyzer<real_t> analyzer(3, 2);
  analyzer.AddLevel(0.5_r, MakeVector({0.25_r, 0.125_r}));
  analyzer.AddLevel(0.25_r, MakeVector({0.0625_r, 0.03125_r}));
  analyzer.AddLevel(0.125_r, MakeVector({0.015625_r, 0.0078125_r}));

  DMatrix<real_t> orders = analyzer.Analyze();
  const real_t* data = orders.HostRead();
  const auto& map = orders.GetMap();
  EXPECT_NEAR(data[map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 0)], 2.0_r, TestTol());
  EXPECT_NEAR(data[map(2, 0)], 2.0_r, TestTol());
  EXPECT_NEAR(data[map(1, 1)], 2.0_r, TestTol());
}

}  // namespace mdecpp
