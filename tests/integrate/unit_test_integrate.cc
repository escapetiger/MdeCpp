// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/integrate/unit_test_integrate.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>

#include <cmath>

#include "common/common.h"
#include "geometry/orthotope.h"
#include "integrate/integrate.h"

namespace mdecpp {

namespace {

real_t TestTol() {
#ifdef MDECPP_USE_DOUBLE
  return 1e-11_r;
#else
  return 1e-5_r;
#endif
}

real_t Pi() { return std::acos(-1.0_r); }

#ifdef MDECPP_USE_EXCEPTION
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_THROW(statement, ErrorException)
#else
#define EXPECT_MDECPP_FAILURE(statement) EXPECT_DEATH(statement, "MDECPP")
#endif

Orthotope<real_t> MakeBox(std::initializer_list<real_t> low_values,
                          std::initializer_list<real_t> high_values) {
  DVector<real_t> low(static_cast<int>(low_values.size()));
  DVector<real_t> high(static_cast<int>(high_values.size()));
  real_t* low_data = low.HostWrite();
  real_t* high_data = high.HostWrite();
  int i = 0;
  for (real_t value : low_values) low_data[i++] = value;
  i = 0;
  for (real_t value : high_values) high_data[i++] = value;
  return Orthotope<real_t>(low, high);
}

Sphere<real_t> MakeSphere(std::initializer_list<real_t> center_values,
                          real_t radius) {
  DVector<real_t> center(static_cast<int>(center_values.size()));
  real_t* center_data = center.HostWrite();
  int i = 0;
  for (real_t value : center_values) center_data[i++] = value;
  return Sphere<real_t>(center, radius);
}

class TestAffineField {
 public:
  int GetNDims() const { return 2; }
  int GetNCodims() const { return 2; }

  void Eval(const DMatrix<real_t>& nodes, DMatrix<real_t>& values) const {
    values.SetShape(DShape<2>(GetNCodims(), nodes.GetExtent(1)));
    const real_t* x = nodes.HostRead();
    real_t* y = values.HostWrite();
    const auto& x_map = nodes.GetMap();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      y[y_map(0, p)] = 1.0_r;
      y[y_map(1, p)] = x[x_map(0, p)] + 2.0_r * x[x_map(1, p)];
    }
  }

  void Diff(const DMatrix<real_t>& nodes, DMatrix<real_t>& values,
            int dim) const {
    values.SetShape(DShape<2>(GetNCodims(), nodes.GetExtent(1)));
    real_t* y = values.HostWrite();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      y[y_map(0, p)] = 0.0_r;
      y[y_map(1, p)] = dim == 0 ? 1.0_r : 2.0_r;
    }
  }
};

class TestQuadraticField {
 public:
  int GetNDims() const { return 2; }
  int GetNCodims() const { return 1; }

  void DiffK(const DMatrix<real_t>& nodes, DMatrix<real_t>& values,
             const DVector<int>& derivative_order) const {
    values.SetShape(DShape<2>(GetNCodims(), nodes.GetExtent(1)));
    const int* order = derivative_order.HostRead();
    const real_t* x = nodes.HostRead();
    real_t* y = values.HostWrite();
    const auto& x_map = nodes.GetMap();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      const real_t x0 = x[x_map(0, p)];
      const real_t x1 = x[x_map(1, p)];
      real_t value = 0.0_r;
      if (order[0] == 0 && order[1] == 0) value = x0 * x0 * x1;
      if (order[0] == 1 && order[1] == 0) value = 2.0_r * x0 * x1;
      if (order[0] == 0 && order[1] == 1) value = x0 * x0;
      if (order[0] == 2 && order[1] == 0) value = 2.0_r * x1;
      if (order[0] == 1 && order[1] == 1) value = 2.0_r * x0;
      y[y_map(0, p)] = value;
    }
  }
};

}  // namespace

TEST(IntegrateTest, PeriodicTrapezoidalRuleOneDimensional) {
  auto interval = MakeBox({0.0_r}, {2.0_r * Pi()});
  PeriodicTrapezoidalRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(interval, 4);

  ASSERT_EQ(q.GetNDims(), 1);
  ASSERT_EQ(q.GetNPoints(), 4);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  EXPECT_NEAR(x[map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 1)], Pi() / 2.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 2)], Pi(), TestTol());
  EXPECT_NEAR(x[map(0, 3)], 3.0_r * Pi() / 2.0_r, TestTol());
  for (int i = 0; i < 4; ++i) EXPECT_NEAR(w[i], Pi() / 2.0_r, TestTol());
}

TEST(IntegrateTest, ClosedNewtonCotesRuleOneDimensional) {
  auto unit_interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);

  Quadrature<real_t> trapezoid = rule.Generate(unit_interval, 2);
  const real_t* x = trapezoid.nodes.HostRead();
  const real_t* w = trapezoid.weights.HostRead();
  const auto& map = trapezoid.nodes.GetMap();
  EXPECT_NEAR(x[map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(w[0], 0.5_r, TestTol());
  EXPECT_NEAR(w[1], 0.5_r, TestTol());

  auto interval = MakeBox({0.0_r}, {2.0_r});
  Quadrature<real_t> simpson = rule.Generate(interval, 3);
  x = simpson.nodes.HostRead();
  w = simpson.weights.HostRead();
  const auto& simpson_map = simpson.nodes.GetMap();
  EXPECT_NEAR(x[simpson_map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(x[simpson_map(0, 1)], 1.0_r, TestTol());
  EXPECT_NEAR(x[simpson_map(0, 2)], 2.0_r, TestTol());
  EXPECT_NEAR(w[0], 1.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(w[1], 4.0_r / 3.0_r, TestTol());
  EXPECT_NEAR(w[2], 1.0_r / 3.0_r, TestTol());

  real_t integral = 0.0_r;
  for (int p = 0; p < simpson.GetNPoints(); ++p) {
    integral += x[simpson_map(0, p)] * x[simpson_map(0, p)] * w[p];
  }
  EXPECT_NEAR(integral, 8.0_r / 3.0_r, TestTol());
}

TEST(IntegrateTest, GaussLegendreRuleOneDimensional) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  GaussLegendreRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(interval, 2);

  const real_t inv_sqrt3 = 1.0_r / std::sqrt(3.0_r);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  EXPECT_NEAR(x[map(0, 0)], (1.0_r - inv_sqrt3) / 2.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 1)], (1.0_r + inv_sqrt3) / 2.0_r, TestTol());
  EXPECT_NEAR(w[0], 0.5_r, TestTol());
  EXPECT_NEAR(w[1], 0.5_r, TestTol());

  real_t cubic_integral = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    cubic_integral += x[map(0, p)] * x[map(0, p)] * x[map(0, p)] * w[p];
  }
  EXPECT_NEAR(cubic_integral, 0.25_r, TestTol());
}

TEST(IntegrateTest, GaussLobattoRuleOneDimensional) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  GaussLobattoRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(interval, 3);

  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  EXPECT_NEAR(x[map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 1)], 0.5_r, TestTol());
  EXPECT_NEAR(x[map(0, 2)], 1.0_r, TestTol());
  EXPECT_NEAR(w[0], 1.0_r / 6.0_r, TestTol());
  EXPECT_NEAR(w[1], 4.0_r / 6.0_r, TestTol());
  EXPECT_NEAR(w[2], 1.0_r / 6.0_r, TestTol());

  real_t cubic_integral = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    cubic_integral += x[map(0, p)] * x[map(0, p)] * x[map(0, p)] * w[p];
  }
  EXPECT_NEAR(cubic_integral, 0.25_r, TestTol());
}

TEST(IntegrateTest, GaussHermiteRuleStandardNormalMoments) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  GaussHermiteRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(interval, 3);

  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  real_t mass = 0.0_r;
  real_t mean = 0.0_r;
  real_t second = 0.0_r;
  real_t fourth = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    const real_t xp = x[map(0, p)];
    mass += w[p];
    mean += xp * w[p];
    second += xp * xp * w[p];
    fourth += xp * xp * xp * xp * w[p];
  }

  EXPECT_NEAR(mass, 1.0_r, TestTol());
  EXPECT_NEAR(mean, 0.0_r, TestTol());
  EXPECT_NEAR(second, 1.0_r, TestTol());
  EXPECT_NEAR(fourth, 3.0_r, TestTol());
}

TEST(IntegrateTest, OrthotopeTensorProductRule) {
  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 2.0_r});
  ClosedNewtonCotesRule<real_t> rule(2);
  DVector<int> n_points(2);
  n_points << 2, 3;

  Quadrature<real_t> q = rule.Generate(box, n_points);

  ASSERT_EQ(q.GetNDims(), 2);
  ASSERT_EQ(q.GetNPoints(), 6);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  real_t volume = 0.0_r;
  real_t linear_integral = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    volume += w[p];
    linear_integral += (x[map(0, p)] + x[map(1, p)]) * w[p];
  }
  EXPECT_NEAR(volume, 2.0_r, TestTol());
  EXPECT_NEAR(linear_integral, 3.0_r, TestTol());
}

TEST(IntegrateTest, DegenerateOrthotopeHasZeroMeasure) {
  auto interval = MakeBox({1.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(interval, 3);

  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  real_t weight_sum = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    EXPECT_NEAR(x[map(0, p)], 1.0_r, TestTol());
    weight_sum += w[p];
  }
  EXPECT_NEAR(weight_sum, 0.0_r, TestTol());
}

TEST(IntegrateTest, GaussTrapezoidalRuleZeroSphere) {
  auto sphere = MakeSphere({2.0_r}, 3.0_r);
  GaussTrapezoidalRule<real_t> rule(1);

  Quadrature<real_t> q = rule.Generate(sphere, 2);

  ASSERT_EQ(q.GetNDims(), 1);
  ASSERT_EQ(q.GetNPoints(), 2);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  EXPECT_NEAR(x[map(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(x[map(0, 1)], 5.0_r, TestTol());
  EXPECT_NEAR(w[0], 1.0_r, TestTol());
  EXPECT_NEAR(w[1], 1.0_r, TestTol());
}

TEST(IntegrateTest, GaussTrapezoidalRuleCircleCartesian) {
  auto circle = MakeSphere({1.0_r, -2.0_r}, 2.0_r);
  GaussTrapezoidalRule<real_t> rule(2);

  Quadrature<real_t> q = rule.Generate(circle, 4);

  ASSERT_EQ(q.GetNDims(), 2);
  ASSERT_EQ(q.GetNPoints(), 4);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  real_t measure = 0.0_r;
  real_t first_moment_x = 0.0_r;
  real_t first_moment_y = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    measure += w[p];
    first_moment_x += x[map(0, p)] * w[p];
    first_moment_y += x[map(1, p)] * w[p];
  }

  const real_t circumference = 4.0_r * Pi();
  EXPECT_NEAR(measure, circumference, TestTol());
  EXPECT_NEAR(first_moment_x, circumference, TestTol());
  EXPECT_NEAR(first_moment_y, -2.0_r * circumference, TestTol());
}

TEST(IntegrateTest, GaussTrapezoidalRuleSphereCartesian) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  GaussTrapezoidalRule<real_t> rule(3);
  DVector<int> n_points(2);
  n_points << 3, 4;

  Quadrature<real_t> q = rule.Generate(sphere, n_points);

  ASSERT_EQ(q.GetNDims(), 3);
  ASSERT_EQ(q.GetNPoints(), 12);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  real_t area = 0.0_r;
  real_t first_moment_x = 0.0_r;
  real_t first_moment_y = 0.0_r;
  real_t first_moment_z = 0.0_r;
  real_t second_moment_x = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    const real_t xp = x[map(0, p)];
    const real_t yp = x[map(1, p)];
    const real_t zp = x[map(2, p)];
    EXPECT_NEAR(xp * xp + yp * yp + zp * zp, 1.0_r, 10.0_r * TestTol());
    area += w[p];
    first_moment_x += xp * w[p];
    first_moment_y += yp * w[p];
    first_moment_z += zp * w[p];
    second_moment_x += xp * xp * w[p];
  }

  EXPECT_NEAR(area, 4.0_r * Pi(), TestTol());
  EXPECT_NEAR(first_moment_x, 0.0_r, TestTol());
  EXPECT_NEAR(first_moment_y, 0.0_r, TestTol());
  EXPECT_NEAR(first_moment_z, 0.0_r, TestTol());
  EXPECT_NEAR(second_moment_x, 4.0_r * Pi() / 3.0_r, TestTol());
}

TEST(IntegrateTest, GaussTrapezoidalRuleSphereCoordinateModes) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  DVector<int> n_points(2);
  n_points << 3, 4;

  GaussTrapezoidalRule<real_t> standard(
      3, SphereCoordinateSystem::kStandardSpherical);
  Quadrature<real_t> q_standard = standard.Generate(sphere, n_points);

  ASSERT_EQ(q_standard.GetNDims(), 2);
  const real_t* xs = q_standard.nodes.HostRead();
  const auto& standard_map = q_standard.nodes.GetMap();
  EXPECT_NEAR(xs[standard_map(0, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(xs[standard_map(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(xs[standard_map(0, 1)], Pi() / 2.0_r, TestTol());

  GaussTrapezoidalRule<real_t> cosine(
      3, SphereCoordinateSystem::kCosineSpherical);
  Quadrature<real_t> q_cosine = cosine.Generate(sphere, n_points);

  ASSERT_EQ(q_cosine.GetNDims(), 2);
  const real_t* xc = q_cosine.nodes.HostRead();
  const auto& cosine_map = q_cosine.nodes.GetMap();
  EXPECT_NEAR(xc[cosine_map(0, 0)], -1.0_r, TestTol());
  EXPECT_NEAR(xc[cosine_map(1, 0)], 0.0_r, TestTol());
  EXPECT_NEAR(xc[cosine_map(0, 1)], 0.0_r, TestTol());
}

TEST(IntegrateTest, MonteCarloOrthotopeRuleSeededSampling) {
  auto box = MakeBox({0.0_r, -1.0_r}, {2.0_r, 3.0_r});
  MonteCarloOrthotopeRule<real_t> rule(2, 2026);

  Quadrature<real_t> q1 = rule.Generate(box, 8);
  Quadrature<real_t> q2 = rule.Generate(box, 8);

  ASSERT_EQ(q1.GetNDims(), 2);
  ASSERT_EQ(q1.GetNPoints(), 8);
  const real_t* x1 = q1.nodes.HostRead();
  const real_t* x2 = q2.nodes.HostRead();
  const real_t* w = q1.weights.HostRead();
  const auto& map = q1.nodes.GetMap();

  real_t weight_sum = 0.0_r;
  for (int p = 0; p < q1.GetNPoints(); ++p) {
    EXPECT_GE(x1[map(0, p)], 0.0_r);
    EXPECT_LE(x1[map(0, p)], 2.0_r);
    EXPECT_GE(x1[map(1, p)], -1.0_r);
    EXPECT_LE(x1[map(1, p)], 3.0_r);
    EXPECT_NEAR(x1[map(0, p)], x2[map(0, p)], 0.0_r);
    EXPECT_NEAR(x1[map(1, p)], x2[map(1, p)], 0.0_r);
    EXPECT_NEAR(w[p], 1.0_r, TestTol());
    weight_sum += w[p];
  }
  EXPECT_NEAR(weight_sum, 8.0_r, TestTol());
}

TEST(IntegrateTest, MonteCarloSphereRuleSeededCartesianSampling) {
  auto sphere = MakeSphere({1.0_r, -2.0_r, 0.5_r}, 2.0_r);
  MonteCarloSphereRule<real_t> rule(3, 77);

  Quadrature<real_t> q1 = rule.Generate(sphere, 16);
  Quadrature<real_t> q2 = rule.Generate(sphere, 16);

  ASSERT_EQ(q1.GetNDims(), 3);
  ASSERT_EQ(q1.GetNPoints(), 16);
  const real_t* x1 = q1.nodes.HostRead();
  const real_t* x2 = q2.nodes.HostRead();
  const real_t* w = q1.weights.HostRead();
  const auto& map = q1.nodes.GetMap();

  real_t area = 0.0_r;
  for (int p = 0; p < q1.GetNPoints(); ++p) {
    real_t dist_sq = 0.0_r;
    for (int d = 0; d < 3; ++d) {
      EXPECT_NEAR(x1[map(d, p)], x2[map(d, p)], 0.0_r);
    }
    dist_sq += (x1[map(0, p)] - 1.0_r) * (x1[map(0, p)] - 1.0_r);
    dist_sq += (x1[map(1, p)] + 2.0_r) * (x1[map(1, p)] + 2.0_r);
    dist_sq += (x1[map(2, p)] - 0.5_r) * (x1[map(2, p)] - 0.5_r);
    EXPECT_NEAR(dist_sq, 4.0_r, 10.0_r * TestTol());
    area += w[p];
  }
  EXPECT_NEAR(area, 16.0_r * Pi(), TestTol());
}

TEST(IntegrateTest, MonteCarloSphereRuleCosineSphericalSampling) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  MonteCarloSphereRule<real_t> rule(
      3, 99, SphereCoordinateSystem::kCosineSpherical);

  Quadrature<real_t> q = rule.Generate(sphere, 12);

  ASSERT_EQ(q.GetNDims(), 2);
  ASSERT_EQ(q.GetNPoints(), 12);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  real_t area = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    EXPECT_GE(x[map(0, p)], -1.0_r);
    EXPECT_LE(x[map(0, p)], 1.0_r);
    EXPECT_GE(x[map(1, p)], 0.0_r);
    EXPECT_LE(x[map(1, p)], 2.0_r * Pi());
    area += w[p];
  }
  EXPECT_NEAR(area, 4.0_r * Pi(), TestTol());
}

TEST(IntegrateTest, LebedevRuleSixPointSphereMoments) {
  auto sphere = MakeSphere({1.0_r, -2.0_r, 0.5_r}, 2.0_r);
  LebedevRule<real_t> rule;

  Quadrature<real_t> q = rule.Generate(sphere, 6);

  ASSERT_EQ(q.GetNDims(), 3);
  ASSERT_EQ(q.GetNPoints(), 6);
  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();

  const real_t area = 16.0_r * Pi();
  real_t weight_sum = 0.0_r;
  real_t first_moment_x = 0.0_r;
  real_t first_moment_y = 0.0_r;
  real_t first_moment_z = 0.0_r;
  real_t centered_second_x = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    const real_t xp = x[map(0, p)];
    const real_t yp = x[map(1, p)];
    const real_t zp = x[map(2, p)];
    const real_t dx = xp - 1.0_r;
    const real_t dy = yp + 2.0_r;
    const real_t dz = zp - 0.5_r;
    EXPECT_NEAR(dx * dx + dy * dy + dz * dz, 4.0_r, 10.0_r * TestTol());
    weight_sum += w[p];
    first_moment_x += xp * w[p];
    first_moment_y += yp * w[p];
    first_moment_z += zp * w[p];
    centered_second_x += dx * dx * w[p];
  }

  EXPECT_NEAR(weight_sum, area, TestTol());
  EXPECT_NEAR(first_moment_x, area, TestTol());
  EXPECT_NEAR(first_moment_y, -2.0_r * area, TestTol());
  EXPECT_NEAR(first_moment_z, 0.5_r * area, TestTol());
  EXPECT_NEAR(centered_second_x, 64.0_r * Pi() / 3.0_r, TestTol());
}

TEST(IntegrateTest, LebedevRuleFiftyPointHighMoments) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  LebedevRule<real_t> rule;

  Quadrature<real_t> q = rule.Generate(sphere, 50);

  const real_t* x = q.nodes.HostRead();
  const real_t* w = q.weights.HostRead();
  const auto& map = q.nodes.GetMap();
  real_t area = 0.0_r;
  real_t first_x = 0.0_r;
  real_t second_x = 0.0_r;
  real_t fourth_x = 0.0_r;
  real_t mixed_xy = 0.0_r;
  for (int p = 0; p < q.GetNPoints(); ++p) {
    const real_t xp = x[map(0, p)];
    const real_t yp = x[map(1, p)];
    const real_t zp = x[map(2, p)];
    EXPECT_NEAR(xp * xp + yp * yp + zp * zp, 1.0_r, 10.0_r * TestTol());
    area += w[p];
    first_x += xp * w[p];
    second_x += xp * xp * w[p];
    fourth_x += xp * xp * xp * xp * w[p];
    mixed_xy += xp * xp * yp * yp * w[p];
  }

  EXPECT_NEAR(area, 4.0_r * Pi(), TestTol());
  EXPECT_NEAR(first_x, 0.0_r, TestTol());
  EXPECT_NEAR(second_x, 4.0_r * Pi() / 3.0_r, TestTol());
  EXPECT_NEAR(fourth_x, 4.0_r * Pi() / 5.0_r, TestTol());
  EXPECT_NEAR(mixed_xy, 4.0_r * Pi() / 15.0_r, TestTol());
}

TEST(IntegrateTest, LebedevRuleExtendedTablesHavePolynomialMoments) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  LebedevRule<real_t> rule;
  const int counts[] = {146,  170,  194,  230,  266,  302,  350,  434,
                        590,  770,  974,  1202, 1454, 1730, 2030, 2354,
                        2702, 3074, 3470, 3890, 4334, 4802, 5810};

  for (int n_points : counts) {
    ASSERT_TRUE(LebedevRule<real_t>::IsAvailable(n_points));
    Quadrature<real_t> q = rule.Generate(sphere, n_points);
    ASSERT_EQ(q.GetNDims(), 3);
    ASSERT_EQ(q.GetNPoints(), n_points);

    const real_t* x = q.nodes.HostRead();
    const real_t* w = q.weights.HostRead();
    const auto& map = q.nodes.GetMap();
    real_t area = 0.0_r;
    real_t first_x = 0.0_r;
    real_t first_y = 0.0_r;
    real_t second_x = 0.0_r;
    real_t fourth_x = 0.0_r;
    real_t mixed_xy = 0.0_r;
    for (int p = 0; p < q.GetNPoints(); ++p) {
      const real_t xp = x[map(0, p)];
      const real_t yp = x[map(1, p)];
      const real_t zp = x[map(2, p)];
      EXPECT_NEAR(xp * xp + yp * yp + zp * zp, 1.0_r,
                  10.0_r * TestTol());
      area += w[p];
      first_x += xp * w[p];
      first_y += yp * w[p];
      second_x += xp * xp * w[p];
      fourth_x += xp * xp * xp * xp * w[p];
      mixed_xy += xp * xp * yp * yp * w[p];
    }

    EXPECT_NEAR(area, 4.0_r * Pi(), 100.0_r * TestTol());
    EXPECT_NEAR(first_x, 0.0_r, 100.0_r * TestTol());
    EXPECT_NEAR(first_y, 0.0_r, 100.0_r * TestTol());
    EXPECT_NEAR(second_x, 4.0_r * Pi() / 3.0_r, 100.0_r * TestTol());
    EXPECT_NEAR(fourth_x, 4.0_r * Pi() / 5.0_r, 100.0_r * TestTol());
    EXPECT_NEAR(mixed_xy, 4.0_r * Pi() / 15.0_r, 100.0_r * TestTol());
  }
}

TEST(IntegrateTest, LebedevRuleAvailablePointCountsHaveCorrectArea) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  LebedevRule<real_t> rule;
  DVector<int> counts = LebedevRule<real_t>::AvailablePointCounts();
  const int* count_data = counts.HostRead();

  EXPECT_EQ(counts.GetSize(), 31);
  EXPECT_EQ(count_data[8], 146);
  EXPECT_EQ(count_data[11], 230);
  EXPECT_EQ(count_data[12], 266);
  EXPECT_EQ(count_data[15], 434);
  EXPECT_EQ(count_data[16], 590);
  EXPECT_EQ(count_data[30], 5810);
  for (int i = 0; i < counts.GetSize(); ++i) {
    const int n_points = count_data[i];
    Quadrature<real_t> q = rule.Generate(sphere, n_points);
    ASSERT_EQ(q.GetNDims(), 3);
    ASSERT_EQ(q.GetNPoints(), n_points);

    const real_t* x = q.nodes.HostRead();
    const real_t* w = q.weights.HostRead();
    const auto& map = q.nodes.GetMap();
    real_t area = 0.0_r;
    for (int p = 0; p < q.GetNPoints(); ++p) {
      const real_t xp = x[map(0, p)];
      const real_t yp = x[map(1, p)];
      const real_t zp = x[map(2, p)];
      EXPECT_NEAR(xp * xp + yp * yp + zp * zp, 1.0_r,
                  10.0_r * TestTol());
      area += w[p];
    }
    EXPECT_NEAR(area, 4.0_r * Pi(), 10.0_r * TestTol());
  }
}

TEST(IntegrateTest, LebedevRuleCoordinateModes) {
  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  LebedevRule<real_t> standard(SphereCoordinateSystem::kStandardSpherical);
  Quadrature<real_t> q_standard = standard.Generate(sphere, 14);

  ASSERT_EQ(q_standard.GetNDims(), 2);
  ASSERT_EQ(q_standard.GetNPoints(), 14);
  const real_t* xs = q_standard.nodes.HostRead();
  const auto& standard_map = q_standard.nodes.GetMap();
  for (int p = 0; p < q_standard.GetNPoints(); ++p) {
    EXPECT_GE(xs[standard_map(0, p)], 0.0_r);
    EXPECT_LE(xs[standard_map(0, p)], Pi());
    EXPECT_GE(xs[standard_map(1, p)], 0.0_r);
    EXPECT_LE(xs[standard_map(1, p)], 2.0_r * Pi());
  }

  LebedevRule<real_t> cosine(SphereCoordinateSystem::kCosineSpherical);
  Quadrature<real_t> q_cosine = cosine.Generate(sphere, 14);

  ASSERT_EQ(q_cosine.GetNDims(), 2);
  ASSERT_EQ(q_cosine.GetNPoints(), 14);
  const real_t* xc = q_cosine.nodes.HostRead();
  const real_t* wc = q_cosine.weights.HostRead();
  const auto& cosine_map = q_cosine.nodes.GetMap();
  real_t area = 0.0_r;
  for (int p = 0; p < q_cosine.GetNPoints(); ++p) {
    EXPECT_GE(xc[cosine_map(0, p)], -1.0_r);
    EXPECT_LE(xc[cosine_map(0, p)], 1.0_r);
    EXPECT_GE(xc[cosine_map(1, p)], 0.0_r);
    EXPECT_LE(xc[cosine_map(1, p)], 2.0_r * Pi());
    area += wc[p];
  }
  EXPECT_NEAR(area, 4.0_r * Pi(), TestTol());
}

TEST(IntegrateTest, IntegratorStoredValuesAndWeightFunction) {
  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 2.0_r});
  ClosedNewtonCotesRule<real_t> rule(2);
  Quadrature<real_t> q = rule.Generate(box, 3);

  DMatrix<real_t> values(2, q.GetNPoints());
  real_t* values_data = values.HostWrite();
  const auto& values_map = values.GetMap();
  const real_t* x = q.nodes.HostRead();
  const auto& x_map = q.nodes.GetMap();
  for (int p = 0; p < q.GetNPoints(); ++p) {
    values_data[values_map(0, p)] = 1.0_r;
    values_data[values_map(1, p)] = x[x_map(0, p)] + x[x_map(1, p)];
  }

  Integrator<real_t> integrator(q);
  integrator.SetValues(values);
  DVector<real_t> result = integrator.IntegrateValues();
  const real_t* result_data = result.HostRead();
  EXPECT_NEAR(result_data[0], 2.0_r, TestTol());
  EXPECT_NEAR(result_data[1], 3.0_r, TestTol());

  DVector<real_t> omega(q.GetNPoints());
  omega = 2.0_r;
  integrator.AddWeightFunction(omega);
  result = integrator.IntegrateValues();
  result_data = result.HostRead();
  EXPECT_NEAR(result_data[0], 4.0_r, TestTol());
  EXPECT_NEAR(result_data[1], 6.0_r, TestTol());

  integrator.AddWeightFunction([](const DMatrix<real_t>& nodes) {
    DVector<real_t> values(nodes.GetExtent(1));
    values = 0.5_r;
    return values;
  });
  result = integrator.IntegrateValues();
  result_data = result.HostRead();
  EXPECT_NEAR(result_data[0], 2.0_r, TestTol());
  EXPECT_NEAR(result_data[1], 3.0_r, TestTol());
}

TEST(IntegrateTest, IntegratorCallableEvaluation) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);
  Integrator<real_t> integrator(rule.Generate(interval, 3));

  DVector<real_t> result = integrator.Integrate(
      [](const DMatrix<real_t>& nodes, DMatrix<real_t>& values) {
        values.SetShape(DShape<2>(1, nodes.GetExtent(1)));
        const real_t* x = nodes.HostRead();
        real_t* y = values.HostWrite();
        const auto& x_map = nodes.GetMap();
        const auto& y_map = values.GetMap();
        for (int p = 0; p < nodes.GetExtent(1); ++p) {
          y[y_map(0, p)] = x[x_map(0, p)] * x[x_map(0, p)];
        }
      });

  EXPECT_NEAR(result.HostRead()[0], 1.0_r / 3.0_r, TestTol());

  result = integrator.Integrate([](const DMatrix<real_t>& nodes) {
    DMatrix<real_t> values(1, nodes.GetExtent(1));
    const real_t* x = nodes.HostRead();
    real_t* y = values.HostWrite();
    const auto& x_map = nodes.GetMap();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      y[y_map(0, p)] = x[x_map(0, p)];
    }
    return values;
  });

  EXPECT_NEAR(result.HostRead()[0], 0.5_r, TestTol());
}

TEST(IntegrateTest, IntegratorCachesFirstPartials) {
  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 2.0_r});
  ClosedNewtonCotesRule<real_t> rule(2);
  Integrator<real_t> integrator(rule.Generate(box, 3));
  TestAffineField field;

  integrator.SetValues(field);
  DVector<real_t> result = integrator.IntegrateValues();
  EXPECT_NEAR(result.HostRead()[0], 2.0_r, TestTol());
  EXPECT_NEAR(result.HostRead()[1], 5.0_r, TestTol());

  integrator.SetPartials(field);
  EXPECT_TRUE(integrator.HasPartials());
  EXPECT_EQ(integrator.NPartials(), 2);
  EXPECT_EQ(integrator.DerivOrder(), 1);
  EXPECT_EQ(integrator.NCodims(), 2);
  const DTensor<real_t, 3>& partials = integrator.GetPartials();
  ASSERT_EQ(partials.GetExtent(0), 2);
  ASSERT_EQ(partials.GetExtent(1), 2);
  ASSERT_EQ(partials.GetExtent(2), integrator.NPoints());
  const real_t* data = partials.HostRead();
  const auto& map = partials.GetMap();
  for (int p = 0; p < integrator.NPoints(); ++p) {
    EXPECT_NEAR(data[map(0, 0, p)], 0.0_r, TestTol());
    EXPECT_NEAR(data[map(0, 1, p)], 0.0_r, TestTol());
    EXPECT_NEAR(data[map(1, 0, p)], 1.0_r, TestTol());
    EXPECT_NEAR(data[map(1, 1, p)], 2.0_r, TestTol());
  }
}

TEST(IntegrateTest, IntegratorCachesDerivativeOrderPartials) {
  DMatrix<real_t> nodes(2, 1);
  DVector<real_t> weights(1);
  nodes.HostWrite()[nodes.GetMap()(0, 0)] = 2.0_r;
  nodes.HostWrite()[nodes.GetMap()(1, 0)] = 3.0_r;
  weights.HostWrite()[0] = 1.0_r;
  Integrator<real_t> integrator(Quadrature<real_t>(nodes, weights));
  TestQuadraticField field;

  integrator.SetPartials(field, 2);

  EXPECT_TRUE(integrator.HasPartials());
  EXPECT_EQ(integrator.NPartials(), 5);
  EXPECT_EQ(integrator.DerivOrder(), 2);
  EXPECT_EQ(integrator.NCodims(), 1);

  const DMatrix<int>& orders = integrator.GetPartialOrders();
  ASSERT_EQ(orders.GetExtent(0), 2);
  ASSERT_EQ(orders.GetExtent(1), 5);
  const int* order_data = orders.HostRead();
  const auto& order_map = orders.GetMap();
  EXPECT_EQ(order_data[order_map(0, 0)], 1);
  EXPECT_EQ(order_data[order_map(1, 0)], 0);
  EXPECT_EQ(order_data[order_map(0, 1)], 0);
  EXPECT_EQ(order_data[order_map(1, 1)], 1);
  EXPECT_EQ(order_data[order_map(0, 2)], 2);
  EXPECT_EQ(order_data[order_map(1, 2)], 0);
  EXPECT_EQ(order_data[order_map(0, 3)], 1);
  EXPECT_EQ(order_data[order_map(1, 3)], 1);
  EXPECT_EQ(order_data[order_map(0, 4)], 0);
  EXPECT_EQ(order_data[order_map(1, 4)], 2);

  const DTensor<real_t, 3>& partials = integrator.GetPartials();
  ASSERT_EQ(partials.GetExtent(0), 1);
  ASSERT_EQ(partials.GetExtent(1), 5);
  ASSERT_EQ(partials.GetExtent(2), 1);
  const real_t* partial_data = partials.HostRead();
  const auto& partial_map = partials.GetMap();
  EXPECT_NEAR(partial_data[partial_map(0, 0, 0)], 12.0_r, TestTol());
  EXPECT_NEAR(partial_data[partial_map(0, 1, 0)], 4.0_r, TestTol());
  EXPECT_NEAR(partial_data[partial_map(0, 2, 0)], 6.0_r, TestTol());
  EXPECT_NEAR(partial_data[partial_map(0, 3, 0)], 4.0_r, TestTol());
  EXPECT_NEAR(partial_data[partial_map(0, 4, 0)], 0.0_r, TestTol());
}

TEST(IntegrateTest, IntegratorCopiesAndForwardsCallableArguments) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);
  Integrator<real_t> integrator(rule.Generate(interval, 2));

  auto affine = [](const DMatrix<real_t>& nodes, real_t slope,
                   real_t shift) {
    DMatrix<real_t> values(1, nodes.GetExtent(1));
    const real_t* x = nodes.HostRead();
    const auto& x_map = nodes.GetMap();
    real_t* y = values.HostWrite();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      y[y_map(0, p)] = slope * x[x_map(0, p)] + shift;
    }
    return values;
  };

  DVector<real_t> result = integrator.IntegrateWithArgs(affine, 2.0_r,
                                                        1.0_r);
  EXPECT_NEAR(result.HostRead()[0], 2.0_r, TestTol());

  Integrator<real_t> copy = integrator.Copy();
  auto shifted_weight = [](const DMatrix<real_t>& nodes, real_t shift,
                           DVector<real_t>& omega) {
    (void)nodes;
    omega = shift;
  };
  integrator.AddWeightFunctionWithArgs(shifted_weight, 3.0_r);
  result = integrator.IntegrateWithArgs(affine, 0.0_r, 1.0_r);
  EXPECT_NEAR(result.HostRead()[0], 3.0_r, TestTol());

  DVector<real_t> copy_result = copy.IntegrateWithArgs(affine, 0.0_r, 1.0_r);
  EXPECT_NEAR(copy_result.HostRead()[0], 1.0_r, TestTol());
}

TEST(IntegrateTest, MultiLevelIntegratorRefinesAndExtrapolates) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);
  MultiLevelIntegrator<real_t> integrator(3);
  integrator.SetPoints(rule, interval, 2);

  EXPECT_EQ(integrator.GetNLevels(), 3);
  EXPECT_EQ(integrator.GetLevel(0).NPoints(), 2);
  EXPECT_EQ(integrator.GetLevel(1).NPoints(), 4);
  EXPECT_EQ(integrator.GetLevel(2).NPoints(), 8);

  auto square = [](const DMatrix<real_t>& nodes, DMatrix<real_t>& values) {
    values.SetShape(DShape<2>(1, nodes.GetExtent(1)));
    const real_t* x = nodes.HostRead();
    real_t* y = values.HostWrite();
    const auto& x_map = nodes.GetMap();
    const auto& y_map = values.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      const real_t xp = x[x_map(0, p)];
      y[y_map(0, p)] = xp * xp;
    }
  };

  DVector<real_t> finest = integrator.Integrate(square);
  EXPECT_NEAR(finest.HostRead()[0], 0.34375_r, TestTol());

  DVector<real_t> coarse = integrator.Integrate(square, 0);
  EXPECT_NEAR(coarse.HostRead()[0], 0.5_r, TestTol());

  DVector<real_t> extrapolated = integrator.IntegrateValues(true);
  EXPECT_NEAR(extrapolated.HostRead()[0], 1.0_r / 3.0_r, TestTol());
}

TEST(IntegrateTest, MultiLevelIntegratorCopiesAndForwardsCallableArguments) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);
  MultiLevelIntegrator<real_t> integrator(2);
  integrator.SetPoints(rule, interval, 2);

  auto constant = [](const DMatrix<real_t>& nodes, real_t value,
                     DMatrix<real_t>& values) {
    values.SetShape(DShape<2>(1, nodes.GetExtent(1)));
    values = value;
  };

  DVector<real_t> result =
      integrator.IntegrateWithArgs(constant, false, 2.0_r);
  EXPECT_NEAR(result.HostRead()[0], 2.0_r, TestTol());

  MultiLevelIntegrator<real_t> copy = integrator.Copy();
  auto weight = [](const DMatrix<real_t>& nodes, DVector<real_t>& omega,
                   real_t scale) {
    (void)nodes;
    omega = scale;
  };
  integrator.AddWeightFunctionWithArgs(weight, 0.5_r);
  result = integrator.IntegrateWithArgs(constant, 1, 2.0_r);
  EXPECT_NEAR(result.HostRead()[0], 1.0_r, TestTol());

  DVector<real_t> copy_result =
      copy.IntegrateWithArgs(constant, 1, 2.0_r);
  EXPECT_NEAR(copy_result.HostRead()[0], 2.0_r, TestTol());
}

TEST(IntegrateTest, MultiLevelIntegratorAppliesWeightFunctions) {
  auto interval = MakeBox({0.0_r}, {1.0_r});
  ClosedNewtonCotesRule<real_t> rule(1);
  MultiLevelIntegrator<real_t> integrator(2);
  integrator.SetPoints(rule, interval, 2);

  integrator.AddWeightFunction(
      [](const DMatrix<real_t>& nodes, DVector<real_t>& omega) {
        (void)nodes;
        omega = 2.0_r;
      });

  DVector<real_t> result = integrator.Integrate(
      [](const DMatrix<real_t>& nodes, DMatrix<real_t>& values) {
        values.SetShape(DShape<2>(1, nodes.GetExtent(1)));
        values = 1.0_r;
      });

  EXPECT_NEAR(result.HostRead()[0], 2.0_r, TestTol());

  integrator.AddWeightFunction([](const DMatrix<real_t>& nodes) {
    DVector<real_t> omega(nodes.GetExtent(1));
    omega = 0.5_r;
    return omega;
  });
  result = integrator.Integrate(
      [](const DMatrix<real_t>& nodes, DMatrix<real_t>& values) {
        values.SetShape(DShape<2>(1, nodes.GetExtent(1)));
        values = 1.0_r;
      });
  EXPECT_NEAR(result.HostRead()[0], 1.0_r, TestTol());

  EXPECT_MDECPP_FAILURE((void)integrator.GetLevel(2));
}

TEST(IntegrateTest, MultiLevelIntegratorCachesFirstPartials) {
  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 2.0_r});
  ClosedNewtonCotesRule<real_t> rule(2);
  MultiLevelIntegrator<real_t> integrator(2);
  integrator.SetPoints(rule, box, 2);
  TestAffineField field;

  integrator.SetPartials(field);
  EXPECT_TRUE(integrator.GetLevel(0).HasPartials());
  EXPECT_TRUE(integrator.GetLevel(1).HasPartials());
  EXPECT_EQ(integrator.GetLevel(0).NPartials(), 2);
  EXPECT_EQ(integrator.GetLevel(1).NPartials(), 2);
  EXPECT_EQ(integrator.GetLevel(0).GetPartials().GetExtent(2), 4);
  EXPECT_EQ(integrator.GetLevel(1).GetPartials().GetExtent(2), 16);
}

TEST(IntegrateTest, MultiLevelIntegratorCachesDerivativeOrderPartials) {
  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 1.0_r});
  ClosedNewtonCotesRule<real_t> rule(2);
  MultiLevelIntegrator<real_t> integrator(2);
  integrator.SetPoints(rule, box, 2);
  TestQuadraticField field;

  integrator.SetPartials(field, 2);

  EXPECT_EQ(integrator.GetLevel(0).DerivOrder(), 2);
  EXPECT_EQ(integrator.GetLevel(1).DerivOrder(), 2);
  EXPECT_EQ(integrator.GetLevel(0).NPartials(), 5);
  EXPECT_EQ(integrator.GetLevel(1).NPartials(), 5);
  EXPECT_EQ(integrator.GetLevel(0).GetPartialOrders().GetExtent(1), 5);
  EXPECT_EQ(integrator.GetLevel(1).GetPartialOrders().GetExtent(1), 5);
}

TEST(IntegrateTest, Validation) {
  EXPECT_MDECPP_FAILURE((void)ClosedNewtonCotesRule<real_t>(0));

  auto box = MakeBox({0.0_r, 0.0_r}, {1.0_r, 1.0_r});
  ClosedNewtonCotesRule<real_t> rule1d(1);
  EXPECT_MDECPP_FAILURE((void)rule1d.Generate(box, 2));

  ClosedNewtonCotesRule<real_t> rule2d(2);
  DVector<int> bad_counts(1);
  bad_counts << 2;
  EXPECT_MDECPP_FAILURE((void)rule2d.Generate(box, bad_counts));

  Integrator<real_t> integrator;
  DMatrix<real_t> values(1, 1);
  EXPECT_MDECPP_FAILURE(integrator.SetValues(values));

  auto sphere = MakeSphere({0.0_r, 0.0_r, 0.0_r}, 1.0_r);
  GaussTrapezoidalRule<real_t> sphere_rule_2d(2);
  EXPECT_MDECPP_FAILURE((void)sphere_rule_2d.Generate(sphere, 4));

  GaussTrapezoidalRule<real_t> sphere_rule_3d(3);
  DVector<int> bad_sphere_counts(1);
  bad_sphere_counts << 3;
  EXPECT_MDECPP_FAILURE((void)sphere_rule_3d.Generate(sphere, bad_sphere_counts));

  auto zero_sphere = MakeSphere({0.0_r}, 1.0_r);
  DVector<int> bad_zero_sphere_counts(1);
  bad_zero_sphere_counts << 3;
  GaussTrapezoidalRule<real_t> zero_sphere_rule(1);
  EXPECT_MDECPP_FAILURE(
      (void)zero_sphere_rule.Generate(zero_sphere, bad_zero_sphere_counts));

  MonteCarloOrthotopeRule<real_t> mc_orthotope_rule(1);
  EXPECT_MDECPP_FAILURE((void)mc_orthotope_rule.Generate(box, 4));
  auto interval = MakeBox({0.0_r}, {1.0_r});
  EXPECT_MDECPP_FAILURE((void)mc_orthotope_rule.Generate(interval, 0));

  MonteCarloSphereRule<real_t> mc_sphere_rule(2);
  EXPECT_MDECPP_FAILURE((void)mc_sphere_rule.Generate(sphere, 4));
  MonteCarloSphereRule<real_t> mc_sphere_rule_3d(3);
  EXPECT_MDECPP_FAILURE((void)mc_sphere_rule_3d.Generate(sphere, 0));

  LebedevRule<real_t> lebedev_rule;
  EXPECT_MDECPP_FAILURE((void)lebedev_rule.Generate(sphere, 12));
  auto circle = MakeSphere({0.0_r, 0.0_r}, 1.0_r);
  EXPECT_MDECPP_FAILURE((void)lebedev_rule.Generate(circle, 6));
}

}  // namespace mdecpp
