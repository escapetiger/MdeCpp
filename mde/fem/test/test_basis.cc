#include <gtest/gtest.h>  // [NOLINT legal/copyright]

#include "mde/fem/basis.h"

namespace mde {

namespace fem {

TEST(TestLegendre, EvaluateLegendre) {
  using mde::fem::internal::legendre;

  EXPECT_DOUBLE_EQ((legendre<double, 0, 0>::map(0.5)), 1.0);
  EXPECT_DOUBLE_EQ((legendre<double, 1, 0>::map(0.5)), 0.5);
  EXPECT_DOUBLE_EQ((legendre<double, 2, 0>::map(0.5)), 0.5 * 0.5 - 1.0 / 12.0);
  EXPECT_DOUBLE_EQ((legendre<double, 3, 0>::map(0.5)),
                   (0.5 * 0.5 - 0.15) * 0.5);
  EXPECT_DOUBLE_EQ((legendre<double, 4, 0>::map(0.5)),
                   ((0.5 * 0.5 - 3.0 / 14.0) * 0.5 * 0.5 + 3.0 / 560.0));
}

TEST(TestLegendre, EvaluateLegendreFirstDerivative) {
  using mde::fem::internal::legendre;

  EXPECT_DOUBLE_EQ((legendre<double, 0, 1>::map(0.5)), 0.0);
  EXPECT_DOUBLE_EQ((legendre<double, 1, 1>::map(0.5)), 1.0);
  EXPECT_DOUBLE_EQ((legendre<double, 2, 1>::map(0.5)), 2.0 * 0.5);
  EXPECT_DOUBLE_EQ((legendre<double, 3, 1>::map(0.5)),
                   0.5 * 0.5 + 2.0 * 0.5 - 0.15);
  EXPECT_DOUBLE_EQ(
      (legendre<double, 4, 1>::map(0.5)),
      2.0 * 0.5 * (0.5 * 0.5 - 3.0 / 14.0) + 2.0 * 0.5 * 0.5 * 0.5);
}

TEST(TestOrthogonalBasis, Evaluate) {
  OrthogonalBasis<double, 2, Qk> basis;
  double x[] = {0.5, 0.5};
  double result = basis.Evaluate(1, 3, x);
  EXPECT_NEAR(result, 0.25, 1e-9);
}

TEST(TestOrthogonalBasis, EvaluateFirstDerivative) {
  OrthogonalBasis<double, 2, Qk> basis;
  double x[2] = {0.5, 0.5};
  double result = basis.EvaluateFirstDerivative(0, 1, 3, x);
  EXPECT_NEAR(result, 0.5, 1e-9);
}

}  // namespace fem

}  // namespace mde
