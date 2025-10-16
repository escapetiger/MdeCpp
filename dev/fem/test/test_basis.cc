#include <gtest/gtest.h>  // [NOLINT legal/copyright]

#include "mde/fem/basis.h"

namespace mde {

namespace fem {

TEST(TestLegendreBasisFn, f0) {
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 0, 0>::Map(0.5)), 1.0);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 1, 0>::Map(0.5)), 0.5);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 2, 0>::Map(0.5)),
                   0.5 * 0.5 - 1.0 / 12.0);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 3, 0>::Map(0.5)),
                   (0.5 * 0.5 - 0.15) * 0.5);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 4, 0>::Map(0.5)),
                   ((0.5 * 0.5 - 3.0 / 14.0) * 0.5 * 0.5 + 3.0 / 560.0));
}

TEST(TestLegendreBasisFn, f1) {
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 0, 1>::Map(0.5)), 0.0);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 1, 1>::Map(0.5)), 1.0);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 2, 1>::Map(0.5)), 2.0 * 0.5);
  EXPECT_DOUBLE_EQ((LegendreBasisFn<double, 3, 1>::Map(0.5)),
                   0.5 * 0.5 + 2.0 * 0.5 - 0.15);
  EXPECT_DOUBLE_EQ(
      (LegendreBasisFn<double, 4, 1>::Map(0.5)),
      2.0 * 0.5 * (0.5 * 0.5 - 3.0 / 14.0) + 2.0 * 0.5 * 0.5 * 0.5);
}

TEST(TestBasis, ModeLegendreEvaluate) {
  Basis<double, 2, 1, kModeLegendre, 'Q'> basis;
  double x[] = {0.5, 0.5};
  double result = basis.Evaluate(3, x);
  EXPECT_NEAR(result, 0.25, 1e-9);
}

TEST(TestBasis, ModeLegendreGradient) {
  Basis<double, 2, 1, kModeLegendre, 'Q'> basis;
  double x[2] = {0.5, 0.5};
  double result = basis.Gradient<0>(3, x);
  EXPECT_NEAR(result, 0.5, 1e-9);
}

TEST(TestBasis, NodeGaussLegendreQ0) {
  double x[] = {0.1, 0.25};
  double sum;

  Basis<double, 2, 0, kNodeGaussLegendre, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLegendreQ1) {
  double x[] = {0.1, 0.25};
  double sum;

  Basis<double, 2, 1, kNodeGaussLegendre, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLegendreQ2) {
  double x[] = {0.1, 0.25};
  double sum;
  Basis<double, 2, 2, kNodeGaussLegendre, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLegendreQ3) {
  double x[] = {0.1, 0.25};
  double sum;
  Basis<double, 2, 3, kNodeGaussLegendre, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLobattoQ0) {
  double x[] = {0.1, 0.25};
  double sum;

  Basis<double, 2, 0, kNodeGaussLobatto, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 1; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLobattoQ1) {
  double x[] = {0.1, 0.25};
  double sum;

  Basis<double, 2, 1, kNodeGaussLobatto, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 4; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLobattoQ2) {
  double x[] = {0.1, 0.25};
  double sum;
  Basis<double, 2, 2, kNodeGaussLobatto, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 9; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

TEST(TestBasis, NodeGaussLobattoQ3) {
  double x[] = {0.1, 0.25};
  double sum;
  Basis<double, 2, 3, kNodeGaussLobatto, 'Q'> b;
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Evaluate(i, x);
  }
  EXPECT_NEAR(sum, 1., 1e-15);
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Gradient<0>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
  sum = 0.;
  for (int i = 0; i < 16; ++i) {
    sum += b.Gradient<1>(i, x);
  }
  EXPECT_NEAR(sum, 0., 1e-15);
}

}  // namespace fem

}  // namespace mde
