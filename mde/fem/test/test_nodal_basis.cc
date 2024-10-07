#include <gtest/gtest.h>  // [NOLINT legal/copyright]

#include "mde/fem/nodal_basis.h"
#include "mde/integrate/quadrature.h"

namespace mde {

namespace fem {

TEST(TestGaussLegendreNodal, EvaluateGaussLegendreNodal) {
  using mde::fem::internal::gauss_nodal_basis;
  using mde::integrate::QuadratureType;
  double x = 0.5;
  std::vector<double> x_1d, w_1d;
  auto nodal = mde::integrate::internal::gauss_map<double>.find(QuadratureType::kGaussLegendre);
  (*(nodal->second))(3, &x_1d, &w_1d);

  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 0>::map(0, x_1d, x)), 0.0);
  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 0>::map(1, x_1d, x)), 1.0);
  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 0>::map(2, x_1d, x)), 0.0);
}

TEST(TestGaussLobattoNodal, EvaluateGaussLobattoNodalFirstDerivative) {
  using mde::fem::internal::gauss_nodal_basis;
  using mde::integrate::QuadratureType;
  double x = 0.5;
  std::vector<double> x_1d, w_1d;
  auto nodal = mde::integrate::internal::gauss_map<double>.find(QuadratureType::kGaussLobatto);
  (*(nodal->second))(3, &x_1d, &w_1d);

  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 1>::map(0, x_1d, x)), - 1.0);
  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 1>::map(1, x_1d, x)), 0.0);
  EXPECT_DOUBLE_EQ((gauss_nodal_basis<double, 1>::map(2, x_1d, x)), 1.0);
}

TEST(TestGaussLegendreNodalBasis, Evaluate) {
  NodalBasis<double, 2, NodalBasisType::kGaussLegendreNodalBasis> basis;
  double x[2] = {0.211324865405187, 0.788675134594813};
  double result = basis.Evaluate(1, 3, x);
  EXPECT_NEAR(result, 0.0, 1e-9);
}

TEST(TestGaussLobattoNodalBasis, EvaluateFirstDerivative) {
  NodalBasis<double, 2, NodalBasisType::kGaussLobattoNodalBasis> basis;
  double x[2] = {0.5, 0.5};
  double result = basis.EvaluateFirstDerivative(0, 1, 3, x);
  EXPECT_NEAR(result, 0.5, 1e-9);
}

}  // namespace fem

}  // namespace mde

