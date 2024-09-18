#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <array>
#include <iomanip>
#include <memory>
#include <utility>

#include "mde/integrate/montecarlo.h"
#include "mde/integrate/quadrature.h"

namespace mde {

namespace integrate {

template <typename _T, int _D> void PRINT(const std::array<_T, _D> &a) {
  for (auto const &v : a) {
    std::cout << std::setprecision(15) << std::fixed << v << ' ';
  }
  std::cout << '\n';
}

template <typename _T, int D>
void EXPECT_EQ_ARRAY(const std::array<_T, D> &a,
                     const std::array<_T, D> &a_true) {
  EXPECT_EQ(a.size(), a_true.size());
  for (int i = 0; i < a.size(); i++) {
    EXPECT_EQ(a[i], a_true[i]);
  }
}

TEST(UnitCubeRule, Quadrature) {
  using mde::integrate::QuadratureRule;
  using mde::integrate::QuadratureType;
  double data_true[4][3] = {
      {0.211324865405187, 0.211324865405187, 0.250000000000000},
      {0.211324865405187, 0.788675134594813, 0.250000000000000},
      {0.788675134594813, 0.211324865405187, 0.250000000000000},
      {0.788675134594813, 0.788675134594813, 0.250000000000000},
  };
  QuadratureRule<double, 2> quad_2d(4, QuadratureType::kGaussLegendre);
  for (int i = 0; i < quad_2d.Size(); i++) {
    for (int d = 0; d < quad_2d.Dimension(); d++) {
      EXPECT_NEAR(quad_2d(i, d), data_true[i][d], 1e-15);
    }
  }
}

// TEST(UnitCubeRule, MonteCarlo) {
//   using sampler_t = mde::random::LatinSampler<double, 2>;
//   using integrate_t =
//       mde::integrate::MonteCarloRuleOnUnitCube<double, 2, sampler_t>;
//   auto sampler = std::make_shared<sampler_t>(new sampler_t());
//   int n = 16;
//   integrate_t rule(sampler, n);
//   for (int d = 0; d < rule.Dimension(); d++) {
//     EXPECT_EQ(rule.Coordinate(d).size(), n);
//   }
// }

}  // namespace integrate

}  // namespace mde
