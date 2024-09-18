#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include <array>
#include <iomanip>

#include "mde/integrate/lebedev.h"
#include "mde/integrate/montecarlo.h"

template <typename _T, size_t D> void PRINT(const std::array<_T, D> &a) {
  for (auto const &v : a) {
    std::cout << std::setprecision(15) << std::fixed << v << ' ';
  }
  std::cout << '\n';
}

template <typename _T, size_t D>
void EXPECT_EQ_ARRAY(const std::array<_T, D> &a,
                     const std::array<_T, D> &a_true) {
  EXPECT_EQ(a.size(), a_true.size());
  for (size_t i = 0; i < a.size(); i++) {
    EXPECT_EQ(a[i], a_true[i]);
  }
}

TEST(UnitSphereRule, Lebedev) {
  using mde::integrate::LebedevRule;
  int N = 6;
  LebedevRule<double> quad(N);
  double p[6][3] = {
      {1., 0., 0.},  {-1., 0., 0.}, {0., 1., 0.},
      {0., -1., 0.}, {0., 0., 1.},  {0., 0., -1.},
  };
  for (int i = 0; i < N; i++) {
    for (int d = 0; d < 3; d++) {
      EXPECT_EQ(quad(i, d), p[i][d]);
    }
  }
}

// TEST(UnitSphereRule, MonteCarlo) {
//   using integrate_t =
//       mde::integrate::MonteCarloRuleOnUnitSphere<double, 2>;
//   size_t n = 16;
//   integrate_t rule(n);
//   for (size_t d = 0; d < rule.GetDimension(); d++) {
//     EXPECT_EQ(rule.Coordinate(d).size(), n);
//   }
// }
