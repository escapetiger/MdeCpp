/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-22 13:24:36
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-22 13:24:36
 */

#ifndef MDE_INTEGRATE_QUADRATURE_H_
#define MDE_INTEGRATE_QUADRATURE_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../utils/index_iterator.h"
#include "./rule.h"

namespace mde {

namespace integrate {

enum class QuadratureType : int {
  kGaussLegendre = 1,
  kGaussLobatto = 2,
  kGaussChebyshev = 3,
};

namespace internal {

template <std::floating_point _T>
void gauss_legendre(int n, std::vector<_T> *x, std::vector<_T> *w) {
  x->resize(n);
  w->resize(n);

  for (int i = 1; i <= (n + 1) / 2; i++) {
    _T z = std::cos(M_PI * (i - 0.25) / (n + 0.5));
    _T pp, p1, dz, xx = 0.;
    bool done = false;
    while (true) {
      _T p2 = 1;
      p1 = z;
      for (int j = 2; j <= n; j++) {
        _T p3 = p2;
        p2 = p1;
        p1 = ((2 * j - 1) * z * p2 - (j - 1) * p3) / j;
      }
      // p1 is Legendre polynomial

      pp = n * (z * p1 - p2) / (z * z - 1);
      if (done) break;

      dz = p1 / pp;
      if (std::fabs(dz) < 1e-16) {
        done = true;
        // map the new point (z-dz) to (0,1):
        xx = ((1 - z) + dz) / 2;  // (1 - (z - dz))/2 has bad round-off
                                  // continue the computation: get pp at the new
                                  // point, then exit
      }
      // update: z = z - dz
      z -= dz;
    }

    _T weight = 1.0 / (4.0 * xx * (1.0 - xx) * pp * pp);
    x->at(i - 1) = xx;
    w->at(i - 1) = weight;
    x->at(n - i) = 1. - xx;
    w->at(n - i) = weight;
  }
}

template <std::floating_point _T>
void gauss_lobatto(int n, std::vector<_T> *x, std::vector<_T> *w) {
  assert(n > 1 && "at least two Gauss-Lobatto points");
  x->resize(n);
  w->resize(n);

  x->at(0) = 0.;
  w->at(0) = 1. / (n * (n - 1));
  x->at(n - 1) = 1.;
  w->at(n - 1) = 1. / (n * (n - 1));
  for (int i = 1; i <= (n - 1) / 2; ++i) {
    _T x_i = std::sin(M_PI * (static_cast<_T>(i) / (n - 1) - 0.5));
    _T z_i = 0., p_l;
    int done = false;
    for (int iter = 0; true; ++iter) {
      _T p_lm1 = 1.0;
      p_l = x_i;

      for (int l = 1; l < (n - 1); ++l) {
        _T p_lp1 = ((2 * l + 1) * x_i * p_l - l * p_lm1) / (l + 1);
        p_lm1 = p_l;
        p_l = p_lp1;
      }
      if (done) break;

      _T dx = (x_i * p_l - p_lm1) / (n * p_l);
      if (std::abs(dx) < 1e-16) {
        done = true;
        z_i = ((1.0 + x_i) - dx) / 2.;
      }
      if (iter > 8) {
        throw std::runtime_error("n = " + std::to_string(n) +
                                 ", i = " + std::to_string(i) +
                                 ", dx = " + std::to_string(dx));
      }
      x_i -= dx;
    }

    x->at(i) = z_i;
    w->at(i) = 1. / (n * (n - 1) * p_l * p_l);
    x->at(n - 1 - i) = 1. - z_i;
    w->at(n - 1 - i) = 1. / (n * (n - 1) * p_l * p_l);
  }
}

template <std::floating_point _T>
void gauss_chebyshev(int n, std::vector<_T> *x, std::vector<_T> *w) {
  x->resize(n);
  w->resize(n);

  for (int i = 1; i <= (n + 1) / 2; ++i) {
    _T z = std::cos(M_PI * (i - 0.5) / n);
    _T xx = 0.5 * (1 + z);
    _T weight = M_PI / n * std::sqrt(1 - z * z) / 2.;
    x->at(i - 1) = 1. - xx;
    w->at(i - 1) = weight;
    x->at(n - i) = xx;
    w->at(n - i) = weight;
  }
}

template <std::floating_point _T>
using gauss_fptr = void (*)(int, std::vector<_T> *, std::vector<_T> *);

template <std::floating_point _T>
static std::map<QuadratureType, gauss_fptr<_T>> gauss_map = {
    {QuadratureType::kGaussLegendre, gauss_legendre},
    {QuadratureType::kGaussLobatto, gauss_lobatto},
    {QuadratureType::kGaussChebyshev, gauss_chebyshev},
};

}  // namespace internal

template <std::floating_point _T, int _Dimension>
class QuadratureRule : public UnitCubeRule<_T, _Dimension> {
 public:
  QuadratureRule(int size, QuadratureType type, _T center = 0.)
      : UnitCubeRule<_T, _Dimension>(size, center), type_(type) {
    std::vector<_T> x_1d, w_1d;
    int n = 1;
    while (std::pow(n, _Dimension) < size) ++n;
    if (std::pow(n, _Dimension) != size) {
      MDE_WARNING(std::to_string(size)
                  << " Gauss points requested, but "
                  << std::to_string(std::pow(n, _Dimension))
                  << " Gauss points generated.");
    }
    auto quadrature = internal::gauss_map<_T>.find(type);
    MDE_THROW(quadrature == mde::integrate::internal::gauss_map<_T>.end(),
              std::runtime_error("invalid gauss type"));
    (*(quadrature->second))(n, &x_1d, &w_1d);

    std::array<int, _Dimension> bound;
    bound.fill(n);
    StackIndexIterator<int, _Dimension> iter(bound);
    for (iter.Reset(); !iter.Exhausted(); iter.Increment()) {
      std::array<int, _Dimension> &index = iter.Index();
      int i = iter.Count();
      for (int j = 0; j < _Dimension; ++j) {
        this->points_[i][j] = x_1d[index[j]] + center;
      }
      this->points_[i][_Dimension] =
          std::accumulate(w_1d.begin(), w_1d.end(), 1., std::multiplies<_T>());
    }
  }

 private:
  QuadratureType type_;
};

}  // namespace integrate

}  // namespace mde

#endif  // MDE_INTEGRATE_QUADRATURE_H_
