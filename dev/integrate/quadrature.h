// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/quadrature.h
// Author: Yi Cai
// Date: 2025-11-11
// ============================================================================

#ifndef INTEGRATE_QUADRATURE_H_
#define INTEGRATE_QUADRATURE_H_

#include "utilities/error.h"
#include "utilities/numeric.h"
#include "linalg/index_iterator.h"
#include "integrate/intrule.h"

namespace mde {

template <typename Real>
struct Quadrature {
  static void GaussLegendre(int n, Real *x, Real *w);

  static void GaussLobatto(int n, Real *x, Real *w);

  static void GaussChebyshev(int n, Real *x, Real *w);
};

enum { kGaussLegendre = 0, kGaussLobatto = 1, kGaussChebyshev = 2 };

template <typename Real, int Dimension, int QuadratureSize,
          int QuadratureType = kGaussLegendre>
class QuadratureRule : public IntegrationRule<Real, Dimension> {
 protected:
  using Base = IntegrationRule<Real, Dimension>;

 public:
  using Base::Data;
  using Base::kRank;

  explicit QuadratureRule(const Real min = 0., const Real max = 1.);

  QuadratureRule(const Real *min, const Real *max);

  explicit QuadratureRule(const Orthotope<Real, Dimension> &geometry);

  static constexpr int Size() { return Pow<int>{}(QuadratureSize, Dimension); }

 private:
  void Make(const Real min, const Real max);

  void Make(const Real *min, const Real *max);

  void SetQuadratureRule1D(Real min, Real max, Real *x, Real *w);
};

template <typename Real>
void Quadrature<Real>::GaussLegendre(int n, Real *x, Real *w) {
  for (int i = 1; i <= (n + 1) / 2; i++) {
    Real z = std::cos(M_PI * (i - 0.25) / (n + 0.5));
    Real pp, p1, dz, xx = 0.;
    bool done = false;
    while (true) {
      Real p2 = 1;
      p1 = z;
      for (int j = 2; j <= n; j++) {
        Real p3 = p2;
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
                                  // continue the computation: get pp at the
                                  // new point, then exit
      }
      // update: z = z - dz
      z -= dz;
    }

    Real weight = 1.0 / (4.0 * xx * (1.0 - xx) * pp * pp);
    x[i - 1] = xx;
    w[i - 1] = weight;
    x[n - i] = 1. - xx;
    w[n - i] = weight;
  }
}

template <typename Real>
void Quadrature<Real>::GaussLobatto(int n, Real *x, Real *w) {
#ifndef MDE_USE_EXCEPTIONS
  MDE_ASSERT(n > 1, "at least two Gauss-Lobatto points");
#else
  MDE_THROW(n <= 1, std::runtime_error("at least two Gauss-Lobatto points"));
#endif

  x[0] = 0.;
  w[0] = 1. / (n * (n - 1));
  x[n - 1] = 1.;
  w[n - 1] = 1. / (n * (n - 1));
  for (int i = 1; i <= (n - 1) / 2; ++i) {
    Real x_i = std::sin(M_PI * (static_cast<Real>(i) / (n - 1) - 0.5));
    Real z_i = 0., p_l;
    int done = false;
    for (int iter = 0; true; ++iter) {
      Real p_lm1 = 1.0;
      p_l = x_i;

      for (int l = 1; l < (n - 1); ++l) {
        Real p_lp1 = ((2 * l + 1) * x_i * p_l - l * p_lm1) / (l + 1);
        p_lm1 = p_l;
        p_l = p_lp1;
      }
      if (done) break;

      Real dx = (x_i * p_l - p_lm1) / (n * p_l);
      if (std::abs(dx) < 1e-16) {
        done = true;
        z_i = ((1.0 + x_i) - dx) / 2.;
      }
      MDERealHROW_RUNTIME_ERROR(iter > 8, "n = " + std::to_string(n) +
                                              ", i = " + std::to_string(i) +
                                              ", dx = " + std::to_string(dx));
      x_i -= dx;
    }

    x[i] = z_i;
    w[i] = 1. / (n * (n - 1) * p_l * p_l);
    x[n - 1 - i] = 1. - z_i;
    w[n - 1 - i] = 1. / (n * (n - 1) * p_l * p_l);
  }
}

template <typename Real>
void Quadrature<Real>::GaussChebyshev(int n, Real *x, Real *w) {
  for (int i = 1; i <= (n + 1) / 2; ++i) {
    Real z = std::cos(M_PI * (i - 0.5) / n);
    Real xx = 0.5 * (1 + z);
    Real weight = M_PI / n * std::sqrt(1 - z * z) / 2.;
    x[i - 1] = 1. - xx;
    w[i - 1] = weight;
    x[n - i] = xx;
    w[n - i] = weight;
  }
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
QuadratureRule<Real, Dimension, QuadratureSize, QuadratureType>::QuadratureRule(
    const Real min, const Real max)
    : Base(Size()) {
  Make(min, max);
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
QuadratureRule<Real, Dimension, QuadratureSize, QuadratureType>::QuadratureRule(
    const Real *min, const Real *max)
    : Base(Size()) {
  Make(min, max);
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
QuadratureRule<Real, Dimension, QuadratureSize, QuadratureType>::QuadratureRule(
    const Orthotope<Real, Dimension> &geometry)
    : Base(Size()) {
  Make(geometry.Min(), geometry.Max());
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
void QuadratureRule<Real, Dimension, QuadratureSize, QuadratureType>::Make(
    const Real min, const Real max) {
  if constexpr (Dimension > 0) {
    Real x[QuadratureSize], w[QuadratureSize];
    SetQuadratureRule1D(min, max, x, w);

    StaticIndexIterator<int, Dimension> iter(QuadratureSize);
    for (iter.Reset(); !iter.Exhausted(); iter.Increment()) {
      IntegrationPoint<Real, Dimension> *ip = &this->data_[iter.Count()];
      ip->data[Dimension] = 1.;
      for (int d = 0; d < Dimension; ++d) {
        int i = iter.Index()[d];
        ip->data[d] = x[i];
        ip->data[Dimension] *= w[i];
      }
    }
  } else {
    for (int d = 0; d < Dimension; d++) {
      this->data_[0].data[d] = min;
    }
    this->data_[0].data[Dimension] = 1.;
  }
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
void QuadratureRule<Real, Dimension, QuadratureSize, QuadratureType>::Make(
    const Real *min, const Real *max) {
  if constexpr (Dimension > 0) {
    Real x[Dimension][QuadratureSize], w[Dimension][QuadratureSize];
    for (int d = 0; d < Dimension; ++d) {
      SetQuadratureRule1D(min[d], max[d], x[d], w[d]);
    }
    StaticIndexIterator<int, Dimension> iter(QuadratureSize);
    for (iter.Reset(); !iter.Exhausted(); iter.Increment()) {
      IntegrationPoint<Real, Dimension> *ip = &this->data_[iter.Count()];
      ip->data[Dimension] = 1.;
      for (int d = 0; d < Dimension; ++d) {
        int i = iter.Index()[d];
        ip->data[d] = x[d][i];
        ip->data[Dimension] *= w[d][i];
      }
    }
  } else {
    for (int d = 0; d < Dimension; d++) {
      this->data_[0].data[d] = min[d];
    }
    this->data_[0].data[Dimension] = 1.;
  }
}

template <typename Real, int Dimension, int QuadratureSize, int QuadratureType>
void QuadratureRule<Real, Dimension, QuadratureSize,
                    QuadratureType>::SetQuadratureRule1D(Real min, Real max,
                                                         Real *x, Real *w) {
  if constexpr (QuadratureType == kGaussLegendre) {
    Quadrature<Real>::GaussLegendre(QuadratureSize, x, w);
  } else if (QuadratureType == kGaussLobatto) {
    Quadrature<Real>::GaussLobatto(QuadratureSize, x, w);
  } else if (QuadratureType == kGaussChebyshev) {
    Quadrature<Real>::GaussChebyshev(QuadratureSize, x, w);
  }

  for (int i = 0; i < QuadratureSize; ++i) {
    x[i] *= (max - min);
    x[i] += min;
    w[i] *= (max - min);
  }
}

}  // namespace mde

#endif  // INTEGRATE_QUADRATURE_H_
