// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: fem/basis.h
// Author: Yi Cai
// Date: 2025-11-11
// ============================================================================

#ifndef FEM_BASIS_H_
#define FEM_BASIS_H_

#include "utilities/error.h"
#include "utilities/numeric.h"
#include "linalg/index_map.h"

namespace mde {

template <typename Real, int Degree, int Derivative>
struct LegendreBasisFn {
  static constexpr Real Map(Real x) noexcept;
};

template <typename Real>
struct LegendreBasis {
  using Function = Real (*)(Real);
  static constexpr Function f0[5] = {
      LegendreBasisFn<Real, 0, 0>::Map, LegendreBasisFn<Real, 1, 0>::Map,
      LegendreBasisFn<Real, 2, 0>::Map, LegendreBasisFn<Real, 3, 0>::Map,
      LegendreBasisFn<Real, 4, 0>::Map};
  static constexpr Function f1[5] = {
      LegendreBasisFn<Real, 0, 1>::Map, LegendreBasisFn<Real, 1, 1>::Map,
      LegendreBasisFn<Real, 2, 1>::Map, LegendreBasisFn<Real, 3, 1>::Map,
      LegendreBasisFn<Real, 4, 1>::Map};
};

template <typename Real, int Degree, int NodeIndex, int Derivative>
struct GaussLegendreBasisFn {
  static constexpr Real Map(Real x) noexcept;
};

template <typename Real, int Degree>
struct GaussLegendreBasis;

template <typename Real, int Degree, int NodeIndex, int Derivative>
struct GaussLobattoBasisFn {
  static constexpr Real Map(Real x) noexcept;
};

template <typename Real, int Degree>
struct GaussLobattoBasis;

enum { kModeLegendre = 0, kNodeGaussLegendre = 1, kNodeGaussLobatto = 2 };

template <typename Real, int Dimension, int Degree,
          int BasisType = kModeLegendre, char PolynomialType = 'Q',
          char StorageOrder = 'C'>
struct Basis {
  MDE_STATIC_ASSERT((Dimension > 0 || Degree > 0),
                    "dimension and degree must be positive");
  MDE_STATIC_ASSERT((PolynomialType == 'P' || PolynomialType == 'Q'),
                    "avaialable polynomial style are: {'P', 'Q'}");
  MDE_STATIC_ASSERT((BasisType == kModeLegendre ||
                     BasisType == kNodeGaussLegendre ||
                     BasisType == kNodeGaussLobatto),
                    "avaialable basis type are: {kModeLegendre, "
                    "kNodeGaussLegendre, kNodeGaussLobatto}");

  static constexpr int NumDoFs() {
    if constexpr (PolynomialType == 'Q') {
      return Pow<int>{}(Degree + 1, Dimension);
    } else if constexpr (PolynomialType == 'P') {
      return Binomial<int>{}(Degree + Dimension, Dimension);
    }
  }

  static Real Evaluate(int offset, Real *x) {
    int index[Dimension];

    if constexpr (PolynomialType == 'Q') {
      LinfIndexMap<int, Dimension, StorageOrder> index_map(Degree + 1);
      index_map.Backward(offset, index);
    } else if constexpr (PolynomialType == 'P') {
      L1IndexMap<int, Dimension, StorageOrder> index_map(Degree + 1);
      index_map.Backward(offset, index);
    }

    Real result = 1.;
    for (int d = 0; d < Dimension; ++d) {
      if constexpr (BasisType == kModeLegendre) {
        result *= (*LegendreBasis<Real>::f0[index[d]])(x[d]);
      } else if constexpr (BasisType == kNodeGaussLegendre) {
        result *= (*GaussLegendreBasis<Real, Degree>::f0[index[d]])(x[d]);
      } else if constexpr (BasisType == kNodeGaussLobatto) {
        result *= (*GaussLobattoBasis<Real, Degree>::f0[index[d]])(x[d]);
      }
    }
    return result;
  }

  template <int Axis>
  static Real Gradient(int offset, Real *x) {
    int index[Dimension];

    if constexpr (PolynomialType == 'Q') {
      LinfIndexMap<int, Dimension, StorageOrder> index_map(Degree + 1);
      index_map.Backward(offset, index);
    } else if constexpr (PolynomialType == 'P') {
      L1IndexMap<int, Dimension, StorageOrder> index_map(Degree + 1);
      index_map.Backward(offset, index);
    }

    Real result = 1.;
    for (int d = 0; d < Dimension; ++d) {
      if constexpr (BasisType == kModeLegendre) {
        if (d == Axis) {
          result *= (*LegendreBasis<Real>::f1[index[d]])(x[d]);
        } else {
          result *= (*LegendreBasis<Real>::f0[index[d]])(x[d]);
        }
      } else if constexpr (BasisType == kNodeGaussLegendre) {
        if (d == Axis) {
          result *= (*GaussLegendreBasis<Real, Degree>::f1[index[d]])(x[d]);
        } else {
          result *= (*GaussLegendreBasis<Real, Degree>::f0[index[d]])(x[d]);
        }
      } else if constexpr (BasisType == kNodeGaussLobatto) {
        if (d == Axis) {
          result *= (*GaussLobattoBasis<Real, Degree>::f1[index[d]])(x[d]);
        } else {
          result *= (*GaussLobattoBasis<Real, Degree>::f0[index[d]])(x[d]);
        }
      }
    }

    return result;
  }
};

// Legendre
template <typename Real>
struct LegendreBasisFn<Real, 0, 0> {
  static constexpr Real Map(Real x) noexcept { return (1.); }
};

template <typename Real>
struct LegendreBasisFn<Real, 1, 0> {
  static constexpr Real Map(Real x) noexcept { return (x); }
};

template <typename Real>
struct LegendreBasisFn<Real, 2, 0> {
  static constexpr Real Map(Real x) noexcept { return (x * x - 1. / 12.); }
};

template <typename Real>
struct LegendreBasisFn<Real, 3, 0> {
  static constexpr Real Map(Real x) noexcept { return ((x * x - .15) * x); }
};

template <typename Real>
struct LegendreBasisFn<Real, 4, 0> {
  static constexpr Real Map(Real x) noexcept {
    return ((x * x - 3.0 / 14.0) * x * x + 3.0 / 560.0);
  }
};

template <typename Real>
struct LegendreBasisFn<Real, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (0.); }
};

template <typename Real>
struct LegendreBasisFn<Real, 1, 1> {
  static constexpr Real Map(Real x) noexcept { return (1.); }
};

template <typename Real>
struct LegendreBasisFn<Real, 2, 1> {
  static constexpr Real Map(Real x) noexcept { return (2. * x); }
};

template <typename Real>
struct LegendreBasisFn<Real, 3, 1> {
  static constexpr Real Map(Real x) noexcept { return (x * x + 2. * x - .15); }
};

template <typename Real>
struct LegendreBasisFn<Real, 4, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (2. * x * (x * x - 3. / 14.) + 2. * x * x * x);
  }
};

// Gauss-Legendre
template <typename Real>
struct GaussLegendreBasisFn<Real, 0, 0, 0> {
  static constexpr Real Map(Real x) noexcept { return (1.); }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 1, 0, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (-Sqrt<Real>{}(3.) * x + .5);
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 1, 1, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (Sqrt<Real>{}(3.) * x + .5);
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 0, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (x * (10. / 3. * x - Sqrt<Real>{}(15.) / 3.));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 1, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (-20. / 3. * (x * x) + 1);
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 2, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (x * (10. / 3. * x + Sqrt<Real>{}(15.) / 3.));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 0, 0> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (x * (x * (1. / (2. * c) - x / (2. * a * c)) -
                 (b * (1. / c - b / (a * c))) / 2. + b / (2. * c)) -
            b * b / (2. * c));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 1, 0> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (a * a / (2. * c) - x * (x * (1. / (2. * c) - x / (2. * b * c)) +
                                    a * a / (2. * b * c)));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 2, 0> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (a * a / (2. * c) -
            x * (x * ((1. / (a + b) + a / (b * (a + b))) / (2. * (a - b)) -
                      a / (2. * b * c) + x / (2. * b * c)) +
                 a / (2. * c) -
                 (a * (1. / (a + b) + a / (b * (a + b)))) / (2. * (a - b))));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 3, 0> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (x * (x * ((1. / (a + b) + b / (a * (a + b))) / (2. * (a - b)) -
                      b / (2. * a * c) + x / (2. * a * c)) +
                 b / (2. * c) -
                 (b * (1. / (a + b) + b / (a * (a + b)))) / (2. * (a - b))) -
            b * b / (2. * c));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 0, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (0.); }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 1, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (-Sqrt<Real>{}(3.)); }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 1, 1, 1> {
  static constexpr Real Map(Real x) noexcept { return (Sqrt<Real>{}(3.)); }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 0, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (20. / 3. * x - Sqrt<Real>{}(15.) / 3.);
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 1, 1> {
  static constexpr Real Map(Real x) noexcept { return (-40. / 3. * x); }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 2, 2, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (20. / 3. * x + Sqrt<Real>{}(15.) / 3.);
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 0, 1> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (x * (1. / c - (3. * x) / (2. * a * c)) -
            (b * (1. / c - b / (a * c))) / 2. + b / (2. * c));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 1, 1> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (-x * (1. / c - (3. * x) / (2. * b * c)) - a * a / (2. * b * c));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 2, 1> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return ((a * (1. / (a + b) + a / (b * (a + b)))) / (2. * (a - b)) -
            a / (2. * c) -
            x * ((1. / (a + b) + a / (b * (a + b))) / (a - b) - a / (b * c) +
                 (3. * x) / (2. * b * c)));
  }
};

template <typename Real>
struct GaussLegendreBasisFn<Real, 3, 3, 1> {
  static constexpr Real a = 0.430568155797026;
  static constexpr Real b = 0.169990521792428;
  static constexpr Real c = (a + b) * (a - b);
  static constexpr Real Map(Real x) noexcept {
    return (x * ((1. / (a + b) + b / (a * (a + b))) / (a - b) - b / (a * c) +
                 (3. * x) / (2. * a * c)) +
            b / (2. * c) -
            (b * (1. / (a + b) + b / (a * (a + b)))) / (2. * (a - b)));
  }
};

template <typename Real>
struct GaussLegendreBasis<Real, 0> {
  using Function = Real (*)(Real);
  static constexpr Function f0[1] = {GaussLegendreBasisFn<Real, 0, 0, 0>::Map};
  static constexpr Function f1[1] = {GaussLegendreBasisFn<Real, 0, 0, 1>::Map};
};

template <typename Real>
struct GaussLegendreBasis<Real, 1> {
  using Function = Real (*)(Real);
  static constexpr Function f0[2] = {GaussLegendreBasisFn<Real, 1, 0, 0>::Map,
                                     GaussLegendreBasisFn<Real, 1, 1, 0>::Map};
  static constexpr Function f1[2] = {GaussLegendreBasisFn<Real, 1, 0, 1>::Map,
                                     GaussLegendreBasisFn<Real, 1, 1, 1>::Map};
};

template <typename Real>
struct GaussLegendreBasis<Real, 2> {
  using Function = Real (*)(Real);
  static constexpr Function f0[3] = {GaussLegendreBasisFn<Real, 2, 0, 0>::Map,
                                     GaussLegendreBasisFn<Real, 2, 1, 0>::Map,
                                     GaussLegendreBasisFn<Real, 2, 2, 0>::Map};
  static constexpr Function f1[3] = {GaussLegendreBasisFn<Real, 2, 0, 1>::Map,
                                     GaussLegendreBasisFn<Real, 2, 1, 1>::Map,
                                     GaussLegendreBasisFn<Real, 2, 2, 1>::Map};
};

template <typename Real>
struct GaussLegendreBasis<Real, 3> {
  using Function = Real (*)(Real);
  static constexpr Function f0[4] = {GaussLegendreBasisFn<Real, 3, 0, 0>::Map,
                                     GaussLegendreBasisFn<Real, 3, 1, 0>::Map,
                                     GaussLegendreBasisFn<Real, 3, 2, 0>::Map,
                                     GaussLegendreBasisFn<Real, 3, 3, 0>::Map};
  static constexpr Function f1[4] = {GaussLegendreBasisFn<Real, 3, 0, 1>::Map,
                                     GaussLegendreBasisFn<Real, 3, 1, 1>::Map,
                                     GaussLegendreBasisFn<Real, 3, 2, 1>::Map,
                                     GaussLegendreBasisFn<Real, 3, 3, 1>::Map};
};

// Gauss-Lobatto
template <typename Real>
struct GaussLobattoBasisFn<Real, 0, 0, 0> {
  static constexpr Real Map(Real x) noexcept { return (1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 1, 0, 0> {
  static constexpr Real Map(Real x) noexcept { return (-x + .5); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 1, 1, 0> {
  static constexpr Real Map(Real x) noexcept { return (x + .5); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 0, 0> {
  static constexpr Real Map(Real x) noexcept { return (2 * x * (x - .5)); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 1, 0> {
  static constexpr Real Map(Real x) noexcept { return (-4 * x * x + 1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 2, 0> {
  static constexpr Real Map(Real x) noexcept { return (2 * x * (x + .5)); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 0, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (-x * (x * (5. * x - 2.5) - .25) - .125);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 1, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (-x * ((5. * Sqrt<Real>{}(5.)) / 4. -
                  x * (5. * Sqrt<Real>{}(5.) * x - 2.5)) +
            .625);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 2, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (x * ((5. * Sqrt<Real>{}(5.)) / 4. -
                 x * (5. * Sqrt<Real>{}(5.) * x + 2.5)) +
            .625);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 3, 0> {
  static constexpr Real Map(Real x) noexcept {
    return (x * (x * (5. * x + 2.5) - .25) - .125);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 0, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (0.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 1, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (-1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 1, 1, 1> {
  static constexpr Real Map(Real x) noexcept { return (1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 0, 1> {
  static constexpr Real Map(Real x) noexcept { return (4. * x - 1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 1, 1> {
  static constexpr Real Map(Real x) noexcept { return (-8. * x); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 2, 2, 1> {
  static constexpr Real Map(Real x) noexcept { return (4. * x + 1.); }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 0, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (-x * (15. * x - 5.) + .25);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 1, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (x * (15. * Sqrt<Real>{}(5.) * x - 5.) -
            (5. * Sqrt<Real>{}(5.)) / 4.);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 2, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (-x * (15. * Sqrt<Real>{}(5.) * x + 5.) +
            (5. * Sqrt<Real>{}(5.)) / 4.);
  }
};

template <typename Real>
struct GaussLobattoBasisFn<Real, 3, 3, 1> {
  static constexpr Real Map(Real x) noexcept {
    return (x * (15. * x + 5.) - .25);
  }
};

template <typename Real>
struct GaussLobattoBasis<Real, 0> {
  using Function = Real (*)(Real);
  static constexpr Function f0[1] = {GaussLobattoBasisFn<Real, 0, 0, 0>::Map};
  static constexpr Function f1[1] = {GaussLobattoBasisFn<Real, 0, 0, 1>::Map};
};

template <typename Real>
struct GaussLobattoBasis<Real, 1> {
  using Function = Real (*)(Real);
  static constexpr Function f0[2] = {GaussLobattoBasisFn<Real, 1, 0, 0>::Map,
                                     GaussLobattoBasisFn<Real, 1, 1, 0>::Map};
  static constexpr Function f1[2] = {GaussLobattoBasisFn<Real, 1, 0, 1>::Map,
                                     GaussLobattoBasisFn<Real, 1, 1, 1>::Map};
};

template <typename Real>
struct GaussLobattoBasis<Real, 2> {
  using Function = Real (*)(Real);
  static constexpr Function f0[3] = {GaussLobattoBasisFn<Real, 2, 0, 0>::Map,
                                     GaussLobattoBasisFn<Real, 2, 1, 0>::Map,
                                     GaussLobattoBasisFn<Real, 2, 2, 0>::Map};
  static constexpr Function f1[3] = {GaussLobattoBasisFn<Real, 2, 0, 1>::Map,
                                     GaussLobattoBasisFn<Real, 2, 1, 1>::Map,
                                     GaussLobattoBasisFn<Real, 2, 2, 1>::Map};
};

template <typename Real>
struct GaussLobattoBasis<Real, 3> {
  using Function = Real (*)(Real);
  static constexpr Function f0[4] = {GaussLobattoBasisFn<Real, 3, 0, 0>::Map,
                                     GaussLobattoBasisFn<Real, 3, 1, 0>::Map,
                                     GaussLobattoBasisFn<Real, 3, 2, 0>::Map,
                                     GaussLobattoBasisFn<Real, 3, 3, 0>::Map};
  static constexpr Function f1[4] = {GaussLobattoBasisFn<Real, 3, 0, 1>::Map,
                                     GaussLobattoBasisFn<Real, 3, 1, 1>::Map,
                                     GaussLobattoBasisFn<Real, 3, 2, 1>::Map,
                                     GaussLobattoBasisFn<Real, 3, 3, 1>::Map};
};

}  // namespace mde

#endif  // FEM_BASIS_H_
