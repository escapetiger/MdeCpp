/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Liang Pan
 * @Date:   2024-09-26
 * @Last Modified by: Liang Pan
 * @Last Modified time: 2024-09-26
 */

#ifndef MDE_FEM_NODALBASIS_H_
#define MDE_FEM_NODALBASIS_H_

#include <array>
#include <cstring>
#include <vector>
#include <map>

#include "../utils/error.h"
#include "../utils/index_map.h"
#include "../utils/macros.h"
#include "../utils/mathext.h"
#include "../utils/meta.h"
#include "../integrate/quadrature.h"

namespace mde {

namespace fem {

enum class NodalBasisType : int {
  kGaussLegendreNodalBasis = 1,
  kGaussLobattoNodalBasis = 2,
  kGaussChebyshevNodalBasis = 3,
};

namespace internal {

template <std::floating_point _T, int _Index, int _Degree, int _Derivative>
struct gauss_legendre_nodal {
  _T map(_T x) MDE_NOEXCEPT;
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_legendre_nodal<_T, _Index, _Degree, 0> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussLegendre);
    _T result = 1.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      result *= (x - xi) / (x_1d(_Index, 0) - xi);
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_legendre_nodal<_T, _Index, _Degree, 1> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussLegendre);
    _T result = 0.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      _T temp = 1. / (x_1d(_Index, 0) - xi);
      for (int j = 0; j <= _Degree && j != i && j != _Index; j++) {
        const _T& xj = x_1d(j, 0);
        temp *= (x - xj) / (x_1d(_Index, 0) - xj);
      }
      result += temp;
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree, int _Derivative>
struct gauss_lobatto_nodal {
  _T map(_T x) MDE_NOEXCEPT;
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_lobatto_nodal<_T, _Index, _Degree, 0> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussLobatto);
    _T result = 1.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      result *= (x - xi) / (x_1d(_Index, 0) - xi);
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_lobatto_nodal<_T, _Index, _Degree, 1> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussLobatto);
    _T result = 0.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      _T temp = 1. / (x_1d(_Index, 0) - xi);
      for (int j = 0; j <= _Degree && j != i && j != _Index; j++) {
        const _T& xj = x_1d(j, 0);
        temp *= (x - xj) / (x_1d(_Index, 0) - xj);
      }
      result += temp;
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree, int _Derivative>
struct gauss_chebyshev_nodal {
  _T map(_T x) MDE_NOEXCEPT;
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_chebyshev_nodal<_T, _Index, _Degree, 0> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussChebyshev);
    _T result = 1.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      result *= (x - xi) / (x_1d(_Index, 0) - xi);
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree>
struct gauss_chebyshev_nodal<_T, _Index, _Degree, 1> {
  static _T map(_T x) MDE_NOEXCEPT {
    using mde::integrate::QuadratureRule;
    using mde::integrate::QuadratureType;
    QuadratureRule<double, 1> x_1d(_Degree + 1, QuadratureType::kGaussChebyshev);
    _T result = 0.;
    for (int i = 0; i <= _Degree && i != _Index; i++) {
      const _T& xi = x_1d(i, 0);
      _T temp = 1. / (x_1d(_Index, 0) - xi);
      for (int j = 0; j <= _Degree && j != i && j != _Index; j++) {
        const _T& xj = x_1d(j, 0);
        temp *= (x - xj) / (x_1d(_Index, 0) - xj);
      }
      result += temp;
    }
    return result;
  };
};

template <std::floating_point _T, int _Index, int _Degree, int _Derivative>
using gauss_nodal_fptr = _T (*)(_T);

template <std::floating_point _T, int _Index, int _Degree, int _Derivative>
static std::map<NodalBasisType, gauss_nodal_fptr<_T, _Index, _Degree, _Derivative>>
    nodal_map = {
    {NodalBasisType::kGaussLegendreNodalBasis,
                    gauss_legendre_nodal<_T, _Index, _Degree, _Derivative>::map},
    {NodalBasisType::kGaussLobattoNodalBasis,
                    gauss_legendre_nodal<_T, _Index, _Degree, _Derivative>::map},
    {NodalBasisType::kGaussChebyshevNodalBasis,
                    gauss_legendre_nodal<_T, _Index, _Degree, _Derivative>::map},
};

}  // namespace internal

template <std::floating_point _T, int _Dimension, NodalBasisType _Type,
          char _Style = 'C'>
struct NodalBasis {
  _T Evaluate(int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::nodal_map;
    std::array<int, _Dimension> index;
    Function function[degree + 1];
    for (int i = 0; i <= degree; i++) {
      auto nodalbasis = nodal_map<_T, i, degree, 0>.find(_Type);
      MDE_THROW(nodalbasis == mde::integrate::internal::gauss_nodal_basis_map<_T>.end(),
              std::runtime_error("invalid gauss nodal basis type"));
      function[i] = nodalbasis->second;
    }

    LinfIndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) result *= (*function[index[d]])(x[d]);
    return result;
  }

  _T EvaluateFirstDerivative(int dim, int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::nodal_map;
    std::array<int, _Dimension> index;
    Function function[degree + 1];
    for (int i = 0; i <= degree; i++) {
      auto nodalbasis = nodal_map<_T, i, degree, 0>.find(_Type);
      MDE_THROW(nodalbasis == mde::integrate::internal::gauss_nodal_basis_map<_T>.end(),
              std::runtime_error("invalid gauss nodal basis type"));
      function[i] = nodalbasis->second;
    }

    Function derivative[degree + 1];
    for (int i = 0; i <= degree; i++) {
      auto nodalbasis = nodal_map<_T, i, degree, 1>.find(_Type);
      MDE_THROW(nodalbasis == mde::integrate::internal::gauss_nodal_basis_map<_T>.end(),
              std::runtime_error("invalid gauss nodal basis type"));
      derivative[i] = nodalbasis->second;
    }
    L1IndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) {
      Function fp = (d == dim) ? derivative[index[d]] : function[index[d]];
      result *= (*fp)(x[d]);
    }
    return result;
  }
};

}  // namespace fem

}  // namespace mde

#endif  // MDE_FEM_NODALBASIS_H_
