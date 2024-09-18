/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-09-14
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-09-14
 */

#ifndef MDE_FEM_BASIS_H_
#define MDE_FEM_BASIS_H_

#include <array>
#include <cstring>

#include "../utils/error.h"
#include "../utils/index_map.h"
#include "../utils/macros.h"
#include "../utils/mathext.h"
#include "../utils/meta.h"

namespace mde {

namespace fem {

namespace internal {

template <std::floating_point _T, int _Degree, int _Derivative>
struct legendre {
  constexpr _T map(_T x) MDE_NOEXCEPT;
};

template <std::floating_point _T> struct legendre<_T, 0, 0> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (1.); }
};

template <std::floating_point _T> struct legendre<_T, 1, 0> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (x); }
};

template <std::floating_point _T> struct legendre<_T, 2, 0> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (x * x - 1. / 12.); }
};

template <std::floating_point _T> struct legendre<_T, 3, 0> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return ((x * x - .15) * x); }
};

template <std::floating_point _T> struct legendre<_T, 4, 0> {
  static constexpr _T map(_T x) MDE_NOEXCEPT {
    return ((x * x - 3.0 / 14.0) * x * x + 3.0 / 560.0);
  }
};

template <std::floating_point _T> struct legendre<_T, 0, 1> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (0.); }
};

template <std::floating_point _T> struct legendre<_T, 1, 1> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (1.); }
};

template <std::floating_point _T> struct legendre<_T, 2, 1> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (2. * x); }
};

template <std::floating_point _T> struct legendre<_T, 3, 1> {
  static constexpr _T map(_T x) MDE_NOEXCEPT { return (x * x + 2. * x - .15); }
};

template <std::floating_point _T> struct legendre<_T, 4, 1> {
  static constexpr _T map(_T x) MDE_NOEXCEPT {
    return (2. * x * (x * x - 3. / 14.) + 2. * x * x * x);
  }
};

}  // namespace internal

enum BasisType { Pk, Qk };

template <std::floating_point _T, int _Dimension, BasisType _Type,
          char _Style = 'C'>
struct OrthogonalBasis;

template <std::floating_point _T, int _Dimension, char _Style>
struct OrthogonalBasis<_T, _Dimension, Qk, _Style> {
  _T Evaluate(int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::legendre;
    std::array<int, _Dimension> index;
    Function function[5] = {
        &legendre<_T, 0, 0>::map, &legendre<_T, 1, 0>::map,
        &legendre<_T, 2, 0>::map, &legendre<_T, 3, 0>::map,
        &legendre<_T, 4, 0>::map,
    };

    LinfIndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) result *= (*function[index[d]])(x[d]);
    return result;
  }

  _T EvaluateFirstDerivative(int dim, int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::legendre;
    std::array<int, _Dimension> index;
    Function function[5] = {
        &legendre<_T, 0, 0>::map, &legendre<_T, 1, 0>::map,
        &legendre<_T, 2, 0>::map, &legendre<_T, 3, 0>::map,
        &legendre<_T, 4, 0>::map,
    };
    Function derivative[5] = {
        &legendre<_T, 0, 1>::map, &legendre<_T, 1, 1>::map,
        &legendre<_T, 2, 1>::map, &legendre<_T, 3, 1>::map,
        &legendre<_T, 4, 1>::map,
    };
    LinfIndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) {
      Function fp = (d == dim) ? derivative[index[d]] : function[index[d]];
      result *= (*fp)(x[d]);
    }
    return result;
  }
};

template <std::floating_point _T, int _Dimension, char _Style>
struct OrthogonalBasis<_T, _Dimension, Pk, _Style> {
  _T Evaluate(int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::legendre;
    std::array<int, _Dimension> index;
    Function function[5] = {
        &legendre<_T, 0, 0>::map, &legendre<_T, 1, 0>::map,
        &legendre<_T, 2, 0>::map, &legendre<_T, 3, 0>::map,
        &legendre<_T, 4, 0>::map,
    };
    L1IndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) result *= (*function[index[d]])(x[d]);
    return result;
  }

  _T EvaluateFirstDerivative(int dim, int degree, int offset, _T *x) {
    using Function = _T (*)(_T);
    using mde::fem::internal::legendre;
    std::array<int, _Dimension> index;
    Function function[5] = {
        &legendre<_T, 0, 0>::map, &legendre<_T, 1, 0>::map,
        &legendre<_T, 2, 0>::map, &legendre<_T, 3, 0>::map,
        &legendre<_T, 4, 0>::map,
    };
    Function derivative[5] = {
        &legendre<_T, 0, 1>::map, &legendre<_T, 1, 1>::map,
        &legendre<_T, 2, 1>::map, &legendre<_T, 3, 1>::map,
        &legendre<_T, 4, 1>::map,
    };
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

#endif  // MDE_FEM_BASIS_H_
