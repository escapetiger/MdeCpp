/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Liang Pan
 * @Date:   2024-10-06
 * @Last Modified by: Liang Pan
 * @Last Modified time: 2024-10-06
 */

#ifndef MDE_FEM_NODAL_BASIS_H_
#define MDE_FEM_NODAL_BASIS_H_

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

// _Index from 0 to _Degree
template <std::floating_point _T, int _Derivative>
struct gauss_nodal_basis {
  _T map(int index, std::vector<_T> x_1d, _T x) MDE_NOEXCEPT;
};

template <std::floating_point _T>
struct gauss_nodal_basis<_T, 0> {
  static _T map(int index, std::vector<_T> x_1d, _T x) MDE_NOEXCEPT {
    const _T& xi = x_1d[index];
    return std::accumulate(x_1d.begin(), x_1d.end(), _T(1.),
                          [x, xi](const _T& result, const _T& xj) {
                            return xj != xi ?
                            result * (x - xj) / (xi - xj) : result; });
  };
};

template <std::floating_point _T>
struct gauss_nodal_basis<_T, 1> {
  static _T map(int index, std::vector<_T> x_1d, _T x) MDE_NOEXCEPT {
    const _T& xi = x_1d[index];
    _T result = 0.;
    for (const _T& xj : x_1d) {
      if (xj != x_1d[index]) {
        result += std::accumulate(x_1d.begin(), x_1d.end(), _T(1.),
                                  [x, xi, xj](const _T& temp, const _T& xk) {
                                    return xk != xj && xk != xi ?
                                    temp * (x - xk) / (xi - xk) :
                                    temp; }) / (xi - xj);
      }
    }
    return result;
  };
};

template <std::floating_point _T>
using gauss_nodal_basis_fptr = void (*)(int, std::vector<_T> *, std::vector<_T> *);

template <std::floating_point _T>
static std::map<NodalBasisType, gauss_nodal_basis_fptr<_T>> gauss_nodal_basis_map = {
    {NodalBasisType::kGaussLegendreNodalBasis, mde::integrate::internal::gauss_legendre},
    {NodalBasisType::kGaussLobattoNodalBasis, mde::integrate::internal::gauss_lobatto},
    {NodalBasisType::kGaussChebyshevNodalBasis, mde::integrate::internal::gauss_chebyshev},
};

}  // namespace internal

template <std::floating_point _T, int _Dimension, NodalBasisType _Type,
          char _Style = 'C'>
struct NodalBasis {
  _T Evaluate(int degree, int offset, _T *x) {
    std::vector<_T> x_1d, w_1d;
    using Function = _T (*)(int, std::vector<_T>, _T);
    using mde::fem::internal::gauss_nodal_basis;
    std::array<int, _Dimension> index;
    auto nodalbasis = internal::gauss_nodal_basis_map<_T>.find(_Type);
    MDE_THROW(nodalbasis == internal::gauss_nodal_basis_map<_T>.end(),
              std::runtime_error("invalid gauss nodal basis type"));
    (*(nodalbasis->second))(degree + 1, &x_1d, &w_1d);

    Function function = &gauss_nodal_basis<_T, 0>::map;
    LinfIndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) result *= (*function)(index[d], x_1d, x[d]);
    return result;
  }

  _T EvaluateFirstDerivative(int dim, int degree, int offset, _T *x) {
    std::vector<_T> x_1d, w_1d;
    using Function = _T (*)(int, std::vector<_T>, _T);
    using mde::fem::internal::gauss_nodal_basis;
    std::array<int, _Dimension> index;
    auto nodalbasis = internal::gauss_nodal_basis_map<_T>.find(_Type);
    MDE_THROW(nodalbasis == internal::gauss_nodal_basis_map<_T>.end(),
              std::runtime_error("invalid gauss nodal basis type"));
    (*(nodalbasis->second))(degree + 1, &x_1d, &w_1d);

    Function function = &gauss_nodal_basis<_T, 0>::map;
    Function derivative = &gauss_nodal_basis<_T, 1>::map;
    LinfIndexMap<int, _Style> index_map(degree + 1);
    index_map.Backward(_Dimension, offset, index.data());
    _T result = 1.;
    for (int d = 0; d < _Dimension; ++d) {
      Function fp = (d == dim) ? derivative : function;
      result *= (*fp)(index[d], x_1d, x[d]);
    }
    return result;
  }
};

}  // namespace fem

}  // namespace mde


#endif  // MDE_FEM_NODAL_BASIS_H_
