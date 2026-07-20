// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: odeint/exponential.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ODEINT_EXPONENTIAL_H_
#define MDECPP_ODEINT_EXPONENTIAL_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "algebra/blas.h"
#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"

namespace mdecpp {

namespace odeint_detail {

template <FloatingPoint T>
DMatrix<T> IdentityMatrix(int n) {
  MDECPP_VERIFY(n > 0, "Matrix size must be positive");
  DMatrix<T> result(n, n);
  result = T(0);
  T* data = result.HostReadWrite();
  const auto& map = result.GetMap();
  for (int i = 0; i < n; ++i) data[map(i, i)] = T(1);
  return result;
}

template <FloatingPoint T>
DMatrix<T> MatrixMultiply(const DMatrix<T>& lhs, const DMatrix<T>& rhs) {
  MDECPP_VERIFY(lhs.GetExtent(1) == rhs.GetExtent(0),
                "Matrix multiplication dimension mismatch");
  DMatrix<T> result(lhs.GetExtent(0), rhs.GetExtent(1));
  MatMul(lhs, rhs, result);
  return result;
}

template <FloatingPoint T>
DMatrix<T> MatrixScale(const DMatrix<T>& matrix, T scale) {
  DMatrix<T> result(matrix.GetShape());
  result = matrix;
  result *= scale;
  return result;
}

template <FloatingPoint T>
void AddScaledInPlace(DMatrix<T>& target, const DMatrix<T>& source, T scale) {
  MDECPP_VERIFY(target.GetExtent(0) == source.GetExtent(0) &&
                    target.GetExtent(1) == source.GetExtent(1),
                "Matrix shape mismatch");
  T* out = target.HostReadWrite();
  const T* src = source.HostRead();
  for (int i = 0; i < target.GetSize(); ++i) out[i] += scale * src[i];
}

template <FloatingPoint T>
DMatrix<T> MatrixAdd(const DMatrix<T>& lhs, const DMatrix<T>& rhs,
                     T rhs_scale = T(1)) {
  DMatrix<T> result(lhs.GetShape());
  result = lhs;
  AddScaledInPlace(result, rhs, rhs_scale);
  return result;
}

template <FloatingPoint T>
T MatrixOneNorm(const DMatrix<T>& matrix) {
  MDECPP_VERIFY(matrix.GetRank() == 2, "Matrix norm requires a matrix");
  const T* data = matrix.HostRead();
  const auto& map = matrix.GetMap();
  T result = T(0);
  for (int j = 0; j < matrix.GetExtent(1); ++j) {
    T column_sum = T(0);
    for (int i = 0; i < matrix.GetExtent(0); ++i) {
      column_sum += std::abs(data[map(i, j)]);
    }
    result = std::max(result, column_sum);
  }
  return result;
}

template <FloatingPoint T>
DMatrix<T> SolveMatrix(const DMatrix<T>& lhs, const DMatrix<T>& rhs) {
  MDECPP_VERIFY(lhs.GetExtent(0) == lhs.GetExtent(1),
                "Matrix solve requires a square left-hand side");
  MDECPP_VERIFY(lhs.GetExtent(0) == rhs.GetExtent(0),
                "Matrix solve dimension mismatch");

  DMatrix<T> result(rhs.GetShape());
  T* out = result.HostWrite();
  const auto& out_map = result.GetMap();
  const T* rhs_data = rhs.HostRead();
  const auto& rhs_map = rhs.GetMap();

  LinearSolver<T> solver;
  solver.SetOperator(lhs);
  for (int col = 0; col < rhs.GetExtent(1); ++col) {
    DVector<T> b(rhs.GetExtent(0));
    T* b_data = b.HostWrite();
    for (int i = 0; i < rhs.GetExtent(0); ++i) {
      b_data[i] = rhs_data[rhs_map(i, col)];
    }
    DVector<T> x(rhs.GetExtent(0));
    solver.LinearSolve(b, x);
    const T* x_data = x.HostRead();
    for (int i = 0; i < rhs.GetExtent(0); ++i) {
      out[out_map(i, col)] = x_data[i];
    }
  }
  return result;
}

template <FloatingPoint T>
T InverseFactorial(int n) {
  MDECPP_VERIFY(n >= 0, "Factorial index must be nonnegative");
  T result = T(1);
  for (int i = 2; i <= n; ++i) result /= T(i);
  return result;
}

template <FloatingPoint T>
bool IsEffectivelySingular(const DMatrix<T>& matrix) {
  const T scale = std::max(T(1), MatrixOneNorm(matrix));
  const T tol = T(128) * std::numeric_limits<T>::epsilon() * scale;
  return std::abs(Determinant(matrix, tol)) <= tol;
}

template <FloatingPoint T>
void StoreTerm(DTensor<T, 3>& sequence, int term, const DMatrix<T>& matrix) {
  T* out = sequence.HostReadWrite();
  const auto& out_map = sequence.GetMap();
  const T* src = matrix.HostRead();
  const auto& src_map = matrix.GetMap();
  for (int i = 0; i < matrix.GetExtent(0); ++i) {
    for (int j = 0; j < matrix.GetExtent(1); ++j) {
      out[out_map(i, j, term)] = src[src_map(i, j)];
    }
  }
}

template <FloatingPoint T>
DMatrix<T> ComputePhiBySeries(const DMatrix<T>& z, int k) {
  const int n = z.GetExtent(0);
  const T tol = T(128) * std::numeric_limits<T>::epsilon();
  constexpr int kMaxTerms = 200;

  DMatrix<T> phi(n, n);
  phi = T(0);
  DMatrix<T> power = IdentityMatrix<T>(n);
  T coefficient = InverseFactorial<T>(k);

  for (int j = 0; j < kMaxTerms; ++j) {
    DMatrix<T> term = MatrixScale(power, coefficient);
    AddScaledInPlace(phi, term, T(1));
    const T term_norm = term.Norm();
    const T phi_norm = std::max(T(1), phi.Norm());
    if (j > 6 && term_norm <= tol * phi_norm) break;
    power = MatrixMultiply(power, z);
    coefficient /= T(k + j + 1);
  }
  return phi;
}

}  // namespace odeint_detail

template <FloatingPoint T>
DMatrix<T> MatrixExp(const DMatrix<T>& matrix) {
  MDECPP_VERIFY(matrix.GetRank() == 2 &&
                    matrix.GetExtent(0) == matrix.GetExtent(1),
                "MatrixExp requires a square matrix");
  const int n = matrix.GetExtent(0);
  if (odeint_detail::MatrixOneNorm(matrix) == T(0)) {
    return odeint_detail::IdentityMatrix<T>(n);
  }

  constexpr T theta13 = T(5.371920351148152);
  const T norm = odeint_detail::MatrixOneNorm(matrix);
  const int scaling =
      norm <= theta13 ? 0 : static_cast<int>(std::ceil(std::log2(norm / theta13)));

  DMatrix<T> a = odeint_detail::MatrixScale(matrix, std::ldexp(T(1), -scaling));
  DMatrix<T> identity = odeint_detail::IdentityMatrix<T>(n);
  DMatrix<T> a2 = odeint_detail::MatrixMultiply(a, a);
  DMatrix<T> a4 = odeint_detail::MatrixMultiply(a2, a2);
  DMatrix<T> a6 = odeint_detail::MatrixMultiply(a4, a2);

  constexpr T b[] = {
      T(64764752532480000.0), T(32382376266240000.0),
      T(7771770303897600.0),  T(1187353796428800.0),
      T(129060195264000.0),   T(10559470521600.0),
      T(670442572800.0),      T(33522128640.0),
      T(1323241920.0),        T(40840800.0),
      T(960960.0),            T(16380.0),
      T(182.0),               T(1.0)};

  DMatrix<T> inner_u = odeint_detail::MatrixScale(a6, b[13]);
  odeint_detail::AddScaledInPlace(inner_u, a4, b[11]);
  odeint_detail::AddScaledInPlace(inner_u, a2, b[9]);
  DMatrix<T> u = odeint_detail::MatrixMultiply(a6, inner_u);
  odeint_detail::AddScaledInPlace(u, a6, b[7]);
  odeint_detail::AddScaledInPlace(u, a4, b[5]);
  odeint_detail::AddScaledInPlace(u, a2, b[3]);
  odeint_detail::AddScaledInPlace(u, identity, b[1]);
  u = odeint_detail::MatrixMultiply(a, u);

  DMatrix<T> inner_v = odeint_detail::MatrixScale(a6, b[12]);
  odeint_detail::AddScaledInPlace(inner_v, a4, b[10]);
  odeint_detail::AddScaledInPlace(inner_v, a2, b[8]);
  DMatrix<T> v = odeint_detail::MatrixMultiply(a6, inner_v);
  odeint_detail::AddScaledInPlace(v, a6, b[6]);
  odeint_detail::AddScaledInPlace(v, a4, b[4]);
  odeint_detail::AddScaledInPlace(v, a2, b[2]);
  odeint_detail::AddScaledInPlace(v, identity, b[0]);

  DMatrix<T> numerator = odeint_detail::MatrixAdd(v, u);
  DMatrix<T> denominator = odeint_detail::MatrixAdd(v, u, T(-1));
  DMatrix<T> result = odeint_detail::SolveMatrix(denominator, numerator);
  for (int i = 0; i < scaling; ++i) {
    result = odeint_detail::MatrixMultiply(result, result);
  }
  return result;
}

template <FloatingPoint T>
DTensor<T, 3> ExpSeq(const DMatrix<T>& z, int n) {
  MDECPP_VERIFY(n >= 0, "ExpSeq order must be nonnegative");
  MDECPP_VERIFY(z.GetRank() == 2 && z.GetExtent(0) == z.GetExtent(1),
                "ExpSeq requires a square matrix");

  const int size = z.GetExtent(0);
  DTensor<T, 3> sequence(size, size, n + 1);
  sequence = T(0);

  DMatrix<T> phi = MatrixExp(z);
  odeint_detail::StoreTerm(sequence, 0, phi);
  if (n == 0) return sequence;

  const bool use_series =
      z.Norm() < T(1e-2) || odeint_detail::IsEffectivelySingular(z);
  if (use_series) {
    for (int k = 1; k <= n; ++k) {
      odeint_detail::StoreTerm(
          sequence, k, odeint_detail::ComputePhiBySeries(z, k));
    }
    return sequence;
  }

  DMatrix<T> identity = odeint_detail::IdentityMatrix<T>(size);
  DMatrix<T> current = phi;
  for (int k = 1; k <= n; ++k) {
    DMatrix<T> numerator = current;
    odeint_detail::AddScaledInPlace(
        numerator, identity, -odeint_detail::InverseFactorial<T>(k - 1));
    current = odeint_detail::SolveMatrix(z, numerator);
    odeint_detail::StoreTerm(sequence, k, current);
  }
  return sequence;
}

template <FloatingPoint T>
DMatrix<T> ExpSeqTerm(const DTensor<T, 3>& sequence, int term) {
  MDECPP_VERIFY(term >= 0 && term < sequence.GetExtent(2),
                "ExpSeq term index out of range");
  DMatrix<T> result(sequence.GetExtent(0), sequence.GetExtent(1));
  T* out = result.HostWrite();
  const auto& out_map = result.GetMap();
  const T* src = sequence.HostRead();
  const auto& src_map = sequence.GetMap();
  for (int i = 0; i < result.GetExtent(0); ++i) {
    for (int j = 0; j < result.GetExtent(1); ++j) {
      out[out_map(i, j)] = src[src_map(i, j, term)];
    }
  }
  return result;
}

}  // namespace mdecpp

#endif  // MDECPP_ODEINT_EXPONENTIAL_H_
