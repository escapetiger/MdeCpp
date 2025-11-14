// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/lup.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_LUP_H_
#define MDECPP_LUP_H_

/// @file lup.h
/// @brief LUP decomposition and linear system solver
///
/// This module provides LU decomposition with partial pivoting (LUP)
/// for solving linear systems and matrix factorization. It supports:
/// - LUP decomposition: P*A = L*U
/// - Linear system solving using forward/backward substitution
/// - In-place and out-of-place decomposition
/// - MArray-based interface for type safety and memory management
///
/// @par Mathematical Background:
/// The LUP decomposition factors a matrix A as P*A = L*U where:
/// - P is a permutation matrix (stored as a permutation vector)
/// - L is lower triangular with unit diagonal
/// - U is upper triangular
///
/// @par Example - Solve Ax = b:
/// @code
/// MatrixXr A(N, N);  // Input matrix
/// MatrixXr L(N, N);  // Lower triangular
/// MatrixXr U(N, N);  // Upper triangular
/// VectorXi P(N);     // Permutation vector
/// VectorXr b(N);     // Right-hand side
/// VectorXr x(N);     // Solution
///
/// mdecpp::LUP(A, L, U, P);         // Decompose
/// mdecpp::LUPSolve(L, U, P, b, x); // Solve for x
/// @endcode
///
/// @par Example - In-place decomposition:
/// @code
/// MatrixXr A(N, N);  // Input matrix
/// VectorXi P(N);     // Permutation vector
/// VectorXr b(N);     // Right-hand side
/// VectorXr x(N);     // Solution
///
/// if (mdecpp::LUP(A, P)) {
///   // A now contains both L and U
///   mdecpp::LUPSolve(A, P, b, x);
/// }
/// @endcode

#include <cmath>
#include <utility>
#include "generic/error.h"
#include "generic/marray.h"

namespace mdecpp {

/// @brief LUP Decomposition with partial pivoting
///
/// Performs LU decomposition with partial pivoting on matrix A:
/// P*A = L*U, where:
///   - P is a permutation matrix (represented by permutation vector)
///   - L is a lower triangular matrix with unit diagonal
///   - U is an upper triangular matrix
///
/// @tparam Matrix Matrix type (must be MArray with 2D shape)
/// @tparam Vector Vector type (must be MArray with 1D shape, integer element
/// type)
/// @param[in,out] A Input matrix (N x N), will be modified in-place
/// @param[out] L Output lower triangular matrix (N x N)
/// @param[out] U Output upper triangular matrix (N x N)
/// @param[out] P Output permutation vector (length N)
///
/// @note Matrix A is destroyed during decomposition
/// @note L has unit diagonal (L[i][i] = 1)
/// @note P[i] stores the index of the row that was swapped with row i
/// @throws MDECPP_ABORT if matrix is singular
///
/// @par Example:
/// @code
/// MatrixXr A(N, N);  // Input matrix
/// MatrixXr L(N, N);  // Lower triangular
/// MatrixXr U(N, N);  // Upper triangular
/// VectorXi P(N);     // Permutation vector
/// mdecpp::LUP(A, L, U, P);
/// @endcode
template <
    typename Matrix, typename Vector,
    typename Enabled = std::enable_if_t<kIsMatrix<Matrix> && kIsVector<Vector>>>
void LUP(Matrix& A, Matrix& L, Matrix& U, Vector& P);

/// @brief Solve linear system using LUP decomposition
///
/// Solves the linear system A*X = b using precomputed LUP decomposition.
/// The solution is computed using forward and backward substitution:
///   1. Forward substitution: L*y = P*b  (solve for y)
///   2. Backward substitution: U*X = y   (solve for X)
///
/// @tparam Matrix Matrix type (must be MArray with 2D shape)
/// @tparam Vector Vector type for unknowns (must be MArray with 1D shape)
/// @tparam Pivot Vector type for permutation (must be MArray with 1D shape,
/// integer)
/// @param[in] L Lower triangular matrix from LUP decomposition (N x N)
/// @param[in] U Upper triangular matrix from LUP decomposition (N x N)
/// @param[in] P Permutation vector from LUP decomposition (length N)
/// @param[in] b Right-hand side vector (length N)
/// @param[out] X Output solution vector (length N)
///
/// @par Example:
/// @code
/// MatrixXr L(N, N);  // From LUP decomposition
/// MatrixXr U(N, N);  // From LUP decomposition
/// VectorXi P(N);     // From LUP decomposition
/// VectorXr b(N);     // Right-hand side
/// VectorXr X(N);     // Solution
/// mdecpp::LUPSolve(L, U, P, b, X);
/// @endcode
template <typename Matrix, typename Vector, typename Pivot,
          typename Enabled = std::enable_if_t<
              kIsMatrix<Matrix> && kIsVector<Vector> && kIsVector<Pivot>>>
void LUPSolve(const Matrix& L, const Matrix& U, const Pivot& P, const Vector& b,
              Vector& X);

/// @brief In-place LUP decomposition
///
/// Performs LUP decomposition storing L and U in matrix A to save memory.
/// After decomposition:
///   - A(i, j) for i > j contains L[i][j]
///   - A(i, j) for i <= j contains U[i][j]
///   - L[i][i] = 1 (implicitly, not stored)
///
/// @tparam Matrix Matrix type (must be MArray with 2D shape)
/// @tparam Vector Vector type (must be MArray with 1D shape, integer element
/// type)
/// @param[in,out] A Input/Output matrix (N x N), will contain L and U
/// @param[out] P Output permutation vector (length N)
///
/// @return true if decomposition succeeded, false if matrix is singular
///
/// @par Example:
/// @code
/// MatrixXr A(N, N);  // Input matrix
/// VectorXi P(N);     // Permutation vector
/// if (mdecpp::LUP(A, P)) {
///   // Decomposition successful
/// }
/// @endcode
template <
    typename Matrix, typename Vector,
    typename Enabled = std::enable_if_t<kIsMatrix<Matrix> && kIsVector<Vector>>>
bool LUP(Matrix& A, Vector& P);

/// @brief Solve linear system using in-place LUP decomposition
///
/// Solves the linear system A*X = b using in-place LUP representation,
/// where L and U are stored in the same matrix A.
///
/// @tparam Matrix Matrix type (must be MArray with 2D shape)
/// @tparam Vector Vector type for unknowns (must be MArray with 1D shape)
/// @tparam Pivot Vector type for permutation (must be MArray with 1D shape,
/// integer)
/// @param[in] A Matrix containing L and U from in-place LUP (N x N)
/// @param[in] P Permutation vector from in-place LUP (length N)
/// @param[in] b Right-hand side vector (length N)
/// @param[out] X Output solution vector (length N)
///
/// @par Example:
/// @code
/// MatrixXr A(N, N);  // From in-place LUP
/// VectorXi P(N);     // From in-place LUP
/// VectorXr b(N);     // Right-hand side
/// VectorXr X(N);     // Solution
/// mdecpp::LUPSolve(A, P, b, X);
/// @endcode
template <typename Matrix, typename Vector, typename Pivot,
          typename Enabled = std::enable_if_t<
              kIsMatrix<Matrix> && kIsVector<Vector> && kIsVector<Pivot>>>
void LUPSolve(const Matrix& A, const Pivot& P, const Vector& b, Vector& X);

// ============================================================================
// Template implementations
// ============================================================================

template <typename Matrix, typename Vector, typename>
void LUP(Matrix& A, Matrix& L, Matrix& U, Vector& P) {
  using T = typename Matrix::DType;

  // Get matrix dimension
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(A.GetExtent(0) == A.GetExtent(1), "A must be square");
  const int N = A.GetExtent(0);

  // Validate dimensions
  MDECPP_ASSERT(L.GetExtent(0) == N && L.GetExtent(1) == N,
                "L must have same dimensions as A");
  MDECPP_ASSERT(U.GetExtent(0) == N && U.GetExtent(1) == N,
                "U must have same dimensions as A");
  MDECPP_ASSERT(P.GetSize() == N, "P must have length N");

  int row = 0;

  // Get host pointers
  int* P_data = P.HostWrite();
  T* A_data = A.HostReadWrite();
  T* L_data = L.HostWrite();
  T* U_data = U.HostWrite();

  // Initialize permutation vector
  for (int i = 0; i < N; i++) {
    P_data[i] = i;
  }

  // LU decomposition with partial pivoting
  // Using column-major layout: A(i,j) = A_data[j*N + i]
  for (int i = 0; i < N - 1; i++) {
    // Find pivot element in column i
    T p = 0;
    for (int j = i; j < N; j++) {
      const T abs_val = std::abs(A_data[i * N + j]);  // A(j, i)
      if (abs_val > p) {
        p = abs_val;
        row = j;
      }
    }

    // Check for singularity
    if (p == 0) {
      MDECPP_ABORT("LUP decomposition failed: matrix is singular");
    }

    // Swap permutation indices
    std::swap(P_data[i], P_data[row]);

    // Swap rows i and row in matrix A (column-major)
    for (int j = 0; j < N; j++) {
      std::swap(A_data[j * N + i], A_data[j * N + row]);
    }

    // Perform LU decomposition for current column
    const T u = A_data[i * N + i];  // A(i, i)
    for (int j = i + 1; j < N; j++) {
      const T l = A_data[i * N + j] / u;  // A(j, i) / u
      A_data[i * N + j] = l;

      for (int k = i + 1; k < N; k++) {
        A_data[k * N + j] -= A_data[k * N + i] * l;  // A(j,k) -= A(i,k)*l
      }
    }
  }

  // Extract L and U from modified A (column-major)
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
      const int idx = j * N + i;  // A(i, j)
      if (i > j) {
        // Lower triangle
        L_data[idx] = A_data[idx];
        U_data[idx] = 0;
      } else if (i == j) {
        // Diagonal
        L_data[idx] = 1;
        U_data[idx] = A_data[idx];
      } else {
        // Upper triangle
        L_data[idx] = 0;
        U_data[idx] = A_data[idx];
      }
    }
  }
}

template <typename Matrix, typename Vector, typename Pivot, typename>
void LUPSolve(const Matrix& L, const Matrix& U, const Pivot& P, const Vector& b,
              Vector& X) {
  using T = typename Vector::DType;

  // Get system dimension
  const int N = L.GetExtent(0);

  // Validate dimensions
  MDECPP_ASSERT(L.GetRank() == 2 && U.GetRank() == 2,
                "L and U must be 2D matrices");
  MDECPP_ASSERT(L.GetExtent(0) == N && L.GetExtent(1) == N, "L must be square");
  MDECPP_ASSERT(U.GetExtent(0) == N && U.GetExtent(1) == N, "U must be square");
  MDECPP_ASSERT(P.GetSize() == N, "P must have length N");
  MDECPP_ASSERT(b.GetSize() == N, "b must have length N");
  MDECPP_ASSERT(X.GetSize() == N, "X must have length N");

  // Get host pointers
  const T* L_data = L.HostRead();
  const T* U_data = U.HostRead();
  const int* P_data = P.HostRead();
  const T* b_data = b.HostRead();
  T* X_data = X.HostWrite();

  // Allocate temporary vector for intermediate result
  Vector y(N);
  T* y_data = y.HostWrite();

  // Forward substitution: L*y = P*b
  // Column-major: L(i,j) = L_data[j*N + i]
  for (int i = 0; i < N; i++) {
    y_data[i] = b_data[P_data[i]];
    for (int j = 0; j < i; j++) {
      y_data[i] -= L_data[j * N + i] * y_data[j];  // L(i,j) * y[j]
    }
  }

  // Backward substitution: U*X = y
  // Column-major: U(i,j) = U_data[j*N + i]
  for (int i = N - 1; i >= 0; i--) {
    X_data[i] = y_data[i];
    for (int j = N - 1; j > i; j--) {
      X_data[i] -= U_data[j * N + i] * X_data[j];  // U(i,j) * X[j]
    }
    X_data[i] /= U_data[i * N + i];  // U(i,i)
  }
}

template <typename Matrix, typename Vector, typename>
bool LUP(Matrix& A, Vector& P) {
  using T = typename Matrix::DType;

  // Get matrix dimension
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(A.GetExtent(0) == A.GetExtent(1), "A must be square");
  const int N = A.GetExtent(0);

  // Validate dimensions
  MDECPP_ASSERT(P.GetSize() == N, "P must have length N");

  int row = 0;

  // Get host pointers for working with data on CPU
  // LUP decomposition is inherently sequential, so we work on host
  int* P_data = P.HostWrite();
  T* A_data = A.HostReadWrite();

  // Initialize permutation vector
  for (int i = 0; i < N; i++) {
    P_data[i] = i;
  }

  // LU decomposition with partial pivoting
  // Using column-major layout: A(i,j) = A_data[j*N + i]
  for (int i = 0; i < N - 1; i++) {
    // Find pivot element in column i
    T p = 0;
    for (int j = i; j < N; j++) {
      const T abs_val = std::abs(A_data[i * N + j]);  // A(j, i) in column-major
      if (abs_val > p) {
        p = abs_val;
        row = j;
      }
    }

    // Check for singularity
    if (p == 0) {
      return false;
    }

    // Swap permutation indices
    std::swap(P_data[i], P_data[row]);

    // Swap rows i and row in matrix A
    // In column-major: row k of A is scattered across columns
    for (int j = 0; j < N; j++) {
      const int idx_i = j * N + i;      // A(i, j)
      const int idx_row = j * N + row;  // A(row, j)
      std::swap(A_data[idx_i], A_data[idx_row]);
    }

    // Perform LU decomposition for current column
    const T u = A_data[i * N + i];  // A(i, i)
    for (int j = i + 1; j < N; j++) {
      const int idx_ji = i * N + j;  // A(j, i)
      const T l = A_data[idx_ji] / u;
      A_data[idx_ji] = l;

      // Update row j of A
      for (int k = i + 1; k < N; k++) {
        const int idx_jk = k * N + j;  // A(j, k)
        const int idx_ik = k * N + i;  // A(i, k)
        A_data[idx_jk] = A_data[idx_jk] - A_data[idx_ik] * l;
      }
    }
  }

  // Check if the last diagonal element is zero (singular matrix)
  if (std::abs(A_data[(N - 1) * N + (N - 1)]) == 0) {
    return false;
  }

  return true;
}

template <typename Matrix, typename Vector, typename Pivot, typename>
void LUPSolve(const Matrix& A, const Pivot& P, const Vector& b, Vector& X) {
  using T = typename Vector::DType;

  // Get system dimension
  const int N = A.GetExtent(0);

  // Validate dimensions
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(A.GetExtent(0) == N && A.GetExtent(1) == N, "A must be square");
  MDECPP_ASSERT(P.GetSize() == N, "P must have length N");
  MDECPP_ASSERT(b.GetSize() == N, "b must have length N");
  MDECPP_ASSERT(X.GetSize() == N, "X must have length N");

  // Get host pointers
  const T* A_data = A.HostRead();
  const int* P_data = P.HostRead();
  const T* b_data = b.HostRead();
  T* X_data = X.HostWrite();

  // Allocate temporary vector for intermediate result
  Vector y(N);
  T* y_data = y.HostWrite();

  // Forward substitution: L*y = P*b
  // (L is stored in lower triangle of A with implicit unit diagonal)
  // Column-major: A(i,j) = A_data[j*N + i]
  for (int i = 0; i < N; i++) {
    y_data[i] = b_data[P_data[i]];
    for (int j = 0; j < i; j++) {
      y_data[i] -= A_data[j * N + i] * y_data[j];  // A(i,j) * y[j]
    }
  }

  // Backward substitution: U*X = y
  // (U is stored in upper triangle of A including diagonal)
  // Column-major: A(i,j) = A_data[j*N + i]
  for (int i = N - 1; i >= 0; i--) {
    X_data[i] = y_data[i];
    for (int j = N - 1; j > i; j--) {
      X_data[i] -= A_data[j * N + i] * X_data[j];  // A(i,j) * X[j]
    }
    X_data[i] /= A_data[i * N + i];  // A(i,i)
  }
}

}  // namespace mdecpp

#endif  // MDECPP_LUP_H_
