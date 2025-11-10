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
/// - Template support for float and double types
///
/// @par Mathematical Background:
/// The LUP decomposition factors a matrix A as P*A = L*U where:
/// - P is a permutation matrix (stored as a permutation vector)
/// - L is lower triangular with unit diagonal
/// - U is upper triangular
///
/// @par Example - Solve Ax = b:
/// @code
/// double** A = ...;  // N × N matrix
/// double** L = ...;  // Preallocated N × N
/// double** U = ...;  // Preallocated N × N
/// int* P = new int[N];
/// double* b = ...;   // Right-hand side
/// double* x = new double[N];
///
/// mdecpp::LUP(A, L, U, P, N);         // Decompose
/// mdecpp::LUPSolve(L, U, P, b, N, x); // Solve for x
/// @endcode
///
/// @par Example - In-place decomposition:
/// @code
/// double** A = ...;
/// int* P = new int[N];
/// if (mdecpp::LUP(A, P, N)) {
///   // A now contains both L and U
///   double* x = new double[N];
///   mdecpp::LUPSolve(A, P, b, N, x);
/// }
/// @endcode

#include <cmath>
#include "generic/error.h"

namespace mdecpp {

/// @brief LUP Decomposition with partial pivoting
///
/// Performs LU decomposition with partial pivoting on matrix A:
/// P*A = L*U, where:
///   - P is a permutation matrix (represented by permutation vector)
///   - L is a lower triangular matrix with unit diagonal
///   - U is an upper triangular matrix
///
/// @tparam T Numeric type (e.g., double, float)
/// @param[in,out] A Input matrix (N x N), will be modified in-place
/// @param[out] L Output lower triangular matrix (N x N)
/// @param[out] U Output upper triangular matrix (N x N)
/// @param[out] P Output permutation vector (length N)
/// @param[in] N Matrix dimension
///
/// @note Matrix A is destroyed during decomposition
/// @note L has unit diagonal (L[i][i] = 1)
/// @note P[i] stores the index of the row that was swapped with row i
/// @throws MDECPP_ABORT if matrix is singular
///
/// @par Example:
/// @code
/// double** A = ...; // Input matrix
/// double** L = ...; // Preallocated N x N matrix
/// double** U = ...; // Preallocated N x N matrix
/// int* P = new int[N];
/// mdecpp::LUP(A, L, U, P, N);
/// @endcode
template <typename T>
void LUP(T** A, T** L, T** U, int* P, int N);

/// @brief Solve linear system using LUP decomposition
///
/// Solves the linear system A*X = b using precomputed LUP decomposition.
/// The solution is computed using forward and backward substitution:
///   1. Forward substitution: L*y = P*b  (solve for y)
///   2. Backward substitution: U*X = y   (solve for X)
///
/// @tparam T Numeric type (e.g., double, float)
/// @param[in] L Lower triangular matrix from LUP decomposition (N x N)
/// @param[in] U Upper triangular matrix from LUP decomposition (N x N)
/// @param[in] P Permutation vector from LUP decomposition (length N)
/// @param[in] b Right-hand side vector (length N)
/// @param[in] N System dimension
/// @param[out] X Output solution vector (length N)
///
/// @par Example:
/// @code
/// double** L = ...; // From LUP decomposition
/// double** U = ...; // From LUP decomposition
/// int* P = ...;     // From LUP decomposition
/// double* b = ...;  // Right-hand side
/// double* X = new double[N];
/// mdecpp::LUPSolve(L, U, P, b, N, X);
/// @endcode
template <typename T>
void LUPSolve(T** L, T** U, int* P, T* b, int N, T* X);

/// @brief In-place LUP decomposition
///
/// Performs LUP decomposition storing L and U in matrix A to save memory.
/// After decomposition:
///   - A[i][j] for i > j contains L[i][j]
///   - A[i][j] for i <= j contains U[i][j]
///   - L[i][i] = 1 (implicitly, not stored)
///
/// @tparam T Numeric type (e.g., double, float)
/// @param[in,out] A Input/Output matrix (N x N), will contain L and U
/// @param[out] P Output permutation vector (length N)
/// @param[in] N Matrix dimension
///
/// @return true if decomposition succeeded, false if matrix is singular
///
/// @par Example:
/// @code
/// double** A = ...; // Input matrix
/// int* P = new int[N];
/// if (mdecpp::LUP(A, P, N)) {
///   // Decomposition successful
/// }
/// @endcode
template <typename T>
bool LUP(T** A, int* P, int N);

/// @brief Solve linear system using in-place LUP decomposition
///
/// Solves the linear system A*X = b using in-place LUP representation,
/// where L and U are stored in the same matrix A.
///
/// @tparam T Numeric type (e.g., double, float)
/// @param[in] A Matrix containing L and U from LUP_Inplace (N x N)
/// @param[in] P Permutation vector from LUP_Inplace (length N)
/// @param[in] b Right-hand side vector (length N)
/// @param[in] N System dimension
/// @param[out] X Output solution vector (length N)
///
/// @par Example:
/// @code
/// double** A = ...; // From LUP_Inplace
/// int* P = ...;     // From LUP_Inplace
/// double* b = ...;  // Right-hand side
/// double* X = new double[N];
/// mdecpp::LUPSolve(A, P, b, N, X);
/// @endcode
template <typename T>
void LUPSolve(T** A, int* P, T* b, int N, T* X);

// ============================================================================
// Template implementations
// ============================================================================

template <typename T>
void LUP(T** A, T** L, T** U, int* P, int N) {
  int row = 0;

  // Initialize permutation vector
  for (int i = 0; i < N; i++) {
    P[i] = i;
  }

  // LU decomposition with partial pivoting
  for (int i = 0; i < N - 1; i++) {
    // Find pivot element
    T p = 0;
    for (int j = i; j < N; j++) {
      if (std::abs(A[j][i]) > p) {
        p = std::abs(A[j][i]);
        row = j;
      }
    }

    // Check for singularity
    if (p == 0) {
      MDECPP_ABORT("LUP decomposition failed: matrix is singular");
    }

    // Swap permutation indices
    int tmp = P[i];
    P[i] = P[row];
    P[row] = tmp;

    // Swap rows in matrix A
    for (int j = 0; j < N; j++) {
      T tmp2 = A[i][j];
      A[i][j] = A[row][j];
      A[row][j] = tmp2;
    }

    // Perform LU decomposition for current column
    T u = A[i][i];
    for (int j = i + 1; j < N; j++) {
      T l = A[j][i] / u;
      A[j][i] = l;
      for (int k = i + 1; k < N; k++) {
        A[j][k] = A[j][k] - A[i][k] * l;
      }
    }
  }

  // Extract L and U from modified A
  for (int i = 0; i < N; i++) {
    for (int j = 0; j <= i; j++) {
      if (i != j) {
        L[i][j] = A[i][j];
      } else {
        L[i][j] = 1;
      }
    }
    for (int k = i; k < N; k++) {
      U[i][k] = A[i][k];
    }
  }

  // Zero out unused entries
  for (int i = 0; i < N; i++) {
    for (int j = i + 1; j < N; j++) {
      L[i][j] = 0;
    }
    for (int j = 0; j < i; j++) {
      U[i][j] = 0;
    }
  }
}

template <typename T>
void LUPSolve(T** L, T** U, int* P, T* b, int N, T* X) {
  // Allocate temporary vector for intermediate result
  T* y = new T[N];

  // Forward substitution: L*y = P*b
  for (int i = 0; i < N; i++) {
    y[i] = b[P[i]];
    for (int j = 0; j < i; j++) {
      y[i] = y[i] - L[i][j] * y[j];
    }
  }

  // Backward substitution: U*X = y
  for (int i = N - 1; i >= 0; i--) {
    X[i] = y[i];
    for (int j = N - 1; j > i; j--) {
      X[i] = X[i] - U[i][j] * X[j];
    }
    X[i] /= U[i][i];
  }

  // Clean up
  delete[] y;
}

template <typename T>
bool LUP(T** A, int* P, int N) {
  int row = 0;

  // Initialize permutation vector
  for (int i = 0; i < N; i++) {
    P[i] = i;
  }

  // LU decomposition with partial pivoting
  for (int i = 0; i < N - 1; i++) {
    // Find pivot element
    T p = 0;
    for (int j = i; j < N; j++) {
      if (std::abs(A[j][i]) > p) {
        p = std::abs(A[j][i]);
        row = j;
      }
    }

    // Check for singularity
    if (p == 0) {
      return false;
    }

    // Swap permutation indices
    int tmp = P[i];
    P[i] = P[row];
    P[row] = tmp;

    // Swap rows in matrix A
    for (int j = 0; j < N; j++) {
      T tmp2 = A[i][j];
      A[i][j] = A[row][j];
      A[row][j] = tmp2;
    }

    // Perform LU decomposition for current column
    T u = A[i][i];
    for (int j = i + 1; j < N; j++) {
      T l = A[j][i] / u;
      A[j][i] = l;
      for (int k = i + 1; k < N; k++) {
        A[j][k] = A[j][k] - A[i][k] * l;
      }
    }
  }

  return true;
}

template <typename T>
void LUPSolve(T** A, int* P, T* b, int N, T* X) {
  // Allocate temporary vector for intermediate result
  T* y = new T[N];

  // Forward substitution: L*y = P*b
  // (L is stored in lower triangle of A with implicit unit diagonal)
  for (int i = 0; i < N; i++) {
    y[i] = b[P[i]];
    for (int j = 0; j < i; j++) {
      y[i] = y[i] - A[i][j] * y[j];
    }
  }

  // Backward substitution: U*X = y
  // (U is stored in upper triangle of A including diagonal)
  for (int i = N - 1; i >= 0; i--) {
    X[i] = y[i];
    for (int j = N - 1; j > i; j--) {
      X[i] = X[i] - A[i][j] * X[j];
    }
    X[i] /= A[i][i];
  }

  // Clean up
  delete[] y;
}

}  // namespace mdecpp

#endif  // MDECPP_LUP_H_
