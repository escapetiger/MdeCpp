// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/algebra/unit_test_lup.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "algebra/lup.h"
#include "generic/marray.h"
#include "common.h"

namespace mdecpp {

// ============================================================================
// Helper Functions for LUP Testing
// ============================================================================

/// @brief Check if matrix is lower triangular with unit diagonal
template <typename T>
bool IsLowerTriangularUnitDiag(const MArray<T, MShape<kDynamic, kDynamic>>& L) {
  const int N = L.GetExtent(0);
  const T eps = static_cast<T>(1e-10);
  const T* data = L.Read(false);

  // Column-major: L(i,j) = data[j*N + i]
  for (int i = 0; i < N; i++) {
    // Check diagonal is 1
    if (std::abs(data[i * N + i] - static_cast<T>(1)) > eps) {
      return false;
    }
    // Check upper triangle is zero (i < j)
    for (int j = i + 1; j < N; j++) {
      if (std::abs(data[j * N + i]) > eps) {  // L(i,j)
        return false;
      }
    }
  }
  return true;
}

/// @brief Check if matrix is upper triangular
template <typename T>
bool IsUpperTriangular(const MArray<T, MShape<kDynamic, kDynamic>>& U) {
  const int N = U.GetExtent(0);
  const T eps = static_cast<T>(1e-10);
  const T* data = U.Read(false);

  // Column-major: U(i,j) = data[j*N + i]
  for (int i = 0; i < N; i++) {
    // Check lower triangle is zero (i > j)
    for (int j = 0; j < i; j++) {
      if (std::abs(data[j * N + i]) > eps) {  // U(i,j)
        return false;
      }
    }
  }
  return true;
}

/// @brief Apply permutation to matrix rows: PA
template <typename T>
void ApplyPermutation(const MArray<T, MShape<kDynamic, kDynamic>>& A,
                      const MArray<int, MShape<kDynamic>>& P,
                      MArray<T, MShape<kDynamic, kDynamic>>& PA) {
  const int N = A.GetExtent(0);
  const T* A_data = A.Read(false);
  const int* P_data = P.Read(false);
  T* PA_data = PA.HostWrite();

  // Column-major: PA(i,j) = A(P[i], j) = A_data[j*N + P[i]]
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
      PA_data[j * N + i] = A_data[j * N + P_data[i]];
    }
  }
}

/// @brief Matrix multiplication: C = A * B
template <typename T>
void MatMul(const MArray<T, MShape<kDynamic, kDynamic>>& A,
            const MArray<T, MShape<kDynamic, kDynamic>>& B,
            MArray<T, MShape<kDynamic, kDynamic>>& C) {
  const int N = A.GetExtent(0);
  const T* A_data = A.Read(false);
  const T* B_data = B.Read(false);
  T* C_data = C.HostWrite();

  // Column-major: C(i,j) = sum_k A(i,k) * B(k,j)
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
      T sum = 0;
      for (int k = 0; k < N; k++) {
        sum += A_data[k * N + i] * B_data[j * N + k];  // A(i,k) * B(k,j)
      }
      C_data[j * N + i] = sum;  // C(i,j)
    }
  }
}

/// @brief Check if two matrices are approximately equal
template <typename T>
bool MatrixEquals(const MArray<T, MShape<kDynamic, kDynamic>>& A,
                  const MArray<T, MShape<kDynamic, kDynamic>>& B,
                  T tol = static_cast<T>(1e-8)) {
  if (A.GetExtent(0) != B.GetExtent(0) || A.GetExtent(1) != B.GetExtent(1)) {
    return false;
  }

  const int rows = A.GetExtent(0);
  const int cols = A.GetExtent(1);
  const T* A_data = A.Read(false);
  const T* B_data = B.Read(false);

  for (int i = 0; i < rows * cols; i++) {
    if (std::abs(A_data[i] - B_data[i]) > tol) {
      return false;
    }
  }
  return true;
}

// ============================================================================
// Typed Test Suite Definition
// ============================================================================

/// @brief Test fixture for LUP decomposition tests
template <typename MemType>
using LUPTest = BackendTest<MemType>;

TYPED_TEST_SUITE(LUPTest, AllMemoryTypes);

// ============================================================================
// Test Cases - Out-of-place LUP Decomposition
// ============================================================================

TYPED_TEST(LUPTest, OutOfPlaceDecomposition3x3Double) {
  const int N = 3;
  auto A = this->template CreateMatrix<double>(N, N);
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize using column-major array
  double A_vals[9] = {
      2.0, 4.0, 8.0,  // Column 0
      1.0, 3.0, 7.0,  // Column 1
      1.0, 3.0, 9.0   // Column 2
  };
  this->InitMatrix(A, A_vals);

  auto A_copy = A;

  // Perform LUP decomposition
  LUP(A, L, U, P);

  // Verify L is lower triangular with unit diagonal
  EXPECT_TRUE(IsLowerTriangularUnitDiag(L));

  // Verify U is upper triangular
  EXPECT_TRUE(IsUpperTriangular(U));

  // Verify PA = LU
  auto PA = this->template CreateMatrix<double>(N, N);
  ApplyPermutation(A_copy, P, PA);

  auto LU = this->template CreateMatrix<double>(N, N);
  MatMul(L, U, LU);

  EXPECT_TRUE(MatrixEquals(PA, LU, 1e-10));
}

TYPED_TEST(LUPTest, OutOfPlaceDecomposition3x3Float) {
  const int N = 3;
  auto A = this->template CreateMatrix<float>(N, N);
  auto L = this->template CreateMatrix<float>(N, N);
  auto U = this->template CreateMatrix<float>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize test matrix
  float A_vals[9] = {
      3.0f, 6.0f, 9.0f,  // Column 0
      2.0f, 5.0f, 8.0f,  // Column 1
      1.0f, 4.0f, 7.0f   // Column 2
  };
  this->InitMatrix(A, A_vals);

  auto A_copy = A;

  // Perform LUP decomposition
  LUP(A, L, U, P);

  // Verify L is lower triangular with unit diagonal
  EXPECT_TRUE(IsLowerTriangularUnitDiag(L));

  // Verify U is upper triangular
  EXPECT_TRUE(IsUpperTriangular(U));

  // Verify PA = LU
  auto PA = this->template CreateMatrix<float>(N, N);
  ApplyPermutation(A_copy, P, PA);

  auto LU = this->template CreateMatrix<float>(N, N);
  MatMul(L, U, LU);

  EXPECT_TRUE(MatrixEquals(PA, LU, 1e-5f));
}

TYPED_TEST(LUPTest, OutOfPlaceDecomposition5x5) {
  const int N = 5;
  auto A = this->template CreateMatrix<double>(N, N);
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize random-like test matrix (column-major)
  double A_vals[25] = {
      5.0, 1.0, 3.0, 4.0, 2.0,  // Column 0
      2.0, 6.0, 1.0, 3.0, 4.0,  // Column 1
      1.0, 2.0, 7.0, 2.0, 3.0,  // Column 2
      3.0, 4.0, 5.0, 8.0, 1.0,  // Column 3
      4.0, 5.0, 6.0, 7.0, 9.0   // Column 4
  };
  this->InitMatrix(A, A_vals);

  auto A_copy = A;

  // Perform LUP decomposition
  LUP(A, L, U, P);

  // Verify L is lower triangular with unit diagonal
  EXPECT_TRUE(IsLowerTriangularUnitDiag(L));

  // Verify U is upper triangular
  EXPECT_TRUE(IsUpperTriangular(U));

  // Verify PA = LU
  auto PA = this->template CreateMatrix<double>(N, N);
  ApplyPermutation(A_copy, P, PA);

  auto LU = this->template CreateMatrix<double>(N, N);
  MatMul(L, U, LU);

  EXPECT_TRUE(MatrixEquals(PA, LU, 1e-10));
}

// ============================================================================
// Test Cases - In-place LUP Decomposition
// ============================================================================

TYPED_TEST(LUPTest, InPlaceDecomposition3x3) {
  const int N = 3;
  auto A = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize test matrix
  double A_vals[9] = {
      2.0, 4.0, 8.0,  // Column 0
      1.0, 3.0, 7.0,  // Column 1
      1.0, 3.0, 9.0   // Column 2
  };
  this->InitMatrix(A, A_vals);

  auto A_copy = A;

  // Perform in-place LUP decomposition
  bool success = LUP(A, P);

  EXPECT_TRUE(success);

  // Extract L and U from A
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);

  double* L_data = L.HostWrite();
  double* U_data = U.HostWrite();
  const double* A_data = A.Read(false);

  // Column-major extraction
  for (int j = 0; j < N; j++) {
    for (int i = 0; i < N; i++) {
      const int idx = j * N + i;
      if (i > j) {
        L_data[idx] = A_data[idx];
        U_data[idx] = 0.0;
      } else if (i == j) {
        L_data[idx] = 1.0;
        U_data[idx] = A_data[idx];
      } else {
        L_data[idx] = 0.0;
        U_data[idx] = A_data[idx];
      }
    }
  }

  // Verify PA = LU
  auto PA = this->template CreateMatrix<double>(N, N);
  ApplyPermutation(A_copy, P, PA);

  auto LU = this->template CreateMatrix<double>(N, N);
  MatMul(L, U, LU);

  EXPECT_TRUE(MatrixEquals(PA, LU, 1e-10));
}

TYPED_TEST(LUPTest, InPlaceDecompositionSingularMatrix) {
  const int N = 3;
  auto A = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize singular matrix (row 2 = 2 * row 1)
  double A_vals[9] = {
      1.0, 2.0, 4.0,  // Column 0
      2.0, 4.0, 5.0,  // Column 1
      3.0, 6.0, 6.0   // Column 2
  };
  this->InitMatrix(A, A_vals);

  // Should return false for singular matrix
  bool success = LUP(A, P);

  EXPECT_FALSE(success);
}

// ============================================================================
// Test Cases - LUP Solve with Separate L and U
// ============================================================================

TYPED_TEST(LUPTest, SolveWithSeparateLU3x3) {
  const int N = 3;
  auto A = this->template CreateMatrix<double>(N, N);
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);
  auto b = this->template CreateVector<double>(N);
  auto x = this->template CreateVector<double>(N);

  // Initialize test system
  double A_vals[9] = {
      2.0, 4.0, 8.0,  // Column 0
      1.0, 3.0, 7.0,  // Column 1
      1.0, 3.0, 9.0   // Column 2
  };
  this->InitMatrix(A, A_vals);

  double b_vals[3] = {4.0, 10.0, 24.0};
  this->InitVector(b, b_vals);

  auto A_copy = A;

  // Decompose
  LUP(A, L, U, P);

  // Solve
  LUPSolve(L, U, P, b, x);

  // Verify Ax = b
  auto Ax = this->template CreateVector<double>(N);
  const double* A_data = A_copy.Read(false);
  const double* x_data = x.Read(false);
  double* Ax_data = Ax.HostWrite();

  // Matrix-vector multiply (column-major)
  for (int i = 0; i < N; i++) {
    Ax_data[i] = 0.0;
    for (int j = 0; j < N; j++) {
      Ax_data[i] += A_data[j * N + i] * x_data[j];  // A(i,j) * x[j]
    }
  }

  const double* b_data = b.Read(false);
  const double* Ax_read = Ax.Read(false);
  for (int i = 0; i < N; i++) {
    EXPECT_NEAR(Ax_read[i], b_data[i], 1e-10);
  }
}

// ============================================================================
// Test Cases - LUP Solve with In-place Decomposition
// ============================================================================

TYPED_TEST(LUPTest, SolveInPlace3x3) {
  const int N = 3;
  auto A = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);
  auto b = this->template CreateVector<double>(N);
  auto x = this->template CreateVector<double>(N);

  // Initialize test system
  double A_vals[9] = {
      2.0, 4.0, 8.0,  // Column 0
      1.0, 3.0, 7.0,  // Column 1
      1.0, 3.0, 9.0   // Column 2
  };
  this->InitMatrix(A, A_vals);

  double b_vals[3] = {4.0, 10.0, 24.0};
  this->InitVector(b, b_vals);

  auto A_copy = A;

  // Decompose in-place
  bool success = LUP(A, P);
  EXPECT_TRUE(success);

  // Solve
  LUPSolve(A, P, b, x);

  // Verify Ax = b
  auto Ax = this->template CreateVector<double>(N);
  const double* A_data = A_copy.Read(false);
  const double* x_data = x.Read(false);
  double* Ax_data = Ax.HostWrite();

  // Matrix-vector multiply (column-major)
  for (int i = 0; i < N; i++) {
    Ax_data[i] = 0.0;
    for (int j = 0; j < N; j++) {
      Ax_data[i] += A_data[j * N + i] * x_data[j];  // A(i,j) * x[j]
    }
  }

  const double* b_data = b.Read(false);
  const double* Ax_read = Ax.Read(false);
  for (int i = 0; i < N; i++) {
    EXPECT_NEAR(Ax_read[i], b_data[i], 1e-10);
  }
}

// ============================================================================
// Test Cases - Edge Cases
// ============================================================================

TYPED_TEST(LUPTest, IdentityMatrix) {
  const int N = 4;
  auto A = this->template CreateMatrix<double>(N, N);
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize identity matrix (column-major)
  double A_vals[16] = {
      1.0, 0.0, 0.0, 0.0,  // Column 0
      0.0, 1.0, 0.0, 0.0,  // Column 1
      0.0, 0.0, 1.0, 0.0,  // Column 2
      0.0, 0.0, 0.0, 1.0   // Column 3
  };
  this->InitMatrix(A, A_vals);

  // Perform LUP decomposition
  LUP(A, L, U, P);

  // For identity matrix, L should be identity and U should be identity
  EXPECT_TRUE(IsLowerTriangularUnitDiag(L));
  EXPECT_TRUE(IsUpperTriangular(U));

  // U should be identity (diagonal elements = 1)
  const double* U_data = U.Read(false);
  for (int i = 0; i < N; i++) {
    EXPECT_NEAR(U_data[i * N + i], 1.0, 1e-10);
  }
}

TYPED_TEST(LUPTest, DiagonalMatrix) {
  const int N = 4;
  auto A = this->template CreateMatrix<double>(N, N);
  auto L = this->template CreateMatrix<double>(N, N);
  auto U = this->template CreateMatrix<double>(N, N);
  auto P = this->template CreateVector<int>(N);

  // Initialize diagonal matrix (column-major)
  double A_vals[16] = {
      2.0, 0.0, 0.0, 0.0,  // Column 0
      0.0, 3.0, 0.0, 0.0,  // Column 1
      0.0, 0.0, 4.0, 0.0,  // Column 2
      0.0, 0.0, 0.0, 5.0   // Column 3
  };
  this->InitMatrix(A, A_vals);

  auto A_copy = A;

  // Perform LUP decomposition
  LUP(A, L, U, P);

  // Verify decomposition
  EXPECT_TRUE(IsLowerTriangularUnitDiag(L));
  EXPECT_TRUE(IsUpperTriangular(U));

  // Verify PA = LU
  auto PA = this->template CreateMatrix<double>(N, N);
  ApplyPermutation(A_copy, P, PA);

  auto LU = this->template CreateMatrix<double>(N, N);
  MatMul(L, U, LU);

  EXPECT_TRUE(MatrixEquals(PA, LU, 1e-10));
}

}  // namespace mdecpp
