// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/algebra/unit_test_lapack.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "common/common.h"
#include "algebra/lapack.h"

namespace mdecpp {

// ============================================================================
// Test Fixture
// ============================================================================

template <typename MemType>
using LinearSolverTest = BaseTest<MemType>;

TYPED_TEST_SUITE(LinearSolverTest, AllMemoryTypes);

// ============================================================================
// Helper Functions
// ============================================================================

/// @brief Compute residual norm ||Ax - b|| / ||b||
template <typename T>
T ComputeResidual(const DMatrix<T>& A, const DVector<T>& x,
                  const DVector<T>& b) {
  const int N = A.GetExtent(0);
  const T* A_data = A.Read(false);
  const T* x_data = x.Read(false);
  const T* b_data = b.Read(false);

  T residual_norm = 0;
  T b_norm = 0;

  for (int i = 0; i < N; ++i) {
    T Ax_i = 0;
    for (int j = 0; j < N; ++j) {
      Ax_i += A_data[j * N + i] * x_data[j];  // A(i,j) * x[j]
    }
    T r_i = Ax_i - b_data[i];
    residual_norm += r_i * r_i;
    b_norm += b_data[i] * b_data[i];
  }

  return std::sqrt(residual_norm) / std::sqrt(b_norm + 1e-30);
}

// ============================================================================
// Basic Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, BasicSolve3x3) {
  const int N = 3;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // Set up a simple system (column-major)
  // A = [2 1 1; 4 3 3; 8 7 9]
  A << 2.0, 4.0, 8.0,  // Column 0
      1.0, 3.0, 7.0,   // Column 1
      1.0, 3.0, 9.0;   // Column 2

  // b = [4, 10, 24]
  b << 4.0, 10.0, 24.0;

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // Check status
  EXPECT_TRUE(solver.IsReady());
  EXPECT_EQ(solver.GetMethod(), SolverMethod::kLUP);

  // Check residual
  real_t residual = ComputeResidual(A, x, b);
  EXPECT_LT(residual, 1e-10);
}

TYPED_TEST(LinearSolverTest, IdentityMatrix) {
  const int N = 5;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // Identity matrix
  real_t* A_data = A.HostWrite();
  for (int i = 0; i < N * N; ++i) {
    A_data[i] = 0.0;
  }
  for (int i = 0; i < N; ++i) {
    A_data[i * N + i] = 1.0;  // A(i,i) = 1
  }

  // RHS
  b << 1.0, 2.0, 3.0, 4.0, 5.0;

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // x should equal b for identity matrix
  const real_t* x_data = x.Read(false);
  const real_t* b_data = b.Read(false);
  for (int i = 0; i < N; ++i) {
    EXPECT_NEAR(x_data[i], b_data[i], 1e-14);
  }
}

TYPED_TEST(LinearSolverTest, DiagonalMatrix) {
  const int N = 4;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // Diagonal matrix: A = diag(2, 3, 4, 5)
  real_t* A_data = A.HostWrite();
  for (int i = 0; i < N * N; ++i) {
    A_data[i] = 0.0;
  }
  for (int i = 0; i < N; ++i) {
    A_data[i * N + i] = static_cast<real_t>(i + 2);  // A(i,i) = i + 2
  }

  // b = [2, 6, 12, 20]
  b << 2.0, 6.0, 12.0, 20.0;

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // Expected: x = [1, 2, 3, 4]
  const real_t* x_data = x.Read(false);
  for (int i = 0; i < N; ++i) {
    EXPECT_NEAR(x_data[i], static_cast<real_t>(i + 1), 1e-14);
  }
}

// ============================================================================
// SPD Matrix Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, SPDMatrix3x3) {
  const int N = 3;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // SPD matrix (diagonally dominant)
  // A = [4 1 1; 1 4 1; 1 1 4]
  A << 4.0, 1.0, 1.0,  // Column 0
      1.0, 4.0, 1.0,   // Column 1
      1.0, 1.0, 4.0;   // Column 2

  // b = [6, 6, 6]
  b << 6.0, 6.0, 6.0;

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // Check residual
  real_t residual = ComputeResidual(A, x, b);
  EXPECT_LT(residual, 1e-10);

  // Expected solution: x = [1, 1, 1]
  const real_t* x_data = x.Read(false);
  for (int i = 0; i < N; ++i) {
    EXPECT_NEAR(x_data[i], 1.0, 1e-10);
  }
}

// ============================================================================
// Repeated Solves Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, RepeatedSolvesDifferentRHS) {
  const int N = 4;
  DMatrix<real_t> A(this->kMemType, N, N);

  // Random-like matrix (column-major)
  A << 5.0, 1.0, 2.0, 1.0,  // Column 0
      2.0, 6.0, 1.0, 2.0,   // Column 1
      1.0, 2.0, 7.0, 1.0,   // Column 2
      2.0, 1.0, 2.0, 8.0;   // Column 3

  // Setup solver once
  LinearSolver<real_t> solver;
  solver.SetOperator(A);

  // Solve with multiple RHS
  for (int k = 0; k < 5; ++k) {
    DVector<real_t> b(this->kMemType, N);
    DVector<real_t> x(this->kMemType, N);

    // Different RHS each time
    real_t* b_data = b.HostWrite();
    for (int i = 0; i < N; ++i) {
      b_data[i] = static_cast<real_t>((k + 1) * (i + 1));
    }

    solver.Solve(b, x);

    // Verify
    real_t residual = ComputeResidual(A, x, b);
    EXPECT_LT(residual, 1e-10);
  }
}

// ============================================================================
// Multiple RHS Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, SolveMultipleRHS) {
  const int N = 3;
  const int M = 4;  // Number of RHS vectors
  DMatrix<real_t> A(this->kMemType, N, N);
  DMatrix<real_t> B(this->kMemType, N, M);
  DMatrix<real_t> X(this->kMemType, N, M);

  // Setup matrix
  A << 3.0, 1.0, 1.0,  // Column 0
      1.0, 4.0, 1.0,   // Column 1
      1.0, 1.0, 5.0;   // Column 2

  // Setup multiple RHS (column-major)
  B << 5.0, 6.0, 7.0,   // Column 0 (first RHS)
      6.0, 9.0, 7.0,    // Column 1 (second RHS)
      7.0, 7.0, 11.0,   // Column 2 (third RHS)
      10.0, 10.0, 10.0; // Column 3 (fourth RHS)

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.SolveMultiple(B, X);

  // Verify each column
  const real_t* A_data = A.Read(false);
  const real_t* B_data = B.Read(false);
  const real_t* X_data = X.Read(false);

  for (int k = 0; k < M; ++k) {
    // Compute residual for column k
    real_t residual_norm = 0;
    real_t b_norm = 0;

    for (int i = 0; i < N; ++i) {
      real_t Ax_i = 0;
      for (int j = 0; j < N; ++j) {
        Ax_i += A_data[j * N + i] * X_data[k * N + j];
      }
      real_t b_i = B_data[k * N + i];
      real_t r_i = Ax_i - b_i;
      residual_norm += r_i * r_i;
      b_norm += b_i * b_i;
    }

    real_t rel_residual = std::sqrt(residual_norm) / std::sqrt(b_norm + 1e-30);
    EXPECT_LT(rel_residual, 1e-10);
  }
}

// ============================================================================
// Convenience Function Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, ConvenienceFunction) {
  const int N = 3;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // Setup
  A << 2.0, 1.0, 1.0,
      1.0, 3.0, 1.0,
      1.0, 1.0, 4.0;
  b << 4.0, 5.0, 6.0;

  // Use convenience function
  Solve<real_t>(A, b, x);

  // Verify
  real_t residual = ComputeResidual(A, x, b);
  EXPECT_LT(residual, 1e-10);
}

// ============================================================================
// Options Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, ForceLUPMethod) {
  const int N = 3;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // SPD matrix
  A << 4.0, 1.0, 1.0,
      1.0, 4.0, 1.0,
      1.0, 1.0, 4.0;
  b << 6.0, 6.0, 6.0;

  // Force LUP method
  LinearSolverOptions opts;
  opts.method = SolverMethod::kLUP;

  LinearSolver<real_t> solver(opts);
  solver.SetOperator(A);
  solver.Solve(b, x);

  EXPECT_EQ(solver.GetMethod(), SolverMethod::kLUP);

  // Verify
  real_t residual = ComputeResidual(A, x, b);
  EXPECT_LT(residual, 1e-10);
}

TYPED_TEST(LinearSolverTest, ClearAndReuse) {
  const int N = 3;
  DMatrix<real_t> A1(this->kMemType, N, N);
  DMatrix<real_t> A2(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // First matrix
  A1 << 2.0, 1.0, 0.0,
       1.0, 3.0, 1.0,
       0.0, 1.0, 4.0;
  b << 3.0, 5.0, 5.0;

  LinearSolver<real_t> solver;
  solver.SetOperator(A1);
  solver.Solve(b, x);

  real_t residual1 = ComputeResidual(A1, x, b);
  EXPECT_LT(residual1, 1e-10);

  // Clear and reuse with different matrix
  solver.Clear();
  EXPECT_FALSE(solver.IsReady());

  A2 << 5.0, 1.0, 1.0,
       1.0, 6.0, 1.0,
       1.0, 1.0, 7.0;
  b << 7.0, 8.0, 9.0;

  solver.SetOperator(A2);
  solver.Solve(b, x);

  real_t residual2 = ComputeResidual(A2, x, b);
  EXPECT_LT(residual2, 1e-10);
}

// ============================================================================
// Float Type Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, FloatPrecision) {
  const int N = 3;
  DMatrix<float> A(this->kMemType, N, N);
  DVector<float> b(this->kMemType, N);
  DVector<float> x(this->kMemType, N);

  // Setup
  A << 3.0f, 1.0f, 1.0f,
      1.0f, 4.0f, 1.0f,
      1.0f, 1.0f, 5.0f;
  b << 5.0f, 6.0f, 7.0f;

  // Solve
  LinearSolver<float> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // Verify (looser tolerance for float)
  const float* A_data = A.Read(false);
  const float* x_data = x.Read(false);
  const float* b_data = b.Read(false);

  float residual_norm = 0;
  float b_norm = 0;

  for (int i = 0; i < N; ++i) {
    float Ax_i = 0;
    for (int j = 0; j < N; ++j) {
      Ax_i += A_data[j * N + i] * x_data[j];
    }
    float r_i = Ax_i - b_data[i];
    residual_norm += r_i * r_i;
    b_norm += b_data[i] * b_data[i];
  }

  float rel_residual = std::sqrt(residual_norm) / std::sqrt(b_norm + 1e-10f);
  EXPECT_LT(rel_residual, 1e-5f);
}

// ============================================================================
// Larger Matrix Tests
// ============================================================================

TYPED_TEST(LinearSolverTest, LargerMatrix10x10) {
  const int N = 10;
  DMatrix<real_t> A(this->kMemType, N, N);
  DVector<real_t> b(this->kMemType, N);
  DVector<real_t> x(this->kMemType, N);

  // Create diagonally dominant matrix
  real_t* A_data = A.HostWrite();
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < N; ++j) {
      if (i == j) {
        A_data[j * N + i] = static_cast<real_t>(N + 1);  // Strong diagonal
      } else {
        A_data[j * N + i] = 1.0;  // Off-diagonal
      }
    }
  }

  // Known solution: x = [1, 2, 3, ..., N]
  real_t* b_data = b.HostWrite();
  for (int i = 0; i < N; ++i) {
    real_t sum = 0;
    for (int j = 0; j < N; ++j) {
      sum += A_data[j * N + i] * static_cast<real_t>(j + 1);
    }
    b_data[i] = sum;
  }

  // Solve
  LinearSolver<real_t> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);

  // Verify solution
  const real_t* x_data = x.Read(false);
  for (int i = 0; i < N; ++i) {
    EXPECT_NEAR(x_data[i], static_cast<real_t>(i + 1), 1e-10);
  }
}

}  // namespace mdecpp
