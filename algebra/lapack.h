// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/lapack.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_LAPACK_H_
#define MDECPP_LAPACK_H_

/// @file lapack.h
/// @brief Linear algebra solver with automatic method selection
///
/// This module provides a unified LinearSolver class that automatically
/// selects the optimal solving strategy based on matrix properties:
/// - Matrix size and sparsity
/// - Symmetry and positive definiteness
/// - Available backends (native, Eigen, MKL)
///
/// @par Design Philosophy:
/// The solver uses a stateful design with factorization caching for efficient
/// repeated solves with the same coefficient matrix. It follows these steps:
/// 1. Analyze matrix properties (size, structure, condition)
/// 2. Select optimal decomposition method
/// 3. Cache factorization for reuse
/// 4. Solve using forward/backward substitution
///
/// @par Solver Selection Strategy:
/// - Small dense matrices (N < threshold): Direct LUP decomposition
/// - Large dense matrices: Eigen's PartialPivLU or LDLT (if SPD)
/// - Sparse matrices: Eigen's SparseLU or SimplicialLDLT (if SPD)
///
/// @par Example - Basic usage:
/// @code
/// DMatrix<real_t> A(N, N);  // Coefficient matrix
/// DVector<real_t> b(N);     // Right-hand side
/// DVector<real_t> x(N);     // Solution
///
/// LinearSolver<real_t> solver;
/// solver.SetOperator(A);    // Analyze and factorize
/// solver.Solve(b, x);       // Solve for x
/// @endcode
///
/// @par Example - Repeated solves:
/// @code
/// LinearSolver<real_t> solver;
/// solver.SetOperator(A);    // Factorize once
///
/// for (int i = 0; i < num_rhs; ++i) {
///   solver.Solve(b[i], x[i]);  // Reuse factorization
/// }
/// @endcode

#include <cmath>
#include <memory>
#include <type_traits>
#include "generic/core/error.h"
#include "generic/core/typedefs.h"
#include "generic/array/marray.h"
#include "algebra/decomp.h"

#ifdef MDECPP_USE_EIGEN
#include <Eigen/Dense>
#include <Eigen/Sparse>
#ifdef MDECPP_USE_MKL
#define EIGEN_USE_MKL_ALL
#include "mkl.h"
#endif
#endif

namespace mdecpp {

// ============================================================================
// Enums and Configuration
// ============================================================================

/// @brief Linear solver method types
enum class SolverMethod {
  kAuto,       ///< Automatic selection based on matrix properties
  kLUP,        ///< LU decomposition with partial pivoting (native)
  kCholesky,   ///< Cholesky decomposition (for SPD matrices)
  kLDLT,       ///< LDLT decomposition (for symmetric matrices)
  kQR,         ///< QR decomposition
  kEigenLU,    ///< Eigen's PartialPivLU (requires MDECPP_USE_EIGEN)
  kEigenLDLT,  ///< Eigen's LDLT (requires MDECPP_USE_EIGEN)
};

/// @brief Solver status flags
enum class SolverStatus {
  kUninitialized,  ///< No operator set
  kAnalyzed,       ///< Matrix analyzed, method selected
  kFactorized,     ///< Factorization complete, ready to solve
  kSingular,       ///< Matrix detected as singular
  kFailed,         ///< Solver failed
};

/// @brief Linear solver configuration options
struct LinearSolverOptions {
  /// Threshold for switching between direct and iterative methods
  int direct_threshold = 1000;

  /// Tolerance for singularity detection
  real_t singularity_tol = 1e-14;

  /// Whether to force a specific method (default: auto)
  SolverMethod method = SolverMethod::kAuto;

  /// Whether to check for symmetry
  bool check_symmetry = true;

  /// Whether to check for positive definiteness
  bool check_spd = true;
};

// ============================================================================
// LinearSolver Class
// ============================================================================

/// @brief Adaptive linear solver with automatic method selection
///
/// LinearSolver provides a unified interface for solving linear systems Ax = b.
/// It automatically detects matrix properties and selects the optimal solving
/// strategy. The solver caches factorizations for efficient repeated solves.
///
/// @tparam T Scalar type (float, double)
///
/// @par Thread Safety:
/// The solver is NOT thread-safe. Each thread should use its own instance.
///
/// @par Memory Management:
/// The solver stores a copy of the factorized matrix internally.
/// Call Clear() to release memory when done.
template <typename T>
class LinearSolver {
 public:
  // --------------------------------------------------------------------------
  // Constructors and Destructor
  // --------------------------------------------------------------------------

  /// @brief Default constructor with default options
  LinearSolver() : options_(), status_(SolverStatus::kUninitialized) {}

  /// @brief Constructor with custom options
  /// @param options Solver configuration options
  explicit LinearSolver(const LinearSolverOptions& options)
      : options_(options), status_(SolverStatus::kUninitialized) {}

  /// @brief Destructor
  ~LinearSolver() = default;

  // Disable copy (solver owns factorization data)
  LinearSolver(const LinearSolver&) = delete;
  LinearSolver& operator=(const LinearSolver&) = delete;

  // Enable move
  LinearSolver(LinearSolver&&) = default;
  LinearSolver& operator=(LinearSolver&&) = default;

  // --------------------------------------------------------------------------
  // Configuration
  // --------------------------------------------------------------------------

  /// @brief Set solver options
  /// @param options New configuration options
  /// @note This clears any cached factorization
  void SetOptions(const LinearSolverOptions& options) {
    options_ = options;
    Clear();
  }

  /// @brief Get current solver options
  /// @return Reference to current options
  const LinearSolverOptions& GetOptions() const { return options_; }

  /// @brief Force a specific solving method
  /// @param method The method to use
  /// @note This clears any cached factorization
  void SetMethod(SolverMethod method) {
    options_.method = method;
    Clear();
  }

  // --------------------------------------------------------------------------
  // Operator Setup
  // --------------------------------------------------------------------------

  /// @brief Set the coefficient matrix (operator) for the linear system
  ///
  /// This method analyzes the matrix properties and computes the factorization.
  /// The factorization is cached for subsequent Solve() calls.
  ///
  /// @param A The coefficient matrix (must be square)
  /// @note The matrix is copied internally
  /// @throws MDECPP_ABORT if matrix is not square or is singular
  template <typename Matrix>
  void SetOperator(const Matrix& A);

  /// @brief Check if the solver has a valid factorization
  /// @return true if ready to solve
  bool IsReady() const { return status_ == SolverStatus::kFactorized; }

  /// @brief Get current solver status
  /// @return Current status
  SolverStatus GetStatus() const { return status_; }

  /// @brief Get the selected solving method
  /// @return The method being used
  SolverMethod GetMethod() const { return selected_method_; }

  /// @brief Get the matrix dimension
  /// @return Matrix size N (for N x N matrix)
  int GetSize() const { return size_; }

  // --------------------------------------------------------------------------
  // Solving
  // --------------------------------------------------------------------------

  /// @brief Solve the linear system Ax = b
  ///
  /// Uses the cached factorization to solve for x.
  /// SetOperator() must be called before this method.
  ///
  /// @param b Right-hand side vector (length N)
  /// @param x Output solution vector (length N)
  /// @throws MDECPP_ABORT if solver is not ready or dimensions mismatch
  template <typename Vector>
  void Solve(const Vector& b, Vector& x) const;

  /// @brief Solve the linear system Ax = b (returns solution)
  ///
  /// Convenience method that allocates and returns the solution.
  ///
  /// @param b Right-hand side vector (length N)
  /// @return Solution vector x
  template <typename Vector>
  Vector Solve(const Vector& b) const;

  /// @brief Solve with multiple right-hand sides: AX = B
  ///
  /// @param B Right-hand side matrix (N x M)
  /// @param X Output solution matrix (N x M)
  template <typename Matrix>
  void SolveMultiple(const Matrix& B, Matrix& X) const;

  // --------------------------------------------------------------------------
  // Utilities
  // --------------------------------------------------------------------------

  /// @brief Clear cached factorization and reset solver
  void Clear() {
    status_ = SolverStatus::kUninitialized;
    size_ = 0;
    // Reset arrays by assigning empty instances
    lup_A_ = DMatrix<T>();
    lup_P_ = DVector<int>();
#ifdef MDECPP_USE_EIGEN
    eigen_lu_.reset();
    eigen_ldlt_.reset();
#endif
  }

 private:
  // --------------------------------------------------------------------------
  // Private Methods
  // --------------------------------------------------------------------------

  /// @brief Analyze matrix and select optimal method
  template <typename Matrix>
  void Analyze(const Matrix& A);

  /// @brief Check if matrix is symmetric
  template <typename Matrix>
  bool IsSymmetric(const Matrix& A, T tol = 1e-10) const;

  /// @brief Check if matrix is positive definite (heuristic)
  template <typename Matrix>
  bool IsPositiveDefinite(const Matrix& A) const;

  /// @brief Factorize using native LUP
  template <typename Matrix>
  void FactorizeLUP(const Matrix& A);

#ifdef MDECPP_USE_EIGEN
  /// @brief Factorize using Eigen's LU
  template <typename Matrix>
  void FactorizeEigenLU(const Matrix& A);

  /// @brief Factorize using Eigen's LDLT
  template <typename Matrix>
  void FactorizeEigenLDLT(const Matrix& A);
#endif

  // --------------------------------------------------------------------------
  // Member Data
  // --------------------------------------------------------------------------

  LinearSolverOptions options_;
  SolverStatus status_;
  SolverMethod selected_method_ = SolverMethod::kAuto;
  int size_ = 0;

  // Native LUP storage
  DMatrix<T> lup_A_;    ///< In-place LUP factorization
  DVector<int> lup_P_;  ///< Permutation vector

#ifdef MDECPP_USE_EIGEN
  // Eigen solver storage
  using EigenMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using EigenVector = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  std::unique_ptr<Eigen::PartialPivLU<EigenMatrix>> eigen_lu_;
  std::unique_ptr<Eigen::LDLT<EigenMatrix>> eigen_ldlt_;
  EigenMatrix eigen_A_;  ///< Copy for Eigen solvers
#endif
};

// ============================================================================
// Template Implementations
// ============================================================================

template <typename T>
template <typename Matrix>
void LinearSolver<T>::SetOperator(const Matrix& A) {
  // Validate input
  MDECPP_ASSERT(A.GetRank() == 2, "A must be a 2D matrix");
  MDECPP_ASSERT(A.GetExtent(0) == A.GetExtent(1), "A must be square");

  size_ = A.GetExtent(0);
  MDECPP_ASSERT(size_ > 0, "Matrix must have positive dimension");

  // Analyze matrix and select method
  Analyze(A);

  // Perform factorization based on selected method
  switch (selected_method_) {
    case SolverMethod::kLUP:
      FactorizeLUP(A);
      break;
#ifdef MDECPP_USE_EIGEN
    case SolverMethod::kEigenLU:
      FactorizeEigenLU(A);
      break;
    case SolverMethod::kEigenLDLT:
      FactorizeEigenLDLT(A);
      break;
#endif
    default:
      // Fall back to native LUP
      FactorizeLUP(A);
      break;
  }
}

template <typename T>
template <typename Matrix>
void LinearSolver<T>::Analyze(const Matrix& A) {
  // If method is forced, use it directly
  if (options_.method != SolverMethod::kAuto) {
    selected_method_ = options_.method;
    status_ = SolverStatus::kAnalyzed;
    return;
  }

  // Auto-select based on matrix properties
  bool use_native = true;

#ifdef MDECPP_USE_EIGEN
  // Use Eigen for larger matrices
  if (size_ > options_.direct_threshold) {
    use_native = false;
  }
#endif

  if (use_native) {
    selected_method_ = SolverMethod::kLUP;
  } else {
#ifdef MDECPP_USE_EIGEN
    // Check for symmetric positive definite
    if (options_.check_symmetry && options_.check_spd) {
      if (IsSymmetric(A) && IsPositiveDefinite(A)) {
        selected_method_ = SolverMethod::kEigenLDLT;
        status_ = SolverStatus::kAnalyzed;
        return;
      }
    }
    selected_method_ = SolverMethod::kEigenLU;
#else
    selected_method_ = SolverMethod::kLUP;
#endif
  }

  status_ = SolverStatus::kAnalyzed;
}

template <typename T>
template <typename Matrix>
bool LinearSolver<T>::IsSymmetric(const Matrix& A, T tol) const {
  const int N = A.GetExtent(0);
  const T* data = A.HostRead();

  // Column-major: A(i,j) = data[j*N + i]
  for (int i = 0; i < N; ++i) {
    for (int j = i + 1; j < N; ++j) {
      T aij = data[j * N + i];  // A(i,j)
      T aji = data[i * N + j];  // A(j,i)
      if (std::abs(aij - aji) > tol * (std::abs(aij) + std::abs(aji) + 1)) {
        return false;
      }
    }
  }
  return true;
}

template <typename T>
template <typename Matrix>
bool LinearSolver<T>::IsPositiveDefinite(const Matrix& A) const {
  const int N = A.GetExtent(0);
  const T* data = A.HostRead();

  // Quick check: diagonal elements must be positive
  for (int i = 0; i < N; ++i) {
    if (data[i * N + i] <= 0) {  // A(i,i)
      return false;
    }
  }

  // Gershgorin circle check for positive eigenvalues
  for (int i = 0; i < N; ++i) {
    T diag = data[i * N + i];
    T off_diag_sum = 0;
    for (int j = 0; j < N; ++j) {
      if (i != j) {
        off_diag_sum += std::abs(data[j * N + i]);  // |A(i,j)|
      }
    }
    if (diag <= off_diag_sum) {
      // Not strictly diagonally dominant, can't guarantee SPD
      // This is a heuristic - may miss some SPD matrices
      return false;
    }
  }
  return true;
}

template <typename T>
template <typename Matrix>
void LinearSolver<T>::FactorizeLUP(const Matrix& A) {
  // Allocate storage
  lup_A_.SetShape(DShape<2>(size_, size_));
  lup_P_.SetShape(DShape<1>(size_));

  // Copy A to lup_A_
  const T* src = A.HostRead();
  T* dst = lup_A_.HostWrite();
  for (int i = 0; i < size_ * size_; ++i) {
    dst[i] = src[i];
  }

  // Perform in-place LUP decomposition
  bool success = LUP(lup_A_, lup_P_);
  if (!success) {
    status_ = SolverStatus::kSingular;
    MDECPP_ABORT("LinearSolver: matrix is singular");
  }

  status_ = SolverStatus::kFactorized;
}

#ifdef MDECPP_USE_EIGEN
template <typename T>
template <typename Matrix>
void LinearSolver<T>::FactorizeEigenLU(const Matrix& A) {
  // Copy to Eigen matrix
  eigen_A_.resize(size_, size_);
  const T* src = A.HostRead();

  // Copy data (both use column-major by default)
  for (int j = 0; j < size_; ++j) {
    for (int i = 0; i < size_; ++i) {
      eigen_A_(i, j) = src[j * size_ + i];
    }
  }

  // Compute LU factorization
  eigen_lu_ = std::make_unique<Eigen::PartialPivLU<EigenMatrix>>(eigen_A_);

  status_ = SolverStatus::kFactorized;
}

template <typename T>
template <typename Matrix>
void LinearSolver<T>::FactorizeEigenLDLT(const Matrix& A) {
  // Copy to Eigen matrix
  eigen_A_.resize(size_, size_);
  const T* src = A.HostRead();

  // Copy data (both use column-major by default)
  for (int j = 0; j < size_; ++j) {
    for (int i = 0; i < size_; ++i) {
      eigen_A_(i, j) = src[j * size_ + i];
    }
  }

  // Compute LDLT factorization
  eigen_ldlt_ = std::make_unique<Eigen::LDLT<EigenMatrix>>(eigen_A_);

  if (eigen_ldlt_->info() != Eigen::Success) {
    status_ = SolverStatus::kFailed;
    MDECPP_ABORT("LinearSolver: LDLT factorization failed");
  }

  status_ = SolverStatus::kFactorized;
}
#endif

template <typename T>
template <typename Vector>
void LinearSolver<T>::Solve(const Vector& b, Vector& x) const {
  MDECPP_ASSERT(status_ == SolverStatus::kFactorized,
                "Solver not ready. Call SetOperator() first.");
  MDECPP_ASSERT(b.GetSize() == size_, "RHS dimension mismatch");
  MDECPP_ASSERT(x.GetSize() == size_, "Solution dimension mismatch");

  switch (selected_method_) {
    case SolverMethod::kLUP: {
      // Use native LUP solve
      LUPSolve(lup_A_, lup_P_, b, x);
      break;
    }
#ifdef MDECPP_USE_EIGEN
    case SolverMethod::kEigenLU: {
      // Copy b to Eigen vector
      EigenVector eigen_b(size_);
      const T* b_data = b.HostRead();
      for (int i = 0; i < size_; ++i) {
        eigen_b(i) = b_data[i];
      }

      // Solve
      EigenVector eigen_x = eigen_lu_->solve(eigen_b);

      // Copy result back
      T* x_data = x.HostWrite();
      for (int i = 0; i < size_; ++i) {
        x_data[i] = eigen_x(i);
      }
      break;
    }
    case SolverMethod::kEigenLDLT: {
      // Copy b to Eigen vector
      EigenVector eigen_b(size_);
      const T* b_data = b.HostRead();
      for (int i = 0; i < size_; ++i) {
        eigen_b(i) = b_data[i];
      }

      // Solve
      EigenVector eigen_x = eigen_ldlt_->solve(eigen_b);

      // Copy result back
      T* x_data = x.HostWrite();
      for (int i = 0; i < size_; ++i) {
        x_data[i] = eigen_x(i);
      }
      break;
    }
#endif
    default:
      MDECPP_ABORT("LinearSolver: unsupported method");
  }
}

template <typename T>
template <typename Vector>
Vector LinearSolver<T>::Solve(const Vector& b) const {
  Vector x(size_);
  Solve(b, x);
  return x;
}

template <typename T>
template <typename Matrix>
void LinearSolver<T>::SolveMultiple(const Matrix& B, Matrix& X) const {
  MDECPP_ASSERT(status_ == SolverStatus::kFactorized,
                "Solver not ready. Call SetOperator() first.");
  MDECPP_ASSERT(B.GetExtent(0) == size_, "RHS row dimension mismatch");

  const int num_rhs = B.GetExtent(1);
  MDECPP_ASSERT(X.GetExtent(0) == size_ && X.GetExtent(1) == num_rhs,
                "Solution dimension mismatch");

  // Solve column by column
  // TODO: Optimize for Eigen backend using matrix solve
  using VectorType = DVector<T>;
  VectorType b_col(size_);
  VectorType x_col(size_);

  const T* B_data = B.HostRead();
  T* X_data = X.HostWrite();

  for (int k = 0; k < num_rhs; ++k) {
    // Extract column k of B
    T* b_data = b_col.HostWrite();
    for (int i = 0; i < size_; ++i) {
      b_data[i] = B_data[k * size_ + i];  // B(i, k) in column-major
    }

    // Solve
    Solve(b_col, x_col);

    // Store in column k of X
    const T* x_data = x_col.HostRead();
    for (int i = 0; i < size_; ++i) {
      X_data[k * size_ + i] = x_data[i];  // X(i, k) in column-major
    }
  }
}

// ============================================================================
// Convenience Functions
// ============================================================================

/// @brief Solve a linear system Ax = b (one-shot, no caching)
///
/// This is a convenience function for single solves without reuse.
/// For repeated solves with the same matrix, use LinearSolver directly.
///
/// @tparam T Scalar type
/// @param A Coefficient matrix (N x N)
/// @param b Right-hand side vector (length N)
/// @param x Output solution vector (length N)
///
/// @par Example:
/// @code
/// DMatrix<real_t> A(N, N);
/// DVector<real_t> b(N), x(N);
/// // ... initialize A and b ...
/// mdecpp::Solve(A, b, x);
/// @endcode
template <typename T, typename Matrix, typename Vector>
void Solve(const Matrix& A, const Vector& b, Vector& x) {
  LinearSolver<T> solver;
  solver.SetOperator(A);
  solver.Solve(b, x);
}

/// @brief Solve a linear system and return solution (one-shot)
///
/// @tparam T Scalar type
/// @param A Coefficient matrix (N x N)
/// @param b Right-hand side vector (length N)
/// @return Solution vector x
template <typename T, typename Matrix, typename Vector>
Vector Solve(const Matrix& A, const Vector& b) {
  LinearSolver<T> solver;
  solver.SetOperator(A);
  return solver.Solve(b);
}

}  // namespace mdecpp

#endif  // MDECPP_LAPACK_H_
