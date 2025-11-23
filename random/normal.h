// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: random/normal.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_NORMAL_H_
#define MDECPP_NORMAL_H_

#include <type_traits>

#include "generic/core/concepts.h"
#include "generic/core/error.h"
#include "generic/array/marray.h"
#include "generic/array/mlayout.h"
#include "random/generator.h"

namespace mdecpp {

// Forward declaration
template <FloatingPoint T, typename Generator>
class RandomSampler;

/// @brief Multivariate normal distribution sampler
///
/// Generates samples from a multivariate normal distribution using
/// Cholesky decomposition of the covariance matrix.
///
/// @tparam T The floating-point type for samples
/// @tparam Generator The random number generator type
template <FloatingPoint T, typename Generator = NormalGenerator<T>>
class NormalSampler : public RandomSampler<T, Generator> {
 protected:
  using Base = RandomSampler<T, Generator>;
  DVector<T> mean_;        ///< Mean vector
  DMatrix<T> covariance_;  ///< Covariance matrix
  DMatrix<T> transform_;   ///< Cholesky decomposition (lower triangular)

 public:
  /// @brief Constructor with mean vector and covariance matrix
  /// @param mean Mean vector (DVector)
  /// @param covariance Covariance matrix (DMatrix)
  NormalSampler(const DVector<T>& mean, const DMatrix<T>& covariance)
      : Base(),
        mean_(mean),
        covariance_(covariance),
        transform_(mean.GetSize(), mean.GetSize()) {
    MDECPP_VERIFY(covariance.GetExtent(0) == covariance.GetExtent(1),
                  "Covariance matrix must be square");
    MDECPP_VERIFY(mean.GetSize() == covariance.GetExtent(0),
                  "Mean and covariance dimensions must match");
    ComputeCholesky();
  }

  /// @brief Constructor with external generator
  /// @param generator Pointer to external generator
  /// @param mean Mean vector (DVector)
  /// @param covariance Covariance matrix (DMatrix)
  NormalSampler(Generator* generator, const DVector<T>& mean,
                const DMatrix<T>& covariance)
      : Base(generator),
        mean_(mean),
        covariance_(covariance),
        transform_(mean.GetSize(), mean.GetSize()) {
    MDECPP_VERIFY(covariance.GetExtent(0) == covariance.GetExtent(1),
                  "Covariance matrix must be square");
    MDECPP_VERIFY(mean.GetSize() == covariance.GetExtent(0),
                  "Mean and covariance dimensions must match");
    ComputeCholesky();
  }

  /// @brief Sample into a 1D buffer (vector)
  /// @tparam Buffer TensorLike type (must be 1D)
  /// @param buffer Output buffer for samples
  template <TensorLike Buffer>
    requires(Buffer::GetRank() == 1)
  void Sample(Buffer& buffer) {
    const int m = buffer.GetSize();
    const int n = mean_.GetSize();

    MDECPP_VERIFY(n == 1, "Use 2D Sample for multivariate distribution");

    // 1D case: scalar normal
    for (int i = 0; i < m; ++i) {
      T z = this->generator_->Next();
      buffer[i] = mean_[0] + transform_[0] * z;
    }
  }

  /// @brief Sample into a 2D buffer (matrix)
  /// @tparam Buffer TensorLike type (must be 2D)
  /// @param buffer Output buffer for samples (matrix)
  template <TensorLike Buffer>
    requires(Buffer::GetRank() == 2)
  void Sample(Buffer& buffer) {
    if constexpr (std::is_same_v<DefaultLayout, LayoutLeft>) {
      const int m = buffer.GetExtent(0);  // Number of samples
      const int n = buffer.GetExtent(1);  // Dimension

      MDECPP_VERIFY(n <= mean_.GetSize(),
                    "Buffer dimension exceeds distribution dimension");

      // Generate m samples of n-dimensional vectors
      for (int i = 0; i < m; ++i) {
        // Generate standard normal samples
        DVector<T> z(n);
        for (int k = 0; k < n; ++k) {
          z[k] = this->generator_->Next();
        }
        // Transform: x = mean + L * z (L is lower triangular)
        for (int j = 0; j < n; ++j) {
          T sum = 0.0;
          for (int k = 0; k <= j; ++k) {
            sum += transform_(j, k) * z[k];
          }
          buffer(i, j) = mean_[j] + sum;
        }
      }
    } else {
      const int m = buffer.GetExtent(1);  // Dimension
      const int n = buffer.GetExtent(0);  // Number of samples

      MDECPP_VERIFY(m <= mean_.GetSize(),
                    "Buffer dimension exceeds distribution dimension");

      // Generate n samples of m-dimensional vectors
      for (int i = 0; i < n; ++i) {
        // Generate standard normal samples
        DVector<T> z(m);
        for (int k = 0; k < m; ++k) {
          z[k] = this->generator_->Next();
        }
        // Transform: x = mean + L * z (L is lower triangular)
        for (int j = 0; j < m; ++j) {
          T sum = 0.0;
          for (int k = 0; k <= j; ++k) {
            sum += transform_(j, k) * z[k];
          }
          buffer(i, j) = mean_[j] + sum;
        }
      }
    }
  }

 private:
  /// @brief Compute Cholesky decomposition of covariance matrix
  ///
  /// Computes L such that \Sigma = L * L^T where L is lower triangular.
  /// Uses column-major storage for both input and output.
  void ComputeCholesky() {
    if constexpr (std::is_same_v<DefaultLayout, LayoutRight>) {
      const int n = mean_.GetSize();
      transform_.SetZeros();
      // Cholesky-Banachiewicz algorithm (column-major)
      for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
          T sum = 0.0;
          for (int k = 0; k < j; ++k) {
            // L(i,k) * L(j,k) in column-major: L(i,k) * L(j,k)
            sum += transform_(i, k) * transform_(j, k);
          }
          if (i == j) {
            // Diagonal element: L(j,j) = sqrt(\Sigma(j,j) - sum)
            transform_(j, j) = std::sqrt(covariance_(j, j) - sum);
          } else {
            // Off-diagonal: L(i,j) = (\Sigma(i,j) - sum) / L(j,j)
            transform_(i, j) = (covariance_(i, j) - sum) / transform_(j, j);
          }
        }
      }
    } else {
      const int n = mean_.GetSize();
      transform_.SetZeros();
      // Cholesky-Banachiewicz algorithm (row-major)
      for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
          T sum = 0.0;
          for (int k = 0; k < j; ++k) {
            // L(i,k) * L(j,k) in row-major: L(k,i) * L(k,j)
            sum += transform_(k, i) * transform_(k, j);
          }
          if (i == j) {
            // Diagonal element: L(j,j) = sqrt(\Sigma(j,j) - sum)
            transform_(j, j) = std::sqrt(covariance_(j, j) - sum);
          } else {
            // Off-diagonal: L(i,j) = (\Sigma(i,j) - sum) / L(j,j)
            transform_(i, j) = (covariance_(i, j) - sum) / transform_(j, j);
          }
        }
      }
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_NORMAL_H_
