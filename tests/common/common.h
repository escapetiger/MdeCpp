// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/common/common.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_TESTS_COMMON_COMMON_H_
#define MDECPP_TESTS_COMMON_COMMON_H_

/// @file common.h
/// @brief Common test utilities and fixtures for all MdeCpp tests
///
/// This header provides shared test infrastructure that works uniformly
/// across both CPU (host memory) and GPU (device memory) tests using
/// GoogleTest's typed test framework.

#include <gtest/gtest.h>
#include "generic/marray.h"

// ============================================================================
// Memory Type Tags for Typed Tests
// ============================================================================

using mdecpp::MemoryType;

/// @brief Tag for CPU (host) memory tests
struct CPU {
  static constexpr MemoryType value = MemoryType::kHost;
  static constexpr const char* name = "CPU";
};

#ifdef MDECPP_USE_CUDA
/// @brief Tag for GPU (device) memory tests
struct GPU {
  static constexpr MemoryType value = MemoryType::kDevice;
  static constexpr const char* name = "GPU";
};

/// @brief Test both CPU and GPU when CUDA is enabled
using AllMemoryTypes = ::testing::Types<CPU, GPU>;
#else
/// @brief Test only CPU when CUDA is disabled
using AllMemoryTypes = ::testing::Types<CPU>;
#endif

namespace mdecpp {

// ============================================================================
// Base Test Fixture Template
// ============================================================================

/// @brief Base test fixture for all cross-backend tests
/// @tparam MemType Memory type configuration (CPU or GPU)
///
/// This fixture provides helper methods to create arrays with the appropriate
/// memory type, allowing the same test code to run on both CPU and GPU.
template <typename MemType>
class BackendTest : public ::testing::Test {
 protected:
  /// @brief The memory type for this test instance
  static constexpr MemoryType kMemType = MemType::value;

  /// @brief Create a 1D array with the specified memory type
  template <typename T>
  DVector<T> CreateVector() {
    return DVector<T>(kMemType);
  }

  /// @brief Create a 1D array with the specified memory type
  template <typename T>
  DVector<T> CreateVector(int size) {
    return DVector<T>(kMemType, size);
  }

  /// @brief Create a 2D array (matrix) with the specified memory type
  template <typename T>
  DMatrix<T> CreateMatrix(int rows, int cols) {
    return DMatrix<T>(kMemType, rows, cols);
  }

  /// @brief Create a 3D array with the specified memory type
  template <typename T>
  DTensor<T, 3> Create3DArray(int dim0, int dim1, int dim2) {
    return DTensor<T, 3>(kMemType, dim0, dim1, dim2);
  }

  /// @brief Initialize 1D array from host data
  template <typename T>
  void InitVector(DVector<T>& vec, const T* data) {
    vec.CopyFromHost(data);
  }

  /// @brief Initialize 2D array from host data (column-major)
  template <typename T>
  void InitMatrix(DMatrix<T>& mat, const T* data) {
    mat.CopyFromHost(data);
  }

  /// @brief Initialize 3D array from host data
  template <typename T>
  void Init3DArray(DTensor<T, 3>& arr, const T* data) {
    arr.CopyFromHost(data);
  }
};

}  // namespace mdecpp

#endif  // MDECPP_TESTS_COMMON_COMMON_H_
