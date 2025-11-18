// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/spmarray.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GENERIC_SPMARRAY_H_
#define MDECPP_GENERIC_SPMARRAY_H_

/// @file spmarray.h
/// @brief Sparse multi-dimensional array
///
/// This module provides the SparseMArray<T, Shape, Format> class template,
/// a sparse array container that inherits common operations from MObject.
///
/// @par Architecture:
/// SparseMArray inherits from MObject<SparseMArray<T, Shape, Format>> using CRTP,
/// which provides all common arithmetic and reduction operations automatically.
///
/// @par Sparse Formats (to be implemented):
/// - COO (Coordinate format): (row, col, value) triplets
/// - CSR (Compressed Sparse Row): row pointers + column indices + values
/// - CSC (Compressed Sparse Column): column pointers + row indices + values
/// - BSR (Block Sparse Row): blocked version of CSR
/// - BSC (Block Sparse Column): blocked version of CSC
///
/// @par Storage:
/// SparseMArray uses UArray for flexible memory control instead of std::vector,
/// allowing heterogeneous computing support (CPU/GPU).
///
/// @par Current Status:
/// This is a placeholder for future sparse array implementation.
/// The basic structure is set up to inherit from MObject.

#include "generic/mobject.h"
#include "generic/typedefs.h"
#include "generic/mshape.h"
#include "generic/uarray.h"

namespace mdecpp {

/// @brief Sparse format tags
struct SparseCOO {};  ///< Coordinate (COO) format
struct SparseCSR {};  ///< Compressed Sparse Row (CSR) format
struct SparseCSC {};  ///< Compressed Sparse Column (CSC) format

/// @brief Sparse multi-dimensional array
///
/// SparseMArray provides sparse storage for multi-dimensional arrays.
/// It inherits all common operations from MObject via CRTP.
///
/// @tparam T Element type
/// @tparam Shape Shape type (e.g., MShape<kDynamicExtent, kDynamicExtent>)
/// @tparam Format Sparse storage format (default: SparseCOO)
///
/// @note This is currently a placeholder. Full implementation coming soon.
template <typename T, typename Shape, typename Format>
class SparseMArray : public MObject<SparseMArray<T, Shape, Format>> {
 public:
  /// Type aliases required by MObject
  using ValueType = T;
  using ShapeType = Shape;
  using FormatType = Format;

  /// Friend declaration for MObject to access private members
  friend class MObject<SparseMArray<T, Shape, Format>>;

  /// @brief Default constructor
  SparseMArray() : shape_(), nnz_(0) {}

  /// @brief Constructor with shape
  /// @param shape Shape of the sparse array
  explicit SparseMArray(const Shape& shape)
      : shape_(shape), nnz_(0) {
    // TODO: Initialize based on format
  }

  /// @brief Destructor
  ~SparseMArray() = default;

  // ==========================================================================
  // Required Interface for MObject
  // ==========================================================================

  /// @brief Get total number of elements (including zeros for sparse)
  inline int GetSize() const { return shape_.GetSize(); }

  /// @brief Get rank (number of dimensions)
  static constexpr int GetRank() { return Shape::GetRank(); }

  /// @brief Get extent along given dimension
  inline int GetExtent(int dim) const { return shape_.GetExtent(dim); }

  /// @brief Get const reference to shape
  inline const Shape& GetShape() const { return shape_; }

  // ==========================================================================
  // Memory Access Interface (required by MObject)
  // ==========================================================================

  /// @brief Get pointer to dense representation (const)
  /// @param on_dev If true, returns device pointer
  /// @note For sparse arrays, this may require conversion to dense format
  inline const T* Read(bool on_dev = false) const {
    // TODO: Implement conversion to dense or return dense cache
    (void)on_dev;
    return dense_cache_.Read(on_dev);
  }

  /// @brief Get pointer to dense representation (mutable, write-only)
  /// @param on_dev If true, returns device pointer
  inline T* Write(bool on_dev = false) {
    // TODO: Implement conversion to dense or return dense cache
    (void)on_dev;
    return dense_cache_.Write(on_dev);
  }

  /// @brief Get pointer to dense representation (mutable, read-write)
  /// @param on_dev If true, returns device pointer
  inline T* ReadWrite(bool on_dev = false) {
    // TODO: Implement conversion to dense or return dense cache
    (void)on_dev;
    return dense_cache_.ReadWrite(on_dev);
  }

  /// @brief Get read-only pointer to host data
  inline const T* HostRead() const { return dense_cache_.HostRead(); }

  /// @brief Get write-only pointer to host data
  inline T* HostWrite() { return dense_cache_.HostWrite(); }

  /// @brief Get read-write pointer to host data
  inline T* HostReadWrite() { return dense_cache_.HostReadWrite(); }

  /// @brief Query whether object uses device memory
  inline bool UseDevice() const { return use_device_; }

  /// @brief Set device usage
  inline void UseDevice(bool use_dev) { use_device_ = use_dev; }

  // ==========================================================================
  // Sparse-Specific Interface (to be implemented)
  // ==========================================================================

  /// @brief Get number of non-zero elements
  inline int GetNNZ() const { return nnz_; }

  /// @brief Get sparsity ratio (nnz / total_size)
  inline double GetSparsity() const {
    const int total = GetSize();
    return (total > 0) ? static_cast<double>(nnz_) / total : 0.0;
  }

  /// @brief Reserve space for non-zero elements
  /// @param capacity Expected number of non-zeros
  inline void Reserve(int capacity) {
    // TODO: Implement based on format
    (void)capacity;
  }

  /// @brief Clear all elements
  inline void Clear() {
    nnz_ = 0;
    // TODO: Clear format-specific storage
  }

 private:
  Shape shape_;          ///< Shape of the sparse array
  int nnz_;              ///< Number of non-zero elements
  bool use_device_;      ///< Whether to use device memory

  // Dense cache for MObject interface compatibility
  // TODO: Make this lazy and on-demand
  Memory<T> dense_cache_;

  // Format-specific storage using UArray instead of std::vector
  // TODO: Specialize based on Format template parameter

  // For COO format:
  // UArray<int> row_indices_;    ///< Row indices of non-zeros
  // UArray<int> col_indices_;    ///< Column indices of non-zeros
  // UArray<T> values_;           ///< Non-zero values

  // For CSR format:
  // UArray<int> row_ptr_;        ///< Row pointers
  // UArray<int> col_indices_;    ///< Column indices
  // UArray<T> values_;           ///< Non-zero values

  // For CSC format:
  // UArray<int> col_ptr_;        ///< Column pointers
  // UArray<int> row_indices_;    ///< Row indices
  // UArray<T> values_;           ///< Non-zero values
};

}  // namespace mdecpp

// Include implementation
#include "generic/spmarray_impl.h"

#endif  // MDECPP_GENERIC_SPMARRAY_H_
