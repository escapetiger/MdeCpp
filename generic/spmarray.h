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
/// @brief Sparse multi-dimensional array with layout-based compression
///
/// This module provides the SparseMArray<T, Shape, Layout> class template,
/// a sparse array container following the same design pattern as DenseMArray.
///
/// @par Architecture:
/// SparseMArray<T, Shape, Layout> follows the same template pattern as
/// DenseMArray:
/// - T: Element type
/// - Shape: MShape for compile-time or runtime dimensionality
/// - Layout: SparseLayoutLeft (CSC), SparseLayoutRight (CSR), or
/// SparseLayoutStride (COO)
///
/// @par Design Philosophy:
/// - Consistent with DenseMArray template signature
/// - Layout policies encapsulate compression strategy (CSR/CSC/COO)
/// - Can be constructed from COO triplets, then compressed to CSR/CSC
/// - Inherits common operations from MObject via CRTP
///
/// @par Sparse Layouts:
/// - SparseLayoutLeft: Column-major compression (CSC format)
/// - SparseLayoutRight: Row-major compression (CSR format)
/// - SparseLayoutStride: Coordinate format (COO) for construction
/// - DefaultSparseLayout: SparseLayoutLeft or SparseLayoutRight based on
/// MDECPP_USE_ROW_MAJOR
///
/// @par Storage:
/// - Uses UArray for memory management (supports CPU/GPU)
/// - Layout::Map encapsulates format-specific storage (row_ptr/col_ptr/indices)
/// - Separate values_ array for non-zero values
///
/// @par Usage Pattern:
/// 1. Construct with SparseLayoutStride (COO) for easy insertion
/// 2. Call Compress() to convert to SparseLayoutLeft/Right (CSC/CSR)
/// 3. Use MObject interface for arithmetic operations
///
/// @par Example:
/// @code
/// // Construct sparse matrix in COO format
/// mdecpp::SparseMArray<double, mdecpp::DShape<2>, mdecpp::SparseLayoutStride>
/// coo_mat(
///     mdecpp::DShape<2>(100, 100));
/// coo_mat.Insert(10, 20, 3.14);
/// coo_mat.Insert(50, 30, 2.71);
/// coo_mat.Finalize();  // Sort triplets
///
/// // Convert to CSR for efficient operations
/// mdecpp::SparseMArray<double, mdecpp::DShape<2>, mdecpp::SparseLayoutRight>
/// csr_mat =
///     coo_mat.ToLayout<mdecpp::SparseLayoutRight>();
///
/// // Or use default sparse layout
/// mdecpp::SparseMArray<double, mdecpp::DShape<2>> mat(mdecpp::DShape<2>(100,
/// 100));
/// @endcode

#include <algorithm>
#include <vector>
#include <utility>

#include "generic/mobject.h"
#include "generic/typedefs.h"
#include "generic/mshape.h"
#include "generic/spmlayout.h"
#include "generic/uarray.h"
#include "generic/error.h"

namespace mdecpp {

// ==========================================================================
// Tuple Structures for Sparse Array Construction
// ==========================================================================

/// @brief N-dimensional tuple for sparse array construction
///
/// Stores indices in all dimensions plus a value.
/// Used for constructing sparse arrays from coordinate format.
///
/// @tparam T Element type
template <typename T>
struct SparseTuple {
  UArray<int> indices;  ///< Indices in all dimensions
  T value;              ///< Non-zero value

  /// @brief Default constructor
  SparseTuple() : indices(), value(T(0)) {}

  /// @brief Constructor with UArray indices and value
  /// @param idx UArray of indices (size = rank)
  /// @param v Value
  SparseTuple(const UArray<int>& idx, const T& v) : indices(idx), value(v) {}

  /// @brief Constructor with initializer list and value
  /// @param idx Initializer list of indices
  /// @param v Value
  SparseTuple(std::initializer_list<int> idx, const T& v)
      : indices(idx), value(v) {}

  /// @brief Comparison operator for sorting (lexicographic)
  bool operator<(const SparseTuple& other) const {
    const int size = indices.GetSize();
    const int other_size = other.indices.GetSize();
    if (size != other_size) {
      return size < other_size;
    }
    const int* data1 = indices.HostRead();
    const int* data2 = other.indices.HostRead();
    for (int i = 0; i < size; ++i) {
      if (data1[i] != data2[i]) {
        return data1[i] < data2[i];
      }
    }
    return false;
  }
};

// ==========================================================================
// SparseMArray Class Template
// ==========================================================================

/// @brief Sparse multi-dimensional array with layout-based compression
///
/// SparseMArray provides sparse storage with the same template signature
/// as DenseMArray, using Layout policies to determine compression format.
///
/// @tparam T Element type (must be trivial)
/// @tparam Shape Shape type (e.g., MShape<kDynamicExtent, kDynamicExtent>)
/// @tparam Layout Sparse layout policy (SparseLayoutLeft/Right/Stride)
///
/// @par Layout-Format Mapping:
/// - SparseLayoutLeft → Compress last dimension (CSC for 2D)
/// - SparseLayoutRight → Compress first dimension (CSR for 2D)
/// - SparseLayoutStride → COO (Coordinate) for arbitrary N-D
///
/// @note Supports arbitrary N-dimensional sparse arrays (rank >= 2).
template <typename T, typename Shape, typename Layout>
class SparseMArray : public MObject<SparseMArray<T, Shape, Layout>> {
 public:
  /// Type aliases
  using ValueType = T;
  using ShapeType = Shape;
  using LayoutType = Layout;
  using MapType = typename Layout::template Map<Shape>;

  /// Friend declaration for MObject to access private members
  friend class MObject<SparseMArray<T, Shape, Layout>>;

  /// Friend declarations for format conversion
  template <typename U, typename S, typename L>
  friend class SparseMArray;

  // ========== Constructors and Destructor ==========

  /// @brief Default constructor
  SparseMArray() : map_() {}

  /// @brief Constructor with shape
  /// @param shape Shape of the sparse array
  explicit SparseMArray(const Shape& shape) : map_(shape) {}

  /// @brief Constructor with shape and memory type
  /// @param shape Shape of the sparse array
  /// @param mt Memory type for allocation
  SparseMArray(const Shape& shape, MemoryType mt) : map_(shape) {
    values_ = UArray<T>(mt);
  }

  /// @brief Constructor with shape and capacity estimate
  /// @param shape Shape of the sparse array
  /// @param capacity Expected number of non-zeros
  SparseMArray(const Shape& shape, int capacity) : map_(shape) {
    Reserve(capacity);
  }

  /// @brief Destructor
  ~SparseMArray() = default;

  // ========== Required MObject Interface ==========

  /// @brief Get total number of elements (dense size, including zeros)
  inline int GetSize() const { return map_.GetSize(); }

  /// @brief Get rank (number of dimensions)
  static constexpr int GetRank() { return Shape::GetRank(); }

  /// @brief Get extent along given dimension
  inline int GetExtent(int dim) const { return map_.GetExtent(dim); }

  /// @brief Get const reference to shape
  inline const Shape& GetShape() const { return map_.GetShape(); }

  // ========== Sparse-Specific Interface ==========

  /// @brief Get number of non-zero elements
  inline int GetNNZ() const { return map_.GetNNZ(); }

  /// @brief Get sparsity ratio (nnz / total_size)
  inline double GetSparsity() const {
    const int total = GetSize();
    return (total > 0) ? static_cast<double>(GetNNZ()) / total : 0.0;
  }

  /// @brief Check if matrix is in compressed format
  inline bool IsCompressed() const { return map_.IsCompressed(); }

  /// @brief Get const reference to layout map
  inline const MapType& GetMap() const { return map_; }

  /// @brief Reserve space for non-zero elements
  /// @param capacity Expected number of non-zeros
  void Reserve(int capacity);

  /// @brief Clear all elements
  void Clear();

  /// @brief Insert a non-zero element with N-dimensional indices
  /// @param indices UArray of indices (size must equal rank)
  /// @param value Value to insert
  /// @note Only supported for SparseLayoutStride (COO format)
  void Insert(const UArray<int>& indices, const T& value);

  /// @brief Insert a non-zero element (2D convenience method)
  /// @param row Row index
  /// @param col Column index
  /// @param value Value to insert
  /// @note Only supported for SparseLayoutStride (COO format)
  void Insert(int row, int col, const T& value);

  /// @brief Set from tuples (N-dimensional interface)
  /// @tparam Iterator SparseTuple iterator type
  /// @param begin Iterator to first tuple
  /// @param end Iterator past last tuple
  template <typename Iterator>
  void SetFromTuples(Iterator begin, Iterator end);

  /// @brief Finalize matrix after insertion (sort and compress)
  void Finalize();

  /// @brief Compress the sparse matrix (layout-specific)
  void Compress();

  /// @brief Convert to different sparse layout
  /// @tparam TargetLayout Target sparse layout type
  /// @return New sparse array with target layout
  template <typename TargetLayout>
  SparseMArray<T, Shape, TargetLayout> ToLayout() const;

  /// @brief Get raw access to values array
  inline const UArray<T>& GetValues() const { return values_; }

  /// @brief Get mutable access to values array
  inline UArray<T>& GetValues() { return values_; }

 private:
  MapType map_;       ///< Layout map
  UArray<T> values_;  ///< Non-zero values

  MDECPP_STATIC_ASSERT(Trivial<T>,
                       "SparseMArray element type T must be a trivial type");
  MDECPP_STATIC_ASSERT(IsMShape<Shape>::value, "Shape must be an MShape type");
  MDECPP_STATIC_ASSERT(IsSparseLayout<Layout>::value,
                       "Layout must be a valid sparse layout type");
  MDECPP_STATIC_ASSERT(Shape::GetRank() >= 2,
                       "SparseMArray requires rank >= 2");
};

}  // namespace mdecpp

// Include implementation
#include "generic/spmarray_impl.h"

#endif  // MDECPP_GENERIC_SPMARRAY_H_
