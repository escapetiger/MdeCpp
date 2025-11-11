// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: generic/marray.h
// Author: Yi Cai
// ============================================================================

#ifndef MDECPP_MARRAY_H_
#define MDECPP_MARRAY_H_

/// @file marray.h
/// @brief Multi-dimensional array with heterogeneous memory support
///
/// This module provides the MArray<T, Shape, Layout> class template, an owning
/// container for multi-dimensional data with compile-time or runtime shape.
/// It integrates with MdeCpp's heterogeneous memory system for automatic
/// host/device synchronization.
///
/// @par Key Features:
/// - Compile-time or runtime dimensionality via Shape parameter
/// - Support for both static and dynamic extents (e.g., MShape<3> vs
/// MShape<kDynamicExtent>)
/// - Heterogeneous computing: CPU/GPU memory with automatic synchronization
/// - Flexible memory layouts: column-major (LayoutLeft) or row-major
/// (LayoutRight)
/// - Element-wise arithmetic operations (+, -, *, / with arrays and scalars)
/// - Multi-dimensional indexing: operator()(i, j, k) or linear indexing:
/// operator[](idx)
/// - Bounds checking in debug builds (MDECPP_ASSERT)
/// - Integration with Memory<T> for advanced memory management
/// - Serialization support (Save/Load)
///
/// @par Memory Management:
/// MArray uses Memory<T> internally for allocation and host/device sync:
/// - Automatic synchronization between host and device via Read/Write/ReadWrite
/// - Multiple memory types (kHost, kDevice, kManaged, kHost32, kHost64)
/// - Ownership tracking (owns data vs. wraps external pointers via MakeRef)
/// - Capacity management (Reserve for pre-allocation, avoids reallocation)
///
/// @par Shape and Layout:
/// - Shape: MShape<N1, N2, ...> where Ni is extent (kDynamicExtent for runtime)
/// - Layout: LayoutLeft (column-major, Fortran order) or LayoutRight
/// (row-major, C order)
/// - Example: MArray<double, MShape<3, 4>, LayoutLeft> is a 3x4 column-major
/// matrix
///
/// @par Type Requirements:
/// Element type T must be trivial (checked at compile-time via static_assert).
/// This ensures safe copying between host and device memory.
///
/// @par Common Type Aliases:
/// - VectorNd, MatrixNd: Dynamic-size double vectors/matrices
/// - Vector3d, Matrix3d: Static-size 3D double vectors/3x3 matrices
/// - VectorNf, MatrixNf: Dynamic-size float vectors/matrices
/// - VectorNi, MatrixNi: Dynamic-size int vectors/matrices
///
/// @par Usage Examples:
/// @code
/// // Dynamic-size 1D array (vector)
/// mdecpp::VectorNd vec(100);
/// vec = 0.0;                          // Set all elements to 0
/// vec[10] = 3.14;                     // Linear indexing
///
/// // Dynamic-size 2D array (matrix)
/// mdecpp::MatrixNd mat(3, 4);         // 3 rows, 4 columns
/// mat(1, 2) = 2.71;                   // Multi-dimensional indexing
///
/// // Static-size 3D vector
/// mdecpp::Vector3d v;
/// v = {1.0, 2.0, 3.0};
///
/// // Static-size 3x3 matrix
/// mdecpp::Matrix3d m;
/// m(0, 0) = 1.0;
///
/// // Arithmetic operations
/// mdecpp::VectorNd a(10), b(10);
/// a = 1.0;
/// b = 2.0;
/// mdecpp::VectorNd c = a + b;         // Element-wise addition
/// a *= 3.0;                           // Scalar multiplication
///
/// // GPU memory (CUDA)
/// mdecpp::VectorNd gpu_vec(mdecpp::MemoryType::kDevice, 1000);
/// gpu_vec.UseDevice(true);
/// const double* dev_ptr = gpu_vec.Read(true);  // Device pointer
///
/// // Non-owning reference
/// double data[10];
/// mdecpp::VectorNd ref;
/// ref.MakeRef(data, mdecpp::MShape<10>(), false);
///
/// // Serialization
/// mat.Save(std::cout);                // Save to stream
/// mat.Load(std::cin);                 // Load from stream
/// @endcode
///
/// @see MSpan for non-owning views with multi-dimensional indexing
/// @see Memory for underlying memory management
/// @see MShape for shape specification

#include <iostream>
#include <type_traits>
#include <initializer_list>
#include <utility>
#include <algorithm>

#include "generic/error.h"
#include "generic/memory.h"
#include "generic/device.h"
#include "generic/mspan.h"
#include "generic/forall.h"

namespace mdecpp {

template <typename T, typename Shape, typename Layout = LayoutLeft>
class MArray;

template <typename T, typename Shape, typename Layout>
void Swap(MArray<T, Shape, Layout>&, MArray<T, Shape, Layout>&);

/// @brief Multi-dimensional array with heterogeneous memory support
///
/// MArray<T, Shape, Layout> is an owning container for multi-dimensional data
/// that integrates with MdeCpp's Memory system, providing automatic host/device
/// synchronization. It supports both compile-time and runtime shape
/// specification.
///
/// @tparam T Element type (must be trivial/POD type)
/// @tparam Shape Shape type (e.g., MShape<3, 4> or MShape<kDynamicExtent>)
/// @tparam Layout Memory layout (LayoutLeft for column-major, LayoutRight for
/// row-major)
///
/// @par Growth Strategy:
/// When capacity is exceeded during SetShape(), the array grows to
/// max(requested_size, 2*capacity). Use Reserve() to preallocate and avoid
/// repeated reallocations.
///
/// @par Ownership:
/// - Owning: MArray manages memory lifetime (default constructors)
/// - Non-owning: Wraps external memory via MakeRef()
///
/// @par Thread Safety:
/// MArray is NOT thread-safe. Use separate instances per thread.
///
/// @see MSpan for non-owning multi-dimensional views
/// @see Memory for underlying memory management
/// @see UArray for 1D dynamic arrays
template <typename T, typename Shape, typename Layout>
class MArray {
 public:
  /// Type alias for the associated span type
  using Span = MSpan<Shape, Layout>;

  /// Get the rank (number of dimensions) of the array
  static constexpr int GetRank() { return Shape::GetRank(); }

  friend void Swap<T, Shape, Layout>(MArray& a, MArray& b);

  // ========== Constructors and Destructor ==========

  /// @brief Default constructor - creates array based on shape type
  /// @note For static shapes, allocates memory; for dynamic shapes, creates
  /// empty array
  MArray();

  /// @brief Construct empty array with specified memory type
  /// @param mt Memory type for allocation (kHost, kDevice, kManaged, etc.)
  explicit inline MArray(MemoryType mt);

  /// @brief Construct array with specified shape
  /// @param shape Array shape
  explicit inline MArray(const Shape& shape);

  /// @brief Construct array with specified shape and memory type
  /// @param shape Array shape
  /// @param mt Memory type for allocation
  inline MArray(const Shape& shape, MemoryType mt);

  /// @brief Construct array with variadic extents
  /// @param extents Extent for each dimension
  template <typename... Extents>
  explicit inline MArray(Extents... extents);

  /// @brief Construct array with memory type and variadic extents
  /// @param mt Memory type for allocation
  /// @param extents Extent for each dimension
  template <typename... Extents>
  inline MArray(MemoryType mt, Extents... extents);

  /// @brief Copy constructor - deep copy
  /// @param other Source array to copy from
  inline MArray(const MArray& other);

  /// @brief Move constructor
  /// @param other Source array (will be reset after move)
  inline MArray(MArray&& other) noexcept : MArray() { Swap(*this, other); }

  /// @brief Destructor - deletes owned memory
  ~MArray() { data_.Delete(); }

  // ========== Assignment Operators ==========

  /// @brief Copy assignment operator
  /// @param other Source array to copy from
  /// @return Reference to this array
  inline MArray& operator=(const MArray& other) {
    if (this != &other) {
      other.CopyTo(*this);
    }
    return *this;
  }

  /// @brief Move assignment operator
  /// @param other Source array to move from
  /// @return Reference to this array
  inline MArray& operator=(MArray&& other) noexcept {
    if (this != &other) {
      Swap(*this, other);
    }
    return *this;
  }

  /// @brief Assign same value to all elements
  /// @param value Value to assign
  /// @return Reference to this array
  inline MArray& operator=(const T& value) {
    const int N = span_.GetSize();
    T* x = Write();
    MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] = value;);
    return *this;
  }

  // ========== Compound Arithmetic Operators ==========

  /// Element-wise addition with another array
  inline MArray& operator+=(const MArray& other);
  /// Element-wise subtraction with another array
  inline MArray& operator-=(const MArray& other);
  /// Element-wise multiplication with another array
  inline MArray& operator*=(const MArray& other);
  /// Element-wise division with another array
  inline MArray& operator/=(const MArray& other);

  /// Add scalar to all elements
  inline MArray& operator+=(const T& value);
  /// Subtract scalar from all elements
  inline MArray& operator-=(const T& value);
  /// Multiply all elements by scalar
  inline MArray& operator*=(const T& value);
  /// Divide all elements by scalar
  inline MArray& operator/=(const T& value);

  // ========== Shape and Size Accessors ==========

  /// @brief Get the shape object
  /// @return Reference to the shape
  inline const Shape& GetShape() const { return span_.GetShape(); }

  /// @brief Change the shape, reallocating if necessary
  /// @param shape New shape
  inline void SetShape(const Shape& shape) {
    if (shape.GetSize() > data_.GetCapacity()) {
      GrowMemory(shape.GetSize());
    }
    span_ = Span(shape);
  }

  /// @brief Change the shape and memory type, reallocating if necessary
  /// @param shape New shape
  /// @param mt New memory type (may trigger reallocation)
  inline void SetShape(const Shape& shape, MemoryType mt);

  /// @brief Resize and initialize new elements with a value
  /// @param shape New shape
  /// @param val Value to assign to new elements (if growing)
  inline void SetShape(const Shape& shape, const T& val);

  /// @brief Change the shape using variadic extents
  /// @param extents Extent for each dimension
  template <typename... Extents>
  inline void SetShape(Extents... extents) {
    SetShape(Shape(extents...));
  }

  /// @brief Reserve space for at least the specified capacity
  /// @param capacity_shape Minimum capacity to reserve
  /// @note Does not change GetSize(), only ensures capacity
  inline void Reserve(const Shape& capacity_shape) {
    if (capacity_shape.GetSize() > data_.GetCapacity()) {
      GrowMemory(capacity_shape.GetSize());
    }
  }

  /// @brief Get the associated span object
  /// @return Reference to the span
  inline const Span& GetSpan() const { return span_; }

  /// @brief Get the current number of elements
  /// @return Number of elements in the array
  inline int GetSize() const { return span_.GetSize(); }

  /// @brief Get extent (size) along a specific dimension
  /// @param i Dimension index
  /// @return Extent along dimension i
  inline int GetExtent(int i) const { return span_.GetExtent(i); }

  /// @brief Check if array is empty
  /// @return True if GetSize() == 0
  inline bool IsEmpty() const { return GetSize() == 0; }

  /// @brief Delete all elements and free memory
  inline void DeleteAll() {
    const bool use_dev = data_.UseDevice();
    data_.Delete();
    data_.Reset();
    span_ = Span();
    data_.UseDevice(use_dev);
  }

  // ========== Element Access ==========

  /// @brief Access element by multi-dimensional indices (non-const)
  /// @param indices Index for each dimension
  /// @return Reference to element
  template <typename... Indices>
  inline T& operator()(Indices... indices) {
    MDECPP_ASSERT(sizeof...(indices) == GetRank(),
                  "incorrect number of indices");
    CheckBounds(indices...);
    return data_[span_.GetOffset(indices...)];
  }

  /// @brief Access element by multi-dimensional indices (const)
  /// @param indices Index for each dimension
  /// @return Const reference to element
  template <typename... Indices>
  inline const T& operator()(Indices... indices) const {
    MDECPP_ASSERT(sizeof...(indices) == GetRank(),
                  "incorrect number of indices");
    CheckBounds(indices...);
    return data_[span_.GetOffset(indices...)];
  }

  /// @brief Element access with bounds checking (debug builds)
  /// @param linear_index Linear index (must be in [0, GetSize()))
  /// @return Reference to element at index
  inline T& operator[](int linear_index) {
    CheckBounds(linear_index);
    return data_[linear_index];
  }

  /// @brief Element access with bounds checking (const, debug builds)
  /// @param linear_index Linear index (must be in [0, GetSize()))
  /// @return Const reference to element at index
  inline const T& operator[](int linear_index) const {
    CheckBounds(linear_index);
    return data_[linear_index];
  }

  // ========== Data Pointers and Memory Management ==========

  /// @brief Get pointer to underlying data
  /// @return Pointer to the data array
  inline T* GetData() { return data_; }

  /// @brief Get const pointer to underlying data
  /// @return Const pointer to the data array
  inline const T* GetData() const { return data_; }

  /// @brief Access the underlying Memory object
  /// @return Reference to the Memory<T> object
  inline Memory<T>& GetMemory() { return data_; }

  /// @brief Access the underlying Memory object (const)
  /// @return Const reference to the Memory<T> object
  inline const Memory<T>& GetMemory() const { return data_; }

  /// @brief Check if this array owns its data
  /// @return True if the array owns and will delete its data
  inline bool OwnsData() const { return data_.OwnsHostPtr(); }

  /// @brief Check if device memory is being used
  /// @return True if device operations are enabled
  inline bool UseDevice() const { return data_.UseDevice(); }

  /// @brief Set whether to use device memory
  /// @param use_dev True to enable device memory operations, false otherwise
  inline void UseDevice(bool use_dev) { return data_.UseDevice(use_dev); }

  /// @brief Get read-only pointer (synchronizes data if needed)
  /// @param on_dev If true, get device pointer; else get host pointer
  /// @return Const pointer to data
  inline const T* Read(bool on_dev = true) const {
    return mdecpp::Read(data_, span_.GetSize(), on_dev);
  }

  /// @brief Get read-only host pointer
  /// @return Const pointer to host data
  inline const T* HostRead() const {
    return mdecpp::Read(data_, span_.GetSize(), false);
  }

  /// @brief Get write-only pointer (invalidates other copy)
  /// @param on_dev If true, get device pointer; else get host pointer
  /// @return Pointer to data
  inline T* Write(bool on_dev = true) {
    return mdecpp::Write(data_, span_.GetSize(), on_dev);
  }

  /// @brief Get write-only host pointer
  /// @return Pointer to host data
  inline T* HostWrite() { return mdecpp::Write(data_, span_.GetSize(), false); }

  /// @brief Get read-write pointer (synchronizes data if needed)
  /// @param on_dev If true, get device pointer; else get host pointer
  /// @return Pointer to data
  inline T* ReadWrite(bool on_dev = true) {
    return mdecpp::ReadWrite(data_, span_.GetSize(), on_dev);
  }

  /// @brief Get read-write host pointer
  /// @return Pointer to host data
  inline T* HostReadWrite() {
    return mdecpp::ReadWrite(data_, span_.GetSize(), false);
  }

  // ========== Copy Operations ==========

  /// @brief Copy data from another MArray
  /// @param src Source array (must have compatible size)
  inline void CopyFrom(const MArray& src) {
    MDECPP_ASSERT(src.span_.GetSize() <= span_.GetSize(), "source too large");
    if (span_.GetSize() == 0) return;
    data_.CopyFrom(src.data_, src.span_.GetSize());
  }

  /// @brief Copy data from host pointer
  /// @param src Source host pointer (must have at least GetSize() elements)
  inline void CopyFromHost(const T* src) {
    if (span_.GetSize() == 0) return;
    data_.CopyFromHost(src, span_.GetSize());
  }

  /// @brief Copy data to another MArray (resizes destination if needed)
  /// @param dest Destination array
  inline void CopyTo(MArray& dest) const {
    dest.SetShape(GetShape(), data_.GetMemoryType());
    if (span_.GetSize() == 0) return;
    data_.CopyTo(dest.data_, span_.GetSize());
  }

  /// @brief Copy data to host pointer
  /// @param dest Destination host pointer (must have at least GetSize()
  /// elements)
  inline void CopyToHost(T* dest) const {
    if (span_.GetSize() == 0) return;
    data_.CopyToHost(dest, span_.GetSize());
  }

  /// @brief Copy data to external pointer with type conversion
  /// @tparam U Destination element type
  /// @param dest Destination pointer
  template <typename U>
  inline void CopyTo(U* dest) const;

  /// @brief Copy data from external pointer with type conversion
  /// @tparam U Source element type
  /// @param src Source pointer
  template <typename U>
  inline void CopyFrom(const U* src);

  // ========== Reference Management ==========

  /// @brief Make this a non-owning reference to external data
  /// @param data Pointer to external data
  /// @param shape Shape of the data
  /// @param own_data If true, take ownership of the data
  inline void MakeRef(T* data, const Shape& shape, bool own_data = false) {
    data_.Delete();
    span_ = Span(shape);
    data_.Wrap(data, span_.GetSize(), own_data);
  }

  /// @brief Make this a non-owning reference with specific memory type
  /// @param data Pointer to external data
  /// @param shape Shape of the data
  /// @param mt Memory type of the data
  /// @param own_data If true, take ownership of the data
  inline void MakeRef(T* data, const Shape& shape, MemoryType mt,
                      bool own_data) {
    data_.Delete();
    span_ = Span(shape);
    data_.Wrap(data, span_.GetSize(), mt, own_data);
  }

  /// @brief Make this a reference (alias) to another MArray
  /// @param master Source array to reference
  inline void MakeRef(const MArray& master) {
    data_.Delete();
    span_ = master.span_;
    data_.MakeAlias(master.GetMemory(), 0, span_.GetSize());
  }

  /// @brief Assign data from external host pointer
  /// @param ptr Source host pointer
  inline void Assign(const T* ptr) { data_.CopyFromHost(ptr, GetSize()); }

  // ========== Iterators and Utility ==========

  /// @brief Get total memory usage in bytes
  /// @return Capacity() * sizeof(T)
  inline std::size_t MemoryUsage() const {
    return data_.GetCapacity() * sizeof(T);
  }

  /// @brief Get iterator to beginning
  /// @return Pointer to first element
  inline T* begin() { return data_; }

  /// @brief Get iterator to end
  /// @return Pointer to one past last element
  inline T* end() { return data_ + GetSize(); }

  /// @brief Get const iterator to beginning
  /// @return Const pointer to first element
  inline const T* begin() const { return data_; }

  /// @brief Get const iterator to end
  /// @return Const pointer to one past last element
  inline const T* end() const { return data_ + GetSize(); }

  // ========== I/O Operations ==========

  /// @brief Print array to output stream
  /// @param os Output stream (default: mdecpp::mout)
  void Print(std::ostream& os = mdecpp::mout) const { PrintImpl(os, 0, 0, 0); }

  /// @brief Save array to output stream
  /// @param os Output stream
  /// @param fmt Format flag (0: include shape, 1: data only)
  void Save(std::ostream& os, int fmt = 0) const;

  /// @brief Load array from input stream
  /// @param in Input stream
  /// @param fmt Format flag (0: read shape first, 1: data only)
  void Load(std::istream& in, int fmt = 0);

  /// @brief Load array with known shape
  /// @param shape Shape to allocate
  /// @param in Input stream (data only, no shape)
  inline void Load(const Shape& shape, std::istream& in) {
    SetShape(shape);
    Load(in, 1);
  }

 private:
  Memory<T> data_;  ///< Underlying memory storage
  Span span_;       ///< Multi-dimensional indexing and shape

  /// @brief Grow capacity to accommodate at least min_size elements
  /// @param min_size Minimum required capacity
  inline void GrowMemory(int min_size);

  /// @brief Recursive print implementation
  /// @param os Output stream
  /// @param axis Current axis being printed
  /// @param offset Current offset in data
  /// @param indent Current indentation level
  void PrintImpl(std::ostream& os, int axis, int offset, int indent) const;

  /// @brief Check bounds for linear index (debug builds only)
  /// @param linear_index Linear index to check
  inline void CheckBounds(int linear_index) const;

  /// @brief Check bounds for multi-dimensional indices (debug builds only)
  /// @param indices Indices to check
  template <typename... Indices>
  inline void CheckBounds(Indices... indices) const;

  MDECPP_STATIC_ASSERT_TRIVIAL_TYPE(T);
};

// ============================================================================
// Non-member functions
// ============================================================================

/// @brief Equality comparison for MArray
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays have same shape and all elements are equal
template <typename T, typename Shape, typename Layout>
inline bool operator==(const MArray<T, Shape, Layout>& lhs,
                       const MArray<T, Shape, Layout>& rhs) {
  if (lhs.GetSize() != rhs.GetSize()) return false;
  if (lhs.GetShape().GetSize() != rhs.GetShape().GetSize()) return false;

  for (int i = 0; i < Shape::GetRank(); ++i) {
    if (lhs.GetExtent(i) != rhs.GetExtent(i)) return false;
  }

  const T* lhs_data = lhs.HostRead();
  const T* rhs_data = rhs.HostRead();
  for (int i = 0; i < lhs.GetSize(); ++i) {
    if (lhs_data[i] != rhs_data[i]) return false;
  }
  return true;
}

/// @brief Inequality comparison for MArray
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays differ in shape or any element
template <typename T, typename Shape, typename Layout>
inline bool operator!=(const MArray<T, Shape, Layout>& lhs,
                       const MArray<T, Shape, Layout>& rhs) {
  return !(lhs == rhs);
}

// ========== Binary Arithmetic Operators (MArray + MArray) ==========

/// @brief Element-wise addition of two arrays
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Element-wise subtraction of two arrays
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Element-wise multiplication of two arrays
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Element-wise division of two arrays
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

// ========== Binary Arithmetic Operators (MArray + Scalar) ==========

/// @brief Add scalar to all elements of array
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs);

/// @brief Subtract scalar from all elements of array
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs);

/// @brief Multiply all elements of array by scalar
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs);

/// @brief Divide all elements of array by scalar
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs);

// ========== Binary Arithmetic Operators (Scalar + MArray) ==========

/// @brief Add array elements to scalar
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Subtract array elements from scalar
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Multiply scalar by array elements
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Divide scalar by array elements
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs);

/// @brief Swap two MArray objects (efficient, O(1))
/// @tparam T Element type
/// @tparam Shape Shape type
/// @tparam Layout Layout type
/// @param lhs First array
/// @param rhs Second array
template <typename T, typename Shape, typename Layout>
inline void Swap(MArray<T, Shape, Layout>& lhs, MArray<T, Shape, Layout>& rhs) {
  std::swap(lhs.data_, rhs.data_);
  std::swap(lhs.span_, rhs.span_);
}

// ============================================================================
// Inline function implementations
// ============================================================================

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray() {
  if constexpr (Shape::GetDynamicRank() == 0) {
    span_ = Span(Shape{});
    if (span_.GetSize() > 0) {
      data_.New(span_.GetSize());
    }
  } else {
    span_ = Span();
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(MemoryType mt) : data_(mt) {
  if constexpr (Shape::GetDynamicRank() == 0) {
    span_ = Span(Shape{});
    if (span_.GetSize() > 0) {
      data_.New(span_.GetSize());
    }
  } else {
    span_ = Span();
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape) : span_(shape) {
  if (span_.GetSize() > 0) {
    data_.New(span_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape, MemoryType mt)
    : data_(mt), span_(shape) {
  if (span_.GetSize() > 0) {
    data_.New(span_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline MArray<T, Shape, Layout>::MArray(Extents... extents)
    : span_(extents...) {
  if (span_.GetSize() > 0) {
    data_.New(span_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline MArray<T, Shape, Layout>::MArray(MemoryType mt, Extents... extents)
    : data_(mt), span_(extents...) {
  if (span_.GetSize() > 0) {
    data_.New(span_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const MArray& other)
    : span_(other.span_) {
  if (span_.GetSize() > 0) {
    data_.New(span_.GetSize(), other.data_.GetMemoryType());
    data_.CopyFrom(other.data_, span_.GetSize());
    data_.UseDevice(other.data_.UseDevice());
  }
}

// Compound assignment operators with MArray
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator+=(
    const MArray& other) {
  MDECPP_ASSERT(GetSize() == other.GetSize(), "size mismatch");
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  const T* y = other.Read(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] += y[i];);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator-=(
    const MArray& other) {
  MDECPP_ASSERT(GetSize() == other.GetSize(), "size mismatch");
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  const T* y = other.Read(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] -= y[i];);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator*=(
    const MArray& other) {
  MDECPP_ASSERT(GetSize() == other.GetSize(), "size mismatch");
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  const T* y = other.Read(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] *= y[i];);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator/=(
    const MArray& other) {
  MDECPP_ASSERT(GetSize() == other.GetSize(), "size mismatch");
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  const T* y = other.Read(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] /= y[i];);
  return *this;
}

// Compound assignment operators with scalar
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator+=(
    const T& value) {
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] += value;);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator-=(
    const T& value) {
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] -= value;);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator*=(
    const T& value) {
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] *= value;);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator/=(
    const T& value) {
  const int N = GetSize();
  T* x = ReadWrite(data_.UseDevice());
  MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] /= value;);
  return *this;
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetShape(const Shape& shape,
                                               MemoryType mt) {
  if (mt == data_.GetMemoryType()) {
    if (shape.GetSize() <= data_.GetCapacity()) {
      span_ = Span(shape);
      return;
    }
  }
  const bool use_dev = data_.UseDevice();
  data_.Delete();
  if (shape.GetSize() > 0) {
    data_.New(shape.GetSize(), mt);
  } else {
    data_.Reset();
  }
  data_.UseDevice(use_dev);
  span_ = Span(shape);
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetShape(const Shape& shape,
                                               const T& val) {
  const int old_size = span_.GetSize();
  SetShape(shape);
  if (span_.GetSize() > old_size) {
    T* data = data_;
    for (int i = old_size; i < span_.GetSize(); ++i) {
      data[i] = val;
    }
  }
}

template <typename T, typename Shape, typename Layout>
template <typename U>
inline void MArray<T, Shape, Layout>::CopyTo(U* dest) const {
  const T* data = HostRead();
  for (int i = 0; i < GetSize(); ++i) {
    dest[i] = static_cast<U>(data[i]);
  }
}

template <typename T, typename Shape, typename Layout>
template <typename U>
inline void MArray<T, Shape, Layout>::CopyFrom(const U* src) {
  T* data = HostWrite();
  for (int i = 0; i < GetSize(); ++i) {
    data[i] = static_cast<T>(src[i]);
  }
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::GrowMemory(int min_size) {
  const int new_size = std::max(min_size, 2 * data_.GetCapacity());
  Memory<T> new_data(new_size, data_.GetMemoryType());
  new_data.CopyFrom(data_, span_.GetSize());
  new_data.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = new_data;
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::CheckBounds(int linear_index) const {
  MDECPP_ASSERT(linear_index >= 0 && linear_index < span_.GetSize(),
                "index " << linear_index << " out of bounds [0, "
                         << span_.GetSize() << ")");
}

template <typename T, typename Shape, typename Layout>
template <typename... Indices>
inline void MArray<T, Shape, Layout>::CheckBounds(Indices... indices) const {
  static_assert(sizeof...(indices) == GetRank(), "incorrect number of indices");
  int index_array[] = {static_cast<int>(indices)...};
  for (int i = 0; i < GetRank(); ++i) {
    MDECPP_ASSERT(index_array[i] >= 0 && index_array[i] < GetExtent(i),
                  "index " << index_array[i] << " out of bounds for dimension "
                           << i << " [0, " << GetExtent(i) << ")");
  }
}

template <typename T, typename Shape, typename Layout>
void MArray<T, Shape, Layout>::PrintImpl(std::ostream& os, int axis, int offset,
                                         int indent) const {
  const int limit = PrintFlag<T>::kLimit;
  int size = span_.GetExtent(axis);
  int ellipsis_start = limit / 2;
  int ellipsis_end = size - (limit / 2);
  if (axis == GetRank() - 1) {
    os << "[";
    for (int i = 0; i < size; ++i) {
      if (size > limit && i == ellipsis_start) {
        os << "...";
        i = ellipsis_end - 1;
      } else {
        PPrint(os, data_[offset + i]);
        if (i < size - 1) os << ", ";
      }
    }
    os << "]";
  } else {
    os << "[";
    int stride = 1;
    for (int i = axis + 1; i < GetRank(); ++i) {
      stride *= span_.GetExtent(i);
    }
    for (int i = 0; i < size; ++i) {
      if (size > limit && i == ellipsis_start) {
        i = ellipsis_end - 1;
        if (i > 0) {
          os << ",\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
          os << "...\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
        }
      } else {
        if (i > 0) {
          os << ",\n";
          for (int j = 0; j < indent + 1; ++j) {
            os << ' ';
          }
        }
      }
      PrintImpl(os, axis + 1, offset + i * stride, indent + 1);
    }
    os << "]";
  }
  if (axis == 0) os << "\n";
}

template <typename T, typename Shape, typename Layout>
void MArray<T, Shape, Layout>::Save(std::ostream& out, int fmt) const {
  if (fmt == 0) {
    out << GetRank() << " ";
    for (int i = 0; i < GetRank(); ++i) {
      out << GetExtent(i) << " ";
    }
    out << std::endl;
  }

  const T* data = HostRead();
  for (int i = 0; i < GetSize(); ++i) {
    out << data[i];
    if (i < GetSize() - 1) out << " ";
  }
  out << std::endl;
}

template <typename T, typename Shape, typename Layout>
void MArray<T, Shape, Layout>::Load(std::istream& in, int fmt) {
  if (fmt == 0) {
    int rank;
    in >> rank;
    MDECPP_ASSERT(rank == GetRank(), "rank mismatch");

    if constexpr (Shape::GetDynamicRank() > 0) {
      int extents[GetRank()];
      for (int i = 0; i < GetRank(); ++i) {
        in >> extents[i];
      }
      if constexpr (GetRank() == 1) {
        SetShape(Shape(extents[0]));
      } else if constexpr (GetRank() == 2) {
        SetShape(Shape(extents[0], extents[1]));
      } else if constexpr (GetRank() == 3) {
        SetShape(Shape(extents[0], extents[1], extents[2]));
      }
    }
  }

  T* data = HostWrite();
  for (int i = 0; i < GetSize(); ++i) {
    in >> data[i];
  }
}

// Binary arithmetic operators (MArray op MArray)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result += rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result -= rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result *= rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const MArray<T, Shape, Layout>& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result /= rhs;
  return result;
}

// Binary arithmetic operators (MArray op scalar)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result += rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result -= rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result *= rhs;
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const MArray<T, Shape, Layout>& lhs,
                                          const T& rhs) {
  MArray<T, Shape, Layout> result(lhs);
  result /= rhs;
  return result;
}

// Binary arithmetic operators (scalar op MArray)
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator+(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.HostWrite();
  const T* y = rhs.HostRead();
  MDECPP_FORALL_SWITCH(rhs.UseDevice(), i, N, x[i] = lhs + y[i];);
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator-(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.HostWrite();
  const T* y = rhs.HostRead();
  MDECPP_FORALL_SWITCH(rhs.UseDevice(), i, N, x[i] = lhs - y[i];);
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator*(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.HostWrite();
  const T* y = rhs.HostRead();
  MDECPP_FORALL_SWITCH(rhs.UseDevice(), i, N, x[i] = lhs * y[i];);
  return result;
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout> operator/(const T& lhs,
                                          const MArray<T, Shape, Layout>& rhs) {
  MArray<T, Shape, Layout> result(rhs.GetShape());
  const int N = rhs.GetSize();
  T* x = result.HostWrite();
  const T* y = rhs.HostRead();
  MDECPP_FORALL_SWITCH(rhs.UseDevice(), i, N, x[i] = lhs / y[i];);
  return result;
}

// ============================================================================
// Generic type aliases
// ============================================================================

/// @brief Generic dynamic-size vector type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DVector<double> v(100);     // Dynamic vector of doubles
/// DVector<int> iv(50);        // Dynamic vector of ints
/// DVector<float> fv(200);     // Dynamic vector of floats
/// @endcode
template <typename T>
using DVector = MArray<T, MShape<kDynamicExtent>>;

/// @brief Generic dynamic-size matrix type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DMatrix<double> m(10, 20);  // 10x20 matrix of doubles
/// DMatrix<int> im(5, 5);      // 5x5 matrix of ints
/// DMatrix<float> fm(3, 4);    // 3x4 matrix of floats
/// @endcode
template <typename T>
using DMatrix = MArray<T, MShape<kDynamicExtent, kDynamicExtent>>;

// Helper template to generate MShape with N dynamic extents
namespace details {
template <typename T, int Rank, int... Extents>
struct DTensorAlias {
  using Type =
      typename DTensorAlias<T, Rank - 1, kDynamicExtent, Extents...>::Type;
};

template <typename T, int... Extents>
struct DTensorAlias<T, 0, Extents...> {
  using Type = MArray<T, MShape<Extents...>>;
};
}  // namespace details

/// @brief Generic dynamic-size tensor type with arbitrary rank
/// @tparam T Element type
/// @tparam Rank Number of dimensions (rank of the tensor)
///
/// @par Usage:
/// @code
/// DTensor<double, 3> t3(10, 20, 30);           // 3D tensor (10x20x30)
/// DTensor<double, 4> t4(5, 10, 15, 20);        // 4D tensor (5x10x15x20)
/// DTensor<int, 2> t2(100, 200);                // 2D tensor (same as
/// Matrix<int>) DTensor<float, 5> t5(2, 3, 4, 5, 6);         // 5D tensor
/// @endcode
template <typename T, int Rank>
using DTensor = typename details::DTensorAlias<T, Rank>::Type;

/// @brief Generic static-size vector type
/// @tparam T Element type
/// @tparam N Vector dimension
///
/// @par Usage:
/// @code
/// SVector<double, 3> v;      // 3D vector of doubles
/// SVector<int, 5> iv;        // 5D vector of ints
/// v[0] = 1.0; v[1] = 2.0; v[2] = 3.0;
/// @endcode
template <typename T, int N>
using SVector = MArray<T, MShape<N>>;

/// @brief Generic static-size matrix type
/// @tparam T Element type
/// @tparam M Number of rows
/// @tparam N Number of columns
///
/// @par Usage:
/// @code
/// SMatrix<double, 3, 3> m;   // 3x3 matrix of doubles
/// SMatrix<int, 2, 4> im;     // 2x4 matrix of ints
/// @endcode
template <typename T, int M, int N>
using SMatrix = MArray<T, MShape<M, N>>;

/// @brief Generic static-size tensor type with arbitrary extents
/// @tparam T Element type
/// @tparam Extents Extents of each dimension
/// @par Usage:
/// @code
/// STensor<double, 2, 3, 4> t3;    // 3D tensor of size 2x3x4
/// STensor<int, 5, 5, 5, 5> t4;       // 4D tensor of size 5x5x5x5
/// @endcode
template <typename T, int... Extents>
using STensor = MArray<T, MShape<Extents...>>;

// ============================================================================
// Concrete type aliases for specific types (for backward compatibility)
// ============================================================================

// Dynamic-size vectors and matrices
using VectorNi = DVector<int>;
using VectorNf = DVector<float>;
using VectorNd = DVector<double>;
using VectorNr = DVector<real_t>;

using MatrixNi = DMatrix<int>;
using MatrixNf = DMatrix<float>;
using MatrixNd = DMatrix<double>;
using MatrixNr = DMatrix<real_t>;

// Static-size vectors (1D, 2D, 3D)
using Vector1i = SVector<int, 1>;
using Vector2i = SVector<int, 2>;
using Vector3i = SVector<int, 3>;
using Vector1f = SVector<float, 1>;
using Vector2f = SVector<float, 2>;
using Vector3f = SVector<float, 3>;
using Vector1d = SVector<double, 1>;
using Vector2d = SVector<double, 2>;
using Vector3d = SVector<double, 3>;
using Vector1r = SVector<real_t, 1>;
using Vector2r = SVector<real_t, 2>;
using Vector3r = SVector<real_t, 3>;

// Static-size matrices (1x1, 2x2, 3x3)
using Matrix1i = SMatrix<int, 1, 1>;
using Matrix2i = SMatrix<int, 2, 2>;
using Matrix3i = SMatrix<int, 3, 3>;
using Matrix1f = SMatrix<float, 1, 1>;
using Matrix2f = SMatrix<float, 2, 2>;
using Matrix3f = SMatrix<float, 3, 3>;
using Matrix1d = SMatrix<double, 1, 1>;
using Matrix2d = SMatrix<double, 2, 2>;
using Matrix3d = SMatrix<double, 3, 3>;
using Matrix1r = SMatrix<real_t, 1, 1>;
using Matrix2r = SMatrix<real_t, 2, 2>;
using Matrix3r = SMatrix<real_t, 3, 3>;

// ============================================================================
// Type aliases and template instantiations
// ============================================================================

/// Macro for generating dynamic-size array type aliases
#define MDECPP_MAKE_DYNAMIC_MARRAYS(Type, Suffix)             \
  extern template class MArray<Type, MShape<kDynamicExtent>>; \
  extern template class MArray<Type, MShape<kDynamicExtent, kDynamicExtent>>;

/// Macro for generating static-size array type aliases
#define MDECPP_MAKE_STATIC_MARRAYS(Type, Suffix, Size) \
  extern template class MArray<Type, MShape<Size>>;    \
  extern template class MArray<Type, MShape<Size, Size>>;

// Generate aliases for dynamic-size arrays
MDECPP_MAKE_DYNAMIC_MARRAYS(int, i)
MDECPP_MAKE_DYNAMIC_MARRAYS(float, f)
MDECPP_MAKE_DYNAMIC_MARRAYS(double, d)

// Generate aliases for static-size arrays (1D, 2D, 3D)
MDECPP_MAKE_STATIC_MARRAYS(int, i, 1)
MDECPP_MAKE_STATIC_MARRAYS(int, i, 2)
MDECPP_MAKE_STATIC_MARRAYS(int, i, 3)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 1)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 2)
MDECPP_MAKE_STATIC_MARRAYS(float, f, 3)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 1)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 2)
MDECPP_MAKE_STATIC_MARRAYS(double, d, 3)

#undef MDECPP_MAKE_DYNAMIC_MARRAYS
#undef MDECPP_MAKE_STATIC_MARRAYS

}  // namespace mdecpp

#endif  // MDECPP_MARRAY_H_
