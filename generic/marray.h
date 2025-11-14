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
/// MShape<kDynamic>)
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
/// - Shape: MShape<N1, N2, ...> where Ni is extent (kDynamic for runtime)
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
/// - VectorXr, MatrixXr: Dynamic-size double vectors/matrices
/// - Vector3r, Matrix3r: Static-size 3D double vectors/3x3 matrices
/// - VectorXi, MatrixXi: Dynamic-size int vectors/matrices
///
/// @par Usage Examples:
/// @code
/// // Dynamic-size 1D array (vector)
/// mdecpp::VectorXr vec(100);
/// vec = 0.0;                          // Set all elements to 0
/// vec[10] = 3.14;                     // Linear indexing
///
/// // Dynamic-size 2D array (matrix)
/// mdecpp::MatrixXr mat(3, 4);         // 3 rows, 4 columns
/// mat(1, 2) = 2.71;                   // Multi-dimensional indexing
///
/// // Static-size 3D vector
/// mdecpp::Vector3r v;
/// v = {1.0, 2.0, 3.0};
///
/// // Static-size 3x3 matrix
/// mdecpp::Matrix3r m;
/// m(0, 0) = 1.0;
///
/// // Arithmetic operations
/// mdecpp::VectorXr a(10), b(10);
/// a = 1.0;
/// b = 2.0;
/// mdecpp::VectorXr c = a + b;         // Element-wise addition
/// a *= 3.0;                           // Scalar multiplication
///
/// // GPU memory (CUDA)
/// mdecpp::VectorXr gpu_vec(mdecpp::MemoryType::kDevice, 1000);
/// gpu_vec.UseDevice(true);
/// const double* dev_ptr = gpu_vec.Read(true);  // Device pointer
///
/// // Non-owning reference
/// double data[10];
/// mdecpp::VectorXr ref;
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
#include <utility>
#include <algorithm>

#include "generic/error.h"
#include "generic/memory.h"
#include "generic/device.h"
#include "generic/mspan.h"
#include "generic/mindex.h"
#include "generic/forall.h"

namespace mdecpp {

template <typename T, typename Shape, typename Layout = DefaultLayout>
class MArray;

/// @brief View type alias for non-owning views with custom strides
/// @tparam T Element type
/// @tparam Shape Shape type (static or dynamic)
///
/// MArrayView is a convenience alias for MArray with LayoutStride layout.
/// All view operations (Transpose, Permute, Slice, etc.) return MArrayView
/// to enable zero-copy access patterns with custom strides.
///
/// @par Usage:
/// @code
/// DMatrix<double> mat(3, 4);
/// MArrayView<double, DShape<2>> mat_T = mat.Transpose();  // Zero-copy view
/// @endcode
template <typename T, typename Shape>
using MArrayView = MArray<T, Shape, LayoutStride>;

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
/// @tparam Shape Shape type (e.g., MShape<3, 4> or MShape<kDynamic>)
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
  /// Type aliases
  using Span = MSpan<Shape, Layout>;
  using DType = T;

  /// Get the rank (number of dimensions) of the array
  static constexpr int GetRank() { return Shape::GetRank(); }

  friend void Swap<T, Shape, Layout>(MArray& a, MArray& b);

  /// Friend declaration for ViewAs to access private members across template
  /// instantiations
  template <typename U, typename S, typename L>
  friend class MArray;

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

  /// @brief Reserve space for at least the specified capacity
  /// @param capacity Minimum capacity to reserve
  /// @note Does not change GetSize(), only ensures capacity
  inline void Reserve(const Shape& capacity) {
    if (capacity.GetSize() > data_.GetCapacity()) {
      GrowMemory(capacity.GetSize());
    }
  }

  /// @brief Get the associated span object
  /// @return Reference to the span
  inline const Span& GetSpan() const { return span_; }

  /// @brief Get the current number of elements
  /// @return Number of elements in the array
  inline int GetSize() const { return span_.GetSize(); }

  /// @brief Get extent (size) along a specific dimension
  /// @param dim Dimension index
  /// @return Extent along dimension i
  inline int GetExtent(int dim) const { return span_.GetExtent(dim); }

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
    T* ptr = ReadWrite(UseDevice());
    return ptr[span_.GetOffset(indices...)];
  }

  /// @brief Access element by multi-dimensional indices (const)
  /// @param indices Index for each dimension
  /// @return Const reference to element
  template <typename... Indices>
  inline const T& operator()(Indices... indices) const {
    MDECPP_ASSERT(sizeof...(indices) == GetRank(),
                  "incorrect number of indices");
    CheckBounds(indices...);
    const T* ptr = Read(UseDevice());
    return ptr[span_.GetOffset(indices...)];
  }

  /// @brief Element access with bounds checking (debug builds)
  /// @param linear_index Linear index (must be in [0, GetSize()))
  /// @return Reference to element at index
  inline T& operator[](int linear_index) {
    CheckBounds(linear_index);
    T* ptr = ReadWrite(UseDevice());
    return ptr[linear_index];
  }

  /// @brief Element access with bounds checking (const, debug builds)
  /// @param linear_index Linear index (must be in [0, GetSize()))
  /// @return Const reference to element at index
  inline const T& operator[](int linear_index) const {
    CheckBounds(linear_index);
    const T* ptr = Read(UseDevice());
    return ptr[linear_index];
  }

  /// @brief Element access using MIndex with function-call syntax (non-const)
  /// @param idx Multi-dimensional index object
  /// @return Reference to element at the specified index
  inline T& operator()(const MIndex<Shape, Layout>& idx) {
    T* ptr = ReadWrite(UseDevice());
    return ptr[idx.GetLinear()];
  }

  /// @brief Element access using MIndex with function-call syntax (const)
  /// @param idx Multi-dimensional index object
  /// @return Const reference to element at the specified index
  inline const T& operator()(const MIndex<Shape, Layout>& idx) const {
    const T* ptr = Read(UseDevice());
    return ptr[idx.GetLinear()];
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

  // ========== Cross-Rank View Methods ==========

  /// @brief Create a different-rank view of this array's data (zero-copy)
  /// @tparam TargetShape Shape type for the target array
  /// @param shape Target shape object
  /// @return New MArray with different rank sharing the same underlying data
  ///
  /// This creates a zero-copy view of the current array's data with a
  /// different rank. The total size must match. The returned array shares
  /// the same memory, so modifications to either array affect both.
  ///
  /// Example:
  /// @code
  /// DVector<int> vec(12);
  /// auto mat = vec.ViewAs<DShape<2>>(DShape<2>(3, 4));  // 1D -> 2D view
  /// mat(1, 2) = 42;  // Modifies vec as well
  /// @endcode
  template <typename TargetShape>
  inline MArray<T, TargetShape, Layout> ViewAs(const TargetShape& shape) const {
    MDECPP_VERIFY(
        shape.GetSize() == GetSize(),
        "ViewAs: total size must match (current=" + std::to_string(GetSize()) +
            ", target=" + std::to_string(shape.GetSize()) + ")");

    MArray<T, TargetShape, Layout> result;
    // Cast away const to get non-const reference for MakeAlias
    auto& mutable_this = const_cast<MArray&>(*this);
    // Directly access private members (allowed via friend declaration)
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.span_ = MSpan<TargetShape, Layout>(shape);
    return result;
  }

  /// @brief Create a different-rank view with variadic extents (zero-copy)
  /// @tparam TargetShape Shape type for the target array
  /// @param extents Variadic extent values for the target shape
  /// @return New MArray with different rank sharing the same underlying data
  ///
  /// Convenience overload that constructs the target shape from extents.
  /// For static shapes, pass dummy values (they are ignored).
  ///
  /// Example:
  /// @code
  /// DVector<int> vec(12);
  /// auto mat = vec.ViewAs<DShape<2>>(3, 4);  // 1D -> 2D view (3x4)
  /// // Static shape example:
  /// SVector<int, 12> svec;
  /// auto smat = svec.ViewAs<MShape<3, 4>>(0, 0);  // Pass dummy values
  /// @endcode
  template <typename TargetShape, typename... Extents>
  inline MArray<T, TargetShape, Layout> ViewAs(Extents... extents) const {
    TargetShape shape;
    if constexpr (TargetShape::GetDynamicRank() > 0) {
      // Dynamic shape: construct with extents
      shape = TargetShape(extents...);
    }
    // Static shape: use default constructor (extents are compile-time)
    return ViewAs(shape);
  }

  /// @brief Assign data from external host pointer
  /// @param ptr Source host pointer
  inline void Assign(const T* ptr) { data_.CopyFromHost(ptr, GetSize()); }

  // ========== Transpose and Permute Methods ==========

 private:
  /// @brief Helper: Create dynamic shape from array of extents
  /// @tparam ShapeType Target shape type (must be fully dynamic)
  /// @param extents Array of extent values
  /// @return Constructed shape object
  template <typename ShapeType>
  static inline ShapeType CreateShapeFromArray(const int* extents) {
    constexpr int rank = ShapeType::GetRank();
    // Use template recursion to construct shape with correct number of args
    return CreateShapeFromArrayImpl<ShapeType>(
        extents, std::make_index_sequence<rank>{});
  }

  /// @brief Helper: Construct shape using index sequence
  template <typename ShapeType, size_t... Is>
  static inline ShapeType CreateShapeFromArrayImpl(const int* extents,
                                                   std::index_sequence<Is...>) {
    return ShapeType(extents[Is]...);
  }

 public:
  /// @brief Transpose array (static shapes) - returns strided view with static
  /// shape
  /// @return Transposed view with reversed compile-time shape
  ///
  /// For static shapes like MShape<2,3>, returns MArray<T, MShape<3,2>,
  /// LayoutStride>. The transposed shape is computed at compile time for
  /// maximum efficiency.
  template <typename S = Shape, typename = std::enable_if_t<S::IsStatic()>>
  inline MArrayView<T, ReverseShape<Shape>> Transpose() const {
    using ResultShape = ReverseShape<Shape>;

    // Simple stride wrapper struct for passing to Map constructor
    struct StrideArray {
      int data[details::kMaxNDims];
      int size;
      constexpr int GetSize() const { return size; }
      constexpr int operator[](int i) const { return data[i]; }
    };

    // Create transposed strides (reverse order)
    StrideArray trans_strides;
    trans_strides.size = GetRank();
    for (int i = 0; i < GetRank(); ++i) {
      trans_strides.data[i] = span_.GetStride(GetRank() - 1 - i);
    }

    // Create strided layout map with transposed shape and strides
    typename LayoutStride::template Map<ResultShape> trans_map(ResultShape{},
                                                               trans_strides);

    // Create result with LayoutStride
    MArrayView<T, ResultShape> result;
    auto& mutable_this = const_cast<MArray&>(*this);
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.span_ = MSpan<ResultShape, LayoutStride>(trans_map);

    return result;
  }

  /// @brief Transpose array (dynamic shapes) - returns strided view
  /// @return Transposed view with dynamic shape
  ///
  /// For dynamic shapes, returns MArray<T, DShape<Rank>, LayoutStride>.
  /// Example:
  /// @code
  /// DMatrix<int> mat(3, 4);  // 3x4 matrix
  /// auto mat_T = mat.Transpose();  // Returns DShape<2> with extents (4,3)
  /// @endcode
  template <typename S = Shape, typename = std::enable_if_t<S::IsDynamic()>,
            typename = void>
  inline MArrayView<T, DShape<Shape::GetRank()>> Transpose() const {
    using ResultShape = DShape<Shape::GetRank()>;

    // Build transposed shape with runtime loop (supports arbitrary rank)
    int trans_extents[Shape::GetRank()];
    for (int i = 0; i < GetRank(); ++i) {
      trans_extents[i] = GetExtent(GetRank() - 1 - i);
    }

    // Create transposed shape from reversed extents
    ResultShape trans_shape = CreateShapeFromArray<ResultShape>(trans_extents);

    // Simple stride wrapper struct for passing to Map constructor
    struct StrideArray {
      int data[details::kMaxNDims];
      int size;
      constexpr int GetSize() const { return size; }
      constexpr int operator[](int i) const { return data[i]; }
    };

    // Create transposed strides (reverse order)
    StrideArray trans_strides;
    trans_strides.size = GetRank();
    for (int i = 0; i < GetRank(); ++i) {
      trans_strides.data[i] = span_.GetStride(GetRank() - 1 - i);
    }

    // Create strided layout map with transposed shape and strides
    typename LayoutStride::template Map<ResultShape> trans_map(trans_shape,
                                                               trans_strides);

    // Create result with LayoutStride - manually construct to avoid default
    // init issues
    MArrayView<T, ResultShape> result;
    // Access private members directly (we have friend access)
    auto& mutable_this = const_cast<MArray&>(*this);
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.span_ = MSpan<ResultShape, LayoutStride>(trans_map);

    return result;
  }

  /// @brief Permute array dimensions (static shapes, compile-time permutation)
  /// @tparam Perm Permutation indices as template parameters
  /// @return Permuted view with permuted compile-time shape
  ///
  /// For static shapes, specify permutation at compile time for maximum
  /// efficiency. Example:
  /// @code
  /// STensor<int, 2, 3, 4> tensor;  // Shape: (2, 3, 4)
  /// auto permuted = tensor.Permute<2, 0, 1>();  // Shape: (4, 2, 3)
  /// @endcode
  template <size_t... Perm, typename S = Shape,
            typename = std::enable_if_t<S::IsStatic() &&
                                        sizeof...(Perm) == S::GetRank()>>
  inline MArrayView<T, PermuteShape<Shape, Perm...>> Permute() const {
    using ResultShape = PermuteShape<Shape, Perm...>;

    // Simple stride wrapper struct for passing to Map constructor
    struct StrideArray {
      int data[details::kMaxNDims];
      int size;
      constexpr int GetSize() const { return size; }
      constexpr int operator[](int i) const { return data[i]; }
    };

    // Create permuted strides using compile-time permutation
    StrideArray perm_strides;
    perm_strides.size = GetRank();
    constexpr size_t perm_array[] = {Perm...};
    for (int i = 0; i < GetRank(); ++i) {
      perm_strides.data[i] = span_.GetStride(perm_array[i]);
    }

    // Create strided layout map
    typename LayoutStride::template Map<ResultShape> perm_map(ResultShape{},
                                                              perm_strides);

    // Create result
    MArrayView<T, ResultShape> result;
    auto& mutable_this = const_cast<MArray&>(*this);
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.span_ = MSpan<ResultShape, LayoutStride>(perm_map);

    return result;
  }

  /// @brief Permute array dimensions (runtime permutation) - returns strided
  /// view
  /// @param perm Permutation vector (length must equal rank)
  /// @return Permuted view with LayoutStride (zero-copy)
  ///
  /// Creates a zero-copy view with permuted dimensions. perm[i] specifies
  /// which original dimension becomes the i-th dimension in the result.
  ///
  /// For runtime permutation on any shape type. Always returns dynamic shape.
  /// Example:
  /// @code
  /// DTensor<int, 3> tensor(2, 3, 4);  // Shape: (2, 3, 4)
  /// DVector<int> perm(3);
  /// perm << 2, 0, 1;  // Permutation: (0,1,2) -> (2,0,1)
  /// auto permuted = tensor.Permute(perm);  // Shape: (4, 2, 3)
  /// @endcode
  template <typename PermVec>
  inline MArrayView<T, DShape<Shape::GetRank()>> Permute(
      const PermVec& perm) const {
    using ResultShape = DShape<Shape::GetRank()>;

    MDECPP_VERIFY(perm.GetSize() == GetRank(),
                  "Permutation size must equal array rank");

    // Verify permutation is valid (contains each index 0..rank-1 exactly once)
    bool seen[details::kMaxNDims] = {false};
    for (int i = 0; i < GetRank(); ++i) {
      int p = perm[i];
      MDECPP_VERIFY(p >= 0 && p < GetRank(),
                    "Permutation index out of range: " + std::to_string(p));
      MDECPP_VERIFY(!seen[p],
                    "Duplicate index in permutation: " + std::to_string(p));
      seen[p] = true;
    }

    // Build permuted shape with runtime loop (supports arbitrary rank)
    int perm_extents[Shape::GetRank()];
    for (int i = 0; i < GetRank(); ++i) {
      perm_extents[i] = GetExtent(perm[i]);
    }

    // Create permuted shape from permuted extents
    ResultShape perm_shape = CreateShapeFromArray<ResultShape>(perm_extents);

    // Simple stride wrapper struct for passing to Map constructor
    struct StrideArray {
      int data[details::kMaxNDims];
      int size;
      constexpr int GetSize() const { return size; }
      constexpr int operator[](int i) const { return data[i]; }
    };

    // Create permuted strides
    StrideArray perm_strides;
    perm_strides.size = GetRank();
    for (int i = 0; i < GetRank(); ++i) {
      perm_strides.data[i] = span_.GetStride(perm[i]);
    }

    // Create strided layout map with permuted shape and strides
    typename LayoutStride::template Map<ResultShape> perm_map(perm_shape,
                                                              perm_strides);

    // Create result with LayoutStride - manually construct to avoid default
    // init issues
    MArrayView<T, ResultShape> result;
    // Access private members directly (we have friend access)
    auto& mutable_this = const_cast<MArray&>(*this);
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.span_ = MSpan<ResultShape, LayoutStride>(perm_map);

    return result;
  }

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
  // ========== Initialization Methods ==========

  /// @brief Set all elements to zero
  inline void SetZeros() {
    const int N = span_.GetSize();
    const bool use_dev = data_.UseDevice();
    T* x = Write(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = T(0););
  }

  /// @brief Set all elements to a constant value
  /// @param value Constant value to set
  inline void SetConstants(const T& value) {
    const int N = span_.GetSize();
    const bool use_dev = data_.UseDevice();
    T* x = Write(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = value;);
  }

  /// @brief Set tensor to identity (all diagonal elements to 1, others to 0)
  /// @note Sets element to 1 if all indices are equal, 0 otherwise
  /// @note For 2D: standard identity matrix; for higher dims: generalized
  /// identity tensor
  inline void SetIdentity();

  // ========== Comma Initialization ==========

  /// @brief Helper class for comma-separated initialization
  ///
  /// Enables Eigen-style comma initialization:
  /// @code
  /// MArray<double, MShape<2, 3>> mat;
  /// mat << 1, 2, 3,
  ///        4, 5, 6;
  /// @endcode
  class CommaInitializer {
   public:
    /// @brief Constructor - starts initialization with first value
    /// @param array Reference to the array being initialized
    /// @param first_value First value to initialize
    inline CommaInitializer(MArray& array, const T& first_value)
        : array_(array), idx_(1) {
      data_ = array_.Write(array_.UseDevice());
      data_[0] = first_value;
    }

    /// @brief Destructor - verify all elements were initialized
    inline ~CommaInitializer() {
      MDECPP_ASSERT(idx_ == array_.GetSize(),
                    "Comma initialization incomplete: provided " +
                        std::to_string(idx_) + " values, expected " +
                        std::to_string(array_.GetSize()));
    }

    /// @brief Add next value via comma operator
    /// @param value Value to add
    /// @return Reference to this initializer for chaining
    inline CommaInitializer& operator,(const T& value) {
      MDECPP_ASSERT(idx_ < array_.GetSize(),
                    "Too many values in comma initialization");
      data_[idx_++] = value;
      return *this;
    }

   private:
    MArray& array_;  ///< Reference to array being initialized
    T* data_;        ///< Pointer to array data
    int idx_;        ///< Current initialization index
  };

  /// @brief Start comma-separated initialization
  /// @param value First value
  /// @return CommaInitializer for remaining values
  ///
  /// @par Example:
  /// @code
  /// mdecpp::MatrixNr mat(2, 3);
  /// mat << 1, 2, 3,
  ///        4, 5, 6;
  /// @endcode
  inline CommaInitializer operator<<(const T& value) {
    return CommaInitializer(*this, value);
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
// NOTE: Binary arithmetic operators (+, -, *, /) and comparison operators
// (==, !=) are now defined in algebra/algops.h to avoid circular dependencies
// and to use simplified template signatures.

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
  // Skip span_ initialization for LayoutStride - it will be set explicitly
  if constexpr (!std::is_same_v<Layout, LayoutStride>) {
    if constexpr (Shape::GetDynamicRank() == 0) {
      span_ = Span(Shape{});
      if (span_.GetSize() > 0) {
        data_.New(span_.GetSize());
      }
    } else {
      span_ = Span();
    }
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

    if constexpr (Shape::IsDynamic()) {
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

// SetIdentity Implementation
template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetIdentity() {
  const int N = span_.GetSize();
  T* x = HostWrite();

  // Create iterator based on whether shape is static or dynamic
  auto CreateIterator = [this]() {
    if constexpr (Shape::IsStatic()) {
      return MIterator<Shape, Layout>();
    } else {
      if constexpr (GetRank() == 1) {
        return MIterator<Shape, Layout>(GetExtent(0));
      } else if constexpr (GetRank() == 2) {
        return MIterator<Shape, Layout>(GetExtent(0), GetExtent(1));
      } else if constexpr (GetRank() == 3) {
        return MIterator<Shape, Layout>(GetExtent(0), GetExtent(1),
                                        GetExtent(2));
      }
    }
  };

  auto iter = CreateIterator();
  for (; !iter.IsExhausted(); ++iter) {
    // Check if all indices are equal (diagonal element)
    bool is_diagonal = true;
    const int first_idx = iter[0];
    for (int dim = 1; dim < GetRank(); ++dim) {
      if (iter[dim] != first_idx) {
        is_diagonal = false;
        break;
      }
    }
    x[iter.GetLinear()] = is_diagonal ? T(1) : T(0);
  }
}

// ============================================================================
// Generic type aliases
// ============================================================================

// Helper template to generate MShape with N dynamic extents
namespace details {
template <typename T, class Seq>
struct DTensorAlias;

template <typename T, int... Extents>
struct DTensorAlias<T, std::integer_sequence<int, Extents...>> {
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
using DTensor = MArray<T, DShape<Rank>>;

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
using DVector = DTensor<T, 1>;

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
using DMatrix = DTensor<T, 2>;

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
using SVector = STensor<T, N>;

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
using SMatrix = STensor<T, M, N>;

// ============================================================================
// View type aliases (using LayoutStride for non-contiguous access patterns)
// ============================================================================

/// @brief Generic dynamic-rank tensor view type
/// @tparam T Element type
/// @tparam Rank Number of dimensions
///
/// View types use LayoutStride to support arbitrary stride patterns,
/// enabling zero-copy operations like Transpose, Permute, and Slice.
///
/// @par Usage:
/// @code
/// DMatrix<double> m(3, 4);
/// auto m_T = m.Transpose();  // Returns DTensorView<double, 2>
/// @endcode
template <typename T, int Rank>
using DTensorView = MArrayView<T, DShape<Rank>>;

/// @brief Dynamic vector view type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DVector<double> v(100);
/// DVectorView<double> v_view = v.Transpose();  // View of same data
/// @endcode
template <typename T>
using DVectorView = DTensorView<T, 1>;

/// @brief Dynamic matrix view type
/// @tparam T Element type
///
/// @par Usage:
/// @code
/// DMatrix<double> m(10, 20);
/// DMatrixView<double> m_T = m.Transpose();  // 20x10 transposed view
/// @endcode
template <typename T>
using DMatrixView = DTensorView<T, 2>;

/// @brief Static-shape tensor view type with arbitrary extents
/// @tparam T Element type
/// @tparam Extents Extents of each dimension
///
/// @par Usage:
/// @code
/// SMatrix<double, 2, 3> m;
/// STensorView<double, 3, 2> m_T = m.Transpose();  // Transposed view
/// @endcode
template <typename T, int... Extents>
using STensorView = MArrayView<T, MShape<Extents...>>;

/// @brief Static-shape vector view type
/// @tparam T Element type
/// @tparam N Vector dimension
///
/// @par Usage:
/// @code
/// SVector<double, 3> v;
/// SVectorView<double, 3> v_view = /* some view operation */;
/// @endcode
template <typename T, int N>
using SVectorView = STensorView<T, N>;

/// @brief Static-shape matrix view type
/// @tparam T Element type
/// @tparam M Number of rows
/// @tparam N Number of columns
///
/// @par Usage:
/// @code
/// SMatrix<double, 2, 3> m;
/// SMatrixView<double, 3, 2> m_T = m.Transpose();  // 3x2 transposed view
/// @endcode
template <typename T, int M, int N>
using SMatrixView = STensorView<T, M, N>;

// ============================================================================
// Explicit template instantiations and type aliases
// ============================================================================

/// Macro for generating dynamic-size vector instantiations and aliases
#define MDECPP_MAKE_DYNAMIC_VECTOR(Type, Suffix)        \
  extern template class MArray<Type, MShape<kDynamic>>; \
  using VectorX##Suffix = MArray<Type, MShape<kDynamic>>;

/// Macro for generating dynamic-size matrix instantiations and aliases
#define MDECPP_MAKE_DYNAMIC_MATRIX(Type, Suffix)                  \
  extern template class MArray<Type, MShape<kDynamic, kDynamic>>; \
  using MatrixX##Suffix = MArray<Type, MShape<kDynamic, kDynamic>>;

/// Macro for generating static-size vector instantiations and aliases
#define MDECPP_MAKE_STATIC_VECTOR(Type, Suffix, Size) \
  extern template class MArray<Type, MShape<Size>>;   \
  using Vector##Size##Suffix = MArray<Type, MShape<Size>>;

/// Macro for generating static-size matrix instantiations and aliases
#define MDECPP_MAKE_STATIC_MATRIX(Type, Suffix, Size)     \
  extern template class MArray<Type, MShape<Size, Size>>; \
  using Matrix##Size##Suffix = MArray<Type, MShape<Size, Size>>;

// Generate aliases for dynamic-size arrays with int and real_t
MDECPP_MAKE_DYNAMIC_VECTOR(int, i)
MDECPP_MAKE_DYNAMIC_VECTOR(real_t, r)
MDECPP_MAKE_DYNAMIC_MATRIX(int, i)
MDECPP_MAKE_DYNAMIC_MATRIX(real_t, r)

// Generate aliases for static-size vectors (2D, 3D, 4D) with int and real_t
MDECPP_MAKE_STATIC_VECTOR(int, i, 2)
MDECPP_MAKE_STATIC_VECTOR(int, i, 3)
MDECPP_MAKE_STATIC_VECTOR(int, i, 4)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 2)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 3)
MDECPP_MAKE_STATIC_VECTOR(real_t, r, 4)

// Generate aliases for static-size matrices (2x2, 3x3, 4x4) with int and real_t
MDECPP_MAKE_STATIC_MATRIX(int, i, 2)
MDECPP_MAKE_STATIC_MATRIX(int, i, 3)
MDECPP_MAKE_STATIC_MATRIX(int, i, 4)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 2)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 3)
MDECPP_MAKE_STATIC_MATRIX(real_t, r, 4)

#undef MDECPP_MAKE_DYNAMIC_VECTOR
#undef MDECPP_MAKE_DYNAMIC_MATRIX
#undef MDECPP_MAKE_STATIC_VECTOR
#undef MDECPP_MAKE_STATIC_MATRIX

// ============================================================================
// Type traits
// ============================================================================
// Helper type trait to check for MArray types
template <typename T>
struct IsMArray : std::false_type {};

template <typename T, typename Shape, typename Layout>
struct IsMArray<MArray<T, Shape, Layout>> : std::true_type {};

template <typename T>
inline constexpr bool kIsMArray = IsMArray<std::decay_t<T>>::value;

// Helper type trait to check for vector types
template <typename T>
struct IsVector : std::false_type {};

template <typename T, int N, typename Layout>
struct IsVector<MArray<T, MShape<N>, Layout>> : std::true_type {};

template <typename T>
inline constexpr bool kIsVector = IsVector<std::decay_t<T>>::value;

template <typename T>
struct IsDVector : std::false_type {};

template <typename T, typename Layout>
struct IsDVector<MArray<T, MShape<kDynamic>, Layout>> : std::true_type {};

template <typename T>
inline constexpr bool kIsDVector = IsDVector<std::decay_t<T>>::value;

template <typename T>
inline constexpr bool kIsSVector = kIsVector<T> && !kIsDVector<T>;

// Helper type trait to check for matrix types
template <typename T>
struct IsMatrix : std::false_type {};

template <typename T, int M, int N, typename Layout>
struct IsMatrix<MArray<T, MShape<M, N>, Layout>> : std::true_type {};

template <typename T>
inline constexpr bool kIsMatrix = IsMatrix<std::decay_t<T>>::value;

template <typename T>
struct IsDMatrix : std::false_type {};

template <typename T, typename Layout>
struct IsDMatrix<MArray<T, MShape<kDynamic, kDynamic>, Layout>>
    : std::true_type {};

template <typename T>
inline constexpr bool kIsDMatrix = IsDMatrix<std::decay_t<T>>::value;

template <typename T>
inline constexpr bool kIsSMatrix = kIsMatrix<T> && !kIsDMatrix<T>;

}  // namespace mdecpp

#endif  // MDECPP_MARRAY_H_
