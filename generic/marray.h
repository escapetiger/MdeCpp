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
/// @see Layout::Map for shape and stride management
/// @see Memory for underlying memory management
/// @see MShape for shape specification

#include <cmath>
#include <iostream>
#include <type_traits>
#include <utility>
#include <algorithm>

#include "generic/error.h"
#include "generic/memory.h"
#include "generic/device.h"
#include "generic/mindex.h"
#include "generic/forall.h"

namespace mdecpp {

template <typename T>
struct PlusOp {
  constexpr T operator()(const T& a, const T& b) const { return a + b; }
};

template <typename T>
struct MinusOp {
  constexpr T operator()(const T& a, const T& b) const { return a - b; }
};

template <typename T>
struct MultipliesOp {
  constexpr T operator()(const T& a, const T& b) const { return a * b; }
};

template <typename T>
struct DividesOp {
  constexpr T operator()(const T& a, const T& b) const { return a / b; }
};

template <typename T>
struct AssignOp {
  constexpr T operator()(const T& a, const T& b) const { return b; }
};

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
/// @see Layout::Map for shape and stride management
/// @see Memory for underlying memory management
/// @see UArray for 1D dynamic arrays
template <typename T, typename Shape, typename Layout>
class MArray {
 public:
  /// Type aliases
  using MapType = typename Layout::template Map<Shape>;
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
    const int N = map_.GetSize();
    T* x = Write();
    MDECPP_FORALL_SWITCH(data_.UseDevice(), i, N, x[i] = value;);
    return *this;
  }

  /// @brief Assignment from another array with broadcasting support
  /// @tparam A Array type (can be any MArray instantiation)
  /// @param other Source array to assign from
  /// @return Reference to this array
  ///
  /// Supports broadcasting when shapes are compatible:
  /// - Same size: element-wise copy
  /// - Vector to matrix: broadcasts vector along first dimension
  /// - General broadcasting: dimensions must be equal or one is 1
  template <typename Other>
  inline MArray& operator=(const Other& other);

  // ========== Compound Arithmetic Operators ==========

  /// Element-wise addition with another array (supports broadcasting)
  template <typename Other>
  inline MArray& operator+=(const Other& other);
  /// Element-wise subtraction with another array (supports broadcasting)
  template <typename Other>
  inline MArray& operator-=(const Other& other);
  /// Element-wise multiplication with another array (supports broadcasting)
  template <typename Other>
  inline MArray& operator*=(const Other& other);
  /// Element-wise division with another array (supports broadcasting)
  template <typename Other>
  inline MArray& operator/=(const Other& other);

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
  inline const Shape& GetShape() const { return map_.GetShape(); }

  /// @brief Change the shape, reallocating if necessary
  /// @param shape New shape
  inline void SetShape(const Shape& shape) {
    if (shape.GetSize() > data_.GetCapacity()) {
      GrowMemory(shape.GetSize());
    }
    map_ = MapType(shape);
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

  /// @brief Get the layout map
  /// @return Reference to the layout map
  inline const MapType& GetMap() const { return map_; }

  /// @brief Check if array uses LayoutLeft (column-major)
  /// @return True if layout is LayoutLeft
  inline bool IsLayoutLeft() const {
    return std::is_same<Layout, LayoutLeft>::value;
  }

  /// @brief Check if array uses LayoutRight (row-major)
  /// @return True if layout is LayoutRight
  inline bool IsLayoutRight() const {
    return std::is_same<Layout, LayoutRight>::value;
  }

  /// @brief Check if array uses LayoutStride (custom strides)
  /// @return True if layout is LayoutStride
  inline bool IsLayoutStride() const {
    return std::is_same<Layout, LayoutStride>::value;
  }

  /// @brief Get the current number of elements
  /// @return Number of elements in the array
  inline int GetSize() const { return map_.GetSize(); }

  /// @brief Get extent (size) along a specific dimension
  /// @param dim Dimension index
  /// @return Extent along dimension i
  inline int GetExtent(int dim) const { return map_.GetExtent(dim); }

  /// @brief Check if array is empty
  /// @return True if GetSize() == 0
  inline bool IsEmpty() const { return GetSize() == 0; }

  /// @brief Create an MIterator instance for this array
  /// @return MIterator for traversing the array
  inline MIterator<Shape, Layout> GetIterator() const {
    return MIterator<Shape, Layout>(map_);
  }

  /// @brief Delete all elements and free memory
  inline void DeleteAll() {
    const bool use_dev = data_.UseDevice();
    data_.Delete();
    data_.Reset();
    map_ = MapType();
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
    return ptr[map_(indices...)];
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
    return ptr[map_(indices...)];
  }

  /// @brief Element access with bounds checking (debug builds)
  /// @param i Linear index (must be in [0, GetSize()))
  /// @return Reference to element at index
  inline T& operator[](int i) {
    CheckBounds(i);
    T* ptr = ReadWrite(UseDevice());
    return ptr[i];
  }

  /// @brief Element access with bounds checking (const, debug builds)
  /// @param i Linear index (must be in [0, GetSize()))
  /// @return Const reference to element at index
  inline const T& operator[](int i) const {
    CheckBounds(i);
    const T* ptr = Read(UseDevice());
    return ptr[i];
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
    return mdecpp::Read(data_, map_.GetSize(), on_dev);
  }

  /// @brief Get read-only host pointer
  /// @return Const pointer to host data
  inline const T* HostRead() const {
    return mdecpp::Read(data_, map_.GetSize(), false);
  }

  /// @brief Get write-only pointer (invalidates other copy)
  /// @param on_dev If true, get device pointer; else get host pointer
  /// @return Pointer to data
  inline T* Write(bool on_dev = true) {
    return mdecpp::Write(data_, map_.GetSize(), on_dev);
  }

  /// @brief Get write-only host pointer
  /// @return Pointer to host data
  inline T* HostWrite() { return mdecpp::Write(data_, map_.GetSize(), false); }

  /// @brief Get read-write pointer (synchronizes data if needed)
  /// @param on_dev If true, get device pointer; else get host pointer
  /// @return Pointer to data
  inline T* ReadWrite(bool on_dev = true) {
    return mdecpp::ReadWrite(data_, map_.GetSize(), on_dev);
  }

  /// @brief Get read-write host pointer
  /// @return Pointer to host data
  inline T* HostReadWrite() {
    return mdecpp::ReadWrite(data_, map_.GetSize(), false);
  }

  // ========== Copy Operations ==========

  /// @brief Copy data from another MArray
  /// @param src Source array (must have compatible size)
  inline void CopyFrom(const MArray& src) {
    MDECPP_ASSERT(src.map_.GetSize() <= map_.GetSize(), "source too large");
    if (map_.GetSize() == 0) return;
    data_.CopyFrom(src.data_, src.map_.GetSize());
  }

  /// @brief Copy data from host pointer
  /// @param src Source host pointer (must have at least GetSize() elements)
  inline void CopyFromHost(const T* src) {
    if (map_.GetSize() == 0) return;
    data_.CopyFromHost(src, map_.GetSize());
  }

  /// @brief Copy data to another MArray (resizes destination if needed)
  /// @param dest Destination array
  inline void CopyTo(MArray& dest) const {
    if (map_.GetSize() == 0) return;
    data_.CopyTo(dest.data_, map_.GetSize());
  }

  /// @brief Copy data to host pointer
  /// @param dest Destination host pointer (must have at least GetSize()
  /// elements)
  inline void CopyToHost(T* dest) const {
    if (map_.GetSize() == 0) return;
    data_.CopyToHost(dest, map_.GetSize());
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
    map_ = MapType(shape);
    data_.Wrap(data, map_.GetSize(), own_data);
  }

  /// @brief Make this a non-owning reference with specific memory type
  /// @param data Pointer to external data
  /// @param shape Shape of the data
  /// @param mt Memory type of the data
  /// @param own_data If true, take ownership of the data
  inline void MakeRef(T* data, const Shape& shape, MemoryType mt,
                      bool own_data) {
    data_.Delete();
    map_ = MapType(shape);
    data_.Wrap(data, map_.GetSize(), mt, own_data);
  }

  /// @brief Make this a reference (alias) to another MArray
  /// @param master Source array to reference
  inline void MakeRef(const MArray& master) {
    data_.Delete();
    map_ = master.map_;
    data_.MakeAlias(master.GetMemory(), 0, map_.GetSize());
  }

  // ========== Cross-Rank View Methods ==========

  /// @brief Create a different-rank view of this array's data (zero-copy)
  /// @tparam ResultShape Shape type for the target array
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
  template <typename ResultShape>
  inline MArray<T, ResultShape, Layout> ViewAs(const ResultShape& shape) const {
    MDECPP_VERIFY(
        shape.GetSize() == GetSize(),
        "ViewAs: total size must match (current=" + std::to_string(GetSize()) +
            ", target=" + std::to_string(shape.GetSize()) + ")");

    MArray<T, ResultShape, Layout> result;
    // Cast away const to get non-const reference for MakeAlias
    auto& mutable_this = const_cast<MArray&>(*this);
    // Directly access private members (allowed via friend declaration)
    result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
    result.map_ = typename Layout::template Map<ResultShape>(shape);
    return result;
  }

  /// @brief Create a different-rank view with variadic extents (zero-copy)
  /// @tparam ResultShape Shape type for the target array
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
  template <typename ResultShape, typename... Extents>
  inline MArray<T, ResultShape, Layout> ViewAs(Extents... extents) const {
    ResultShape shape;
    if constexpr (ResultShape::GetDynamicRank() > 0) {
      // Dynamic shape: construct with extents
      shape = ResultShape(extents...);
    }
    // Static shape: use default constructor (extents are compile-time)
    return ViewAs(shape);
  }

  // ========== Transpose and Permute Methods ==========
 public:
  /// @brief Transpose array with reversed dimensions
  /// @return Transposed view with reversed shape
  inline MArrayView<T, ReverseShape<Shape>> Transpose() const;

  /// @brief Permute array dimensions (static shapes, compile-time permutation)
  /// @tparam Perm Permutation indices as template parameters
  /// @return Permuted view with permuted compile-time shape
  ///
  /// For static shapes, specify permutation at compile time for maximum
  /// efficiency. For runtime permutation on any shape type. Always returns
  /// dynamic shape.
  ///
  /// Example:
  /// @code
  /// STensor<int, 2, 3, 4> tensor;  // Shape: (2, 3, 4)
  /// auto permuted = tensor.Permute<2, 0, 1>();  // Shape: (4, 2, 3)
  /// @endcode
  /// @code
  /// DTensor<int, 3> tensor(2, 3, 4);  // Shape: (2, 3, 4)
  /// auto permuted = tensor.Permute<2, 0, 1>();  // Shape: (4, 2, 3)
  /// @endcode
  template <size_t... Is>
  inline MArrayView<T, PermuteShape<Shape, Is...>> Permute() const;

  // ========== Slicing and Subarray Views ==========

  /// @brief Extract a slice along a specific dimension (zero-copy)
  /// @param dim Dimension to slice along
  /// @param index Index along that dimension
  /// @return View with rank reduced by 1
  ///
  /// Creates a zero-copy view by fixing one dimension at a specific index,
  /// reducing the rank by 1. The resulting view shares memory with the
  /// original array.
  ///
  /// @par Example:
  /// @code
  /// DTensor<double, 3> tensor(2, 3, 4);  // 2x3x4 tensor
  /// auto slice = tensor.Slice(1, 2);     // Fix dimension 1 at index 2
  /// // Result is 2x4 matrix (dimensions 0 and 2)
  /// slice(0, 3) = 42.0;  // Modifies tensor(0, 2, 3)
  ///
  /// DMatrix<double> mat(3, 4);  // 3x4 matrix
  /// auto col = mat.Slice(1, 2); // Extract column 2 (3rd column)
  /// // Result is a 3-element vector
  /// @endcode
  template <int R = Shape::GetRank(), typename = std::enable_if_t<(R > 1)>>
  inline MArrayView<T, DShape<R - 1>> Slice(int dim, int index) const;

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
  inline void SetZeros();

  /// @brief Set all elements to one
  inline void SetOnes();

  /// @brief Set all elements to a constant value
  /// @param value Constant value to set
  inline void SetConstants(const T& value);

  /// @brief Set tensor to identity (all diagonal elements to 1, others to 0)
  /// @note Sets element to 1 if all indices are equal, 0 otherwise
  /// @note For 2D: standard identity matrix; for higher dims: generalized
  /// identity tensor
  inline void SetIdentity();

  /// @brief Compute p-norm of the array
  /// @param p Norm parameter:
  ///          - p = 0: L0 "norm" (total number of elements)
  ///          - p = 1: L1 norm (sum of absolute values)
  ///          - p = 2: L2 norm (Euclidean, default)
  ///          - p = -1: L-infinity norm (maximum absolute value)
  ///          - p > 0: General Lp norm
  /// @return The p-norm value
  ///
  /// @par Layout Awareness:
  /// This method is layout-aware and works correctly with strided layouts,
  /// including sliced views (e.g., row or column slices of matrices).
  /// For rank-1 arrays with non-unit stride, it properly accounts for the
  /// stride when accessing elements.
  inline T Norm(int p = 2) const;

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

  /// @brief Apply binary operation with broadcasting support
  /// @tparam A Array type (can be any MArray instantiation)
  /// @tparam BinaryOp Binary operation type (e.g., PlusOp, MinusOp)
  /// @param other Other array to operate with
  /// @param op Binary operation functor
  template <typename Other, typename BinaryOp>
  inline void Broadcast(const Other& other, BinaryOp op);

 private:
  Memory<T> data_;  ///< Underlying memory storage
  MapType map_;     ///< Layout map (shape + strides + mapping logic)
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
  std::swap(lhs.map_, rhs.map_);
}

// ============================================================================
// Inline function implementations
// ============================================================================

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray() {
  if constexpr (Shape::GetDynamicRank() == 0 &&
                !std::is_same_v<Layout, LayoutStride>) {
    // Static shape (non-stride): initialize map with default shape
    map_ = MapType(Shape{});
    if (map_.GetSize() > 0) {
      data_.New(map_.GetSize());
    }
  }
  // For dynamic shapes or LayoutStride, map_ is default-constructed
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(MemoryType mt) : data_(mt) {
  if constexpr (Shape::GetDynamicRank() == 0 &&
                !std::is_same_v<Layout, LayoutStride>) {
    map_ = MapType(Shape{});
    if (map_.GetSize() > 0) {
      data_.New(map_.GetSize());
    }
  }
  // For dynamic shapes or LayoutStride, map_ is default-constructed
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape) : map_(shape) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape, MemoryType mt)
    : data_(mt), map_(shape) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline MArray<T, Shape, Layout>::MArray(Extents... extents)
    : map_(Shape(extents...)) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline MArray<T, Shape, Layout>::MArray(MemoryType mt, Extents... extents)
    : data_(mt), map_(Shape(extents...)) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const MArray& other)
    : map_(other.map_) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), other.data_.GetMemoryType());
    data_.CopyFrom(other.data_, map_.GetSize());
    data_.UseDevice(other.data_.UseDevice());
  }
}

// Assignment operator with broadcasting
template <typename T, typename Shape, typename Layout>
template <typename Other>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator=(
    const Other& other) {
  Broadcast(other, AssignOp<T>());
  return *this;
}

// Compound assignment operators with MArray (unified template version)
template <typename T, typename Shape, typename Layout>
template <typename Other>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator+=(
    const Other& other) {
  Broadcast(other, PlusOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator-=(
    const Other& other) {
  Broadcast(other, MinusOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator*=(
    const Other& other) {
  Broadcast(other, MultipliesOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline MArray<T, Shape, Layout>& MArray<T, Shape, Layout>::operator/=(
    const Other& other) {
  Broadcast(other, DividesOp<T>());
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
      map_ = MapType(shape);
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
  map_ = MapType(shape);
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetShape(const Shape& shape,
                                               const T& val) {
  const int old_size = map_.GetSize();
  SetShape(shape);
  if (map_.GetSize() > old_size) {
    T* data = data_;
    for (int i = old_size; i < map_.GetSize(); ++i) {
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
  new_data.CopyFrom(data_, map_.GetSize());
  new_data.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = new_data;
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::CheckBounds(int linear_index) const {
  MDECPP_ASSERT(linear_index >= 0 && linear_index < map_.GetSize(),
                "index " << linear_index << " out of bounds [0, "
                         << map_.GetSize() << ")");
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
template <typename Other, typename BinaryOp>
inline void MArray<T, Shape, Layout>::Broadcast(const Other& other,
                                                BinaryOp op) {
  const bool use_dev = data_.UseDevice();

  // Special case: Scalar broadcasting (rank 0)
  if (other.GetRank() == 0) {
    const int N = GetSize();
    T* x_data = ReadWrite(use_dev);
    const T scalar_value = *other.Read(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N,
                         x_data[i] = op(x_data[i], scalar_value););
    return;
  }

  // Detect if other array has strided layout
  // Check if A has GetMap() method and if its type is LayoutStride-based
  const bool other_is_strided =
      other.GetRank() == 1 && other.GetMap().GetStride(0) != 1;

  // Check if broadcasting is needed
  if (GetSize() == other.GetSize()) {
    // Element-wise operation (same size)
    const int N = GetSize();
    T* x_data = ReadWrite(use_dev);
    const T* y_data = other.Read(use_dev);

    // For strided 1D views, account for the stride
    if (other_is_strided) {
      const int stride = other.GetMap().GetStride(0);
      MDECPP_FORALL_SWITCH(use_dev, i, N,
                           x_data[i] = op(x_data[i], y_data[i * stride]););
    } else {
      // Standard contiguous access
      MDECPP_FORALL_SWITCH(use_dev, i, N,
                           x_data[i] = op(x_data[i], y_data[i]););
    }
  } else {
    // Broadcasting: other must be broadcastable to this
    MDECPP_VERIFY(other.GetRank() == 1 || other.GetRank() == GetRank(),
                  "Broadcasting: incompatible ranks");

    if (other.GetRank() == 1) {
      // Vector broadcasting to higher-rank array
      // For column-major layout: broadcast vector along first dimension
      MDECPP_VERIFY(other.GetSize() == GetExtent(0),
                    "Broadcasting: vector size must match first dimension");

      const int vec_size = other.GetSize();
      T* x_data = ReadWrite(use_dev);
      const T* vec_data = other.Read(use_dev);

      // Account for potential stride in the vector
      if (other_is_strided) {
        const int stride = other.GetMap().GetStride(0);
        MDECPP_FORALL_SWITCH(use_dev, idx, GetSize(), {
          const int i = idx % vec_size;  // Index in vector
          x_data[idx] = op(x_data[idx], vec_data[i * stride]);
        });
      } else {
        MDECPP_FORALL_SWITCH(use_dev, idx, GetSize(), {
          const int i = idx % vec_size;  // Index in vector
          x_data[idx] = op(x_data[idx], vec_data[i]);
        });
      }
    } else {
      // General broadcasting for same-rank arrays
      // Check that all dimensions are either equal or one is 1
      bool broadcastable = true;
      for (int d = 0; d < GetRank(); ++d) {
        if (GetExtent(d) != other.GetExtent(d) && other.GetExtent(d) != 1) {
          broadcastable = false;
          break;
        }
      }
      MDECPP_VERIFY(broadcastable,
                    "Broadcasting: dimensions must be compatible");

      // Perform broadcasting operation
      T* x_data = ReadWrite(use_dev);
      const T* y_data = other.Read(use_dev);

      // Capture member variables for CUDA lambda
      int extents[GetRank()];
      int other_extents[GetRank()];
      for (int d = 0; d < GetRank(); ++d) {
        extents[d] = GetExtent(d);
        other_extents[d] = other.GetExtent(d);
      }

      MDECPP_FORALL_SWITCH(use_dev, idx, GetSize(), {
        // Compute multi-dimensional index for this array
        int temp_idx = idx;
        int other_idx = 0;
        int stride = 1;
        for (int d = GetRank() - 1; d >= 0; --d) {
          int coord = temp_idx % extents[d];
          temp_idx /= extents[d];
          // For other array, use coord or 0 if dimension is 1
          int other_coord = (other_extents[d] == 1) ? 0 : coord;
          other_idx += other_coord * stride;
          stride *= other_extents[d];
        }
        x_data[idx] = op(x_data[idx], y_data[other_idx]);
      });
    }
  }
}

template <typename T, typename Shape, typename Layout>
void MArray<T, Shape, Layout>::PrintImpl(std::ostream& os, int axis, int offset,
                                         int indent) const {
  const int limit = PrintFlag<T>::kLimit;
  int size = map_.GetExtent(axis);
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
      stride *= map_.GetExtent(i);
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

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetZeros() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = T(0););
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetOnes() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = T(1););
}

/// @brief Set all elements to a constant value
/// @param value Constant value to set
template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetConstants(const T& value) {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = value;);
}

template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetIdentity() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);

  // Create iterator based on whether shape is static or dynamic
  MIterator<Shape, Layout> iter = GetIterator();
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

template <typename T, typename Shape, typename Layout>
inline T MArray<T, Shape, Layout>::Norm(int p) const {
  MDECPP_ASSERT(GetSize() > 0, "array is empty");
  const int N = GetSize();
  if (p == 0) {
    // L0 "norm": total number of elements
    return T(N);
  }

  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  T result = T(0);
  for (; !iter.IsExhausted(); ++iter) {
    int i = iter.GetLinear();
    if (p == 1) {
      // L1 norm: sum of absolute values
      result += std::abs(x[i]);
    } else if (p == 2) {
      // L2 norm: Euclidean norm
      result += x[i] * x[i];
    } else if (p == -1) {
      // L-infinity norm: maximum absolute value
      T abs_val = std::abs(x[i]);
      if (abs_val > result) result = abs_val;
    } else if (p > 0) {
      // General Lp norm
      result += std::pow(std::abs(x[i]), T(p));
    }
  }
  if (p == 2) {
    return std::sqrt(result);
  } else if (p > 0) {
    return std::pow(result, T(1) / T(p));
  } else {
    return result;
  }
}

template <typename T, typename Shape, typename Layout>
inline MArrayView<T, ReverseShape<Shape>> MArray<T, Shape, Layout>::Transpose()
    const {
  using ResultShape = ReverseShape<Shape>;

  ResultShape trans_shape = CreateReverseShape<Shape>(GetShape());

  // Create transposed strides (reverse order)
  constexpr int kRank = GetRank();
  int trans_strides[kRank];
  for (int i = 0; i < kRank; ++i) {
    trans_strides[i] = map_.GetStride(kRank - 1 - i);
  }

  // Create strided layout map with transposed shape and strides
  typename LayoutStride::template Map<ResultShape> trans_map(trans_shape,
                                                             trans_strides);

  // Create result with LayoutStride
  MArrayView<T, ResultShape> result;
  auto& mutable_this = const_cast<MArray&>(*this);
  result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
  result.map_ = trans_map;

  return result;
}

template <typename T, typename Shape, typename Layout>
template <size_t... Is>
inline MArrayView<T, PermuteShape<Shape, Is...>>
MArray<T, Shape, Layout>::Permute() const {
  using ResultShape = PermuteShape<Shape, Is...>;

  MDECPP_VERIFY(sizeof...(Is) == GetRank(),
                "Permutation size must equal array rank");

  // Verify permutation is valid (contains each index 0..rank-1 exactly once)
  constexpr int perm[] = {Is...};
  bool seen[GetRank()] = {false};
  for (int i = 0; i < GetRank(); ++i) {
    int p = perm[i];
    MDECPP_VERIFY(p >= 0 && p < GetRank(),
                  "Permutation index out of range: " + std::to_string(p));
    MDECPP_VERIFY(!seen[p],
                  "Duplicate index in permutation: " + std::to_string(p));
    seen[p] = true;
  }

  ResultShape perm_shape = CreatePermuteShape<Shape, Is...>(GetShape());

  // Create permuted strides using compile-time permutation
  constexpr int kRank = GetRank();
  int perm_strides[kRank];
  for (int i = 0; i < kRank; ++i) {
    perm_strides[i] = map_.GetStride(perm[i]);
  }

  // Create strided layout map
  typename LayoutStride::template Map<ResultShape> perm_map(perm_shape,
                                                            perm_strides);

  // Create result
  MArrayView<T, ResultShape> result;
  auto& mutable_this = const_cast<MArray&>(*this);
  result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
  result.map_ = perm_map;

  return result;
}

template <typename T, typename Shape, typename Layout>
template <int R, typename>
inline MArrayView<T, DShape<R - 1>> MArray<T, Shape, Layout>::Slice(
    int dim, int index) const {
  MDECPP_VERIFY(dim >= 0 && dim < GetRank(),
                "Slice dimension out of bounds: " + std::to_string(dim) +
                    " (must be in [0, " + std::to_string(GetRank()) + "))");
  MDECPP_VERIFY(index >= 0 && index < GetExtent(dim),
                "Slice index out of bounds: " + std::to_string(index) +
                    " (must be in [0, " + std::to_string(GetExtent(dim)) +
                    "))");

  using ResultShape = DShape<R - 1>;

  // Build new shape with dimension `dim` removed
  int new_extents[R - 1];
  int new_strides[R - 1];
  int out_idx = 0;
  for (int i = 0; i < GetRank(); ++i) {
    if (i != dim) {
      new_extents[out_idx] = GetExtent(i);
      new_strides[out_idx] = map_.GetStride(i);
      out_idx++;
    }
  }

  // Create result shape
  ResultShape result_shape = ResultShape(new_extents);

  // Create result strides
  int strides[R - 1];
  for (int i = 0; i < R - 1; ++i) {
    strides[i] = new_strides[i];
  }

  typename LayoutStride::template Map<ResultShape> map(result_shape, strides);

  // Create result view
  MArrayView<T, ResultShape> result;
  auto& mutable_this = const_cast<MArray&>(*this);

  // Compute offset for the sliced index
  const int offset = index * map_.GetStride(dim);

  // For the MakeAlias, we need the memory range that will be accessed.
  // The sliced view has its own shape/stride, and it will access elements
  // through its stride pattern starting from offset.
  // The maximum linear index that can be accessed is:
  // offset + sum((extent[i]-1) * stride[i]) for all i in result dimensions
  int max_offset = offset;
  for (int i = 0; i < R - 1; ++i) {
    max_offset += (new_extents[i] - 1) * new_strides[i];
  }
  // Size of memory range that might be accessed
  int alias_size = max_offset - offset + 1;

  result.data_.MakeAlias(mutable_this.data_, offset, alias_size);
  result.map_ = map;

  return result;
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

/// @brief Scalar type (rank-0 tensor)
/// @tparam T Element type
/// @par Usage:
/// @code
/// Scalar<double> s;          // Scalar of type double
/// Scalar<int> si;            // Scalar of type int
/// s = 3.14;                  // Assign value
/// double val = s();          // Access value
/// @endcode
template <typename T>
using Scalar = MArray<T, DShape<0>>;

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
#define MDECPP_MAKE_DYNAMIC_VECTOR(Type, Suffix)              \
  extern template class MArray<Type, MShape<kDynamicExtent>>; \
  using VectorX##Suffix = MArray<Type, MShape<kDynamicExtent>>;

/// Macro for generating dynamic-size matrix instantiations and aliases
#define MDECPP_MAKE_DYNAMIC_MATRIX(Type, Suffix)                              \
  extern template class MArray<Type, MShape<kDynamicExtent, kDynamicExtent>>; \
  using MatrixX##Suffix = MArray<Type, MShape<kDynamicExtent, kDynamicExtent>>;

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
struct IsDVector<MArray<T, MShape<kDynamicExtent>, Layout>> : std::true_type {};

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
struct IsDMatrix<MArray<T, MShape<kDynamicExtent, kDynamicExtent>, Layout>>
    : std::true_type {};

template <typename T>
inline constexpr bool kIsDMatrix = IsDMatrix<std::decay_t<T>>::value;

template <typename T>
inline constexpr bool kIsSMatrix = kIsMatrix<T> && !kIsDMatrix<T>;

}  // namespace mdecpp

#endif  // MDECPP_MARRAY_H_
