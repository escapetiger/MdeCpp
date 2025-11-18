// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/dsmarray_impl.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_DSMARRAY_IMPL_H_
#define MDECPP_DSMARRAY_IMPL_H_

#include <algorithm>
#include <utility>
// Note: expr.h is included in marray.h before this file

namespace mdecpp {

// ============================================================================
// Comparison Operators
// ============================================================================

/// @brief Equality comparison for DenseMArray
/// @tparam Tensor Tensor type (must be DenseMArray)
/// @tparam T Element type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays have same shape and all elements are equal
template <typename T, typename Shape, typename Layout>
inline bool operator==(const DenseMArray<T, Shape, Layout>& lhs,
                       const DenseMArray<T, Shape, Layout>& rhs) {
  if (lhs.GetSize() != rhs.GetSize()) return false;
  if (lhs.GetShape().GetSize() != rhs.GetShape().GetSize()) return false;

  const int rank = lhs.GetShape().GetRank();
  for (int i = 0; i < rank; ++i) {
    if (lhs.GetExtent(i) != rhs.GetExtent(i)) return false;
  }

  const T* lhs_data = lhs.Read();
  const T* rhs_data = rhs.Read();
  for (int i = 0; i < lhs.GetSize(); ++i) {
    if (lhs_data[i] != rhs_data[i]) return false;
  }
  return true;
}

/// @brief Inequality comparison for DenseMArray
/// @tparam Tensor Tensor type (must be DenseMArray)
/// @tparam T Element type
/// @param lhs Left-hand side array
/// @param rhs Right-hand side array
/// @return True if arrays differ in shape or any element
template <typename T, typename Shape, typename Layout>
inline bool operator!=(const DenseMArray<T, Shape, Layout>& lhs,
                       const DenseMArray<T, Shape, Layout>& rhs) {
  return !(lhs == rhs);
}

template <typename T, typename Shape, typename Layout>
inline void Swap(DenseMArray<T, Shape, Layout>& lhs,
                 DenseMArray<T, Shape, Layout>& rhs) {
  std::swap(lhs.data_, rhs.data_);
  std::swap(lhs.map_, rhs.map_);
}

template <typename T, typename Shape, typename Layout>
inline DenseMArray<T, Shape, Layout>::DenseMArray() {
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
inline DenseMArray<T, Shape, Layout>::DenseMArray(MemoryType mt) : data_(mt) {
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
inline DenseMArray<T, Shape, Layout>::DenseMArray(const Shape& shape)
    : map_(shape) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
inline DenseMArray<T, Shape, Layout>::DenseMArray(const Shape& shape,
                                                  MemoryType mt)
    : data_(mt), map_(shape) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline DenseMArray<T, Shape, Layout>::DenseMArray(Extents... extents)
    : map_(Shape(extents...)) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize());
  }
}

template <typename T, typename Shape, typename Layout>
template <typename... Extents>
inline DenseMArray<T, Shape, Layout>::DenseMArray(MemoryType mt,
                                                  Extents... extents)
    : data_(mt), map_(Shape(extents...)) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), mt);
  }
}

template <typename T, typename Shape, typename Layout>
inline DenseMArray<T, Shape, Layout>::DenseMArray(const DenseMArray& other)
    : map_(other.map_) {
  if (map_.GetSize() > 0) {
    data_.New(map_.GetSize(), other.data_.GetMemoryType());
    data_.CopyFrom(other.data_, map_.GetSize());
    data_.UseDevice(other.data_.UseDevice());
  }
}

// Assignment operator with broadcasting and expression template support
template <typename T, typename Shape, typename Layout>
template <typename Other>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator=(
    const Other& other) {
  // Check if Other is an expression type (CRTP pattern)
  if constexpr (std::is_base_of_v<Expression<Other>, Other>) {
    // Expression template path: evaluate element-wise
    const int N = GetSize();
    const bool use_dev = UseDevice();
    T* dest_data = ReadWrite(use_dev);
    MDECPP_FORALL_SWITCH(use_dev, i, N, dest_data[i] = other[i];);
  } else {
    // Regular broadcast path for DenseMArray and scalars
    Broadcast(other, AssignOp<T>());
  }
  return *this;
}

// Compound assignment operators with DenseMArray (unified template version)
template <typename T, typename Shape, typename Layout>
template <typename Other>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator+=(
    const Other& other) {
  Broadcast(other, AddOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator-=(
    const Other& other) {
  Broadcast(other, SubOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator*=(
    const Other& other) {
  Broadcast(other, MulOp<T>());
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <typename Other>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator/=(
    const Other& other) {
  Broadcast(other, DivOp<T>());
  return *this;
}

// Compound assignment operators with scalar
template <typename T, typename Shape, typename Layout>
template <Arithmetic U>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator+=(
    const U& value) {
  const bool use_dev = data_.UseDevice();
  T* x = ReadWrite(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  for (; !iter.IsExhausted(); ++iter) {
    int offset = iter.GetOffset();
    x[offset] += T(value);
  }
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <Arithmetic U>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator-=(
    const U& value) {
  const bool use_dev = data_.UseDevice();
  T* x = ReadWrite(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  for (; !iter.IsExhausted(); ++iter) {
    int offset = iter.GetOffset();
    x[offset] -= T(value);
  }
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <Arithmetic U>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator*=(
    const U& value) {
  const bool use_dev = data_.UseDevice();
  T* x = ReadWrite(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  for (; !iter.IsExhausted(); ++iter) {
    int offset = iter.GetOffset();
    x[offset] *= T(value);
  }
  return *this;
}

template <typename T, typename Shape, typename Layout>
template <Arithmetic U>
inline DenseMArray<T, Shape, Layout>& DenseMArray<T, Shape, Layout>::operator/=(
    const U& value) {
  const bool use_dev = data_.UseDevice();
  T* x = ReadWrite(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  for (; !iter.IsExhausted(); ++iter) {
    int offset = iter.GetOffset();
    x[offset] /= T(value);
  }
  return *this;
}

// Unary negation operator
template <typename T, typename Shape, typename Layout>
inline DenseMArray<T, Shape, Layout> DenseMArray<T, Shape, Layout>::operator-()
    const {
  DenseMArray<T, Shape, Layout> result(GetShape());
  const bool use_dev = data_.UseDevice();
  result.UseDevice(use_dev);
  const T* x = Read(use_dev);
  T* y = result.ReadWrite(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  for (; !iter.IsExhausted(); ++iter) {
    int offset = iter.GetOffset();
    y[offset] = -x[offset];
  }
  return result;
}

template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::SetShape(const Shape& shape,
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
inline void DenseMArray<T, Shape, Layout>::SetShape(const Shape& shape,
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
inline void DenseMArray<T, Shape, Layout>::CopyTo(U* dest) const {
  const T* data = HostRead();
  for (int i = 0; i < GetSize(); ++i) {
    dest[i] = static_cast<U>(data[i]);
  }
}

template <typename T, typename Shape, typename Layout>
template <typename U>
inline void DenseMArray<T, Shape, Layout>::CopyFrom(const U* src) {
  T* data = HostWrite();
  for (int i = 0; i < GetSize(); ++i) {
    data[i] = static_cast<T>(src[i]);
  }
}

template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::GrowMemory(int min_size) {
  const int new_size = std::max(min_size, 2 * data_.GetCapacity());
  Memory<T> new_data(new_size, data_.GetMemoryType());
  new_data.CopyFrom(data_, map_.GetSize());
  new_data.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = new_data;
}

template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::CheckBounds(int offset) const {
  MDECPP_ASSERT(
      offset >= 0 && offset < map_.GetSize(),
      "index " << offset << " out of bounds [0, " << map_.GetSize() << ")");
}

template <typename T, typename Shape, typename Layout>
template <typename... Indices>
inline void DenseMArray<T, Shape, Layout>::CheckBounds(
    Indices... indices) const {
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
inline void DenseMArray<T, Shape, Layout>::Broadcast(const Other& other,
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
void DenseMArray<T, Shape, Layout>::PrintImpl(std::ostream& os, int axis,
                                              int offset, int indent) const {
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
void DenseMArray<T, Shape, Layout>::Save(std::ostream& out, int fmt) const {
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
void DenseMArray<T, Shape, Layout>::Load(std::istream& in, int fmt) {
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
inline void DenseMArray<T, Shape, Layout>::SetZeros() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = T(0););
}

template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::SetOnes() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = T(1););
}

/// @brief Set all elements to a constant value
/// @param value Constant value to set
template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::SetConstants(const T& value) {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);
  MDECPP_FORALL_SWITCH(use_dev, i, N, x[i] = value;);
}

template <typename T, typename Shape, typename Layout>
inline void DenseMArray<T, Shape, Layout>::SetIdentity() {
  const int N = map_.GetSize();
  const bool use_dev = data_.UseDevice();
  T* x = Write(use_dev);

  // Create iterator based on whether shape is static or dynamic
  MIterator<Shape, Layout> iter = GetIterator();
  for (int i = iter.GetOffset(); !iter.IsExhausted();
       i = (++iter).GetOffset()) {
    // Check if all indices are equal (diagonal element)
    bool is_diagonal = true;
    const int first_idx = iter[0];
    for (int dim = 1; dim < GetRank(); ++dim) {
      if (iter[dim] != first_idx) {
        is_diagonal = false;
        break;
      }
    }
    x[i] = is_diagonal ? T(1) : T(0);
  }
}

template <typename T, typename Shape, typename Layout>
inline MArrayView<T, TransposedShape<Shape>>
DenseMArray<T, Shape, Layout>::Transpose() const {
  using ResultShape = TransposedShape<Shape>;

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
  auto& mutable_this = const_cast<DenseMArray&>(*this);
  result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
  result.map_ = trans_map;

  return result;
}

template <typename T, typename Shape, typename Layout>
template <size_t... Is>
inline MArrayView<T, PermutedShape<Shape, Is...>>
DenseMArray<T, Shape, Layout>::Permute() const {
  using ResultShape = PermutedShape<Shape, Is...>;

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
  auto& mutable_this = const_cast<DenseMArray&>(*this);
  result.data_.MakeAlias(mutable_this.data_, 0, GetSize());
  result.map_ = perm_map;

  return result;
}

template <typename T, typename Shape, typename Layout>
template <HighRankShape S>
inline MArrayView<T, DShape<S::GetRank() - 1>>
DenseMArray<T, Shape, Layout>::Slice(int dim, int index) const {
  MDECPP_VERIFY(dim >= 0 && dim < GetRank(),
                "Slice dimension out of bounds: " + std::to_string(dim) +
                    " (must be in [0, " + std::to_string(GetRank()) + "))");
  MDECPP_VERIFY(index >= 0 && index < GetExtent(dim),
                "Slice index out of bounds: " + std::to_string(index) +
                    " (must be in [0, " + std::to_string(GetExtent(dim)) +
                    "))");

  constexpr int ResultRank = S::GetRank() - 1;
  using ResultShape = DShape<ResultRank>;

  // Build new shape with dimension `dim` removed
  int new_extents[ResultRank];
  int new_strides[ResultRank];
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
  int strides[ResultRank];
  for (int i = 0; i < ResultRank; ++i) {
    strides[i] = new_strides[i];
  }

  typename LayoutStride::template Map<ResultShape> map(result_shape, strides);

  // Create result view
  MArrayView<T, ResultShape> result;
  auto& mutable_this = const_cast<DenseMArray&>(*this);

  // Compute offset for the sliced index
  const int offset = index * map_.GetStride(dim);

  // For the MakeAlias, we need the memory range that will be accessed.
  // The sliced view has its own shape/stride, and it will access elements
  // through its stride pattern starting from offset.
  // The maximum linear index that can be accessed is:
  // offset + sum((extent[i]-1) * stride[i]) for all i in result dimensions
  int max_offset = offset;
  for (int i = 0; i < ResultRank; ++i) {
    max_offset += (new_extents[i] - 1) * new_strides[i];
  }
  // Size of memory range that might be accessed
  int alias_size = max_offset - offset + 1;

  result.data_.MakeAlias(mutable_this.data_, offset, alias_size);
  result.map_ = map;

  return result;
}

// ============================================================================
// Reduction Operations (DenseMArray-specific, uses MIterator for
// layout-awareness)
// ============================================================================

template <typename T, typename Shape, typename Layout>
inline T DenseMArray<T, Shape, Layout>::Norm(int p) const {
  const int N = GetSize();
  MDECPP_ASSERT(N > 0, "array is empty");
  if (p == 0) {
    // L0 "norm": total number of elements
    return T(N);
  }

  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  T result = T(0);
  for (int i = iter.GetOffset(); !iter.IsExhausted();
       i = (++iter).GetOffset()) {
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
inline T DenseMArray<T, Shape, Layout>::Sum() const {
  const int N = GetSize();
  MDECPP_ASSERT(N > 0, "array is empty");
  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  int i = iter.GetOffset();
  T result = T(0);
  for (; !iter.IsExhausted(); i = (++iter).GetOffset()) {
    result += x[i];
  }
  return result;
}

template <typename T, typename Shape, typename Layout>
inline T DenseMArray<T, Shape, Layout>::Product() const {
  const int N = GetSize();
  MDECPP_ASSERT(N > 0, "array is empty");
  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  int i = iter.GetOffset();
  T result = T(1);
  for (; !iter.IsExhausted(); i = (++iter).GetOffset()) {
    result *= x[i];
  }
  return result;
}

template <typename T, typename Shape, typename Layout>
inline T DenseMArray<T, Shape, Layout>::Mean() const {
  return Sum() / T(GetSize());
}

template <typename T, typename Shape, typename Layout>
inline T DenseMArray<T, Shape, Layout>::Maximum() const {
  const int N = GetSize();
  MDECPP_ASSERT(N > 0, "array is empty");
  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  int i = iter.GetOffset();
  T result = x[i];
  for (; !iter.IsExhausted(); i = (++iter).GetOffset()) {
    if (x[i] > result) result = x[i];
  }
  return result;
}

template <typename T, typename Shape, typename Layout>
inline T DenseMArray<T, Shape, Layout>::Minimum() const {
  const int N = GetSize();
  MDECPP_ASSERT(N > 0, "array is empty");
  const bool use_dev = data_.UseDevice();
  const T* x = Read(use_dev);
  MIterator<Shape, Layout> iter = GetIterator();
  int i = iter.GetOffset();
  T result = x[i];
  for (; !iter.IsExhausted(); i = (++iter).GetOffset()) {
    if (x[i] < result) result = x[i];
  }
  return result;
}

}  // namespace mdecpp

#endif  // MDECPP_DSMARRAY_IMPL_H_
