// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/marray.h
// Author: Yi Cai
// ============================================================================

#ifndef ALGEBRA_MARRAY_H_
#define ALGEBRA_MARRAY_H_

#include <iostream>
#include <type_traits>
#include <initializer_list>
#include <utility>
#include <algorithm>

#include "generic/error.h"
#include "generic/memory.h"
#include "generic/device.h"
#include "algebra/mspan.h"

namespace mdecpp {

template <typename T, typename ShapeType, typename LayoutPolicy = LayoutLeft>
class MArray;

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void Swap(MArray<T, ShapeType, LayoutPolicy>& lhs,
                 MArray<T, ShapeType, LayoutPolicy>& rhs);

template <typename T, typename ShapeType, typename LayoutPolicy>
class MArray {
 public:
  using value_type = T;
  using reference = T&;
  using const_reference = const T&;
  using shape_type = ShapeType;
  using layout_type = LayoutPolicy;
  using span_type = MSpan<ShapeType, LayoutPolicy>;

  static constexpr int Rank() { return ShapeType::Rank(); }

  friend void Swap<T, ShapeType, LayoutPolicy>(MArray& a, MArray& b);

  MArray();

  explicit inline MArray(MemoryType mt);

  explicit inline MArray(const shape_type& shape);

  inline MArray(const shape_type& shape, MemoryType mt);

  template <typename... Extents>
  explicit inline MArray(Extents... exts);

  template <typename... Extents>
  inline MArray(MemoryType mt, Extents... exts);

  inline MArray(const MArray& other);

  inline MArray(MArray&& other) noexcept : MArray() { Swap(*this, other); }

  ~MArray() { memory_.Delete(); }

  inline MArray& operator=(const MArray& other);

  inline MArray& operator=(MArray&& other) noexcept;

  inline MArray& operator=(const T& value);

  inline const shape_type& Shape() const { return span_.Shape(); }

  inline void SetShape(const shape_type& new_shape);

  inline void SetShape(const shape_type& new_shape, MemoryType mt);

  inline void SetShape(const shape_type& new_shape, const T& init_value);

  template <typename... Extents>
  inline void SetShape(Extents... exts) {
    SetShape(shape_type(exts...));
  }

  inline void Reserve(const shape_type& capacity_shape);

  inline const span_type& Span() const { return span_; }

  inline int Size() const { return span_.Size(); }

  inline int Extent(int d) const { return span_.Extent(d); }

  inline bool Empty() const { return Size() == 0; }

  inline void DeleteAll();

  template <typename... Indices>
  inline reference operator()(Indices... indices);

  template <typename... Indices>
  inline const_reference operator()(Indices... indices) const;

  inline reference operator[](int linear_index);

  inline const_reference operator[](int linear_index) const;

  inline T* GetData() { return memory_; }

  inline const T* GetData() const { return memory_; }

  inline Memory<T>& GetMemory() { return memory_; }

  inline const Memory<T>& GetMemory() const { return memory_; }

  inline bool OwnsData() const { return memory_.OwnsHostPtr(); }

  inline bool UseDevice() const { return memory_.UseDevice(); }

  inline void UseDevice(bool use_dev) { return memory_.UseDevice(use_dev); }

  inline const T* Read(bool on_dev = true) const {
    return mdecpp::Read(memory_, span_.Size(), on_dev);
  }

  inline const T* HostRead() const {
    return mdecpp::Read(memory_, span_.Size(), false);
  }

  inline T* Write(bool on_dev = true) {
    return mdecpp::Write(memory_, span_.Size(), on_dev);
  }

  inline T* HostWrite() { return mdecpp::Write(memory_, span_.Size(), false); }

  inline T* ReadWrite(bool on_dev = true) {
    return mdecpp::ReadWrite(memory_, span_.Size(), on_dev);
  }

  inline T* HostReadWrite() {
    return mdecpp::ReadWrite(memory_, span_.Size(), false);
  }

  inline void CopyFrom(const MArray& src);
  inline void CopyFromHost(const T* src);
  inline void CopyTo(MArray& dest) const;
  inline void CopyToHost(T* dest) const;

  inline void MakeRef(T* data, const shape_type& shape, bool own_data = false);
  inline void MakeRef(T* data, const shape_type& shape, MemoryType mt,
                      bool own_data);
  inline void MakeRef(const MArray& master);

  inline void Assign(const T* ptr) { memory_.CopyFromHost(ptr, Size()); }

  template <typename U>
  inline void CopyTo(U* dest) const;

  template <typename U>
  inline void CopyFrom(const U* src);

  inline std::size_t MemoryUsage() const {
    return memory_.Capacity() * sizeof(T);
  }

  inline T* begin() { return memory_; }
  inline T* end() { return memory_ + Size(); }
  inline const T* begin() const { return memory_; }
  inline const T* end() const { return memory_ + Size(); }

  void Print(std::ostream& os = mdecpp::mout) const { PrintImpl(os, 0, 0, 0); }
  void Save(std::ostream& os, int fmt = 0) const;
  void Load(std::istream& in, int fmt = 0);
  inline void Load(const shape_type& new_shape, std::istream& in);

 private:
  Memory<T> memory_;
  span_type span_;

  inline void GrowMemory(int min_size);

  void PrintImpl(std::ostream& os, int axis, int offset, int indent) const;

  inline void CheckBounds(int linear_index) const;

  template <typename... Indices>
  inline void CheckBounds(Indices... indices) const;

  MDECPP_STATIC_ASSERT_TRIVIAL_TYPE(T);
};

// Inline function implementations

template <typename T, typename ShapeType, typename LayoutPolicy>
inline bool operator==(const MArray<T, ShapeType, LayoutPolicy>& lhs,
                       const MArray<T, ShapeType, LayoutPolicy>& rhs) {
  if (lhs.Size() != rhs.Size()) return false;
  if (lhs.Shape().Size() != rhs.Shape().Size()) return false;

  for (int i = 0; i < ShapeType::Rank(); ++i) {
    if (lhs.Extent(i) != rhs.Extent(i)) return false;
  }

  const T* lhs_data = lhs.HostRead();
  const T* rhs_data = rhs.HostRead();
  for (int i = 0; i < lhs.Size(); ++i) {
    if (lhs_data[i] != rhs_data[i]) return false;
  }
  return true;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline bool operator!=(const MArray<T, ShapeType, LayoutPolicy>& lhs,
                       const MArray<T, ShapeType, LayoutPolicy>& rhs) {
  return !(lhs == rhs);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void Swap(MArray<T, ShapeType, LayoutPolicy>& lhs,
                 MArray<T, ShapeType, LayoutPolicy>& rhs) {
  std::swap(lhs.memory_, rhs.memory_);
  std::swap(lhs.span_, rhs.span_);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>::MArray() {
  if constexpr (ShapeType::DynamicRank() == 0) {
    span_ = span_type(ShapeType{});
    if (span_.Size() > 0) {
      memory_.New(span_.Size());
    }
  } else {
    span_ = span_type();
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(MemoryType mt) : memory_(mt) {
  if constexpr (ShapeType::DynamicRank() == 0) {
    span_ = span_type(ShapeType{});
    if (span_.Size() > 0) {
      memory_.New(span_.Size());
    }
  } else {
    span_ = span_type();
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(const shape_type& shape)
    : span_(shape) {
  if (span_.Size() > 0) {
    memory_.New(span_.Size());
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(const shape_type& shape,
                                                  MemoryType mt)
    : memory_(mt), span_(shape) {
  if (span_.Size() > 0) {
    memory_.New(span_.Size(), mt);
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename... Extents>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(Extents... exts)
    : span_(exts...) {
  if (span_.Size() > 0) {
    memory_.New(span_.Size());
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename... Extents>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(MemoryType mt,
                                                  Extents... exts)
    : memory_(mt), span_(exts...) {
  if (span_.Size() > 0) {
    memory_.New(span_.Size(), mt);
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>::MArray(const MArray& other)
    : span_(other.span_) {
  if (span_.Size() > 0) {
    memory_.New(span_.Size(), other.memory_.GetMemoryType());
    memory_.CopyFrom(other.memory_, span_.Size());
    memory_.UseDevice(other.memory_.UseDevice());
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>&
MArray<T, ShapeType, LayoutPolicy>::operator=(const MArray& other) {
  if (this != &other) {
    other.CopyTo(*this);
  }
  return *this;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>&
MArray<T, ShapeType, LayoutPolicy>::operator=(MArray&& other) noexcept {
  if (this != &other) {
    Swap(*this, other);
  }
  return *this;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline MArray<T, ShapeType, LayoutPolicy>&
MArray<T, ShapeType, LayoutPolicy>::operator=(const T& value) {
  T* data = memory_;
  for (int i = 0; i < span_.Size(); ++i) {
    data[i] = value;
  }
  return *this;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::SetShape(
    const shape_type& new_shape) {
  span_ = span_type(new_shape);
  if (span_.Size() > memory_.Capacity()) {
    GrowMemory(span_.Size());
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::SetShape(
    const shape_type& new_shape, MemoryType mt) {
  span_ = span_type(new_shape);
  if (mt == memory_.GetMemoryType()) {
    if (span_.Size() <= memory_.Capacity()) {
      return;
    }
  }
  const bool use_dev = memory_.UseDevice();
  memory_.Delete();
  if (span_.Size() > 0) {
    memory_.New(span_.Size(), mt);
  } else {
    memory_.Reset();
  }
  memory_.UseDevice(use_dev);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::SetShape(
    const shape_type& new_shape, const T& init_value) {
  const int old_size = span_.Size();
  SetShape(new_shape);
  if (span_.Size() > old_size) {
    T* data = memory_;
    for (int i = old_size; i < span_.Size(); ++i) {
      data[i] = init_value;
    }
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::Reserve(
    const shape_type& capacity_shape) {
  span_type capacity_span(capacity_shape);
  if (capacity_span.Size() > memory_.Capacity()) {
    GrowMemory(capacity_span.Size());
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::DeleteAll() {
  const bool use_dev = memory_.UseDevice();
  memory_.Delete();
  memory_.Reset();
  span_ = span_type();
  memory_.UseDevice(use_dev);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename... Indices>
inline typename MArray<T, ShapeType, LayoutPolicy>::reference
MArray<T, ShapeType, LayoutPolicy>::operator()(Indices... indices) {
  MDECPP_ASSERT(sizeof...(indices) == Rank(), "incorrect number of indices");
  CheckBounds(indices...);
  return memory_[span_.Offset(indices...)];
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename... Indices>
inline typename MArray<T, ShapeType, LayoutPolicy>::const_reference
MArray<T, ShapeType, LayoutPolicy>::operator()(Indices... indices) const {
  MDECPP_ASSERT(sizeof...(indices) == Rank(), "incorrect number of indices");
  CheckBounds(indices...);
  return memory_[span_.Offset(indices...)];
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline typename MArray<T, ShapeType, LayoutPolicy>::reference
MArray<T, ShapeType, LayoutPolicy>::operator[](int linear_index) {
  CheckBounds(linear_index);
  return memory_[linear_index];
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline typename MArray<T, ShapeType, LayoutPolicy>::const_reference
MArray<T, ShapeType, LayoutPolicy>::operator[](int linear_index) const {
  CheckBounds(linear_index);
  return memory_[linear_index];
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyFrom(const MArray& src) {
  MDECPP_ASSERT(src.span_.Size() <= span_.Size(), "source too large");
  if (span_.Size() == 0) return;
  memory_.CopyFrom(src.memory_, src.span_.Size());
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyFromHost(const T* src) {
  if (span_.Size() == 0) return;
  memory_.CopyFromHost(src, span_.Size());
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyTo(MArray& dest) const {
  dest.SetShape(Shape(), memory_.GetMemoryType());
  if (span_.Size() == 0) return;
  memory_.CopyTo(dest.memory_, span_.Size());
  dest.memory_.UseDevice(memory_.UseDevice());
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyToHost(T* dest) const {
  if (span_.Size() == 0) return;
  memory_.CopyToHost(dest, span_.Size());
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::MakeRef(T* data,
                                                        const shape_type& shape,
                                                        bool own_data) {
  memory_.Delete();
  span_ = span_type(shape);
  memory_.Wrap(data, span_.Size(), own_data);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::MakeRef(T* data,
                                                        const shape_type& shape,
                                                        MemoryType mt,
                                                        bool own_data) {
  memory_.Delete();
  span_ = span_type(shape);
  memory_.Wrap(data, span_.Size(), mt, own_data);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::MakeRef(const MArray& master) {
  memory_.Delete();
  span_ = master.span_;
  memory_.MakeAlias(master.GetMemory(), 0, span_.Size());
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::Load(
    const shape_type& new_shape, std::istream& in) {
  SetShape(new_shape);
  Load(in, 1);
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename U>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyTo(U* dest) const {
  const T* data = HostRead();
  for (int i = 0; i < Size(); ++i) {
    dest[i] = static_cast<U>(data[i]);
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename U>
inline void MArray<T, ShapeType, LayoutPolicy>::CopyFrom(const U* src) {
  T* data = HostWrite();
  for (int i = 0; i < Size(); ++i) {
    data[i] = static_cast<T>(src[i]);
  }
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::GrowMemory(int min_size) {
  const int new_size = std::max(min_size, 2 * memory_.Capacity());
  Memory<T> new_memory(new_size, memory_.GetMemoryType());
  new_memory.CopyFrom(memory_, span_.Size());
  new_memory.UseDevice(memory_.UseDevice());
  memory_.Delete();
  memory_ = new_memory;
}

template <typename T, typename ShapeType, typename LayoutPolicy>
inline void MArray<T, ShapeType, LayoutPolicy>::CheckBounds(
    int linear_index) const {
  MDECPP_ASSERT(
      linear_index >= 0 && linear_index < span_.Size(),
      "index " << linear_index << " out of bounds [0, " << span_.Size() << ")");
}

template <typename T, typename ShapeType, typename LayoutPolicy>
template <typename... Indices>
inline void MArray<T, ShapeType, LayoutPolicy>::CheckBounds(
    Indices... indices) const {
  static_assert(sizeof...(indices) == Rank(), "incorrect number of indices");
  int index_array[] = {static_cast<int>(indices)...};
  for (int i = 0; i < Rank(); ++i) {
    MDECPP_ASSERT(index_array[i] >= 0 && index_array[i] < Extent(i),
               "index " << index_array[i] << " out of bounds for dimension "
                        << i << " [0, " << Extent(i) << ")");
  }
}

// Macro for dynamic-size arrays
#define MDECPP_MAKE_DYNAMIC_MARRAY_ALIASES(Type, Suffix)                        \
  extern template class MArray<Type, Shape<kDynamicExtent>>;                 \
  extern template class MArray<Type, Shape<kDynamicExtent, kDynamicExtent>>; \
  using VectorN##Suffix = MArray<Type, Shape<kDynamicExtent>>;               \
  using MatrixN##Suffix = MArray<Type, Shape<kDynamicExtent, kDynamicExtent>>;

// Macro for static-size arrays
#define MDECPP_MAKE_STATIC_MARRAY_ALIASES(Type, Suffix, Size) \
  extern template class MArray<Type, Shape<Size>>;         \
  extern template class MArray<Type, Shape<Size, Size>>;   \
  using Vector##Size##Suffix = MArray<Type, Shape<Size>>;  \
  using Matrix##Size##Suffix = MArray<Type, Shape<Size, Size>>;

// Generate aliases of dynamic-size arrays
MDECPP_MAKE_DYNAMIC_MARRAY_ALIASES(int, i)
MDECPP_MAKE_DYNAMIC_MARRAY_ALIASES(real_t, r)

// Generate aliases of static-size arrays
MDECPP_MAKE_STATIC_MARRAY_ALIASES(int, i, 1)
MDECPP_MAKE_STATIC_MARRAY_ALIASES(int, i, 2)
MDECPP_MAKE_STATIC_MARRAY_ALIASES(int, i, 3)
MDECPP_MAKE_STATIC_MARRAY_ALIASES(real_t, r, 1)
MDECPP_MAKE_STATIC_MARRAY_ALIASES(real_t, r, 2)
MDECPP_MAKE_STATIC_MARRAY_ALIASES(real_t, r, 3)

}  // namespace mdecpp

#endif  // ALGEBRA_MARRAY_H_
