// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/uarray.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_UARRAY_H_
#define CORE_UARRAY_H_

#include <iostream>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <type_traits>
#include <initializer_list>
#include <utility>

#include "../config/config.h"
#include "core/globals.h"
#include "core/error.h"
#include "core/memory.h"
#include "core/device.h"

namespace mde {

template <typename T>
class UArray;

template <typename T>
void Swap(UArray<T> &, UArray<T> &);

template <typename T>
class UArray {
 public:
  using value_type = T;
  using reference = T &;
  using const_reference = const T &;

  friend void Swap<T>(UArray<T> &, UArray<T> &);

  inline UArray() : size_(0) {}

  inline explicit UArray(MemoryType mt) : data_(mt), size_(0) {}

  explicit inline UArray(int asize) : size_(asize) {
    if (asize > 0) {
      data_.New(asize);
    }
  }

  inline UArray(int asize, MemoryType mt) : data_(mt), size_(asize) {
    if (asize > 0) {
      data_.New(asize, mt);
    }
  }

  inline UArray(T *data, int asize, bool own_data = false) {
    data_.Wrap(data, asize, own_data);
    size_ = asize;
  }

  inline UArray(const UArray &src);

  template <typename CT>
  inline UArray(const UArray<CT> &src);

  template <typename CT, int N>
  explicit inline UArray(const CT (&values)[N]);

  template <typename CT,
            typename std::enable_if<std::is_convertible<CT, T>::value,
                                    bool>::type = true>
  explicit inline UArray(std::initializer_list<CT> values);

  inline UArray(UArray<T> &&src) : UArray() { Swap(src, *this); }

  inline ~UArray() { data_.Delete(); }

  UArray<T> &operator=(const UArray<T> &src) {
    src.Copy(*this);
    return *this;
  }

  template <typename CT>
  inline UArray &operator=(const UArray<CT> &src);

  inline operator T *() { return data_; }

  inline operator const T *() const { return data_; }

  inline T *GetData() { return data_; }
  inline const T *GetData() const { return data_; }

  Memory<T> &GetMemory() { return data_; }

  const Memory<T> &GetMemory() const { return data_; }

  bool UseDevice() const { return data_.UseDevice(); }

  inline bool OwnsData() const { return data_.OwnsHostPtr(); }

  inline void StealData(T **p) {
    *p = data_;
    data_.Reset();
    size_ = 0;
  }

  inline void LoseData() {
    data_.Reset();
    size_ = 0;
  }

  void MakeDataOwner() const { data_.SetHostPtrOwner(true); }

  inline int Size() const { return size_; }

  inline void SetSize(int nsize);

  inline void SetSize(int nsize, const T &initval);

  inline void SetSize(int nsize, MemoryType mt);

  inline int Capacity() const { return data_.Capacity(); }

  inline void Reserve(int capacity) {
    if (capacity > Capacity()) {
      GrowSize(capacity);
    }
  }

  inline T &operator[](int i);

  inline const T &operator[](int i) const;

  inline int Append(const T &el);

  void push_back(const T &el) { Append(el); }

  inline int Append(const T *els, int nels);

  inline int Append(const UArray<T> &els) { return Append(els, els.Size()); }

  inline int Prepend(const T &el);

  inline T &Last();

  inline const T &Last() const;

  inline int Union(const T &el);

  inline int Find(const T &el) const;

  inline int FindSorted(const T &el) const;

  inline void DeleteLast() {
    if (size_ > 0) {
      size_--;
    }
  }

  inline void DeleteFirst(const T &el);

  inline void DeleteAll();

  inline void ShrinkToFit();

  inline void Copy(UArray &copy) const;

  inline void MakeRef(T *data, int size, bool own_data = false);

  inline void MakeRef(T *data, int size, MemoryType mt, bool own_data);

  inline void MakeRef(const UArray &master);

  template <typename I>
  inline void Permute(I &&indices);
  template <typename I>
  inline void Permute(const I &indices) {
    Permute(I(indices));
  }

  inline void GetSubUArray(int offset, int sa_size, UArray<T> &sa) const;

  void Print(std::ostream &out = mde::mout, int width = 4) const;

  void Save(std::ostream &out, int fmt = 0) const;

  void Load(std::istream &in, int fmt = 0);

  void Load(int new_size, std::istream &in) {
    SetSize(new_size);
    Load(in, 1);
  }

  T Max() const;

  T Min() const;

  void Sort() { std::sort(static_cast<T *>(data_), data_ + size_); }

  template <class Compare>
  void Sort(Compare cmp) {
    std::sort(static_cast<T *>(data_), data_ + size_, cmp);
  }

  void Unique() {
    T *end = std::unique(static_cast<T *>(data_), data_ + size_);
    SetSize(static_cast<int>(end - data_));
  }

  int IsSorted() const;

  bool IsEmpty() const { return Size() == 0; }

  void PartialSum();

  void Abs();

  T Sum() const;

  inline void operator=(const T &a);

  inline void Assign(const T *ptr) { data_.CopyFromHost(ptr, Size()); }

  template <typename U>
  inline void CopyTo(U *dest) {
    std::copy(begin(), end(), dest);
  }

  template <typename U>
  inline void CopyFrom(const U *src) {
    std::memcpy(begin(), src, MemoryUsage());
  }

  inline T *begin() { return data_; }

  inline T *end() { return data_ + size_; }

  inline const T *begin() const { return data_; }

  inline const T *end() const { return data_ + size_; }

  std::size_t MemoryUsage() const { return Capacity() * sizeof(T); }

  const T *Read(bool on_dev = true) const {
    return mde::Read(data_, size_, on_dev);
  }

  const T *HostRead() const { return mde::Read(data_, size_, false); }

  T *Write(bool on_dev = true) { return mde::Write(data_, size_, on_dev); }

  T *HostWrite() { return mde::Write(data_, size_, false); }

  T *ReadWrite(bool on_dev = true) {
    return mde::ReadWrite(data_, size_, on_dev);
  }

  T *HostReadWrite() { return mde::ReadWrite(data_, size_, false); }

 protected:
  Memory<T> data_;
  int size_;

  inline void GrowSize(int minsize);

  static_assert(std::is_trivial<T>::value, "type T must be trivial");
};

template <typename T>
inline bool operator==(const UArray<T> &LHS, const UArray<T> &RHS) {
  if (LHS.Size() != RHS.Size()) {
    return false;
  }
  for (int i = 0; i < LHS.Size(); i++) {
    if (LHS[i] != RHS[i]) {
      return false;
    }
  }
  return true;
}

template <typename T>
inline bool operator!=(const UArray<T> &LHS, const UArray<T> &RHS) {
  return !(LHS == RHS);
}

template <typename T>
const T &AsConst(const T &a) {
  return a;
}

template <typename T>
inline void Swap(T &a, T &b) {
  T c = a;
  a = b;
  b = c;
}

template <typename T>
inline void Swap(UArray<T> &a, UArray<T> &b) {
  Swap(a.data_, b.data_);
  Swap(a.size_, b.size_);
}

template <typename T>
inline UArray<T>::UArray(const UArray &src) : size_(src.Size()) {
  size_ > 0 ? data_.New(size_, src.data_.GetMemoryType()) : data_.Reset();
  data_.CopyFrom(src.data_, size_);
  data_.UseDevice(src.data_.UseDevice());
}

template <typename T>
template <typename CT>
inline UArray<T>::UArray(const UArray<CT> &src) : size_(src.Size()) {
  size_ > 0 ? data_.New(size_) : data_.Reset();
  for (int i = 0; i < size_; i++) {
    (*this)[i] = T(src[i]);
  }
}

template <typename T>
template <typename CT, typename std::enable_if<
                           std::is_convertible<CT, T>::value, bool>::type>
inline UArray<T>::UArray(std::initializer_list<CT> values)
    : UArray(values.size()) {
  std::copy(values.begin(), values.end(), begin());
}

template <typename T>
template <typename CT, int N>
inline UArray<T>::UArray(const CT (&values)[N]) : UArray(N) {
  std::copy(values, values + N, begin());
}

template <typename T>
inline void UArray<T>::GrowSize(int minsize) {
  const int nsize = std::max(minsize, 2 * data_.Capacity());
  Memory<T> p(nsize, data_.GetMemoryType());
  p.CopyFrom(data_, size_);
  p.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = p;
}

template <typename T>
inline void UArray<T>::ShrinkToFit() {
  if (Capacity() == size_) {
    return;
  }
  Memory<T> p(size_, data_.GetMemoryType());
  p.CopyFrom(data_, size_);
  p.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = p;
}

template <typename T>
template <typename I>
inline void UArray<T>::Permute(I &&indices) {
  for (int i = 0; i < size_; i++) {
    auto current = i;
    while (i != indices[current]) {
      auto next = indices[current];
      std::swap(data_[current], data_[next]);
      indices[current] = current;
      current = next;
    }
    indices[current] = current;
  }
}

template <typename T>
template <typename CT>
inline UArray<T> &UArray<T>::operator=(const UArray<CT> &src) {
  SetSize(src.Size());
  for (int i = 0; i < size_; i++) {
    (*this)[i] = T(src[i]);
  }
  return *this;
}

template <typename T>
inline void UArray<T>::SetSize(int nsize) {
  MDE_ASSERT(nsize >= 0, "Size must be non-negative.  It is " << nsize);
  if (nsize > Capacity()) {
    GrowSize(nsize);
  }
  size_ = nsize;
}

template <typename T>
inline void UArray<T>::SetSize(int nsize, const T &initval) {
  MDE_ASSERT(nsize >= 0, "Size must be non-negative.  It is " << nsize);
  if (nsize > size_) {
    if (nsize > Capacity()) {
      GrowSize(nsize);
    }
    for (int i = size_; i < nsize; i++) {
      data_[i] = initval;
    }
  }
  size_ = nsize;
}

template <typename T>
inline void UArray<T>::SetSize(int nsize, MemoryType mt) {
  MDE_ASSERT(nsize >= 0, "invalid new size: " << nsize);
  if (mt == data_.GetMemoryType()) {
    if (nsize <= Capacity()) {
      size_ = nsize;
      return;
    }
  }
  const bool use_dev = data_.UseDevice();
  data_.Delete();
  if (nsize > 0) {
    data_.New(nsize, mt);
    size_ = nsize;
  } else {
    data_.Reset();
    size_ = 0;
  }
  data_.UseDevice(use_dev);
}

template <typename T>
inline T &UArray<T>::operator[](int i) {
  MDE_ASSERT(i >= 0 && i < size_,
             "Access element " << i << " of array, size = " << size_);
  return data_[i];
}

template <typename T>
inline const T &UArray<T>::operator[](int i) const {
  MDE_ASSERT(i >= 0 && i < size_,
             "Access element " << i << " of array, size = " << size_);
  return data_[i];
}

template <typename T>
inline int UArray<T>::Append(const T &el) {
  SetSize(size_ + 1);
  data_[size_ - 1] = el;
  return size_;
}

template <typename T>
inline int UArray<T>::Append(const T *els, int nels) {
  const int old_size = size_;

  SetSize(size_ + nels);
  for (int i = 0; i < nels; i++) {
    data_[old_size + i] = els[i];
  }
  return size_;
}

template <typename T>
inline int UArray<T>::Prepend(const T &el) {
  SetSize(size_ + 1);
  for (int i = size_ - 1; i > 0; i--) {
    data_[i] = data_[i - 1];
  }
  data_[0] = el;
  return size_;
}

template <typename T>
inline T &UArray<T>::Last() {
  MDE_ASSERT(size_ > 0, "UArray size is zero: " << size_);
  return data_[size_ - 1];
}

template <typename T>
inline const T &UArray<T>::Last() const {
  MDE_ASSERT(size_ > 0, "UArray size is zero: " << size_);
  return data_[size_ - 1];
}

template <typename T>
inline int UArray<T>::Union(const T &el) {
  int i = 0;
  while ((i < size_) && (data_[i] != el)) {
    i++;
  }
  if (i == size_) {
    Append(el);
  }
  return i;
}

template <typename T>
inline int UArray<T>::Find(const T &el) const {
  for (int i = 0; i < size_; i++) {
    if (data_[i] == el) {
      return i;
    }
  }
  return -1;
}

template <typename T>
inline int UArray<T>::FindSorted(const T &el) const {
  const T *begin = data_, *end = begin + size_;
  const T *first = std::lower_bound(begin, end, el);
  if (first == end || !(*first == el)) {
    return -1;
  }
  return static_cast<int>(first - begin);
}

template <typename T>
inline void UArray<T>::DeleteFirst(const T &el) {
  for (int i = 0; i < size_; i++) {
    if (data_[i] == el) {
      for (i++; i < size_; i++) {
        data_[i - 1] = data_[i];
      }
      size_--;
      return;
    }
  }
}

template <typename T>
inline void UArray<T>::DeleteAll() {
  const bool use_dev = data_.UseDevice();
  data_.Delete();
  data_.Reset();
  size_ = 0;
  data_.UseDevice(use_dev);
}

template <typename T>
inline void UArray<T>::Copy(UArray &copy) const {
  copy.SetSize(Size(), data_.GetMemoryType());
  data_.CopyTo(copy.data_, Size());
  copy.data_.UseDevice(data_.UseDevice());
}

template <typename T>
inline void UArray<T>::MakeRef(T *data, int size, bool own_data) {
  data_.Delete();
  data_.Wrap(data, size, own_data);
  size_ = size;
}

template <typename T>
inline void UArray<T>::MakeRef(T *data, int size, MemoryType mt,
                               bool own_data) {
  data_.Delete();
  data_.Wrap(data, size, mt, own_data);
  size_ = size;
}

template <typename T>
inline void UArray<T>::MakeRef(const UArray &master) {
  data_.Delete();
  size_ = master.size_;
  data_.MakeAlias(master.GetMemory(), 0, size_);
}

template <typename T>
inline void UArray<T>::GetSubUArray(int offset, int sa_size,
                                    UArray<T> &sa) const {
  sa.SetSize(sa_size);
  for (int i = 0; i < sa_size; i++) {
    sa[i] = (*this)[offset + i];
  }
}

template <typename T>
inline void UArray<T>::operator=(const T &a) {
  for (int i = 0; i < size_; i++) {
    data_[i] = a;
  }
}

}  // namespace mde

#endif  // CORE_UARRAY_H_
