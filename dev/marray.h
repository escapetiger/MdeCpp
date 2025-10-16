// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: utils/marray.h
// Author: Yi Cai
// Date: 2025-07-08
// ============================================================================

#ifndef UTILS_MARRAY_H_
#define UTILS_MARRAY_H_

#include <iostream>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <type_traits>
#include <initializer_list>
#include <utility>

#include "utils/memory.h"
#include "utils/device.h"
#include "utils/forall.h"

namespace mde {

template <typename T>
class MArray;

template <typename T>
void Swap(MArray<T> &, MArray<T> &);

template <typename T>
class MArray {
 public:
  using value_type = T;
  using reference = T &;
  using const_reference = const T &;

  friend void Swap<T>(MArray<T> &, MArray<T> &);

  inline MArray() : size_(0) {}

  inline explicit MArray(MemoryType mt) : data_(mt), size_(0) {}

  explicit inline MArray(int asize) : size_(asize) {
    if (asize > 0) {
      data_.New(asize);
    }
  }

  inline MArray(int asize, MemoryType mt) : data_(mt), size_(asize) {
    if (asize > 0) {
      data_.New(asize, mt);
    }
  }

  inline MArray(T *data, int asize, bool own_data = false) {
    data_.Wrap(data, asize, own_data);
    size_ = asize;
  }

  inline MArray(const MArray &src);

  template <typename CT>
  inline MArray(const MArray<CT> &src);

  template <typename CT, int N>
  explicit inline MArray(const CT (&values)[N]);

  template <typename CT,
            typename std::enable_if<std::is_convertible<CT, T>::value,
                                    bool>::type = true>
  explicit inline MArray(std::initializer_list<CT> values);

  inline MArray(MArray<T> &&src) : MArray() { Swap(src, *this); }

  inline ~MArray() { data_.Delete(); }

  MArray<T> &operator=(const MArray<T> &src) {
    src.Copy(*this);
    return *this;
  }

  template <typename CT>
  inline MArray &operator=(const MArray<CT> &src);

  inline operator T *() { return data_; }

  inline operator const T *() const { return data_; }

  inline T *Data() { return data_; }
  inline const T *Data() const { return data_; }

  Memory<T> &GetMemory() { return data_; }

  const Memory<T> &GetMemory() const { return data_; }

  bool UseDevice() const { return data_.UseDevice(); }

  inline bool OwnsData() const { return data_.OwnsHostPtr(); }

  inline void StealData(T **p) {
    *p = data_;
    data_.Reset();
    size_ = 0;
  }

  inline void SetDataOwner(bool owner) const { data_.SetHostPtrOwner(owner); }

  inline void LoseData() {
    data_.Reset();
    size_ = 0;
  }

  inline int Size() const { return size_; }

  inline void Resize(int nsize);

  inline void Resize(int nsize, const T &initval);

  inline void Resize(int nsize, MemoryType mt);

  inline int Capacity() const { return data_.Capacity(); }

  inline void Reserve(int capacity) {
    if (capacity > this->Capacity()) {
      GrowSize(capacity);
    }
  }

  inline T &operator[](int i);

  inline const T &operator[](int i) const;

  inline int Append(const T &el);

  void PushBack(const T &el) { Append(el); }

  inline int Append(const T *els, int nels);

  inline int Append(const MArray<T> &els) { return Append(els, els.Size()); }

  inline int Prepend(const T &el);

  inline T &Back();

  inline const T &Back() const;

  inline int Union(const T &el);

  inline int Find(const T &el) const;

  inline int FindSorted(const T &el) const;

  inline void PopBack() {
    if (size_ > 0) {
      size_--;
    }
  }

  inline void DeleteFirst(const T &el);

  inline void Clear();

  inline void ShrinkToFit();

  inline void Copy(MArray &copy) const;

  inline void MakeRef(T *data, int size, bool own_data = false);

  inline void MakeRef(T *data, int size, MemoryType mt, bool own_data);

  inline void MakeRef(const MArray &master);

  template <typename I>
  inline void Permute(I &&indices);
  template <typename I>
  inline void Permute(const I &indices) {
    Permute(I(indices));
  }

  inline void GetSubArray(int offset, int sa_size, MArray<T> &sa) const;

  void Print(std::ostream &out = mde::mout, int width = 4) const;

  void Save(std::ostream &out, int fmt = 0) const;

  void Load(std::istream &in, int fmt = 0);

  void Load(int new_size, std::istream &in) {
    Resize(new_size);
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
    Resize(static_cast<int>(end - data_));
  }

  int IsSorted() const;

  bool Empty() const { return Size() == 0; }

  void PartialSum();

  void Abs();

  T Sum() const;

  inline void operator=(const T &a);

  inline void Assign(const T *);

  template <typename U>
  inline void CopyTo(U *dest) {
    std::copy(Begin(), End(), dest);
  }

  template <typename U>
  inline void CopyFrom(const U *src) {
    std::memcpy(Begin(), src, MemoryUsage());
  }

  inline T *Begin() { return data_; }

  inline T *End() { return data_ + size_; }

  inline const T *Begin() const { return data_; }

  inline const T *End() const { return data_ + size_; }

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
inline bool operator==(const MArray<T> &lhs, const MArray<T> &rhs) {
  if (lhs.Size() != rhs.Size()) {
    return false;
  }
  for (int i = 0; i < lhs.Size(); ++i) {
    if (lhs[i] != rhs[i]) {
      return false;
    }
  }
  return true;
}

template <typename T>
inline bool operator!=(const MArray<T> &lhs, const MArray<T> &rhs) {
  return !(lhs == rhs);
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
inline void Swap(MArray<T> &a, MArray<T> &b) {
  Swap(a.data_, b.data_);
  Swap(a.size_, b.size_);
}

template <typename T>
inline MArray<T>::MArray(const MArray &src) : size_(src.Size()) {
  size_ > 0 ? data_.New(size_, src.data_.GetMemoryType()) : data_.Reset();
  data_.CopyFrom(src.data_, size_);
  data_.UseDevice(src.data_.UseDevice());
}

template <typename T>
template <typename CT>
inline MArray<T>::MArray(const MArray<CT> &src) : size_(src.Size()) {
  size_ > 0 ? data_.New(size_) : data_.Reset();
  for (int i = 0; i < size_; ++i) {
    (*this)[i] = T(src[i]);
  }
}

template <typename T>
template <typename CT, typename std::enable_if<
                           std::is_convertible<CT, T>::value, bool>::type>
inline MArray<T>::MArray(std::initializer_list<CT> values)
    : MArray(values.size()) {
  std::copy(values.begin(), values.end(), Begin());
}

template <typename T>
template <typename CT, int N>
inline MArray<T>::MArray(const CT (&values)[N]) : MArray(N) {
  std::copy(values, values + N, Begin());
}

template <typename T>
inline void MArray<T>::GrowSize(int minsize) {
  const int nsize = std::max(minsize, 2 * data_.Capacity());
  Memory<T> p(nsize, data_.GetMemoryType());
  p.CopyFrom(data_, size_);
  p.UseDevice(data_.UseDevice());
  data_.Delete();
  data_ = p;
}

template <typename T>
inline void MArray<T>::ShrinkToFit() {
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
inline void MArray<T>::Permute(I &&indices) {
  for (int i = 0; i < size_; ++i) {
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
inline MArray<T> &MArray<T>::operator=(const MArray<CT> &src) {
  Resize(src.Size());
  for (int i = 0; i < size_; ++i) {
    (*this)[i] = T(src[i]);
  }
  return *this;
}

template <typename T>
inline void MArray<T>::Resize(int nsize) {
  MDE_ASSERT(nsize >= 0, "Size must be non-negative.  It is " << nsize);
  if (nsize > Capacity()) {
    GrowSize(nsize);
  }
  size_ = nsize;
}

template <typename T>
inline void MArray<T>::Resize(int nsize, const T &initval) {
  MDE_ASSERT(nsize >= 0, "Size must be non-negative.  It is " << nsize);
  if (nsize > size_) {
    if (nsize > Capacity()) {
      GrowSize(nsize);
    }
    for (int i = size_; i < nsize; ++i) {
      data_[i] = initval;
    }
  }
  size_ = nsize;
}

template <typename T>
inline void MArray<T>::Resize(int nsize, MemoryType mt) {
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
inline T &MArray<T>::operator[](int i) {
  MDE_ASSERT(i >= 0 && i < size_,
             "Access element " << i << " of array, size = " << size_);
  return data_[i];
}

template <typename T>
inline const T &MArray<T>::operator[](int i) const {
  MDE_ASSERT(i >= 0 && i < size_,
             "Access element " << i << " of array, size = " << size_);
  return data_[i];
}

template <typename T>
inline int MArray<T>::Append(const T &el) {
  Resize(size_ + 1);
  data_[size_ - 1] = el;
  return size_;
}

template <typename T>
inline int MArray<T>::Append(const T *els, int nels) {
  const int old_size = size_;

  Resize(size_ + nels);
  for (int i = 0; i < nels; ++i) {
    data_[old_size + i] = els[i];
  }
  return size_;
}

template <typename T>
inline int MArray<T>::Prepend(const T &el) {
  Resize(size_ + 1);
  for (int i = size_ - 1; i > 0; i--) {
    data_[i] = data_[i - 1];
  }
  data_[0] = el;
  return size_;
}

template <typename T>
inline T &MArray<T>::Back() {
  MDE_ASSERT(size_ > 0, "Array size is zero: " << size_);
  return data_[size_ - 1];
}

template <typename T>
inline const T &MArray<T>::Back() const {
  MDE_ASSERT(size_ > 0, "Array size is zero: " << size_);
  return data_[size_ - 1];
}

template <typename T>
inline int MArray<T>::Union(const T &el) {
  int i = 0;
  while ((i < size_) && (data_[i] != el)) {
    ++i;
  }
  if (i == size_) {
    Append(el);
  }
  return i;
}

template <typename T>
inline int MArray<T>::Find(const T &el) const {
  for (int i = 0; i < size_; ++i) {
    if (data_[i] == el) {
      return i;
    }
  }
  return -1;
}

template <typename T>
inline int MArray<T>::FindSorted(const T &el) const {
  const T *begin = data_, *end = begin + size_;
  const T *first = std::lower_bound(begin, end, el);
  if (first == end || !(*first == el)) {
    return -1;
  }
  return static_cast<int>(first - begin);
}

template <typename T>
inline void MArray<T>::DeleteFirst(const T &el) {
  for (int i = 0; i < size_; ++i) {
    if (data_[i] == el) {
      for (++i; i < size_; ++i) {
        data_[i - 1] = data_[i];
      }
      size_--;
      return;
    }
  }
}

template <typename T>
inline void MArray<T>::Clear() {
  const bool use_dev = data_.UseDevice();
  data_.Delete();
  data_.Reset();
  size_ = 0;
  data_.UseDevice(use_dev);
}

template <typename T>
inline void MArray<T>::Copy(MArray &copy) const {
  copy.Resize(Size(), data_.GetMemoryType());
  data_.CopyTo(copy.data_, Size());
  copy.data_.UseDevice(data_.UseDevice());
}

template <typename T>
inline void MArray<T>::MakeRef(T *data, int size, bool own_data) {
  data_.Delete();
  data_.Wrap(data, size, own_data);
  size_ = size;
}

template <typename T>
inline void MArray<T>::MakeRef(T *data, int size, MemoryType mt,
                               bool own_data) {
  data_.Delete();
  data_.Wrap(data, size, mt, own_data);
  size_ = size;
}

template <typename T>
inline void MArray<T>::MakeRef(const MArray &master) {
  data_.Delete();
  size_ = master.size_;
  data_.MakeAlias(master.GetMemory(), 0, size_);
}

template <typename T>
inline void MArray<T>::GetSubArray(int offset, int sa_size,
                                   MArray<T> &sa) const {
  sa.Resize(sa_size);
  for (int i = 0; i < sa_size; ++i) {
    sa[i] = (*this)[offset + i];
  }
}

template <typename T>
inline void MArray<T>::operator=(const T &a) {
  for (int i = 0; i < size_; ++i) {
    data_[i] = a;
  }
}

template <typename T>
inline void MArray<T>::Assign(const T *p) {
  data_.CopyFromHost(p, Size());
}

template <class T>
void MArray<T>::Print(std::ostream &os, int width) const {
  for (int i = 0; i < size_; ++i) {
    os << data_[i];
    if (!((i + 1) % width) || i + 1 == size_) {
      os << '\n';
    } else {
      os << " ";
    }
  }
}

template <class T>
void MArray<T>::Save(std::ostream &os, int fmt) const {
  if (fmt == 0) {
    os << size_ << '\n';
  }
  for (int i = 0; i < size_; ++i) {
    os << operator[](i) << '\n';
  }
}

template <class T>
void MArray<T>::Load(std::istream &in, int fmt) {
  if (fmt == 0) {
    int new_size;
    in >> new_size;
    Resize(new_size);
  }
  for (int i = 0; i < size_; ++i) {
    in >> operator[](i);
  }
}

template <class T>
T MArray<T>::Max() const {
  MDE_ASSERT(size_ > 0, "Array is empty with size " << size_);

  T max = operator[](0);
  for (int i = 1; i < size_; ++i) {
    if (max < operator[](i)) {
      max = operator[](i);
    }
  }

  return max;
}

template <class T>
T MArray<T>::Min() const {
  MDE_ASSERT(size_ > 0, "Array is empty with size " << size_);

  T min = operator[](0);
  for (int i = 1; i < size_; ++i) {
    if (operator[](i) < min) {
      min = operator[](i);
    }
  }

  return min;
}

// Partial Sum
template <class T>
void MArray<T>::PartialSum() {
  T sum = static_cast<T>(0);
  for (int i = 0; i < size_; ++i) {
    sum += operator[](i);
    operator[](i) = sum;
  }
}

template <class T>
void MArray<T>::Abs() {
  static_assert(std::is_arithmetic<T>::value, "Use with arithmetic types!");
  const bool kUseDevice = UseDevice();
  const int N = size_;
  auto y = ReadWrite(kUseDevice);
  mde::ForallSwitch(kUseDevice, N,
                    [=] MDE_HOST_DEVICE(int i) { y[i] = std::abs(y[i]); });
}

// Sum
template <class T>
T MArray<T>::Sum() const {
  T sum = static_cast<T>(0);
  for (int i = 0; i < size_; ++i) {
    sum += operator[](i);
  }

  return sum;
}

template <class T>
int MArray<T>::IsSorted() const {
  T val_prev = operator[](0), val;
  for (int i = 1; i < size_; ++i) {
    val = operator[](i);
    if (val < val_prev) {
      return 0;
    }
    val_prev = val;
  }

  return 1;
}

extern template class MArray<char>;
extern template class MArray<int>;
extern template class MArray<real_t>;

}  // namespace mde

#endif  // UTILS_MARRAY_H_
