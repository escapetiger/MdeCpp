// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: linalg/memory.h
// Author: Yi Cai
// Date: 2025-07-06
// ============================================================================

#ifndef LINALG_MEMORY_H_
#define LINALG_MEMORY_H_

#include <algorithm>

#include "utils/checks.h"

namespace mde {

template <typename T>
struct MemoryManager {
  static T* New(int size) { return (size > 0 ? new T[size] : nullptr); }

  static void Delete(T* ptr) { delete[] ptr; }

  static T* Alloc(int size, int alignment = 32);

  static void Free(T* ptr) { free(ptr); }

  static void Copy(int size, const T* src, T* dest);

  static void Fill(int size, T value, T* dest);
};

template <typename T>
class Memory {
 public:
  Memory() { Reset(); }

  explicit Memory(int capacity);

  Memory(int capacity, const T* ptr);

  Memory(int capacity, T* ptr, bool own = false);

  Memory(std::initializer_list<T> list);

  Memory(const Memory& src);

  Memory(Memory&& src) noexcept;

  Memory& operator=(const Memory& src);

  Memory& operator=(Memory&& src) noexcept;

  ~Memory() { Delete(); }

  T* Data() noexcept { return data_; }

  const T* Data() const noexcept { return data_; }

  int Capacity() const noexcept { return capacity_; }

  bool Own() const noexcept { return own_; }

  bool Empty() const noexcept { return data_ == nullptr; }

  inline void Reset() noexcept;

  inline void Wrap(int capacity, T* ptr, bool own = false) noexcept;

  inline void New(int capacity);

  inline void Delete();

  void CopyFrom(int size, const Memory& src) {
    MemoryManager<T>::Copy(size, src.data_, data_);
  }

  void CopyFrom(int size, const T* src) {
    MemoryManager<T>::Copy(size, src, data_);
  }

  void CopyTo(int size, Memory& dest) const { dest.CopyFrom(size, *this); }

  void CopyTo(int size, T* dest) const {
    MemoryManager<T>::Copy(size, data_, dest);
  }

  void Fill(int size, T value, int offset = 0) {
    MemoryManager<T>::Fill(size, value, data_ + offset);
  }

  T* begin() noexcept { return data_; }

  const T* begin() const noexcept { return data_; }

  T* end() noexcept { return data_ + capacity_; }

  const T* end() const noexcept { return data_ + capacity_; }

  T& operator[](int i) noexcept { return data_[i]; }

  const T& operator[](int i) const noexcept { return data_[i]; }

  operator T*() noexcept { return data_; }

  operator const T*() const noexcept { return data_; }

  template <typename U>
  explicit operator U*() noexcept {
    return reinterpret_cast<U*>(data_);
  }

  template <typename U>
  explicit operator const U*() const noexcept {
    return reinterpret_cast<U*>(data_);
  }

  friend bool operator==(const Memory& lhs, const Memory& rhs) {
    return std::equal(lhs.data_, lhs.data_ + lhs.capacity_, rhs.data_);
  }

 private:
  T* data_;
  int capacity_;
  bool own_;
};

template <typename T>
T* MemoryManager<T>::Alloc(int size, int alignment) {
  if (size == 0) return nullptr;
  void* ptr = aligned_alloc(alignment, size * sizeof(T));
#ifndef MDE_ENABLE_SANITY_CHECK
  MDE_ASSERT(!ptr, "bad allocation");
#else
  MDE_THROW(!ptr, std::bad_alloc());
#endif
  return static_cast<T*>(ptr);
}

template <typename T>
void MemoryManager<T>::Copy(int size, const T* src, T* dest) {
  if constexpr (std::is_trivially_copyable<T>::value) {
    std::copy(src, src + size, dest);
  } else {
    for (int i = 0; i < size; ++i) {
      dest[i] = src[i];
    }
  }
}

template <typename T>
void MemoryManager<T>::Fill(int size, T value, T* dest) {
  if constexpr (std::is_trivially_copy_assignable<T>::value) {
    std::fill(dest, dest + size, value);
  } else {
    for (int i = 0; i < size; ++i) {
      dest[i] = value;
    }
  }
}

template <typename T>
Memory<T>::Memory(int capacity) {
  Reset();
  New(capacity);
}

template <typename T>
Memory<T>::Memory(int capacity, const T* ptr) {
  Reset();
  New(capacity);
  CopyFrom(capacity, ptr);
}

template <typename T>
Memory<T>::Memory(int capacity, T* ptr, bool own) {
  Reset();
  Wrap(capacity, ptr, own);
}

template <typename T>
Memory<T>::Memory(std::initializer_list<T> list) {
  Reset();
  New(list.size());
  int i = 0;
  for (const auto& v : list) {
    data_[i++] = v;
  }
}

template <typename T>
Memory<T>::Memory(const Memory<T>& src) {
  Reset();
  New(src.capacity_);
  MemoryManager<T>::Copy(capacity_, src.data_, data_);
}

template <typename T>
Memory<T>::Memory(Memory<T>&& src) noexcept {
  data_ = src.data_;
  capacity_ = src.capacity_;
  own_ = true;
  src.Reset();
}

template <typename T>
Memory<T>& Memory<T>::operator=(const Memory<T>& src) {
  if (this != &src) {
    Delete();
    New(src.capacity_);
    MemoryManager<T>::Copy(capacity_, src.data_, data_);
  }
  return *this;
}

template <typename T>
Memory<T>& Memory<T>::operator=(Memory<T>&& src) noexcept {
  if (this != &src) {
    data_ = src.data_;
    capacity_ = src.capacity_;
    own_ = true;
    src.Reset();
  }
  return *this;
}

template <typename T>
inline void Memory<T>::Reset() noexcept {
  data_ = nullptr;
  capacity_ = 0;
  own_ = false;
}

template <typename T>
inline void Memory<T>::Wrap(int capacity, T* ptr, bool own) noexcept {
  capacity_ = capacity;
  data_ = ptr;
  own_ = own;
}

template <typename T>
inline void Memory<T>::New(int capacity) {
  capacity_ = capacity;
  own_ = capacity > 0;
  data_ = MemoryManager<T>::New(capacity);
}

template <typename T>
inline void Memory<T>::Delete() {
  if (own_ && data_) {
    MemoryManager<T>::Delete(data_);
  }
  Reset();
}

}  // namespace mde

#endif  // LINALG_MEMORY_H_
