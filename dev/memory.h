// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: linalg/memory.h
// Author: Yi Cai
// Date: 2025-07-06
// CPU/CUDA Memory Management System
// ============================================================================

#ifndef LINALG_MEMORY_H_
#define LINALG_MEMORY_H_

#include <utility>
#include <algorithm>
#include <iostream>
#include <memory>
#include <mutex>
#include <type_traits>
#include <unordered_map>
#include <cstring>

#include "utils/checks.h"

#ifdef MDE_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace mde {

enum FlagMask : unsigned char {
  kOwned = 1 << 0,  // Memory is owned
  kValid = 1 << 1,  // Memory contains valid data
};

enum class MemoryType {
  kHost = 0,  // Standard host memory
  kHost32,    // 32-byte aligned host memory
  kHost64,    // 64-byte aligned host memory
#ifdef MDE_USE_CUDA
  kDevice,      // CUDA device memory
  kManaged,     // CUDA managed memory
  kHostPinned,  // CUDA pinned host memory
#endif
  kInvalid  // Invalid memory type
};

enum class MemoryClass {
  kHost,  // All host memory types
#ifdef MDE_USE_CUDA
  kDevice,   // All device memory types
  kManaged,  // Managed memory
#endif
  kInvalid  // Invalid memory class
};

class Device {
 public:
  static void Configure();
  static void SetDevice(int device_id);
  static int GetDevice();
  static bool IsConfigured() { return configured_; }
  static void UseDevice(bool use_dev) { use_device_ = use_dev; }
  static bool UseDevice() { return use_device_ && configured_; }
  static void SetMemoryTypes(MemoryType h_mt, MemoryType d_mt);
  static MemoryType GetHostMemoryType() { return host_mem_type_; }
  static MemoryType GetDeviceMemoryType() { return device_mem_type_; }

 private:
  static bool configured_;
  static bool use_device_;
  static int device_id_;
  static MemoryType host_mem_type_;
  static MemoryType device_mem_type_;
};

class MemoryManager {
 public:
  static MemoryManager& GetInstance();

  void RegisterMemory(void* ptr, MemoryType mt, size_t bytes, bool own);
  void UnregisterMemory(void* ptr);
  bool IsRegistered(const void* ptr) const;
  MemoryType GetMemoryType(const void* ptr) const;
  void PrintMemoryMap() const;

  // Memory operations
  void* Alloc(MemoryType mt, size_t bytes);
  void Free(MemoryType mt, void* ptr);
  void Copy(void* dest, const void* src, size_t bytes, MemoryType dest_mt,
            MemoryType src_mt);

 private:
  MemoryManager() = default;
  ~MemoryManager() = default;

  struct MemoryInfo {
    MemoryType mem_type;
    size_t bytes;
    bool owned;
  };

  std::unordered_map<const void*, MemoryInfo> memory_map_;
  mutable std::mutex mutex_;

  // Helper methods for different memory types
  void* AllocHost(size_t bytes);
  void* AllocAligned(size_t bytes, size_t alignment);
  void FreeHost(void* ptr);
  void FreeAligned(void* ptr);

#ifdef MDE_USE_CUDA
  void* AllocDevice(size_t bytes);
  void* AllocManaged(size_t bytes);
  void* AllocHostPinned(size_t bytes);
  void FreeDevice(void* ptr);
  void FreeManaged(void* ptr);
  void FreeHostPinned(void* ptr);
#endif
};

// Utility functions
const char* GetMemoryTypeName(MemoryType mt);
MemoryClass GetMemoryClass(MemoryType mt);
bool IsHostMemory(MemoryType mt);
bool IsDeviceMemory(MemoryType mt);

// Enhanced Memory class template for CPU/CUDA operations
template <typename T>
class Memory {
 public:
  Memory() { Reset(); }

  explicit Memory(int capacity);
  Memory(int capacity, MemoryType mt);
  Memory(int capacity, MemoryType h_mt, MemoryType d_mt);
  Memory(int capacity, const T* ptr);
  Memory(int capacity, T* ptr, bool own = false);
  Memory(std::initializer_list<T> list);
  Memory(const Memory& src);
  Memory(Memory&& src) noexcept;

  Memory& operator=(const Memory& src);
  Memory& operator=(Memory&& src) noexcept;

  ~Memory() { Delete(); }

  // Capacity and state queries
  int Capacity() const noexcept { return capacity_; }
  bool Empty() const noexcept { return capacity_ == 0; }
  MemoryType GetHostMemoryType() const noexcept { return h_mt_; }
  MemoryType GetDeviceMemoryType() const noexcept { return d_mt_; }
  bool OwnsData() const noexcept {
    return (h_flags_ & kOwned) || (d_flags_ & kOwned);
  }
  bool HostIsValid() const noexcept { return h_flags_ & kValid; }
  bool DeviceIsValid() const noexcept { return d_flags_ & kValid; }

  // Memory allocation and management
  void Reset() noexcept;
  void New(int capacity);
  void New(int capacity, MemoryType mt);
  void New(int capacity, MemoryType h_mt, MemoryType d_mt);
  void Wrap(int capacity, T* ptr, bool own = false);
  void Wrap(int capacity, T* ptr, MemoryType mt, bool own = false);
  void Delete();

  // Data access with intent declaration
  const T* Read(MemoryClass mc = MemoryClass::kHost) const;
  T* Write(MemoryClass mc = MemoryClass::kHost);
  T* ReadWrite(MemoryClass mc = MemoryClass::kHost);

  // Host-specific access
  const T* HostRead() const;
  T* HostWrite();
  T* HostReadWrite();

  // Device-specific access
  const T* DeviceRead() const;
  T* DeviceWrite();
  T* DeviceReadWrite();

  // Legacy data access
  T* Data() noexcept { return ReadWrite(); }
  const T* Data() const noexcept { return Read(); }

  // Array access operators with bounds checking
  T& operator[](int i) noexcept {
    MDE_ASSERT(i >= 0 && i < capacity_, "Index out of bounds");
    return ReadWrite()[i];
  }

  const T& operator[](int i) const noexcept {
    MDE_ASSERT(i >= 0 && i < capacity_, "Index out of bounds");
    return Read()[i];
  }

  // Pointer conversion operators
  operator T*() noexcept { return ReadWrite(); }
  operator const T*() const noexcept { return Read(); }

  template <typename U>
  explicit operator U*() noexcept {
    return reinterpret_cast<U*>(ReadWrite());
  }

  template <typename U>
  explicit operator const U*() const noexcept {
    return reinterpret_cast<const U*>(Read());
  }

  // Copy operations
  void CopyFrom(int size, const Memory& src);
  void CopyFrom(int size, const T* src);
  void CopyTo(int size, Memory& dest) const;
  void CopyTo(int size, T* dest) const;

  // Fill operations
  void Fill(int size, const T& value, int offset = 0);
  void Fill(const T& value);
  void Zero();

  // Synchronization operations
  void SyncToHost() const;
  void SyncToDevice() const;

  // Utility methods
  void Swap(Memory& other) noexcept;
  Memory View(int offset, int size) const;
  void Print(std::ostream& out = std::cout) const;

  // Memory usage statistics
  size_t SizeBytes() const noexcept { return capacity_ * sizeof(T); }

  // Check if memory is properly aligned for SIMD operations
  bool IsAligned(size_t alignment = 32) const noexcept {
    const T* ptr = Read();
    return ptr && (reinterpret_cast<uintptr_t>(ptr) % alignment) == 0;
  }

 private:
  T* h_ptr_;                       // Host pointer
  T* d_ptr_;                       // Device pointer
  int capacity_;                   // Memory capacity in elements
  MemoryType h_mt_;                // Host memory type
  MemoryType d_mt_;                // Device memory type
  mutable unsigned char h_flags_;  // Host memory flags (owned/valid)
  mutable unsigned char d_flags_;  // Device memory flags (owned/valid)
};

// Comparison operators
template <typename T>
bool operator==(const Memory<T>& lhs, const Memory<T>& rhs);

template <typename T>
bool operator!=(const Memory<T>& lhs, const Memory<T>& rhs) {
  return !(lhs == rhs);
}

// Non-member utility functions
template <typename T>
void Swap(Memory<T>& a, Memory<T>& b) noexcept {
  a.Swap(b);
}

//==============================================================================
// Template implementations
//==============================================================================

template <typename T>
Memory<T>::Memory(int capacity) {
  Reset();
  New(capacity);
}

template <typename T>
Memory<T>::Memory(int capacity, MemoryType mt) {
  Reset();
  New(capacity, mt);
}

template <typename T>
Memory<T>::Memory(int capacity, MemoryType h_mt, MemoryType d_mt) {
  Reset();
  New(capacity, h_mt, d_mt);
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
  New(static_cast<int>(list.size()));
  int i = 0;
  T* data = HostWrite();
  for (const auto& v : list) {
    data[i++] = v;
  }
}

template <typename T>
Memory<T>::Memory(const Memory& src) {
  Reset();
  *this = src;
}

template <typename T>
Memory<T>::Memory(Memory&& src) noexcept {
  Reset();
  *this = std::move(src);
}

template <typename T>
Memory<T>& Memory<T>::operator=(const Memory& src) {
  if (this != &src) {
    Delete();
    if (src.capacity_ > 0) {
      New(src.capacity_, src.h_mt_, src.d_mt_);
      if (src.h_ptr_ && (src.h_flags_ & kValid)) {
        CopyFrom(src.capacity_, src.h_ptr_);
      }
    }
  }
  return *this;
}

template <typename T>
Memory<T>& Memory<T>::operator=(Memory&& src) noexcept {
  if (this != &src) {
    Delete();
    h_ptr_ = src.h_ptr_;
    d_ptr_ = src.d_ptr_;
    capacity_ = src.capacity_;
    h_mt_ = src.h_mt_;
    d_mt_ = src.d_mt_;
    h_flags_ = src.h_flags_;
    d_flags_ = src.d_flags_;
    src.Reset();
  }
  return *this;
}

template <typename T>
void Memory<T>::Reset() noexcept {
  h_ptr_ = nullptr;
  d_ptr_ = nullptr;
  capacity_ = 0;
  h_mt_ = MemoryType::kHost;
  d_mt_ = MemoryType::kDevice;
  h_flags_ = 0;
  d_flags_ = 0;
}

template <typename T>
void Memory<T>::New(int capacity) {
  New(capacity, Device::GetHostMemoryType(), Device::GetDeviceMemoryType());
}

template <typename T>
void Memory<T>::New(int capacity, MemoryType mt) {
  if (IsHostMemory(mt)) {
    New(capacity, mt, Device::GetDeviceMemoryType());
  } else {
    New(capacity, Device::GetHostMemoryType(), mt);
  }
}

template <typename T>
void Memory<T>::New(int capacity, MemoryType h_mt, MemoryType d_mt) {
  Delete();
  capacity_ = capacity;
  h_mt_ = h_mt;
  d_mt_ = d_mt;

  if (capacity > 0) {
    auto& mm = MemoryManager::GetInstance();

    // Allocate host memory
    h_ptr_ = static_cast<T*>(mm.Alloc(h_mt, capacity * sizeof(T)));
    h_flags_ = kOwned;  // Owned but not valid yet

    if (!h_ptr_) {
      Reset();
      MDE_THROW(!h_ptr_, std::bad_alloc());
    }

    // Allocate device memory if device is enabled
    if (Device::UseDevice() && IsDeviceMemory(d_mt)) {
      d_ptr_ = static_cast<T*>(mm.Alloc(d_mt, capacity * sizeof(T)));
      d_flags_ = kOwned;  // Owned but not valid yet

      if (!d_ptr_) {
        Delete();
        MDE_THROW(!d_ptr_, std::bad_alloc());
      }
    }
  }
}

template <typename T>
void Memory<T>::Wrap(int capacity, T* ptr, bool own) {
  Wrap(capacity, ptr, MemoryType::kHost, own);
}

template <typename T>
void Memory<T>::Wrap(int capacity, T* ptr, MemoryType mt, bool own) {
  Delete();
  capacity_ = capacity;

  if (IsHostMemory(mt)) {
    h_ptr_ = ptr;
    h_mt_ = mt;
    h_flags_ = kValid | (own ? kOwned : 0);
    d_mt_ = Device::GetDeviceMemoryType();
  } else {
    d_ptr_ = ptr;
    d_mt_ = mt;
    d_flags_ = kValid | (own ? kOwned : 0);
    h_mt_ = Device::GetHostMemoryType();
  }
}

template <typename T>
void Memory<T>::Delete() {
  if (h_ptr_ && (h_flags_ & kOwned)) {
    auto& mm = MemoryManager::GetInstance();
    mm.Free(h_mt_, h_ptr_);
  }
  if (d_ptr_ && (d_flags_ & kOwned)) {
    auto& mm = MemoryManager::GetInstance();
    mm.Free(d_mt_, d_ptr_);
  }
  Reset();
}

template <typename T>
const T* Memory<T>::Read(MemoryClass mc) const {
  if (mc == MemoryClass::kHost || !Device::UseDevice()) {
    return HostRead();
  } else {
    return DeviceRead();
  }
}

template <typename T>
T* Memory<T>::Write(MemoryClass mc) {
  if (mc == MemoryClass::kHost || !Device::UseDevice()) {
    return HostWrite();
  } else {
    return DeviceWrite();
  }
}

template <typename T>
T* Memory<T>::ReadWrite(MemoryClass mc) {
  if (mc == MemoryClass::kHost || !Device::UseDevice()) {
    return HostReadWrite();
  } else {
    return DeviceReadWrite();
  }
}

template <typename T>
const T* Memory<T>::HostRead() const {
  SyncToHost();
  return h_ptr_;
}

template <typename T>
T* Memory<T>::HostWrite() {
  h_flags_ |= kValid;
  d_flags_ &= ~kValid;  // Clear device valid flag
  return h_ptr_;
}

template <typename T>
T* Memory<T>::HostReadWrite() {
  SyncToHost();
  d_flags_ &= ~kValid;  // Clear device valid flag
  return h_ptr_;
}

template <typename T>
const T* Memory<T>::DeviceRead() const {
  if (!Device::UseDevice() || !d_ptr_) {
    return HostRead();
  }
  SyncToDevice();
  return d_ptr_;
}

template <typename T>
T* Memory<T>::DeviceWrite() {
  if (!Device::UseDevice() || !d_ptr_) {
    return HostWrite();
  }
  d_flags_ |= kValid;
  h_flags_ &= ~kValid;  // Clear host valid flag
  return d_ptr_;
}

template <typename T>
T* Memory<T>::DeviceReadWrite() {
  if (!Device::UseDevice() || !d_ptr_) {
    return HostReadWrite();
  }
  SyncToDevice();
  h_flags_ &= ~kValid;  // Clear host valid flag
  return d_ptr_;
}

template <typename T>
void Memory<T>::CopyFrom(int size, const Memory& src) {
  MDE_ASSERT(size <= capacity_, "Copy size exceeds capacity");
  MDE_ASSERT(size <= src.capacity_, "Copy size exceeds source capacity");

  auto& mm = MemoryManager::GetInstance();
  const T* src_ptr = src.Read();
  T* dest_ptr = Write();

  mm.Copy(dest_ptr, src_ptr, size * sizeof(T), h_mt_, src.h_mt_);
}

template <typename T>
void Memory<T>::CopyFrom(int size, const T* src) {
  MDE_ASSERT(size <= capacity_, "Copy size exceeds capacity");
  MDE_ASSERT(src != nullptr, "Source pointer is null");

  auto& mm = MemoryManager::GetInstance();
  T* dest_ptr = Write();
  mm.Copy(dest_ptr, src, size * sizeof(T), h_mt_, MemoryType::kHost);
}

template <typename T>
void Memory<T>::CopyTo(int size, Memory& dest) const {
  dest.CopyFrom(size, *this);
}

template <typename T>
void Memory<T>::CopyTo(int size, T* dest) const {
  MDE_ASSERT(size <= capacity_, "Copy size exceeds capacity");
  MDE_ASSERT(dest != nullptr, "Destination pointer is null");

  auto& mm = MemoryManager::GetInstance();
  const T* src_ptr = Read();
  mm.Copy(dest, src_ptr, size * sizeof(T), MemoryType::kHost, h_mt_);
}

template <typename T>
void Memory<T>::Fill(int size, const T& value, int offset) {
  MDE_ASSERT(offset >= 0 && offset + size <= capacity_,
             "Fill range exceeds capacity");

  T* ptr = Write();
  if constexpr (std::is_trivially_copy_assignable_v<T>) {
    std::fill(ptr + offset, ptr + offset + size, value);
  } else {
    for (int i = 0; i < size; ++i) {
      ptr[offset + i] = value;
    }
  }
}

template <typename T>
void Memory<T>::Fill(const T& value) {
  Fill(capacity_, value, 0);
}

template <typename T>
void Memory<T>::Zero() {
  T* ptr = Write();
  if constexpr (std::is_trivially_copyable_v<T>) {
    std::memset(ptr, 0, capacity_ * sizeof(T));
  } else {
    Fill(T{});
  }
}

template <typename T>
void Memory<T>::SyncToHost() const {
  if (!(h_flags_ & kValid) && (d_flags_ & kValid) && d_ptr_) {
    auto& mm = MemoryManager::GetInstance();
    mm.Copy(h_ptr_, d_ptr_, capacity_ * sizeof(T), h_mt_, d_mt_);
    h_flags_ |= kValid;
  }
}

template <typename T>
void Memory<T>::SyncToDevice() const {
  if (!(d_flags_ & kValid) && (h_flags_ & kValid) && h_ptr_ && d_ptr_) {
    auto& mm = MemoryManager::GetInstance();
    mm.Copy(d_ptr_, h_ptr_, capacity_ * sizeof(T), d_mt_, h_mt_);
    d_flags_ |= kValid;
  }
}

template <typename T>
void Memory<T>::Swap(Memory& other) noexcept {
  std::swap(h_ptr_, other.h_ptr_);
  std::swap(d_ptr_, other.d_ptr_);
  std::swap(capacity_, other.capacity_);
  std::swap(h_mt_, other.h_mt_);
  std::swap(d_mt_, other.d_mt_);
  std::swap(h_flags_, other.h_flags_);
  std::swap(d_flags_, other.d_flags_);
}

template <typename T>
Memory<T> Memory<T>::View(int offset, int size) const {
  MDE_ASSERT(offset >= 0 && offset + size <= capacity_,
             "View range exceeds capacity");

  Memory view;
  view.h_ptr_ = h_ptr_ ? h_ptr_ + offset : nullptr;
  view.d_ptr_ = d_ptr_ ? d_ptr_ + offset : nullptr;
  view.capacity_ = size;
  view.h_mt_ = h_mt_;
  view.d_mt_ = d_mt_;
  view.h_flags_ = h_flags_ & kValid;  // Copy valid flag, but not owned
  view.d_flags_ = d_flags_ & kValid;  // Copy valid flag, but not owned
  return view;
}

template <typename T>
void Memory<T>::Print(std::ostream& out) const {
  out << "Memory info: "
      << "h_ptr=" << static_cast<const void*>(h_ptr_) << ", "
      << "d_ptr=" << static_cast<const void*>(d_ptr_) << ", "
      << "capacity=" << capacity_ << ", "
      << "h_owns=" << ((h_flags_ & kOwned) ? "true" : "false") << ", "
      << "d_owns=" << ((d_flags_ & kOwned) ? "true" : "false") << ", "
      << "h_valid=" << ((h_flags_ & kValid) ? "true" : "false") << ", "
      << "d_valid=" << ((d_flags_ & kValid) ? "true" : "false") << ", "
      << "h_type=" << GetMemoryTypeName(h_mt_) << ", "
      << "d_type=" << GetMemoryTypeName(d_mt_) << ", "
      << "size_bytes=" << (capacity_ * sizeof(T)) << std::endl;
}

template <typename T>
bool operator==(const Memory<T>& lhs, const Memory<T>& rhs) {
  if (lhs.Capacity() != rhs.Capacity()) return false;

  const T* lhs_data = lhs.Read();
  const T* rhs_data = rhs.Read();

  if (!lhs_data || !rhs_data) return lhs_data == rhs_data;

  return std::equal(lhs_data, lhs_data + lhs.Capacity(), rhs_data);
}

}  // namespace mde

#endif  // LINALG_MEMORY_H_
