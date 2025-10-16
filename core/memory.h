// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/memory.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_MEMORY_H_
#define CORE_MEMORY_H_

#include <cstring>
#include <type_traits>
#include <cstddef>

#include "core/globals.h"
#include "core/error.h"
#include "core/casts.h"

namespace mde {

enum class MemoryType {
  kHost = 0,
  kHost32,
  kHost64,
  kManaged,
  kDevice,
  kSize,
  kDefault
};

constexpr int kMemoryTypeSize = static_cast<int>(MemoryType::kSize);
constexpr int kHostMemoryType = static_cast<int>(MemoryType::kHost);
constexpr int kHostMemoryTypeSize = static_cast<int>(MemoryType::kDevice);
constexpr int kDeviceMemoryType = static_cast<int>(MemoryType::kManaged);
constexpr int kDeviceMemoryTypeSize = kMemoryTypeSize - kDeviceMemoryType;

extern MDE_EXPORT const char *kMemoryTypeName[kMemoryTypeSize];

enum class MemoryClass { kHost, kHost32, kHost64, kDevice, kManaged };

inline bool IsHostMemory(MemoryType mt) { return mt <= MemoryType::kManaged; }

inline bool IsDeviceMemory(MemoryType mt) {
  return mt >= MemoryType::kManaged && mt < MemoryType::kSize;
}

MemoryType GetMemoryType(MemoryClass mc);
bool MemoryClassContainsType(MemoryClass mc, MemoryType mt);
MemoryClass operator*(MemoryClass mc1, MemoryClass mc2);

template <typename T>
class Memory {
 protected:
  friend class MemoryManager;
  friend void MemoryPrintFlags(unsigned flags);

  enum FlagMask : unsigned {
    kRegistered = 1 << 0,
    kOwnsHost = 1 << 1,
    kOwnsDevice = 1 << 2,
    kOwnsInternal = 1 << 3,
    kValidHost = 1 << 4,
    kValidDevice = 1 << 5,
    kUseDevice = 1 << 6,
    kAlias = 1 << 7
  };

  int capacity_;
  T *h_ptr_;
  MemoryType h_mt_;
  mutable unsigned flags_;

 public:
  Memory() { Reset(); }
  Memory(const Memory &orig) = default;
  Memory(Memory &&orig) {
    *this = orig;
    orig.Reset();
  }
  Memory &operator=(const Memory &orig) = default;
  Memory &operator=(Memory &&orig) {
    if (this == &orig) return *this;
    *this = orig;
    orig.Reset();
    return *this;
  }

  explicit Memory(int size) { New(size); }
  explicit Memory(MemoryType mt) { Reset(mt); }
  Memory(int size, MemoryType mt) { New(size, mt); }
  Memory(int size, MemoryType h_mt, MemoryType d_mt) { New(size, h_mt, d_mt); }
  explicit Memory(T *ptr, int size, bool own) { Wrap(ptr, size, own); }
  Memory(T *ptr, int size, MemoryType mt, bool own) {
    Wrap(ptr, size, mt, own);
  }
  Memory(const Memory &base, int offset, int size) {
    MakeAlias(base, offset, size);
  }

  ~Memory() = default;

  bool OwnsHostPtr() const { return flags_ & kOwnsHost; }
  void SetHostPtrOwner(bool own) const {
    flags_ = own ? (flags_ | kOwnsHost) : (flags_ & ~kOwnsHost);
  }

  bool OwnsDevicePtr() const { return flags_ & kOwnsDevice; }
  void SetDevicePtrOwner(bool own) const {
    flags_ = own ? (flags_ | kOwnsDevice) : (flags_ & ~kOwnsDevice);
  }

  void ClearOwnerFlags() const {
    flags_ = flags_ & ~(kOwnsHost | kOwnsDevice | kOwnsInternal);
  }

  bool UseDevice() const { return flags_ & kUseDevice; }
  void UseDevice(bool use_dev) const {
    flags_ = use_dev ? (flags_ | kUseDevice) : (flags_ & ~kUseDevice);
  }

  int Capacity() const { return capacity_; }

  void Reset();
  void Reset(MemoryType host_mt);
  bool Empty() const { return h_ptr_ == nullptr; }

  void New(int size);
  void New(int size, MemoryType mt);
  void New(int size, MemoryType h_mt, MemoryType d_mt);
  void Wrap(T *ptr, int size, bool own);
  void Wrap(T *ptr, int size, MemoryType mt, bool own);
  void Wrap(T *h_ptr, T *d_ptr, int size, MemoryType h_mt, bool own,
            bool valid_host = false, bool valid_device = true);
  void MakeAlias(const Memory &base, int offset, int size);
  void SetDeviceMemoryType(MemoryType d_mt);
  void Delete();
  void DeleteDevice(bool copy_to_host = true);

  T &operator[](int idx);
  const T &operator[](int idx) const;
  operator T *();
  operator const T *() const;

  template <typename U>
  explicit operator U *();
  template <typename U>
  explicit operator const U *() const;

  T *ReadWrite(MemoryClass mc, int size);
  const T *Read(MemoryClass mc, int size) const;
  T *Write(MemoryClass mc, int size);

  void Sync(const Memory &other) const;
  void SyncAlias(const Memory &base, int alias_size) const;
  MemoryType GetMemoryType() const;
  MemoryType GetHostMemoryType() const { return h_mt_; }
  MemoryType GetDeviceMemoryType() const;
  bool HostIsValid() const;
  bool DeviceIsValid() const;

  void CopyFrom(const Memory &src, int size);
  void CopyFromHost(const T *src, int size);
  void CopyTo(Memory &dest, int size) const;
  void CopyToHost(T *dest, int size) const;
  void PrintFlags() const;
  int CompareHostAndDevice(int size) const;

 private:
  static constexpr std::size_t DefAlignBytes() {
    return alignof(std::max_align_t);
  }
  static constexpr std::size_t kDefAlignBytes = DefAlignBytes();
  static constexpr std::size_t kNewAlignBytes = alignof(T) > kDefAlignBytes
                                                    ? alignof(T)
                                                    : kDefAlignBytes;

  template <std::size_t align_bytes, bool dummy = true>
  struct Alloc {
#if __cplusplus < 201703L
    static inline T *New(std::size_t) {
      MDE_VERIFY(false, "overaligned type cannot use MemoryType::kHost");
      return nullptr;
    }
#else
    static inline T *New(std::size_t size) { return new T[size]; }
#endif
  };

#if __cplusplus < 201703L
  template <bool dummy>
  struct Alloc<kDefAlignBytes, dummy> {
    static inline T *New(std::size_t size) { return new T[size]; }
  };
#endif

  static inline T *NewHost(std::size_t size) {
    return Alloc<kNewAlignBytes>::New(size);
  }
};

class MDE_EXPORT MemoryManager {
 private:
  typedef MemoryType MemType;
  typedef Memory<int> Mem;

  template <typename T>
  friend class Memory;

  static MemoryType host_mem_type_;
  static MemoryType device_mem_type_;
  static bool exists_;
  static MemoryType dual_map_[kMemoryTypeSize];
  static void UpdateDualMemoryType(MemoryType mt, MemoryType dual_mt);
  static bool configured_;

  static bool Exists() { return exists_; }

 private:
  static void *New_(void *h_tmp, size_t bytes, MemoryType mt, unsigned &flags);
  static void *New_(void *h_tmp, size_t bytes, MemoryType h_mt, MemoryType d_mt,
                    unsigned valid_flags, unsigned &flags);
  static void *Register_(void *ptr, void *h_ptr, size_t bytes, MemoryType mt,
                         bool own, bool alias, unsigned &flags);
  static void Register2_(void *h_ptr, void *d_ptr, size_t bytes,
                         MemoryType h_mt, MemoryType d_mt, bool own, bool alias,
                         unsigned &flags, unsigned valid_flags);
  static void Alias_(void *base_h_ptr, size_t offset, size_t bytes,
                     unsigned base_flags, unsigned &flags);
  static void SetDeviceMemoryType_(void *h_ptr, unsigned flags,
                                   MemoryType d_mt);
  static void Delete_(void *h_ptr, MemoryType mt, unsigned flags);
  static void DeleteDevice_(void *h_ptr, unsigned &flags);
  static bool MemoryClassCheck_(MemoryClass mc, void *h_ptr, MemoryType h_mt,
                                size_t bytes, unsigned flags);
  static void *ReadWrite_(void *h_ptr, MemoryType h_mt, MemoryClass mc,
                          size_t bytes, unsigned &flags);
  static const void *Read_(void *h_ptr, MemoryType h_mt, MemoryClass mc,
                           size_t bytes, unsigned &flags);
  static void *Write_(void *h_ptr, MemoryType h_mt, MemoryClass mc,
                      size_t bytes, unsigned &flags);
  static void SyncAlias_(const void *base_h_ptr, void *alias_h_ptr,
                         size_t alias_bytes, unsigned base_flags,
                         unsigned &alias_flags);
  static MemoryType GetDeviceMemoryType_(void *h_ptr, bool alias);
  static MemoryType GetHostMemoryType_(void *h_ptr);
  static void CheckHostMemoryType_(MemoryType h_mt, void *h_ptr, bool alias);
  static void Copy_(void *dest_h_ptr, const void *src_h_ptr, size_t bytes,
                    unsigned src_flags, unsigned &dest_flags);
  static void CopyToHost_(void *dest_h_ptr, const void *src_h_ptr, size_t bytes,
                          unsigned src_flags);
  static void CopyFromHost_(void *dest_h_ptr, const void *src_h_ptr,
                            size_t bytes, unsigned &dest_flags);
  static bool IsKnown_(const void *h_ptr);
  static bool IsAlias_(const void *h_ptr);
  static int CompareHostAndDevice_(void *h_ptr, size_t size, unsigned flags);

 private:
  void Insert(void *h_ptr, size_t bytes, MemoryType h_mt, MemoryType d_mt);
  void InsertDevice(void *d_ptr, void *h_ptr, size_t bytes, MemoryType h_mt,
                    MemoryType d_mt);
  void InsertAlias(const void *base_ptr, void *alias_ptr, const size_t bytes,
                   const bool base_is_alias);
  void Erase(void *h_ptr, bool free_dev_ptr = true);
  void EraseDevice(void *h_ptr);
  void EraseAlias(void *alias_ptr);
  void *GetDevicePtr(const void *h_ptr, size_t bytes, bool copy_data);
  void *GetAliasDevicePtr(const void *alias_ptr, size_t bytes, bool copy_data);
  void *GetHostPtr(const void *d_ptr, size_t bytes, bool copy_data);
  void *GetAliasHostPtr(const void *alias_ptr, size_t bytes, bool copy_data);

 public:
  MemoryManager();
  ~MemoryManager();

  void Init();
  static inline MemoryType GetDualMemoryType(MemoryType mt) {
    return dual_map_[static_cast<int>(mt)];
  }
  static void SetDualMemoryType(MemoryType mt, MemoryType dual_mt);
  void Configure(const MemoryType h_mt, const MemoryType d_mt);
  void Destroy();
  bool IsKnown(const void *h_ptr) { return IsKnown_(h_ptr); }
  bool IsAlias(const void *h_ptr) { return IsAlias_(h_ptr); }
  void RegisterCheck(void *h_ptr);
  int PrintPtrs(std::ostream &out = mde::mout);
  int PrintAliases(std::ostream &out = mde::mout);
  static MemoryType GetHostMemoryType() { return host_mem_type_; }
  static MemoryType GetDeviceMemoryType() { return device_mem_type_; }
};

template <typename T>
inline void Memory<T>::Reset() {
  h_ptr_ = nullptr;
  h_mt_ = MemoryManager::GetHostMemoryType();
  capacity_ = 0;
  flags_ = 0;
}

template <typename T>
inline void Memory<T>::Reset(MemoryType host_mt) {
  h_ptr_ = nullptr;
  h_mt_ = host_mt;
  capacity_ = 0;
  flags_ = 0;
}

template <typename T>
inline void Memory<T>::New(int size) {
  capacity_ = size;
  flags_ = kOwnsHost | kValidHost;
  h_mt_ = MemoryManager::GetHostMemoryType();
  h_ptr_ = (h_mt_ == MemoryType::kHost)
               ? NewHost(size)
               : static_cast<T *>(MemoryManager::New_(nullptr, size * sizeof(T),
                                                      h_mt_, flags_));
}

template <typename T>
inline void Memory<T>::New(int size, MemoryType mt) {
  capacity_ = size;
  const size_t bytes = size * sizeof(T);
  const bool mt_host = mt == MemoryType::kHost;
  if (mt_host) {
    flags_ = kOwnsHost | kValidHost;
  }
  h_mt_ = IsHostMemory(mt) ? mt : MemoryManager::GetDualMemoryType(mt);
  T *h_tmp = (h_mt_ == MemoryType::kHost) ? NewHost(size) : nullptr;
  h_ptr_ =
      (mt_host)
          ? h_tmp
          : static_cast<T *>(MemoryManager::New_(h_tmp, bytes, mt, flags_));
}

template <typename T>
inline void Memory<T>::New(int size, MemoryType host_mt, MemoryType device_mt) {
  capacity_ = size;
  const size_t bytes = size * sizeof(T);
  this->h_mt_ = host_mt;
  T *h_tmp = (host_mt == MemoryType::kHost) ? NewHost(size) : nullptr;
  h_ptr_ = static_cast<T *>(MemoryManager::New_(h_tmp, bytes, host_mt,
                                                device_mt, kValidHost, flags_));
}

template <typename T>
inline void Memory<T>::Wrap(T *ptr, int size, bool own) {
  h_ptr_ = ptr;
  capacity_ = size;
  flags_ = (own ? kOwnsHost : 0) | kValidHost;
  h_mt_ = MemoryManager::GetHostMemoryType();
  if (own && h_mt_ != MemoryType::kHost) {
    const size_t bytes = size * sizeof(T);
    MemoryManager::Register_(ptr, ptr, bytes, h_mt_, own, false, flags_);
  }
}

template <typename T>
inline void Memory<T>::Wrap(T *ptr, int size, MemoryType mt, bool own) {
  capacity_ = size;
  if (IsHostMemory(mt)) {
    h_mt_ = mt;
    h_ptr_ = ptr;
    if (mt == MemoryType::kHost || !own) {
      flags_ = (own ? kOwnsHost : 0) | kValidHost;
      return;
    }
  } else {
    h_mt_ = MemoryManager::GetDualMemoryType(mt);
    h_ptr_ = (h_mt_ == MemoryType::kHost) ? NewHost(size) : nullptr;
  }
  flags_ = 0;
  h_ptr_ = static_cast<T *>(MemoryManager::Register_(
      ptr, h_ptr_, size * sizeof(T), mt, own, false, flags_));
}

template <typename T>
inline void Memory<T>::Wrap(T *h_ptr, T *d_ptr, int size, MemoryType h_mt,
                            bool own, bool valid_host, bool valid_device) {
  h_mt_ = h_mt;
  flags_ = 0;
  h_ptr_ = h_ptr;
  capacity_ = size;
  MDE_VERIFY(IsHostMemory(h_mt), "");
  MDE_VERIFY(valid_host || valid_device, "");
  const size_t bytes = size * sizeof(T);
  const MemoryType d_mt = MemoryManager::GetDualMemoryType(h_mt);
  MemoryManager::Register2_(
      h_ptr, d_ptr, bytes, h_mt, d_mt, own, false, flags_,
      valid_host * kValidHost | valid_device * kValidDevice);
}

template <typename T>
inline void Memory<T>::MakeAlias(const Memory &base, int offset, int size) {
  MDE_VERIFY(0 <= offset, "invalid offset = " << offset);
  MDE_VERIFY(0 <= size, "invalid size = " << size);
  MDE_VERIFY(offset + size <= base.capacity_,
             "invalid offset + size = "
                 << offset + size << " > base capacity = " << base.capacity_);
  capacity_ = size;
  h_mt_ = base.h_mt_;
  h_ptr_ = base.h_ptr_ + offset;
  if (!(base.flags_ & kRegistered)) {
    if (MemoryManager::Exists()) {
      MemoryManager::Register_(base.h_ptr_, nullptr, base.capacity_ * sizeof(T),
                               base.h_mt_, base.flags_ & kOwnsHost,
                               base.flags_ & kAlias, base.flags_);
    } else {
      flags_ = (base.flags_ | kAlias) & ~(kOwnsHost | kOwnsDevice);
      return;
    }
  }
  const size_t s_bytes = size * sizeof(T);
  const size_t o_bytes = offset * sizeof(T);
  MemoryManager::Alias_(base.h_ptr_, o_bytes, s_bytes, base.flags_, flags_);
}

template <typename T>
inline void Memory<T>::SetDeviceMemoryType(MemoryType d_mt) {
  if (!IsDeviceMemory(d_mt)) {
    return;
  }
  if (!(flags_ & kRegistered)) {
    MemoryManager::Register_(h_ptr_, nullptr, capacity_ * sizeof(T), h_mt_,
                             flags_ & kOwnsHost, flags_ & kAlias, flags_);
  }
  MemoryManager::SetDeviceMemoryType_(h_ptr_, flags_, d_mt);
}

template <typename T>
inline void Memory<T>::Delete() {
  const bool registered = flags_ & kRegistered;
  const bool mt_host = h_mt_ == MemoryType::kHost;
  const bool std_delete = !registered && mt_host;

  if (!std_delete) {
    MemoryManager::Delete_(static_cast<void *>(h_ptr_), h_mt_, flags_);
  }

  if (mt_host) {
    if (flags_ & kOwnsHost) {
      delete[] h_ptr_;
    }
  }
  Reset(h_mt_);
}

template <typename T>
inline void Memory<T>::DeleteDevice(bool copy_to_host) {
  if (flags_ & kRegistered) {
    if (copy_to_host) {
      Read(MemoryClass::kHost, capacity_);
    }
    MemoryManager::DeleteDevice_(static_cast<void *>(h_ptr_), flags_);
  }
}

template <typename T>
inline T &Memory<T>::operator[](int idx) {
  MDE_VERIFY((flags_ & kValidHost) && !(flags_ & kValidDevice),
             "invalid host pointer access");
  return h_ptr_[idx];
}

template <typename T>
inline const T &Memory<T>::operator[](int idx) const {
  MDE_VERIFY((flags_ & kValidHost), "invalid host pointer access");
  return h_ptr_[idx];
}

template <typename T>
inline Memory<T>::operator T *() {
  MDE_VERIFY(Empty() || ((flags_ & kValidHost) &&
                         (std::is_const<T>::value || !(flags_ & kValidDevice))),
             "invalid host pointer access");
  return h_ptr_;
}

template <typename T>
inline Memory<T>::operator const T *() const {
  MDE_VERIFY(Empty() || (flags_ & kValidHost), "invalid host pointer access");
  return h_ptr_;
}

template <typename T>
template <typename U>
inline Memory<T>::operator U *() {
  MDE_VERIFY(Empty() || ((flags_ & kValidHost) &&
                         (std::is_const<U>::value || !(flags_ & kValidDevice))),
             "invalid host pointer access");
  return static_cast<U *>(h_ptr_);
}

template <typename T>
template <typename U>
inline Memory<T>::operator const U *() const {
  MDE_VERIFY(Empty() || (flags_ & kValidHost), "invalid host pointer access");
  return static_cast<U *>(h_ptr_);
}

template <typename T>
inline T *Memory<T>::ReadWrite(MemoryClass mc, int size) {
  const size_t bytes = size * sizeof(T);
  if (!(flags_ & kRegistered)) {
    if (mc == MemoryClass::kHost) {
      return h_ptr_;
    }
    MemoryManager::Register_(h_ptr_, nullptr, capacity_ * sizeof(T), h_mt_,
                             flags_ & kOwnsHost, flags_ & kAlias, flags_);
  }
  return static_cast<T *>(
      MemoryManager::ReadWrite_(h_ptr_, h_mt_, mc, bytes, flags_));
}

template <typename T>
inline const T *Memory<T>::Read(MemoryClass mc, int size) const {
  const size_t bytes = size * sizeof(T);
  if (!(flags_ & kRegistered)) {
    if (mc == MemoryClass::kHost) {
      return h_ptr_;
    }
    MemoryManager::Register_(h_ptr_, nullptr, capacity_ * sizeof(T), h_mt_,
                             flags_ & kOwnsHost, flags_ & kAlias, flags_);
  }
  return (const T *)MemoryManager::Read_(h_ptr_, h_mt_, mc, bytes, flags_);
}

template <typename T>
inline T *Memory<T>::Write(MemoryClass mc, int size) {
  const size_t bytes = size * sizeof(T);
  if (!(flags_ & kRegistered)) {
    if (mc == MemoryClass::kHost) {
      return h_ptr_;
    }
    MemoryManager::Register_(h_ptr_, nullptr, capacity_ * sizeof(T), h_mt_,
                             flags_ & kOwnsHost, flags_ & kAlias, flags_);
  }
  return static_cast<T *>(
      MemoryManager::Write_(h_ptr_, h_mt_, mc, bytes, flags_));
}

template <typename T>
inline void Memory<T>::Sync(const Memory &other) const {
  if (!(flags_ & kRegistered) && (other.flags_ & kRegistered)) {
    MDE_VERIFY(
        h_ptr_ == other.h_ptr_ && (flags_ & kAlias) == (other.flags_ & kAlias),
        "invalid input");
    flags_ = (flags_ | kRegistered) & ~(kOwnsDevice | kOwnsInternal);
  }
  flags_ = (flags_ & ~(kValidHost | kValidDevice)) |
           (other.flags_ & (kValidHost | kValidDevice));
}

template <typename T>
inline void Memory<T>::SyncAlias(const Memory &base, int alias_size) const {
  MDE_VERIFY(!(flags_ & kRegistered) || (base.flags_ & kRegistered),
             "invalid base state");
  if (!(base.flags_ & kRegistered)) {
    return;
  }
  MemoryManager::SyncAlias_(base.h_ptr_, h_ptr_, alias_size * sizeof(T),
                            base.flags_, flags_);
}

template <typename T>
inline MemoryType Memory<T>::GetMemoryType() const {
  if (h_ptr_ == nullptr || !(flags_ & kValidDevice)) {
    return h_mt_;
  }
  return MemoryManager::GetDeviceMemoryType_(h_ptr_, flags_ & kAlias);
}

template <typename T>
inline MemoryType Memory<T>::GetDeviceMemoryType() const {
  if (!(flags_ & kRegistered)) {
    return MemoryType::kHost;
  }
  return MemoryManager::GetDeviceMemoryType_(h_ptr_, flags_ & kAlias);
}

template <typename T>
inline bool Memory<T>::HostIsValid() const {
  return flags_ & kValidHost ? true : false;
}

template <typename T>
inline bool Memory<T>::DeviceIsValid() const {
  return flags_ & kValidDevice ? true : false;
}

template <typename T>
inline void Memory<T>::CopyFrom(const Memory &src, int size) {
  MDE_VERIFY(src.capacity_ >= size && capacity_ >= size, "Incorrect size");
  if (size <= 0) {
    return;
  }
  if (!(flags_ & kRegistered) && !(src.flags_ & kRegistered)) {
    if (h_ptr_ != src.h_ptr_) {
      MDE_VERIFY(h_ptr_ + size <= src.h_ptr_ || src.h_ptr_ + size <= h_ptr_,
                 "data overlaps!");
      std::memcpy(h_ptr_, src, size * sizeof(T));
    }
  } else {
    MemoryManager::Copy_(h_ptr_, src.h_ptr_, size * sizeof(T), src.flags_,
                         flags_);
  }
}

template <typename T>
inline void Memory<T>::CopyFromHost(const T *src, int size) {
  MDE_VERIFY(capacity_ >= size, "Incorrect size");
  if (size <= 0) {
    return;
  }
  if (!(flags_ & kRegistered)) {
    if (h_ptr_ != src) {
      MDE_VERIFY(h_ptr_ + size <= src || src + size <= h_ptr_,
                 "data overlaps!");
      std::memcpy(h_ptr_, src, size * sizeof(T));
    }
  } else {
    MemoryManager::CopyFromHost_(h_ptr_, src, size * sizeof(T), flags_);
  }
}

template <typename T>
inline void Memory<T>::CopyTo(Memory &dest, int size) const {
  dest.CopyFrom(*this, size);
}

template <typename T>
inline void Memory<T>::CopyToHost(T *dest, int size) const {
  MDE_VERIFY(capacity_ >= size, "Incorrect size");
  if (size <= 0) {
    return;
  }
  if (!(flags_ & kRegistered)) {
    if (h_ptr_ != dest) {
      MDE_VERIFY(h_ptr_ + size <= dest || dest + size <= h_ptr_,
                 "data overlaps!");
      std::memcpy(dest, h_ptr_, size * sizeof(T));
    }
  } else {
    MemoryManager::CopyToHost_(dest, h_ptr_, size * sizeof(T), flags_);
  }
}

extern void MemoryPrintFlags(unsigned flags);

template <typename T>
inline void Memory<T>::PrintFlags() const {
  MemoryPrintFlags(flags_);
}

template <typename T>
inline int Memory<T>::CompareHostAndDevice(int size) const {
  if (!(flags_ & kValidHost) || !(flags_ & kValidDevice)) {
    return 0;
  }
  return MemoryManager::CompareHostAndDevice_(h_ptr_, size * sizeof(T), flags_);
}

extern MDE_EXPORT MemoryManager mm;

}  // namespace mde

#endif  // CORE_MEMORY_H_
