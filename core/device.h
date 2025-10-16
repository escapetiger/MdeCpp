// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/device.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_DEVICE_H_
#define CORE_DEVICE_H_

#include <string>

#include "core/globals.h"
#include "core/memory.h"

namespace mde {
struct Backend {
  enum : unsigned {
    // [host] Default CPU backend: sequential execution.
    kCpu = 1 << 0,
    // [host] OpenMP backend. Enabled when MDE_USE_OPENMP = YES.
    kOmp = 1 << 1,
    // [device] CUDA backend. Enabled when MDE_USE_CUDA = YES.
    kCuda = 1 << 2
  };

  // Number of backends: from (1 << 0) to (1 << (kNBackends-1)).
  static constexpr int kNBackends = 3;
};

class Device {
 private:
  friend class MemoryManager;

  static bool device_env, mem_host_env, mem_device_env, mem_types_set;
  static MDE_EXPORT Device device_singleton;

  int dev_ = 0;    //< Device ID of the configured device.
  int ngpu_ = -1;  //< Number of detected devices; -1: not initialized.

  unsigned backends_ = Backend::kCpu;

  bool destroy_mm_ = false;

  MemoryType host_mem_type_ = MemoryType::kHost;
  MemoryClass host_mem_class_ = MemoryClass::kHost;

  MemoryType device_mem_type_ = MemoryType::kHost;
  MemoryClass device_mem_class_ = MemoryClass::kHost;

  Device(const Device &) = delete;
  Device &operator=(const Device &) = delete;

  static Device &Get() { return device_singleton; }

  void Setup(const std::string &device_option, const int device_id);

  void UpdateMemoryTypeAndClass(const std::string &device_option);

  void MarkBackend(unsigned b) { backends_ |= b; }

 public:
  Device();

  explicit Device(const std::string &device, const int device_id = 0) {
    Configure(device, device_id);
  }

  ~Device();

  void Configure(const std::string &device, const int device_id = 0);

  static void SetMemoryTypes(MemoryType h_mt, MemoryType d_mt);

  void Print(std::ostream &os = mde::mout);

  static inline bool IsConfigured() { return Get().ngpu_ >= 0; }

  static inline bool IsAvailable() { return Get().ngpu_ > 0; }

  static inline bool IsEnabled() { return Get().backends_ & ~(Backend::kCpu); }

  static inline bool IsDisabled() { return !IsEnabled(); }

  static inline int GetId() { return Get().dev_; }

  static int GetDeviceCount();

  static inline bool Allows(unsigned b_mask) {
    return Get().backends_ & b_mask;
  }

  static inline MemoryType GetHostMemoryType() { return Get().host_mem_type_; }

  static inline MemoryClass GetHostMemoryClass() {
    return Get().host_mem_class_;
  }

  static inline MemoryType GetDeviceMemoryType() {
    return Get().device_mem_type_;
  }

  static inline MemoryType GetMemoryType() { return Get().device_mem_type_; }

  static inline MemoryClass GetDeviceMemoryClass() {
    return Get().device_mem_class_;
  }

  static inline MemoryClass GetMemoryClass() { return Get().device_mem_class_; }

  static MemoryType QueryMemoryType(void *ptr);

  static int NumMultiprocessors(int device_id);

  static int NumMultiprocessors();

  static int WarpSize(int device_id);

  static int WarpSize();

  static void DeviceMem(size_t *free, size_t *total);
};

template <typename T>
inline MemoryClass GetMemoryClass(const Memory<T> &mem, bool on_dev) {
  if (!on_dev) {
    return Device::GetHostMemoryClass();
  } else {
    mem.UseDevice(true);
    return Device::GetDeviceMemoryClass();
  }
}

template <typename T>
inline const T *Read(const Memory<T> &mem, int size, bool on_dev = true) {
  return mem.Read(GetMemoryClass(mem, on_dev), size);
}

template <typename T>
inline const T *HostRead(const Memory<T> &mem, int size) {
  return mde::Read(mem, size, false);
}

template <typename T>
inline T *Write(Memory<T> &mem, int size, bool on_dev = true) {
  return mem.Write(GetMemoryClass(mem, on_dev), size);
}

template <typename T>
inline T *HostWrite(Memory<T> &mem, int size) {
  return mde::Write(mem, size, false);
}

template <typename T>
inline T *ReadWrite(Memory<T> &mem, int size, bool on_dev = true) {
  return mem.ReadWrite(GetMemoryClass(mem, on_dev), size);
}

template <typename T>
inline T *HostReadWrite(Memory<T> &mem, int size) {
  return mde::ReadWrite(mem, size, false);
}

}  // namespace mde

#endif  // CORE_DEVICE_H_
