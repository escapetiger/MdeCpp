// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: linalg/memory.cc
// Author: Yi Cai
// Date: 2025-07-06
// CPU/CUDA Memory Management Implementation
// ============================================================================

#include "memory.h"
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace mde {

// Device static member definitions
bool Device::configured_ = false;
bool Device::use_device_ = false;
int Device::device_id_ = 0;
MemoryType Device::host_mem_type_ = MemoryType::kHost;
MemoryType Device::device_mem_type_ = MemoryType::kDevice;

// Device implementation
void Device::Configure() {
#ifdef MDE_USE_CUDA
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err == cudaSuccess && device_count > 0) {
    configured_ = true;
    device_mem_type_ = MemoryType::kDevice;
    std::cout << "CUDA device configured with " << device_count << " devices"
              << std::endl;
  } else {
    std::cout << "CUDA not available or no devices found: "
              << cudaGetErrorString(err) << std::endl;
  }
#else
  std::cout << "CUDA support not compiled" << std::endl;
#endif
}

void Device::SetDevice(int device_id) {
#ifdef MDE_USE_CUDA
  if (configured_) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err == cudaSuccess) {
      device_id_ = device_id;
    } else {
      std::cerr << "Failed to set CUDA device " << device_id << ": "
                << cudaGetErrorString(err) << std::endl;
    }
  }
#endif
}

int Device::GetDevice() {
#ifdef MDE_USE_CUDA
  if (configured_) {
    cudaGetDevice(&device_id_);
  }
#endif
  return device_id_;
}

void Device::SetMemoryTypes(MemoryType h_mt, MemoryType d_mt) {
  host_mem_type_ = h_mt;
  device_mem_type_ = d_mt;
}

// Utility functions implementation
const char* GetMemoryTypeName(MemoryType mt) {
  switch (mt) {
    case MemoryType::kHost:
      return "kHost";
    case MemoryType::kHost32:
      return "kHost32";
    case MemoryType::kHost64:
      return "kHost64";
#ifdef MDE_USE_CUDA
    case MemoryType::kDevice:
      return "kDevice";
    case MemoryType::kManaged:
      return "kManaged";
    case MemoryType::kHostPinned:
      return "kHostPinned";
#endif
    case MemoryType::kInvalid:
      return "kInvalid";
    default:
      return "kUnknown";
  }
}

MemoryClass GetMemoryClass(MemoryType mt) {
  switch (mt) {
    case MemoryType::kHost:
    case MemoryType::kHost32:
    case MemoryType::kHost64:
#ifdef MDE_USE_CUDA
    case MemoryType::kHostPinned:
      return MemoryClass::kHost;

    case MemoryType::kDevice:
      return MemoryClass::kDevice;

    case MemoryType::kManaged:
      return MemoryClass::kManaged;
#endif

    default:
      return MemoryClass::kInvalid;
  }
}

bool IsHostMemory(MemoryType mt) {
  return GetMemoryClass(mt) == MemoryClass::kHost;
}

bool IsDeviceMemory(MemoryType mt) {
  return GetMemoryClass(mt) == MemoryClass::kDevice;
}

// MemoryManager implementation
MemoryManager& MemoryManager::GetInstance() {
  static MemoryManager instance;
  return instance;
}

void MemoryManager::RegisterMemory(void* ptr, MemoryType mt, size_t bytes,
                                   bool own) {
  if (!ptr) return;

  std::lock_guard<std::mutex> lock(mutex_);
  memory_map_[ptr] = {mt, bytes, own};
}

void MemoryManager::UnregisterMemory(void* ptr) {
  if (!ptr) return;

  std::lock_guard<std::mutex> lock(mutex_);
  memory_map_.erase(ptr);
}

bool MemoryManager::IsRegistered(const void* ptr) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return memory_map_.find(ptr) != memory_map_.end();
}

MemoryType MemoryManager::GetMemoryType(const void* ptr) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = memory_map_.find(ptr);
  return (it != memory_map_.end()) ? it->second.mem_type : MemoryType::kInvalid;
}

void MemoryManager::PrintMemoryMap() const {
  std::lock_guard<std::mutex> lock(mutex_);
  std::cout << "Memory Manager Map (" << memory_map_.size()
            << " entries):" << std::endl;
  for (const auto& [ptr, info] : memory_map_) {
    std::cout << "  " << ptr << ": " << GetMemoryTypeName(info.mem_type) << ", "
              << info.bytes << " bytes, owned=" << info.owned << std::endl;
  }
}

void* MemoryManager::Alloc(MemoryType mt, size_t bytes) {
  if (bytes == 0) return nullptr;

  void* ptr = nullptr;

  switch (mt) {
    case MemoryType::kHost:
      ptr = AllocHost(bytes);
      break;

    case MemoryType::kHost32:
      ptr = AllocAligned(bytes, 32);
      break;

    case MemoryType::kHost64:
      ptr = AllocAligned(bytes, 64);
      break;

#ifdef MDE_USE_CUDA
    case MemoryType::kDevice:
      ptr = AllocDevice(bytes);
      break;

    case MemoryType::kManaged:
      ptr = AllocManaged(bytes);
      break;

    case MemoryType::kHostPinned:
      ptr = AllocHostPinned(bytes);
      break;
#endif

    default:
      std::cerr << "Unsupported memory type: " << GetMemoryTypeName(mt)
                << std::endl;
      return nullptr;
  }

  if (ptr) {
    RegisterMemory(ptr, mt, bytes, true);
  } else {
    std::cerr << "Failed to allocate " << bytes << " bytes of "
              << GetMemoryTypeName(mt) << " memory" << std::endl;
  }

  return ptr;
}

void MemoryManager::Free(MemoryType mt, void* ptr) {
  if (!ptr) return;

  UnregisterMemory(ptr);

  switch (mt) {
    case MemoryType::kHost:
      FreeHost(ptr);
      break;

    case MemoryType::kHost32:
    case MemoryType::kHost64:
      FreeAligned(ptr);
      break;

#ifdef MDE_USE_CUDA
    case MemoryType::kDevice:
      FreeDevice(ptr);
      break;

    case MemoryType::kManaged:
      FreeManaged(ptr);
      break;

    case MemoryType::kHostPinned:
      FreeHostPinned(ptr);
      break;
#endif

    default:
      std::cerr << "Unsupported memory type for free: " << GetMemoryTypeName(mt)
                << std::endl;
  }
}

void MemoryManager::Copy(void* dest, const void* src, size_t bytes,
                         MemoryType dest_mt, MemoryType src_mt) {
  if (!dest || !src || bytes == 0) return;

  // Handle different copy scenarios
  if (IsHostMemory(dest_mt) && IsHostMemory(src_mt)) {
    // Host to host
    std::memcpy(dest, src, bytes);
  }
#ifdef MDE_USE_CUDA
  else if (IsDeviceMemory(dest_mt) && IsHostMemory(src_mt)) {
    // Host to device
    cudaError_t err = cudaMemcpy(dest, src, bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
      std::cerr << "CUDA host-to-device copy failed: "
                << cudaGetErrorString(err) << std::endl;
    }
  } else if (IsHostMemory(dest_mt) && IsDeviceMemory(src_mt)) {
    // Device to host
    cudaError_t err = cudaMemcpy(dest, src, bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
      std::cerr << "CUDA device-to-host copy failed: "
                << cudaGetErrorString(err) << std::endl;
    }
  } else if (IsDeviceMemory(dest_mt) && IsDeviceMemory(src_mt)) {
    // Device to device
    cudaError_t err = cudaMemcpy(dest, src, bytes, cudaMemcpyDeviceToDevice);
    if (err != cudaSuccess) {
      std::cerr << "CUDA device-to-device copy failed: "
                << cudaGetErrorString(err) << std::endl;
    }
  } else if (dest_mt == MemoryType::kManaged ||
             src_mt == MemoryType::kManaged) {
    // Managed memory copy
    cudaError_t err = cudaMemcpy(dest, src, bytes, cudaMemcpyDefault);
    if (err != cudaSuccess) {
      std::cerr << "CUDA managed memory copy failed: "
                << cudaGetErrorString(err) << std::endl;
    }
  }
#endif
  else {
    // Fallback to memcpy for other cases
    std::memcpy(dest, src, bytes);
  }
}

// Private helper methods
void* MemoryManager::AllocHost(size_t bytes) { return std::malloc(bytes); }

void* MemoryManager::AllocAligned(size_t bytes, size_t alignment) {
  void* ptr = nullptr;

#ifdef _WIN32
  ptr = _aligned_malloc(bytes, alignment);
#else
  if (posix_memalign(&ptr, alignment, bytes) != 0) {
    ptr = nullptr;
  }
#endif

  return ptr;
}

void MemoryManager::FreeHost(void* ptr) { std::free(ptr); }

void MemoryManager::FreeAligned(void* ptr) {
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

#ifdef MDE_USE_CUDA
void* MemoryManager::AllocDevice(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, bytes);
  if (err != cudaSuccess) {
    std::cerr << "CUDA device allocation failed: " << cudaGetErrorString(err)
              << " (requested " << bytes << " bytes)" << std::endl;
    return nullptr;
  }
  return ptr;
}

void* MemoryManager::AllocManaged(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaMallocManaged(&ptr, bytes);
  if (err != cudaSuccess) {
    std::cerr << "CUDA managed allocation failed: " << cudaGetErrorString(err)
              << " (requested " << bytes << " bytes)" << std::endl;
    return nullptr;
  }
  return ptr;
}

void* MemoryManager::AllocHostPinned(size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaMallocHost(&ptr, bytes);
  if (err != cudaSuccess) {
    std::cerr << "CUDA pinned host allocation failed: "
              << cudaGetErrorString(err) << " (requested " << bytes << " bytes)"
              << std::endl;
    return nullptr;
  }
  return ptr;
}

void MemoryManager::FreeDevice(void* ptr) {
  cudaError_t err = cudaFree(ptr);
  if (err != cudaSuccess) {
    std::cerr << "CUDA device free failed: " << cudaGetErrorString(err)
              << std::endl;
  }
}

void MemoryManager::FreeManaged(void* ptr) {
  cudaError_t err = cudaFree(ptr);
  if (err != cudaSuccess) {
    std::cerr << "CUDA managed free failed: " << cudaGetErrorString(err)
              << std::endl;
  }
}

void MemoryManager::FreeHostPinned(void* ptr) {
  cudaError_t err = cudaFreeHost(ptr);
  if (err != cudaSuccess) {
    std::cerr << "CUDA pinned host free failed: " << cudaGetErrorString(err)
              << std::endl;
  }
}
#endif

}  // namespace mde
