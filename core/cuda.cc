// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/cuda.cc
// Author: Yi Cai
// ============================================================================

#include "core/globals.h"
#include "core/cuda.h"

namespace mde {

#ifdef MDE_USE_CUDA
void MdeCudaError(cudaError_t err, const char* expr, const char* func,
                  const char* file, int line) {
  mde::merr << "\n\nCUDA error: (" << expr << ") failed with error:\n --> "
            << cudaGetErrorString(err) << "\n ... in function: " << func
            << "\n ... in file: " << file << ':' << line << '\n';
  MdeError();
}
#endif

void* CuMemAlloc(void** dptr, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMalloc(dptr, bytes));
#endif
  return *dptr;
}

void* CuMallocManaged(void** dptr, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMallocManaged(dptr, bytes));
#endif
  return *dptr;
}

void* CuMemAllocHostPinned(void** ptr, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMallocHost(ptr, bytes));
#endif
  return *ptr;
}

void* CuMemFree(void* dptr) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaFree(dptr));
#endif
  return dptr;
}

void* CuMemFreeHostPinned(void* ptr) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaFreeHost(ptr));
#endif
  return ptr;
}

void* CuMemcpyHtoD(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
#endif
  return dst;
}

void* CuMemcpyHtoDAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoD(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoDAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoH(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
#endif
  return dst;
}

void* CuMemcpyDtoHAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost));
#endif
  return dst;
}

void CuCheckLastError() {
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaGetLastError());
#endif
}

int CuGetDeviceCount() {
  int num_gpus = -1;
#ifdef MDE_USE_CUDA
  MDE_GPU_CHECK(cudaGetDeviceCount(&num_gpus));
#endif
  return num_gpus;
}

}  // namespace mde
