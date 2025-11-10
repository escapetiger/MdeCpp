// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/cuda.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/globals.h"
#include "generic/cuda.h"

namespace mdecpp {

#ifdef MDECPP_USE_CUDA
void MdeCppCudaError(cudaError_t err, const char* expr, const char* func,
                  const char* file, int line) {
  mdecpp::merr << "\n\nCUDA error: (" << expr << ") failed with error:\n --> "
            << cudaGetErrorString(err) << "\n ... in function: " << func
            << "\n ... in file: " << file << ':' << line << '\n';
  MdeCppError();
}
#endif

void* CuMemAlloc(void** dptr, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMalloc(dptr, bytes));
#endif
  return *dptr;
}

void* CuMallocManaged(void** dptr, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMallocManaged(dptr, bytes));
#endif
  return *dptr;
}

void* CuMemAllocHostPinned(void** ptr, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMallocHost(ptr, bytes));
#endif
  return *ptr;
}

void* CuMemFree(void* dptr) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaFree(dptr));
#endif
  return dptr;
}

void* CuMemFreeHostPinned(void* ptr) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaFreeHost(ptr));
#endif
  return ptr;
}

void* CuMemcpyHtoD(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
#endif
  return dst;
}

void* CuMemcpyHtoDAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoD(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoDAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice));
#endif
  return dst;
}

void* CuMemcpyDtoH(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
#endif
  return dst;
}

void* CuMemcpyDtoHAsync(void* dst, const void* src, size_t bytes) {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost));
#endif
  return dst;
}

void CuCheckLastError() {
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaGetLastError());
#endif
}

int CuGetDeviceCount() {
  int num_gpus = -1;
#ifdef MDECPP_USE_CUDA
  MDECPP_GPU_CHECK(cudaGetDeviceCount(&num_gpus));
#endif
  return num_gpus;
}

}  // namespace mdecpp
