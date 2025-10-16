// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/cuda.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_CUDA_H_
#define CORE_CUDA_H_

#include "config/config.h"
#include "core/error.h"

#ifdef MDE_USE_CUDA
#include <cusparse.h>
#include <library_types.h>
#include <cuda_runtime.h>
#include <cuda.h>
#endif

// CUDA block size used by MDE.
#define MDE_CUDA_BLOCKS 256

#ifdef MDE_USE_CUDA
#define MDE_USE_CUDA_OR_HIP
#define MDE_DEVICE __device__
#define MDE_HOST __host__
#define MDE_LAMBDA __host__
// #define MDE_HOST_DEVICE __host__ __device__ // defined in config/config.hpp
#define MDE_DEVICE_SYNC MDE_GPU_CHECK(cudaDeviceSynchronize())
#define MDE_STREAM_SYNC MDE_GPU_CHECK(cudaStreamSynchronize(0))
// Define a CUDA error check macro, MDE_GPU_CHECK(x), where x returns/is of
// type 'cudaError_t'. This macro evaluates 'x' and raises an error if the
// result is not cudaSuccess.
#define MDE_GPU_CHECK(x)                                                 \
  do {                                                                   \
    cudaError_t mde_err_internal_var_name = (x);                         \
    if (mde_err_internal_var_name != cudaSuccess) {                      \
      ::mde::MdeCudaError(mde_err_internal_var_name, #x, _MDE_FUNC_NAME, \
                          __FILE__, __LINE__);                           \
    }                                                                    \
  } while (0)
#else
#define MDE_DEVICE
#define MDE_HOST
#define MDE_LAMBDA
#define MDE_STREAM_SYNC
#endif  // MDE_USE_CUDA

// Define the MDE inner threading macros
#if defined(MDE_USE_CUDA) && defined(__CUDA_ARCH__)
#define MDE_SHARED __shared__
#define MDE_SYNC_THREAD __syncthreads()
#define MDE_BLOCK_ID(k) blockIdx.k
#define MDE_THREAD_ID(k) threadIdx.k
#define MDE_THREAD_SIZE(k) blockDim.k
#define MDE_FOREACH_THREAD(i, k, N) \
  for (int i = threadIdx.k; i < N; i += blockDim.k)
#define MDE_FOREACH_THREAD_DIRECT(i, k, N) if (const int i = threadIdx.k; i < N)
#endif

namespace mde {

#ifdef MDE_USE_CUDA
// Function used by the macro MDE_GPU_CHECK.
void MdeCudaError(cudaError_t err, const char *expr, const char *func,
                  const char *file, int line);
#endif

/// Allocates device memory and returns destination ptr.
void *CuMemAlloc(void **d_ptr, size_t bytes);

/// Allocates managed device memory
void *CuMallocManaged(void **d_ptr, size_t bytes);

/// Allocates page-locked (pinned) host memory
void *CuMemAllocHostPinned(void **ptr, size_t bytes);

/// Frees device memory and returns destination ptr.
void *CuMemFree(void *d_ptr);

/// Frees page-locked (pinned) host memory and returns destination ptr.
void *CuMemFreeHostPinned(void *ptr);

/// Copies memory from Host to Device and returns destination ptr.
void *CuMemcpyHtoD(void *d_dst, const void *h_src, size_t bytes);

/// Copies memory from Host to Device and returns destination ptr.
void *CuMemcpyHtoDAsync(void *d_dst, const void *h_src, size_t bytes);

/// Copies memory from Device to Device
void *CuMemcpyDtoD(void *d_dst, const void *d_src, size_t bytes);

/// Copies memory from Device to Device
void *CuMemcpyDtoDAsync(void *d_dst, const void *d_src, size_t bytes);

/// Copies memory from Device to Host
void *CuMemcpyDtoH(void *h_dst, const void *d_src, size_t bytes);

/// Copies memory from Device to Host
void *CuMemcpyDtoHAsync(void *h_dst, const void *d_src, size_t bytes);

/// Check the error code returned by cudaGetLastError(), aborting on error.
void CuCheckLastError();

/// Get the number of CUDA devices
int CuGetDeviceCount();

}  // namespace mde

#endif  // CORE_CUDA_H_
