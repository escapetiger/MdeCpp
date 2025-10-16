// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/forall.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_FORALL_H_
#define CORE_FORALL_H_

#include "core/error.h"
#include "core/memory.h"
#include "core/device.h"

#ifdef MDE_USE_CUDA
#include "core/cuda.h"
#endif

namespace mde {

// MDE pragma macros that can be used inside MDE_FORALL macros.
#define MDE_PRAGMA(X) _Pragma(#X)

// MDE_UNROLL pragma macro that can be used inside MDE_FORALL macros.
#if defined(MDE_USE_CUDA) && defined(__CUDA_ARCH__)
#ifdef __NVCC__
#define MDE_UNROLL(N) MDE_PRAGMA(unroll(N))
#else  // Assuming Clang CUDA
#define MDE_UNROLL(N) MDE_PRAGMA(unroll N)
#endif
#else
#define MDE_UNROLL(N)
#endif

#if defined(MDE_USE_CUDA)
#define MDE_GPU_FORALL(i, N, ...) \
  CuWrap1d(N, [=] MDE_DEVICE(int i) { __VA_ARGS__ })
#else
#define MDE_GPU_FORALL(i, N, ...) \
  do {                            \
  } while (false)
#endif

// The MDE_FORALL wrapper
#define MDE_FORALL(i, N, ...) \
  ForallWrap<1>(true, N, [=] MDE_HOST_DEVICE(int i) { __VA_ARGS__ })

// MDE_FORALL with a 2D CUDA block
#define MDE_FORALL_2D(i, N, X, Y, BZ, ...) \
  ForallWrap<2>(true, N, [=] MDE_HOST_DEVICE(int i) { __VA_ARGS__ }, X, Y, BZ)

// MDE_FORALL with a 3D CUDA block
#define MDE_FORALL_3D(i, N, X, Y, Z, ...) \
  ForallWrap<3>(true, N, [=] MDE_HOST_DEVICE(int i) { __VA_ARGS__ }, X, Y, Z)

// MDE_FORALL with a 3D CUDA block and grid
// With G=0, this is the same as MDE_FORALL_3D(i,N,X,Y,Z,...)
#define MDE_FORALL_3D_GRID(i, N, X, Y, Z, G, ...) \
  ForallWrap<3>(true, N, [=] MDE_HOST_DEVICE(int i) { __VA_ARGS__ }, X, Y, Z, G)

// MDE_FORALL that uses the basic CPU backend when use_dev is false.
#define MDE_FORALL_SWITCH(use_dev, i, N, ...) \
  ForallWrap<1>(use_dev, N, [=] MDE_HOST_DEVICE(int i) { __VA_ARGS__ })

// OpenMP backend
template <typename HBody>
void OmpWrap(const int N, HBody &&h_body) {
#ifdef MDE_USE_OPENMP
#pragma omp parallel for
  for (int k = 0; k < N; k++) {
    h_body(k);
  }
#else
  MDE_CONTRACT_VAR(N);
  MDE_CONTRACT_VAR(h_body);
  MDE_ABORT("OpenMP requested for MDE but OpenMP is not enabled!");
#endif
}

// CUDA backend
#ifdef MDE_USE_CUDA

template <typename Body>
__global__ static void CuKernel1d(const int N, Body body) {
  const int k = blockDim.x * blockIdx.x + threadIdx.x;
  if (k >= N) {
    return;
  }
  body(k);
}

template <typename Body>
__global__ static void CuKernel2d(const int N, Body body) {
  const int k = blockIdx.x * blockDim.z + threadIdx.z;
  if (k >= N) {
    return;
  }
  body(k);
}

template <typename Body>
__global__ static void CuKernel3d(const int N, Body body) {
  for (int k = blockIdx.x; k < N; k += gridDim.x) {
    body(k);
  }
}

template <const int Blck = MDE_CUDA_BLOCKS, typename DBody>
void CuWrap1d(const int N, DBody &&d_body) {
  if (N == 0) {
    return;
  }
  const int kGrid = (N + Blck - 1) / Blck;
  CuKernel1d<<<kGrid, Blck>>>(N, d_body);
  MDE_GPU_CHECK(cudaGetLastError());
}

template <typename DBody>
void CuWrap2d(const int N, DBody &&d_body, const int X, const int Y,
              const int BZ) {
  if (N == 0) {
    return;
  }
  MDE_VERIFY(BZ > 0, "");
  const int kGrid = (N + BZ - 1) / BZ;
  const dim3 kBlck(X, Y, BZ);
  CuKernel2d<<<kGrid, kBlck>>>(N, d_body);
  MDE_GPU_CHECK(cudaGetLastError());
}

template <typename DBody>
void CuWrap3d(const int N, DBody &&d_body, const int X, const int Y,
              const int Z, const int G) {
  if (N == 0) {
    return;
  }
  const int kGrid = G == 0 ? N : G;
  const dim3 kBlck(X, Y, Z);
  CuKernel3d<<<kGrid, kBlck>>>(N, d_body);
  MDE_GPU_CHECK(cudaGetLastError());
}

template <int Dim>
struct CuWrap;

template <>
struct CuWrap<1> {
  template <const int Blck = MDE_CUDA_BLOCKS, typename DBody>
  static void run(const int N, DBody &&d_body, const int X, const int Y,
                  const int Z, const int G) {
    CuWrap1d<Blck>(N, d_body);
  }
};

template <>
struct CuWrap<2> {
  template <const int Blck = MDE_CUDA_BLOCKS, typename DBody>
  static void run(const int N, DBody &&d_body, const int X, const int Y,
                  const int Z, const int G) {
    CuWrap2d(N, d_body, X, Y, Z);
  }
};

template <>
struct CuWrap<3> {
  template <const int Blck = MDE_CUDA_BLOCKS, typename DBody>
  static void run(const int N, DBody &&d_body, const int X, const int Y,
                  const int Z, const int G) {
    CuWrap3d(N, d_body, X, Y, Z, G);
  }
};

#endif  // MDE_USE_CUDA

// The forall kernel body wrapper
template <const int Dim, typename DLambda, typename HLambda>
inline void ForallWrap(const bool use_dev, const int N, DLambda &&d_body,
                       HLambda &&h_body, const int X = 0, const int Y = 0,
                       const int Z = 0, const int G = 0) {
  MDE_CONTRACT_VAR(X);
  MDE_CONTRACT_VAR(Y);
  MDE_CONTRACT_VAR(Z);
  MDE_CONTRACT_VAR(G);
  MDE_CONTRACT_VAR(d_body);
  if (!use_dev) {
    goto backend_cpu;
  }

#ifdef MDE_USE_CUDA
  if (Device::Allows(Backend::kCuda)) {
    return CuWrap<Dim>::run(N, d_body, X, Y, Z, G);
  }
#endif

#ifdef MDE_USE_OPENMP
  if (Device::Allows(Backend::kOmp)) {
    return OmpWrap(N, h_body);
  }
#endif

backend_cpu:
  for (int k = 0; k < N; k++) {
    h_body(k);
  }
}

template <const int Dim, typename Lambda>
inline void ForallWrap(const bool use_dev, const int N, Lambda &&body,
                       const int X = 0, const int Y = 0, const int Z = 0,
                       const int G = 0) {
  ForallWrap<Dim>(use_dev, N, body, body, X, Y, Z, G);
}

template <typename Lambda>
inline void Forall(int N, Lambda &&body) {
  ForallWrap<1>(true, N, body);
}

template <typename Lambda>
inline void ForallSwitch(bool use_dev, int N, Lambda &&body) {
  ForallWrap<1>(use_dev, N, body);
}

template <typename Lambda>
inline void Forall2d(int N, int X, int Y, Lambda &&body) {
  ForallWrap<2>(true, N, body, X, Y, 1);
}

template <typename Lambda>
inline void Forall2dBatch(int N, int X, int Y, int BZ, Lambda &&body) {
  ForallWrap<2>(true, N, body, X, Y, BZ);
}

template <typename Lambda>
inline void Forall3d(int N, int X, int Y, int Z, Lambda &&body) {
  ForallWrap<3>(true, N, body, X, Y, Z, 0);
}

template <typename Lambda>
inline void Forall3dGrid(int N, int X, int Y, int Z, int G, Lambda &&body) {
  ForallWrap<3>(true, N, body, X, Y, Z, G);
}

}  // namespace mde

#endif  // CORE_FORALL_H_
