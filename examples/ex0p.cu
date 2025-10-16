// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: examples/ex0.cc
// Author: Yi Cai
// ============================================================================

#include <iostream>

#include "mde.h"

int main(int argc, char const *argv[]) {
  // 1. Set the MDE device
  mde::Device device("cpu");  // Try "cpu", "omp", "cuda"
  device.Print();

  // 2. Create an mde::Array of doubles
  const int N = 10;
  mde::UArray<double> data(N);

  // 3. Initialize the array on the host
  for (int i = 0; i < N; i++) {
    data[i] = i;
  }
  data.GetMemory().PrintFlags();
  data.Print();

  // Access device memory for writing
  double *d_ptr = data.ReadWrite(true);
  mde::Forall(N, [=] MDE_HOST_DEVICE(int i) { d_ptr[i] *= 2.0; });
  data.GetMemory().PrintFlags();

  // Access host data (implicitly synchronizes)
  const double *h_ptr = data.Read(false);  // host pointer, now synchronized
  data.GetMemory().PrintFlags();
  data.Print();
  return 0;
}
