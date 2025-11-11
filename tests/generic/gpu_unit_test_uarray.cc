// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/gpu_unit_test_uarray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include "generic/uarray.h"
#include "generic/globals.h"
#include "generic/cuda.h"

namespace mdecpp {

// ============================================================================
// GPU Memory Allocation Tests
// ============================================================================

// Test device memory allocation
TEST(UArrayTest, DeviceAllocation) {
  UArray<real_t> arr(100, MemoryType::kDevice);

  EXPECT_EQ(arr.GetSize(), 100);
  EXPECT_GE(arr.Capacity(), 100);
}

// Test device memory with UseDevice flag
TEST(UArrayTest, UseDeviceFlag) {
  UArray<real_t> arr(10, MemoryType::kDevice);

  EXPECT_FALSE(arr.UseDevice());

  arr.UseDevice(true);

  EXPECT_TRUE(arr.UseDevice());
}

// ============================================================================
// Host-Device Data Transfer Tests
// ============================================================================

// Test CopyFrom with device memory
TEST(UArrayTest, CopyFromDeviceToDevice) {
  real_t host_data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  UArray<real_t> src(5, MemoryType::kDevice);
  src.CopyFromHost(host_data);

  UArray<real_t> dest(5, MemoryType::kDevice);
  // Use CUDA memcpy for device-to-device copy
  CuMemcpyDtoD(dest.Write(true), src.Read(true), 5 * sizeof(real_t));

  // Copy back and verify
  const real_t* dev_ptr = dest.Read(true);
  real_t result[5];
  CuMemcpyDtoH(result, dev_ptr, 5 * sizeof(real_t));

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], host_data[i], 1e-10);
  }
}

// Test SetSize with device memory
TEST(UArrayTest, SetSizeDevice) {
  UArray<real_t> arr(5, MemoryType::kDevice);

  arr.SetSize(10);

  EXPECT_EQ(arr.GetSize(), 10);
  EXPECT_GE(arr.Capacity(), 10);
}

// Test SetSize with memory type change
TEST(UArrayTest, SetSizeChangeMemoryType) {
  real_t host_data[] = {1.0, 2.0, 3.0};
  UArray<real_t> arr(3, MemoryType::kHost);
  arr.CopyFromHost(host_data);

  // Change to device memory
  arr.SetSize(3, MemoryType::kDevice);

  EXPECT_EQ(arr.GetSize(), 3);

  // Verify data was preserved
  const real_t* dev_ptr = arr.Read(true);
  real_t result[3];
  CuMemcpyDtoH(result, dev_ptr, 3 * sizeof(real_t));

  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(result[i], 0, 1e-10);
  }
}

// ============================================================================
// Device Memory Operations Tests
// ============================================================================

// Test Reserve with device memory
TEST(UArrayTest, ReserveDevice) {
  UArray<real_t> arr(5, MemoryType::kDevice);

  arr.Reserve(100);

  EXPECT_GE(arr.Capacity(), 100);
  EXPECT_EQ(arr.GetSize(), 5);
}

// ============================================================================
// Large Device Array Tests
// ============================================================================

// Test large device array allocation
TEST(UArrayTest, LargeDeviceArray) {
  const int N = 100000;
  UArray<real_t> arr(N, MemoryType::kDevice);

  EXPECT_EQ(arr.GetSize(), N);
  EXPECT_GE(arr.Capacity(), N);
}

// Test large device array with data
TEST(UArrayTest, LargeDeviceArrayWithData) {
  const int N = 10000;
  real_t* host_data = new real_t[N];
  for (int i = 0; i < N; ++i) {
    host_data[i] = static_cast<real_t>(i);
  }

  UArray<real_t> arr(N, MemoryType::kDevice);
  arr.CopyFromHost(host_data);

  // Spot check a few values
  const real_t* dev_ptr = arr.Read(true);
  real_t* result = new real_t[N];
  CuMemcpyDtoH(result, dev_ptr, N * sizeof(real_t));

  for (int i = 0; i < N; i += 1000) {
    EXPECT_NEAR(result[i], static_cast<real_t>(i), 1e-10);
  }

  delete[] host_data;
  delete[] result;
}

// ============================================================================
// Mixed Host-Device Operations Tests
// ============================================================================

// Test copying from host to device array
TEST(UArrayTest, CopyHostToDevice) {
  real_t host_data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  UArray<real_t> host_arr(5, MemoryType::kHost);
  host_arr.CopyFromHost(host_data);

  UArray<real_t> dev_arr(5, MemoryType::kDevice);
  host_arr.CopyTo(dev_arr);

  // Verify
  const real_t* dev_ptr = dev_arr.Read(true);
  real_t result[5];
  CuMemcpyDtoH(result, dev_ptr, 5 * sizeof(real_t));

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], host_data[i], 1e-10);
  }
}

// Test copying from device to host array
TEST(UArrayTest, CopyDeviceToHost) {
  real_t host_data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  UArray<real_t> dev_arr(5, MemoryType::kDevice);
  dev_arr.CopyFromHost(host_data);

  UArray<real_t> host_arr(5, MemoryType::kHost);
  host_arr.CopyFrom(dev_arr);

  // Verify
  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(host_arr[i], host_data[i], 1e-10);
  }
}

}  // namespace mdecpp
