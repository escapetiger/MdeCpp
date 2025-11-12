// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/gpu_unit_test_marray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include "generic/marray.h"
#include "generic/globals.h"
#include "generic/cuda.h"
#include "algebra/algops.h"  // For binary operators (+, -, *, /, ==, !=)

namespace mdecpp {

// ============================================================================
// GPU Memory Allocation Tests
// ============================================================================

// Test device memory allocation
TEST(MArrayTest, DeviceAllocation) {
  DVector<double> vec(MemoryType::kDevice, 100);

  EXPECT_EQ(vec.GetSize(), 100);
  // Memory type verified by UseDevice
}

// Test device memory with UseDevice flag
TEST(MArrayTest, UseDeviceFlag) {
  DVector<double> vec(MemoryType::kDevice, 10);
  vec.UseDevice(true);

  EXPECT_TRUE(vec.UseDevice());

  // Initialize with data
  real_t init_data[10];
  for (int i = 0; i < 10; ++i) init_data[i] = 0.0;
  vec.CopyFromHost(init_data);

  // Set values on device using operator=
  vec = 3.14;

  // Read back and verify
  real_t host_data[10];
  vec.CopyToHost(host_data);

  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(host_data[i], 3.14, 1e-10);
  }
}

// ============================================================================
// Host-Device Data Transfer Tests
// ============================================================================

// Test CopyFromHost to device memory
TEST(MArrayTest, CopyFromHostToDevice) {
  real_t host_data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  DVector<double> vec(MemoryType::kDevice, 5);
  vec.UseDevice(true);

  vec.CopyFromHost(host_data);

  // Copy back to verify
  real_t result[5];
  vec.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], host_data[i], 1e-10);
  }
}

// Test CopyToHost from device memory
TEST(MArrayTest, CopyToHostFromDevice) {
  DVector<double> vec(MemoryType::kDevice, 5);
  vec.UseDevice(true);

  // Initialize on host first
  real_t host_init[] = {1.5, 2.5, 3.5, 4.5, 5.5};
  vec.CopyFromHost(host_init);

  // Copy back
  real_t host_result[5];
  vec.CopyToHost(host_result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(host_result[i], host_init[i], 1e-10);
  }
}

// Test CopyFrom with device memory
TEST(MArrayTest, CopyFromDeviceToDevice) {
  DVector<double> src(MemoryType::kDevice, 5);
  src.UseDevice(true);

  real_t host_data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  src.CopyFromHost(host_data);

  DVector<double> dest(MemoryType::kDevice, 5);
  dest.UseDevice(true);
  dest.CopyFrom(src);

  real_t result[5];
  dest.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], host_data[i], 1e-10);
  }
}

// ============================================================================
// GPU Arithmetic Operations Tests
// ============================================================================

// Test scalar assignment on device
TEST(MArrayTest, DeviceScalarAssignment) {
  DVector<double> vec(MemoryType::kDevice, 100);
  vec.UseDevice(true);

  // Initialize with zeros
  real_t init_data[100];
  for (int i = 0; i < 100; ++i) init_data[i] = 0.0;
  vec.CopyFromHost(init_data);

  vec = 2.5;

  real_t result[100];
  vec.CopyToHost(result);

  for (int i = 0; i < 100; ++i) {
    EXPECT_NEAR(result[i], 2.5, 1e-10);
  }
}

// Test operator+= with arrays on device
TEST(MArrayTest, DeviceOperatorPlusEqualsArray) {
  DVector<double> a(MemoryType::kDevice, 5);
  DVector<double> b(MemoryType::kDevice, 5);
  a.UseDevice(true);
  b.UseDevice(true);

  real_t data_a[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  real_t data_b[] = {0.5, 1.0, 1.5, 2.0, 2.5};
  a.CopyFromHost(data_a);
  b.CopyFromHost(data_b);

  a += b;

  real_t result[5];
  a.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data_a[i] + data_b[i], 1e-10);
  }
}

// Test operator+= with scalar on device
TEST(MArrayTest, DeviceOperatorPlusEqualsScalar) {
  DVector<double> vec(MemoryType::kDevice, 5);
  vec.UseDevice(true);

  real_t data[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  vec.CopyFromHost(data);

  vec += 10.0;

  real_t result[5];
  vec.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data[i] + 10.0, 1e-10);
  }
}

// Test operator-= with arrays on device
TEST(MArrayTest, DeviceOperatorMinusEqualsArray) {
  DVector<double> a(MemoryType::kDevice, 5);
  DVector<double> b(MemoryType::kDevice, 5);
  a.UseDevice(true);
  b.UseDevice(true);

  real_t data_a[] = {5.0, 4.0, 3.0, 2.0, 1.0};
  real_t data_b[] = {1.0, 1.0, 1.0, 1.0, 1.0};
  a.CopyFromHost(data_a);
  b.CopyFromHost(data_b);

  a -= b;

  real_t result[5];
  a.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data_a[i] - data_b[i], 1e-10);
  }
}

// Test operator*= with arrays on device
TEST(MArrayTest, DeviceOperatorTimesEqualsArray) {
  DVector<double> a(MemoryType::kDevice, 5);
  DVector<double> b(MemoryType::kDevice, 5);
  a.UseDevice(true);
  b.UseDevice(true);

  real_t data_a[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  real_t data_b[] = {2.0, 2.0, 2.0, 2.0, 2.0};
  a.CopyFromHost(data_a);
  b.CopyFromHost(data_b);

  a *= b;

  real_t result[5];
  a.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data_a[i] * data_b[i], 1e-10);
  }
}

// Test operator/= with arrays on device
TEST(MArrayTest, DeviceOperatorDivideEqualsArray) {
  DVector<double> a(MemoryType::kDevice, 5);
  DVector<double> b(MemoryType::kDevice, 5);
  a.UseDevice(true);
  b.UseDevice(true);

  real_t data_a[] = {10.0, 20.0, 30.0, 40.0, 50.0};
  real_t data_b[] = {2.0, 4.0, 5.0, 8.0, 10.0};
  a.CopyFromHost(data_a);
  b.CopyFromHost(data_b);

  a /= b;

  real_t result[5];
  a.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data_a[i] / data_b[i], 1e-10);
  }
}

// Test chained arithmetic operations on device
TEST(MArrayTest, DeviceChainedArithmeticOperations) {
  DVector<double> a(MemoryType::kDevice, 5);
  DVector<double> b(MemoryType::kDevice, 5);
  DVector<double> c(MemoryType::kDevice, 5);
  a.UseDevice(true);
  b.UseDevice(true);
  c.UseDevice(true);

  real_t data_a[] = {1.0, 2.0, 3.0, 4.0, 5.0};
  real_t data_b[] = {2.0, 3.0, 4.0, 5.0, 6.0};
  a.CopyFromHost(data_a);
  b.CopyFromHost(data_b);

  c = a + b * 2.0;

  real_t result[5];
  c.CopyToHost(result);

  for (int i = 0; i < 5; ++i) {
    EXPECT_NEAR(result[i], data_a[i] + data_b[i] * 2.0, 1e-10);
  }
}

// ============================================================================
// GPU Matrix Operations Tests
// ============================================================================

// Test device matrix allocation and operations
TEST(MArrayTest, DeviceMatrixOperations) {
  DMatrix<double> mat(MemoryType::kDevice, 3, 4);
  mat.UseDevice(true);

  // Initialize on host
  real_t host_data[12];
  for (int i = 0; i < 12; ++i) {
    host_data[i] = static_cast<real_t>(i);
  }
  mat.CopyFromHost(host_data);

  // Perform operation on device
  mat *= 2.0;

  // Copy back and verify
  real_t result[12];
  mat.CopyToHost(result);

  for (int i = 0; i < 12; ++i) {
    EXPECT_NEAR(result[i], host_data[i] * 2.0, 1e-10);
  }
}

// Test large device array
TEST(MArrayTest, LargeDeviceArray) {
  const int N = 10000;
  DVector<double> vec(MemoryType::kDevice, N);
  vec.UseDevice(true);

  // Initialize with zeros
  real_t* init_data = new real_t[N];
  for (int i = 0; i < N; ++i) init_data[i] = 0.0;
  vec.CopyFromHost(init_data);
  delete[] init_data;

  vec = 1.5;

  // Spot check a few values
  real_t* result = new real_t[N];
  vec.CopyToHost(result);

  for (int i = 0; i < N; i += 1000) {
    EXPECT_NEAR(result[i], 1.5, 1e-10);
  }
  delete[] result;
}

}  // namespace mdecpp
