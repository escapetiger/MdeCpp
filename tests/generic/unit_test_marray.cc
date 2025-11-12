// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_marray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <sstream>
#include "generic/marray.h"
#include "generic/mspan.h"
#include "generic/globals.h"
#include "common.h"

namespace mdecpp {

// ============================================================================
// MArray tests - Memory allocation, use TYPED_TEST_SUITE
// ============================================================================

template <typename MemType>
using MArrayTest = BackendTest<MemType>;

TYPED_TEST_SUITE(MArrayTest, AllMemoryTypes);

TYPED_TEST(MArrayTest, DefaultConstructor) {
  MArray<int, MShape<kDynamic>> arr;
  EXPECT_EQ(arr.GetSize(), 0);
}

TYPED_TEST(MArrayTest, VectorConstructor) {
  auto vec = this->template CreateVector<int>(10);

  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 10);
  EXPECT_EQ(vec.GetExtent(0), 10);
}

TYPED_TEST(MArrayTest, MatrixConstructor) {
  auto mat = this->template CreateMatrix<int>(3, 4);

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 12);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

TYPED_TEST(MArrayTest, CopyConstructor) {
  auto vec1 = this->template CreateVector<int>(5);
  int data[5] = {0, 10, 20, 30, 40};
  this->InitVector(vec1, data);

  auto vec2 = vec1;

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());

  const int* vec1_ptr = vec1.Read(false);
  const int* vec2_ptr = vec2.Read(false);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], vec1_ptr[i]);
  }

  // Modify vec2 and verify vec1 is not affected
  int* vec2_write = vec2.HostWrite();
  vec2_write[0] = 999;

  vec1_ptr = vec1.Read(false);
  vec2_ptr = vec2.Read(false);
  EXPECT_NE(vec1_ptr[0], vec2_ptr[0]);
}

TYPED_TEST(MArrayTest, MoveConstructor) {
  auto vec1 = this->template CreateVector<int>(5);
  int data[5] = {0, 10, 20, 30, 40};
  this->InitVector(vec1, data);

  auto vec2 = std::move(vec1);

  EXPECT_EQ(vec2.GetSize(), 5);

  const int* vec2_ptr = vec2.Read(false);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], i * 10);
  }
}

TYPED_TEST(MArrayTest, ElementAccess1D) {
  auto vec = this->template CreateVector<int>(5);
  int data[5] = {0, 2, 4, 6, 8};
  this->InitVector(vec, data);

  const int* vec_ptr = vec.Read(false);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec_ptr[i], i * 2);
  }
}

TYPED_TEST(MArrayTest, ElementAccess2D) {
  auto mat = this->template CreateMatrix<int>(3, 4);

  // Initialize with column-major data
  int data[12];
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      data[j * 3 + i] = i * 10 + j;
    }
  }
  this->InitMatrix(mat, data);

  const int* mat_ptr = mat.Read(false);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(mat_ptr[j * 3 + i], i * 10 + j);
    }
  }
}

TYPED_TEST(MArrayTest, CopyAssignment) {
  auto vec1 = this->template CreateVector<int>(5);
  int data[5] = {0, 1, 2, 3, 4};
  this->InitVector(vec1, data);

  auto vec2 = this->template CreateVector<int>(5);
  vec2 = vec1;

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());

  const int* vec1_ptr = vec1.Read(false);
  const int* vec2_ptr = vec2.Read(false);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], vec1_ptr[i]);
  }
}

TYPED_TEST(MArrayTest, MoveAssignment) {
  auto vec1 = this->template CreateVector<int>(5);
  int data[5] = {0, 1, 2, 3, 4};
  this->InitVector(vec1, data);

  auto vec2 = this->template CreateVector<int>(5);
  vec2 = std::move(vec1);

  EXPECT_EQ(vec2.GetSize(), 5);

  const int* vec2_ptr = vec2.Read(false);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], i);
  }
}

TYPED_TEST(MArrayTest, ScalarAssignment) {
  auto vec = this->template CreateVector<int>(10);
  vec = 42;

  const int* vec_ptr = vec.Read(false);
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec_ptr[i], 42);
  }
}

}  // namespace mdecpp
