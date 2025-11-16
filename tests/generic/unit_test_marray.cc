// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_marray.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include <algorithm>
#include <sstream>
#include "common/common.h"
#include "generic/marray.h"

namespace mdecpp {

// ============================================================================
// MArray Basic Tests - Constructors and Memory
// ============================================================================

template <typename MemType>
using MArrayTest = BaseTest<MemType>;

TYPED_TEST_SUITE(MArrayTest, AllMemoryTypes);

TYPED_TEST(MArrayTest, DefaultConstructor) {
  DVector<int> arr;
  EXPECT_EQ(arr.GetSize(), 0);
  EXPECT_TRUE(arr.IsEmpty());
}

TYPED_TEST(MArrayTest, VectorConstructor) {
  DVector<int> vec(this->kMemType, 10);

  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 10);
  EXPECT_EQ(vec.GetExtent(0), 10);
  EXPECT_FALSE(vec.IsEmpty());
}

TYPED_TEST(MArrayTest, MatrixConstructor) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 12);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

TYPED_TEST(MArrayTest, StaticVectorConstructor) {
  SVector<int, 5> vec(this->kMemType);
  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 5);
  EXPECT_EQ(vec.GetExtent(0), 5);
}

TYPED_TEST(MArrayTest, StaticMatrixConstructor) {
  SMatrix<int, 3, 4> mat(this->kMemType);
  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 12);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

TYPED_TEST(MArrayTest, CopyConstructor) {
  DVector<int> vec1(this->kMemType, 5);
  vec1 << 0, 10, 20, 30, 40;

  DVector<int> vec2 = vec1;
  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());

  const int* vec1_ptr = vec1.HostRead();
  const int* vec2_ptr = vec2.HostRead();

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], vec1_ptr[i]);
  }

  // Modify vec2 and verify vec1 is not affected (deep copy)
  int* vec2_write = vec2.HostWrite();
  vec2_write[0] = 999;

  vec1_ptr = vec1.HostRead();
  vec2_ptr = vec2.HostRead();
  EXPECT_NE(vec1_ptr[0], vec2_ptr[0]);
}

TYPED_TEST(MArrayTest, MoveConstructor) {
  DVector<int> vec1(this->kMemType, 5);
  vec1 << 0, 10, 20, 30, 40;

  DVector<int> vec2 = std::move(vec1);
  EXPECT_EQ(vec2.GetSize(), 5);

  const int* vec2_ptr = vec2.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], i * 10);
  }
}

TYPED_TEST(MArrayTest, CopyAssignment) {
  DVector<int> vec1(this->kMemType, 5);
  vec1 << 0, 1, 2, 3, 4;

  DVector<int> vec2(this->kMemType, 5);
  vec2 = vec1;

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());

  const int* vec1_ptr = vec1.HostRead();
  const int* vec2_ptr = vec2.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], vec1_ptr[i]);
  }
}

TYPED_TEST(MArrayTest, MoveAssignment) {
  DVector<int> vec1(this->kMemType, 5);
  vec1 << 0, 1, 2, 3, 4;
  DVector<int> vec2(this->kMemType, 5);
  vec2 = std::move(vec1);

  EXPECT_EQ(vec2.GetSize(), 5);

  const int* vec2_ptr = vec2.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], i);
  }
}

TYPED_TEST(MArrayTest, ScalarAssignment) {
  DVector<int> vec(this->kMemType, 10);
  vec = 42;

  const int* vec_ptr = vec.HostRead();
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec_ptr[i], 42);
  }
}

// ============================================================================
// Element Access Tests
// ============================================================================

TYPED_TEST(MArrayTest, ElementAccess1D_LinearIndex) {
  DVector<int> vec(this->kMemType, 5);
  vec << 0, 2, 4, 6, 8;
  const int* vec_ptr = vec.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec_ptr[i], i * 2);
    EXPECT_EQ(vec[i], i * 2);  // Operator[] access
  }
}

TYPED_TEST(MArrayTest, ElementAccess1D_FunctionCall) {
  DVector<int> vec(this->kMemType, 5);
  int* vec_ptr = vec.HostWrite();
  for (int i = 0; i < 5; ++i) {
    vec_ptr[i] = i * 3;
  }

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec(i), i * 3);  // Operator() access
  }
}

TYPED_TEST(MArrayTest, ElementAccess2D) {
  DMatrix<int> mat(this->kMemType, 3, 4);

  // Initialize with column-major data
  int data[12];
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      data[j * 3 + i] = i * 10 + j;
    }
  }
  mat << 0, 10, 20, 1, 11, 21, 2, 12, 22, 3, 13, 23;

  const int* mat_ptr = mat.Read(mat.UseDevice());
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(mat_ptr[j * 3 + i], i * 10 + j);
      EXPECT_EQ(mat(i, j), i * 10 + j);  // Operator() access
    }
  }
}

TYPED_TEST(MArrayTest, ElementAccessMIndex) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  int* mat_ptr = mat.HostWrite();

  // Initialize using MIndex
  MIndex<DShape<2>> idx(3, 4);
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      idx.SetMulti(i, j);
      mat_ptr[idx.GetLinear()] = i + j * 10;
    }
  }

  // Access using MIndex
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      idx.SetMulti(i, j);
      EXPECT_EQ(mat(idx), i + j * 10);
    }
  }
}

// ============================================================================
// Shape and Resize Tests
// ============================================================================

TYPED_TEST(MArrayTest, SetShape_SameSize) {
  DMatrix<int> mat(this->kMemType, 3, 2);
  mat << 1, 2, 3, 4, 5, 6;

  // Reshape from (6) to (2, 3) - same total size
  mat.SetShape(DShape<2>(2, 3));

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 2);
  EXPECT_EQ(mat.GetExtent(1), 3);
  EXPECT_EQ(mat.GetSize(), 6);

  // Data should remain unchanged
  const int* vec_ptr = mat.HostRead();
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(vec_ptr[i], i + 1);
  }
}

TYPED_TEST(MArrayTest, SetShape_DifferentSize) {
  DVector<int> vec(this->kMemType, 4);
  vec << 1, 2, 3, 4;

  // Reshape to larger size
  vec.SetShape(DShape<1>(10));

  EXPECT_EQ(vec.GetSize(), 10);
}

// ============================================================================
// Initialization Methods Tests
// ============================================================================

TYPED_TEST(MArrayTest, SetZeros) {
  DVector<real_t> vec(this->kMemType, 10);
  vec.SetZeros();

  const real_t* vec_ptr = vec.HostRead();
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec_ptr[i], 0.0_r);
  }
}

TYPED_TEST(MArrayTest, SetOnes) {
  DVector<real_t> vec(this->kMemType, 10);
  vec.SetOnes();

  const real_t* vec_ptr = vec.HostRead();
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec_ptr[i], 1.0_r);
  }
}

TYPED_TEST(MArrayTest, SetConstants) {
  DVector<real_t> vec(this->kMemType, 10);
  vec.SetConstants(3.14_r);

  const real_t* vec_ptr = vec.HostRead();
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec_ptr[i], 3.14_r);
  }
}

TYPED_TEST(MArrayTest, SetIdentity2D) {
  DMatrix<real_t> mat(this->kMemType, 3, 3);
  mat.SetIdentity();

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      if (i == j) {
        EXPECT_EQ(mat(i, j), 1.0_r);
      } else {
        EXPECT_EQ(mat(i, j), 0.0_r);
      }
    }
  }
}

TYPED_TEST(MArrayTest, SetIdentity3D) {
  DTensor<real_t, 3> tensor(this->kMemType, 3, 3, 3);
  tensor.SetIdentity();

  // Check diagonal elements (i == j == k)
  EXPECT_EQ(tensor(0, 0, 0), 1.0_r);
  EXPECT_EQ(tensor(1, 1, 1), 1.0_r);
  EXPECT_EQ(tensor(2, 2, 2), 1.0_r);

  // Check non-diagonal elements
  EXPECT_EQ(tensor(0, 1, 0), 0.0_r);
  EXPECT_EQ(tensor(1, 0, 1), 0.0_r);
  EXPECT_EQ(tensor(0, 0, 1), 0.0_r);
}

TYPED_TEST(MArrayTest, CommaInitialization) {
  SMatrix<int, 2, 3> mat(this->kMemType);
  mat << 1, 2, 3, 4, 5, 6;

  // Column-major order: (0,0), (1,0), (0,1), (1,1), (0,2), (1,2)
  EXPECT_EQ(mat(0, 0), 1);
  EXPECT_EQ(mat(1, 0), 2);
  EXPECT_EQ(mat(0, 1), 3);
  EXPECT_EQ(mat(1, 1), 4);
  EXPECT_EQ(mat(0, 2), 5);
  EXPECT_EQ(mat(1, 2), 6);
}

// ============================================================================
// Copy Methods Tests
// ============================================================================

TYPED_TEST(MArrayTest, CopyToPointer) {
  DVector<int> vec(this->kMemType, 5);
  vec << 1, 2, 3, 4, 5;

  int dest[5] = {0};
  vec.CopyTo(dest);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(dest[i], i + 1);
  }
}

TYPED_TEST(MArrayTest, CopyFromPointer) {
  DVector<int> vec(this->kMemType, 5);
  int data[5] = {10, 20, 30, 40, 50};

  vec.CopyFrom(data);

  const int* vec_ptr = vec.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec_ptr[i], data[i]);
  }
}

// ============================================================================
// Swap and MakeRef Tests
// ============================================================================

TYPED_TEST(MArrayTest, Swap) {
  DVector<int> vec1(this->kMemType, 5);
  DVector<int> vec2(this->kMemType, 5);

  vec1 << 1, 2, 3, 4, 5;
  vec2 << 10, 20, 30, 40, 50;

  Swap(vec1, vec2);

  const int* vec1_ptr = vec1.HostRead();
  const int* vec2_ptr = vec2.HostRead();

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec1_ptr[i], 10 * (i + 1));
    EXPECT_EQ(vec2_ptr[i], i + 1);
  }
}

TYPED_TEST(MArrayTest, MakeRef) {
  DVector<int> vec1(this->kMemType, 5);
  vec1 << 1, 2, 3, 4, 5;

  DVector<int> vec2(this->kMemType, 5);
  vec1.MakeRef(vec2);

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());

  // Modify vec2 and verify vec1 is affected (reference)
  int* vec2_ptr = vec2.HostWrite();
  vec2_ptr[0] = 999;

  const int* vec1_ptr = vec1.HostRead();
  EXPECT_EQ(vec1_ptr[0], 999);
}

// ============================================================================
// Save and Load Tests
// ============================================================================

TYPED_TEST(MArrayTest, SaveAndLoad) {
  DVector<int> vec(this->kMemType, 5);
  int* vec_ptr = vec.HostWrite();
  for (int i = 0; i < 5; ++i) {
    vec_ptr[i] = i * 10;
  }

  // Save to stringstream
  std::stringstream ss;
  vec.Save(ss);

  // Load into new array
  DVector<int> vec2;
  vec2.Load(ss);

  EXPECT_EQ(vec2.GetSize(), 5);
  const int* vec2_ptr = vec2.HostRead();
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2_ptr[i], i * 10);
  }
}

TYPED_TEST(MArrayTest, SaveAndLoadMatrix) {
  DMatrix<int> mat(this->kMemType, 2, 3);
  int* mat_ptr = mat.HostWrite();
  for (int i = 0; i < 6; ++i) {
    mat_ptr[i] = i;
  }

  std::stringstream ss;
  mat.Save(ss);

  DMatrix<int> mat2;
  mat2.Load(ss);

  EXPECT_EQ(mat2.GetExtent(0), 2);
  EXPECT_EQ(mat2.GetExtent(1), 3);

  const int* mat2_ptr = mat2.HostRead();
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(mat2_ptr[i], i);
  }
}

// ============================================================================
// Memory Type Tests
// ============================================================================

TYPED_TEST(MArrayTest, GetMemoryType) {
  DVector<int> vec(this->kMemType, 10);

  // Verify memory type matches what was requested
  EXPECT_EQ(vec.GetMemory().GetMemoryType(), this->kMemType);
}

TYPED_TEST(MArrayTest, UseDevice) {
  DVector<int> vec(this->kMemType, 10);

  EXPECT_FALSE(vec.UseDevice());

  vec.UseDevice(true);
  EXPECT_TRUE(vec.UseDevice());

  vec.UseDevice(false);
  EXPECT_FALSE(vec.UseDevice());
}

// ============================================================================
// Iterator Tests
// ============================================================================

TYPED_TEST(MArrayTest, Iterator1D) {
  SVector<int, 5> vec(this->kMemType);
  int* data = vec.HostWrite();
  for (int i = 0; i < 5; ++i) {
    data[i] = i * 2;
  }
  vec << 0, 2, 4, 6, 8;
  MIterator<MShape<5>> it;
  int count = 0;
  for (; !it.IsExhausted(); ++it) {
    EXPECT_EQ(vec[it.GetLinear()], count * 2);
    count++;
  }
  EXPECT_EQ(count, 5);
}

TYPED_TEST(MArrayTest, Iterator2D) {
  SMatrix<int, 3, 4> mat(this->kMemType);
  int* data = mat.HostWrite();

  MIterator<MShape<3, 4>> it;
  int idx = 0;
  for (; !it.IsExhausted(); ++it) {
    data[it.GetLinear()] = idx++;
  }

  // Verify all elements were set
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(mat(i, j), j * 3 + i);
    }
  }
}

// ============================================================================
// Print Tests
// ============================================================================

TYPED_TEST(MArrayTest, Print1D) {
  SVector<int, 5> vec(this->kMemType);
  vec << 1, 2, 3, 4, 5;

  std::stringstream ss;
  vec.Print(ss);

  // Just verify it doesn't crash and produces some output
  EXPECT_GT(ss.str().length(), 0);
}

TYPED_TEST(MArrayTest, Print2D) {
  SMatrix<int, 2, 3> mat(this->kMemType);
  mat << 1, 2, 3, 4, 5, 6;

  std::stringstream ss;
  mat.Print(ss);

  EXPECT_GT(ss.str().length(), 0);
}

// ============================================================================
// ViewAs Tests - Cross-Rank Views
// ============================================================================

TYPED_TEST(MArrayTest, Vector1DTo2D) {
  DVector<int> vec(this->kMemType, 12);
  vec << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Create 2D view (3x4) of 1D vector - zero copy
  DMatrix<int> mat = vec.ViewAs<DShape<2>>(3, 4);

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
  EXPECT_EQ(mat.GetSize(), 12);

  // Verify data is shared (zero-copy)
  mat(1, 2) = 999;
  EXPECT_EQ(vec[1 + 2 * 3], 999);  // Column-major: mat(1,2) = vec[7]

  // Verify all elements
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      int linear_idx = i + j * 3;
      if (linear_idx != 7) {
        EXPECT_EQ(mat(i, j), linear_idx);
      }
    }
  }
}

TYPED_TEST(MArrayTest, Vector1DTo3D) {
  DVector<int> vec(this->kMemType, 24);
  for (int i = 0; i < 24; ++i) {
    vec[i] = i;
  }

  // Create 3D view (2x3x4) of 1D vector
  auto tensor = vec.ViewAs<DShape<3>>(2, 3, 4);

  EXPECT_EQ(tensor.GetRank(), 3);
  EXPECT_EQ(tensor.GetExtent(0), 2);
  EXPECT_EQ(tensor.GetExtent(1), 3);
  EXPECT_EQ(tensor.GetExtent(2), 4);
  EXPECT_EQ(tensor.GetSize(), 24);

  // Verify data is shared
  tensor(1, 1, 1) = 888;
  int expected_idx = 1 + 1 * 2 + 1 * 2 * 3;  // Column-major
  EXPECT_EQ(vec[expected_idx], 888);
}

TYPED_TEST(MArrayTest, Matrix2DTo1D) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  int* data = mat.HostWrite();
  for (int i = 0; i < 12; ++i) {
    data[i] = i * 10;
  }

  // Create 1D view of 2D matrix
  auto vec = mat.ViewAs<DShape<1>>(12);

  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 12);

  // Verify data is shared
  vec[5] = 777;
  EXPECT_EQ(mat.HostRead()[5], 777);

  // Verify all elements
  for (int i = 0; i < 12; ++i) {
    if (i != 5) {
      EXPECT_EQ(vec[i], i * 10);
    }
  }
}

TYPED_TEST(MArrayTest, Matrix2DTo3D) {
  DMatrix<real_t> mat(this->kMemType, 6, 2);
  for (int i = 0; i < 12; ++i) {
    mat.HostWrite()[i] = static_cast<real_t>(i);
  }

  // Reshape 2D (6x2) to 3D (2x2x3)
  auto tensor = mat.ViewAs<DShape<3>>(2, 2, 3);

  EXPECT_EQ(tensor.GetRank(), 3);
  EXPECT_EQ(tensor.GetSize(), 12);

  // Verify data sharing
  tensor(0, 1, 2) = 12.34_r;
  int idx = 0 + 1 * 2 + 2 * 2 * 2;  // Column-major
  EXPECT_EQ(mat.HostRead()[idx], 12.34_r);
}

TYPED_TEST(MArrayTest, ViewAsWithShapeObject) {
  DVector<int> vec(this->kMemType, 20);
  for (int i = 0; i < 20; ++i) {
    vec[i] = i;
  }

  // Use shape object instead of variadic extents
  DShape<2> mat_shape(4, 5);
  auto mat = vec.ViewAs(mat_shape);

  EXPECT_EQ(mat.GetExtent(0), 4);
  EXPECT_EQ(mat.GetExtent(1), 5);

  // Verify shared data
  mat(2, 3) = 999;
  EXPECT_EQ(vec[2 + 3 * 4], 999);
}

TYPED_TEST(MArrayTest, StaticToStatic) {
  SVector<int, 12> vec(this->kMemType);
  vec << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // View static 1D as static 2D
  auto mat = vec.ViewAs<MShape<3, 4>>(3, 4);

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 12);

  // Verify shared data
  mat(2, 1) = 555;
  EXPECT_EQ(vec[2 + 1 * 3], 555);
}

TYPED_TEST(MArrayTest, MultipleViews) {
  DVector<int> vec(this->kMemType, 12);
  for (int i = 0; i < 12; ++i) {
    vec[i] = i;
  }

  // Create multiple views - all share same data
  auto mat = vec.ViewAs<DShape<2>>(3, 4);
  auto tensor = vec.ViewAs<DShape<3>>(2, 2, 3);

  // Modify through matrix view
  mat(1, 1) = 111;

  // Should be visible in vector and tensor
  int idx1 = 1 + 1 * 3;  // mat(1,1) in column-major
  EXPECT_EQ(vec[idx1], 111);

  // Find same element in tensor view
  // We need to find which tensor indices map to linear index 4
  // For shape (2,2,3): linear = i + j*2 + k*2*2
  // So idx1=4 means: 4 = i + j*2 + k*4
  // One solution: i=0, j=0, k=1
  EXPECT_EQ(tensor(0, 0, 1), 111);
}

TYPED_TEST(MArrayTest, ConstView) {
  DVector<int> vec(this->kMemType, 6);
  vec << 0, 1, 2, 3, 4, 5;

  const auto& const_vec = vec;

  // Create const view
  auto mat = const_vec.ViewAs<DShape<2>>(2, 3);

  EXPECT_EQ(mat(0, 1), 2);  // Column-major: (0,1) -> index 2
  EXPECT_EQ(mat(1, 2), 5);  // Column-major: (1,2) -> index 5
}

// ============================================================================
// Transpose and Permute Tests
// ============================================================================

TYPED_TEST(MArrayTest, TransposeBasic) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  // Fill in column-major order
  mat << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Transpose: 3x4 -> 4x3
  auto mat_T = mat.Transpose();

  EXPECT_EQ(mat_T.GetRank(), 2);
  EXPECT_EQ(mat_T.GetExtent(0), 4);
  EXPECT_EQ(mat_T.GetExtent(1), 3);
  EXPECT_EQ(mat_T.GetSize(), 12);

  // Verify transposition: mat_T(i, j) == mat(j, i)
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(mat_T(i, j), mat(j, i))
          << "Mismatch at mat_T(" << i << ", " << j << ")";
    }
  }
}

TYPED_TEST(MArrayTest, TransposeZeroCopy) {
  DMatrix<int> mat(this->kMemType, 2, 3);
  mat << 1, 2, 3, 4, 5, 6;

  auto mat_T = mat.Transpose();

  // Verify zero-copy: modifying transpose affects original
  mat_T(1, 0) = 999;  // mat_T(1, 0) corresponds to mat(0, 1)

  EXPECT_EQ(mat(0, 1), 999);
  EXPECT_EQ(mat_T(1, 0), 999);
}

TYPED_TEST(MArrayTest, TransposeSquareMatrix) {
  DMatrix<int> mat(this->kMemType, 3, 3);
  mat << 1, 2, 3, 4, 5, 6, 7, 8, 9;

  auto mat_T = mat.Transpose();

  // Verify diagonal unchanged
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(mat_T(i, i), mat(i, i));
  }

  // Verify off-diagonal swapped
  EXPECT_EQ(mat_T(0, 1), mat(1, 0));
  EXPECT_EQ(mat_T(0, 2), mat(2, 0));
  EXPECT_EQ(mat_T(1, 2), mat(2, 1));
}

TYPED_TEST(MArrayTest, TransposeIdentity) {
  DMatrix<real_t> mat(this->kMemType, 3, 3);
  mat.SetIdentity();

  auto mat_T = mat.Transpose();

  // Identity matrix should be unchanged after transpose
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(mat_T(i, j), mat(i, j));
      if (i == j) {
        EXPECT_EQ(mat_T(i, j), 1.0_r);
      } else {
        EXPECT_EQ(mat_T(i, j), 0.0_r);
      }
    }
  }
}

TYPED_TEST(MArrayTest, TransposeStatic) {
  SMatrix<int, 2, 3> mat(this->kMemType);
  mat << 10, 20, 30, 40, 50, 60;

  SMatrixView<int, 3, 2> mat_T = mat.Transpose();

  EXPECT_EQ(mat_T.GetExtent(0), 3);
  EXPECT_EQ(mat_T.GetExtent(1), 2);

  // Verify transposition: mat_T(i,j) == mat(j,i)
  // Original mat (2x3): [[10,30,50], [20,40,60]]
  // Transposed (3x2):   [[10,20], [30,40], [50,60]]
  EXPECT_EQ(mat_T(0, 0), 10);  // mat_T(0,0) = mat(0,0)
  EXPECT_EQ(mat_T(0, 1), 20);  // mat_T(0,1) = mat(1,0)
  EXPECT_EQ(mat_T(1, 0), 30);  // mat_T(1,0) = mat(0,1)
  EXPECT_EQ(mat_T(1, 1), 40);  // mat_T(1,1) = mat(1,1)
  EXPECT_EQ(mat_T(2, 0), 50);  // mat_T(2,0) = mat(0,2)
  EXPECT_EQ(mat_T(2, 1), 60);  // mat_T(2,1) = mat(1,2)
}

TYPED_TEST(MArrayTest, Permute2D) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  mat << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Permutation (0, 1) -> (1, 0) is equivalent to transpose
  DMatrixView<int> mat_perm = mat.Permute<1, 0>();

  EXPECT_EQ(mat_perm.GetExtent(0), 4);
  EXPECT_EQ(mat_perm.GetExtent(1), 3);

  // Verify same as transpose
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(mat_perm(i, j), mat(j, i));
    }
  }
}

TYPED_TEST(MArrayTest, Permute3D_Swap01) {
  DTensor<int, 3> tensor(this->kMemType, 2, 3, 4);

  // Initialize with recognizable pattern
  int* data = tensor.HostWrite();
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        int idx = i + j * 2 + k * 2 * 3;
        data[idx] = i * 100 + j * 10 + k;
      }
    }
  }

  // Permutation: (0, 1, 2) -> (1, 0, 2) - swap first two dimensions
  DTensorView<int, 3> tensor_perm = tensor.Permute<1, 0, 2>();

  EXPECT_EQ(tensor_perm.GetExtent(0), 3);
  EXPECT_EQ(tensor_perm.GetExtent(1), 2);
  EXPECT_EQ(tensor_perm.GetExtent(2), 4);

  // Verify permutation: tensor_perm(j, i, k) == tensor(i, j, k)
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(tensor_perm(j, i, k), tensor(i, j, k));
      }
    }
  }
}

TYPED_TEST(MArrayTest, Permute3D_CyclicRotation) {
  DTensor<int, 3> tensor(this->kMemType, 2, 3, 4);

  int* data = tensor.HostWrite();
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        int idx = i + j * 2 + k * 2 * 3;
        data[idx] = idx;
      }
    }
  }

  // Cyclic rotation: (0, 1, 2) -> (2, 0, 1)
  DTensorView<int, 3> tensor_perm = tensor.Permute<2, 0, 1>();

  EXPECT_EQ(tensor_perm.GetExtent(0), 4);  // Was dim 2
  EXPECT_EQ(tensor_perm.GetExtent(1), 2);  // Was dim 0
  EXPECT_EQ(tensor_perm.GetExtent(2), 3);  // Was dim 1

  // Verify: tensor_perm(k, i, j) == tensor(i, j, k)
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(tensor_perm(k, i, j), tensor(i, j, k));
      }
    }
  }
}

TYPED_TEST(MArrayTest, Permute3D_Reverse) {
  DTensor<int, 3> tensor(this->kMemType, 2, 3, 4);

  int* data = tensor.HostWrite();
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        int idx = i + j * 2 + k * 2 * 3;
        data[idx] = i * 100 + j * 10 + k;
      }
    }
  }

  // Reverse dimensions: (0, 1, 2) -> (2, 1, 0)
  DTensorView<int, 3> tensor_perm = tensor.Permute<2, 1, 0>();

  EXPECT_EQ(tensor_perm.GetExtent(0), 4);
  EXPECT_EQ(tensor_perm.GetExtent(1), 3);
  EXPECT_EQ(tensor_perm.GetExtent(2), 2);

  // Verify: tensor_perm(k, j, i) == tensor(i, j, k)
  for (int k = 0; k < 4; ++k) {
    for (int j = 0; j < 3; ++j) {
      for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(tensor_perm(k, j, i), tensor(i, j, k));
      }
    }
  }
}

TYPED_TEST(MArrayTest, PermuteZeroCopy) {
  DTensor<int, 3> tensor(this->kMemType, 2, 3, 4);
  tensor = 0;
  tensor(1, 2, 3) = 42;

  DTensorView<int, 3> tensor_perm = tensor.Permute<2, 0, 1>();

  // Verify zero-copy: tensor(1, 2, 3) = tensor_perm(3, 1, 2)
  EXPECT_EQ(tensor_perm(3, 1, 2), 42);

  // Modify through permuted view
  tensor_perm(0, 0, 0) = 999;

  // Should affect original: tensor(0, 0, 0) = tensor_perm(0, 0, 0)
  EXPECT_EQ(tensor(0, 0, 0), 999);
}

TYPED_TEST(MArrayTest, PermuteIdentityPermutation) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  mat << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Identity permutation: (0, 1) -> (0, 1)
  DMatrixView<int> mat_perm = mat.Permute<0, 1>();
  EXPECT_EQ(mat_perm.GetExtent(0), 3);
  EXPECT_EQ(mat_perm.GetExtent(1), 4);

  // Should be identical to original
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(mat_perm(i, j), mat(i, j));
    }
  }
}

// ============================================================================
// MArray Slice Tests
// ============================================================================

TYPED_TEST(MArrayTest, SliceMatrixColumn) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  mat << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Extract column 2 (third column in column-major layout)
  auto col = mat.Slice(1, 2);

  EXPECT_EQ(col.GetRank(), 1);
  EXPECT_EQ(col.GetSize(), 3);

  const int* col_data = col.HostRead();
  EXPECT_EQ(col(0), 6);
  EXPECT_EQ(col(1), 7);
  EXPECT_EQ(col(2), 8);
}

TYPED_TEST(MArrayTest, SliceMatrixRow) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  mat << 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11;

  // Extract row 1 (second row)
  auto row = mat.Slice(0, 1);

  EXPECT_EQ(row.GetRank(), 1);
  EXPECT_EQ(row.GetSize(), 4);

  // For row slices (strided in column-major), use indexed access
  // instead of raw pointer access to account for strides
  EXPECT_EQ(row(0), 1);
  EXPECT_EQ(row(1), 4);
  EXPECT_EQ(row(2), 7);
  EXPECT_EQ(row(3), 10);
}

TYPED_TEST(MArrayTest, SliceZeroCopy) {
  DMatrix<int> mat(this->kMemType, 3, 4);
  mat = 0;
  mat(2, 3) = 42;

  // Extract column 3
  auto col = mat.Slice(1, 3);

  // Verify zero-copy: col[2] should be mat(2, 3)
  const int* col_data = col.HostRead();
  EXPECT_EQ(col_data[2], 42);

  // Modify through slice
  int* col_write = col.HostWrite();
  col_write[0] = 999;

  // Should affect original matrix
  const int* mat_data = mat.HostRead();
  EXPECT_EQ(mat(0, 3), 999);
}

TYPED_TEST(MArrayTest, Slice3DTensor) {
  DTensor<int, 3> tensor(this->kMemType, 2, 3, 4);
  // Initialize tensor with unique values
  int* data = tensor.HostWrite();
  for (int i = 0; i < 24; ++i) {
    data[i] = i;
  }

  // Slice along dimension 2 (third dimension), index 1
  auto slice = tensor.Slice(2, 1);

  EXPECT_EQ(slice.GetRank(), 2);
  EXPECT_EQ(slice.GetExtent(0), 2);
  EXPECT_EQ(slice.GetExtent(1), 3);

  // Verify values: slice(i, j) should be tensor(i, j, 1)
  const int* slice_data = slice.HostRead();
  for (int j = 0; j < 3; ++j) {
    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(slice(i, j), tensor(i, j, 1));
    }
  }
}

// ============================================================================
// MArray Broadcasting Tests
// ============================================================================

TYPED_TEST(MArrayTest, BroadcastAddSameSize) {
  DVector<int> a(this->kMemType, 5);
  DVector<int> b(this->kMemType, 5);
  a << 1, 2, 3, 4, 5;
  b << 10, 20, 30, 40, 50;

  a += b;

  const int* result = a.HostRead();
  EXPECT_EQ(result[0], 11);
  EXPECT_EQ(result[1], 22);
  EXPECT_EQ(result[2], 33);
  EXPECT_EQ(result[3], 44);
  EXPECT_EQ(result[4], 55);
}

// Note: Broadcasting between different template types (e.g., DVector to DMatrix)
// is not currently supported because compound operators require exact type match.
// The BroadcastBinaryOp method supports broadcasting logic internally, but the
// operator+= signature is: MArray<T,Shape,Layout>& operator+=(const MArray<T,Shape,Layout>&)

// ============================================================================
// MArray Norm Tests
// ============================================================================

TYPED_TEST(MArrayTest, NormL0) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -2.0, 3.0, -4.0, 5.0;

  // L0 "norm": total number of elements
  double l0 = x.Norm(0);
  EXPECT_DOUBLE_EQ(l0, 5.0);
}

TYPED_TEST(MArrayTest, NormL1) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -2.0, 3.0, -4.0, 5.0;

  // Test member function
  double l1 = x.Norm(1);
  EXPECT_DOUBLE_EQ(l1, 15.0);
}

TYPED_TEST(MArrayTest, NormL2) {
  DVector<double> x(this->kMemType, 3);
  x << 3.0, 4.0, 0.0;

  // Test member function with explicit p=2
  double l2 = x.Norm(2);
  EXPECT_DOUBLE_EQ(l2, 5.0);

  // Test member function with default parameter
  double l2_default = x.Norm();
  EXPECT_DOUBLE_EQ(l2_default, 5.0);
}

TYPED_TEST(MArrayTest, NormLinf) {
  DVector<double> x(this->kMemType, 5);
  x << 1.0, -7.0, 3.0, -4.0, 5.0;

  // L-infinity norm: maximum absolute value
  double linf = x.Norm(-1);
  EXPECT_DOUBLE_EQ(linf, 7.0);
}

TYPED_TEST(MArrayTest, NormLp) {
  DVector<double> x(this->kMemType, 3);
  x << 1.0, 2.0, 2.0;

  // L3 norm: (|x1|^3 + |x2|^3 + |x3|^3)^(1/3)
  double l3 = x.Norm(3);
  EXPECT_NEAR(l3, std::pow(1.0 + 8.0 + 8.0, 1.0 / 3.0), 1e-10);
}

TYPED_TEST(MArrayTest, NormMatrix) {
  DMatrix<double> mat(this->kMemType, 2, 3);
  mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

  // L2 norm of all elements (Frobenius norm)
  double l2 = mat.Norm(2);
  double expected = std::sqrt(1.0 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0);
  EXPECT_NEAR(l2, expected, 1e-10);

  // L1 norm of all elements
  double l1 = mat.Norm(1);
  EXPECT_DOUBLE_EQ(l1, 21.0);
}

TYPED_TEST(MArrayTest, NormLayoutAware) {
  // Test that Norm works correctly with sliced views
  DMatrix<double> mat(this->kMemType, 3, 2);
  // Column-major initialization: (0,0)=1, (1,0)=2, (2,0)=3, (0,1)=4, (1,1)=5, (2,1)=6
  mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

  // Full matrix norm as reference
  double full_norm = mat.Norm(2);
  double expected_full = std::sqrt(1.0 + 4.0 + 9.0 + 16.0 + 25.0 + 36.0);
  EXPECT_NEAR(full_norm, expected_full, 1e-10);

  // Test column slice (contiguous in column-major layout)
  auto col0 = mat.Slice(1, 0);
  double col0_norm = col0.Norm(2);
  // Column 0 contains: mat(0, 0)=1, mat(1, 0)=2, mat(2, 0)=3
  double expected_col0 = std::sqrt(1.0 + 4.0 + 9.0);
  EXPECT_NEAR(col0_norm, expected_col0, 1e-10);
}

TYPED_TEST(MArrayTest, NormLayoutRowAware) {
  // Test that Norm works correctly with sliced views
  DMatrix<double> mat(this->kMemType, 3, 2);
  // Column-major initialization: (0,0)=1, (1,0)=2, (2,0)=3, (0,1)=4, (1,1)=5, (2,1)=6
  mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

  // Test column slice (contiguous in column-major layout)
  auto col0 = mat.Slice(0, 0);
  double col0_norm = col0.Norm(2);
  // Column 0 contains: mat(0, 0)=1, mat(0, 1)=4
  double expected_col0 = std::sqrt(1.0 + 16.0);
  EXPECT_NEAR(col0_norm, expected_col0, 1e-10);
}

}  // namespace mdecpp
