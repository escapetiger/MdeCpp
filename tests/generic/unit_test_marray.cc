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

namespace mdecpp {

// ============================================================================
// MShape tests
// ============================================================================

// Test MShape with static extents
TEST(MShapeTest, StaticExtents) {
  MShape<3, 4> shape;

  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 0);
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

// Test MShape with dynamic extents
TEST(MShapeTest, DynamicExtents) {
  MShape<kDynamicExtent, kDynamicExtent> shape(3, 4);

  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 2);
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

// Test MShape with mixed extents
TEST(MShapeTest, MixedExtents) {
  MShape<3, kDynamicExtent> shape(4);

  EXPECT_EQ(shape.GetRank(), 2);
  EXPECT_EQ(shape.GetDynamicRank(), 1);
  EXPECT_EQ(shape.GetExtent(0), 3);
  EXPECT_EQ(shape.GetExtent(1), 4);
  EXPECT_EQ(shape.GetSize(), 12);
}

// ============================================================================
// MSpan tests with LayoutLeft (column-major)
// ============================================================================

// Test MSpan with LayoutLeft
TEST(MSpanTest, LayoutLeft) {
  MShape<3, 4> shape;
  MSpan<MShape<3, 4>, LayoutLeft> span(shape);

  EXPECT_EQ(span.GetRank(), 2);
  EXPECT_EQ(span.GetExtent(0), 3);
  EXPECT_EQ(span.GetExtent(1), 4);
  EXPECT_EQ(span.GetSize(), 12);

  // Column-major: stride[0] = 1, stride[1] = 3
  EXPECT_EQ(span.GetStride(0), 1);
  EXPECT_EQ(span.GetStride(1), 3);

  // Offset calculation for (1, 2) should be 1 + 2*3 = 7
  EXPECT_EQ(span.GetOffset(1, 2), 7);
}

// ============================================================================
// MSpan tests with LayoutRight (row-major)
// ============================================================================

// Test MSpan with LayoutRight
TEST(MSpanTest, LayoutRight) {
  MShape<3, 4> shape;
  MSpan<MShape<3, 4>, LayoutRight> span(shape);

  EXPECT_EQ(span.GetRank(), 2);
  EXPECT_EQ(span.GetExtent(0), 3);
  EXPECT_EQ(span.GetExtent(1), 4);
  EXPECT_EQ(span.GetSize(), 12);

  // Row-major: stride[0] = 4, stride[1] = 1
  EXPECT_EQ(span.GetStride(0), 4);
  EXPECT_EQ(span.GetStride(1), 1);

  // Offset calculation for (1, 2) should be 1*4 + 2 = 6
  EXPECT_EQ(span.GetOffset(1, 2), 6);
}

// ============================================================================
// MArray construction tests
// ============================================================================

// Test default constructor
TEST(MArrayTest, DefaultConstructor) {
  VectorNi arr;
  EXPECT_EQ(arr.GetSize(), 0);
}

// Test size constructor for vector
TEST(MArrayTest, VectorConstructor) {
  VectorNi vec(10);

  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 10);
  EXPECT_EQ(vec.GetExtent(0), 10);
}

// Test size constructor for matrix
TEST(MArrayTest, MatrixConstructor) {
  MatrixNi mat(3, 4);

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 12);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

// Test copy constructor
TEST(MArrayTest, CopyConstructor) {
  VectorNi vec1(5);
  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 10;
  }

  VectorNi vec2(vec1);

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());
  for (int i = 0; i < vec1.GetSize(); ++i) {
    EXPECT_EQ(vec2[i], vec1[i]);
  }

  // Modify vec2 and verify vec1 is not affected
  vec2[0] = 999;
  EXPECT_NE(vec1[0], vec2[0]);
}

// Test move constructor
TEST(MArrayTest, MoveConstructor) {
  VectorNi vec1(5);
  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 10;
  }

  VectorNi vec2(std::move(vec1));

  EXPECT_EQ(vec2.GetSize(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2[i], i * 10);
  }
}

// ============================================================================
// Element access tests
// ============================================================================

// Test operator[] for 1D array
TEST(MArrayTest, ElementAccess1D) {
  VectorNi vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 2;
  }

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], i * 2);
  }
}

// Test operator() for 2D array
TEST(MArrayTest, ElementAccess2D) {
  MatrixNi mat(3, 4);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      mat(i, j) = i * 10 + j;
    }
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 4; ++j) {
      EXPECT_EQ(mat(i, j), i * 10 + j);
    }
  }
}

// Test const operator()
TEST(MArrayTest, ConstElementAccess) {
  MatrixNi mat(2, 3);
  mat(0, 0) = 1;
  mat(0, 1) = 2;
  mat(1, 2) = 6;

  const MatrixNi& const_mat = mat;

  EXPECT_EQ(const_mat(0, 0), 1);
  EXPECT_EQ(const_mat(0, 1), 2);
  EXPECT_EQ(const_mat(1, 2), 6);
}

// ============================================================================
// Assignment tests
// ============================================================================

// Test copy assignment
TEST(MArrayTest, CopyAssignment) {
  VectorNi vec1(5);
  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
  }

  VectorNi vec2;
  vec2 = vec1;

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());
  for (int i = 0; i < vec1.GetSize(); ++i) {
    EXPECT_EQ(vec2[i], vec1[i]);
  }
}

// Test move assignment
TEST(MArrayTest, MoveAssignment) {
  VectorNi vec1(5);
  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
  }

  VectorNi vec2;
  vec2 = std::move(vec1);

  EXPECT_EQ(vec2.GetSize(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2[i], i);
  }
}

// Test scalar assignment
TEST(MArrayTest, ScalarAssignment) {
  VectorNi vec(10);
  vec = 42;

  for (int i = 0; i < vec.GetSize(); ++i) {
    EXPECT_EQ(vec[i], 42);
  }
}

// ============================================================================
// Shape manipulation tests
// ============================================================================

// Test SetShape
TEST(MArrayTest, SetShape) {
  VectorNi vec;
  vec.SetShape(10);

  EXPECT_EQ(vec.GetSize(), 10);
  EXPECT_EQ(vec.GetExtent(0), 10);
}

// Test SetShape for matrix
TEST(MArrayTest, SetShapeMatrix) {
  MatrixNi mat;
  mat.SetShape(3, 4);

  EXPECT_EQ(mat.GetSize(), 12);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

// Test Reserve
TEST(MArrayTest, Reserve) {
  VectorNi vec;
  vec.Reserve(MShape<kDynamicExtent>(100));

  EXPECT_EQ(vec.GetSize(), 0);
  // After reserve, capacity should be >= 100
}

// ============================================================================
// Copy operations tests
// ============================================================================

// Test CopyFrom
TEST(MArrayTest, CopyFrom) {
  VectorNi src(5);
  for (int i = 0; i < 5; ++i) {
    src[i] = i * 10;
  }

  VectorNi dst(5);
  dst.CopyFrom(src);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(dst[i], src[i]);
  }
}

// Test CopyTo
TEST(MArrayTest, CopyTo) {
  VectorNi src(5);
  for (int i = 0; i < 5; ++i) {
    src[i] = i * 10;
  }

  VectorNi dst;
  src.CopyTo(dst);

  EXPECT_EQ(dst.GetSize(), src.GetSize());
  for (int i = 0; i < src.GetSize(); ++i) {
    EXPECT_EQ(dst[i], src[i]);
  }
}

// Test CopyFromHost
TEST(MArrayTest, CopyFromHost) {
  int host_data[] = {1, 2, 3, 4, 5};
  VectorNi vec(5);

  vec.CopyFromHost(host_data);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], host_data[i]);
  }
}

// Test CopyToHost
TEST(MArrayTest, CopyToHost) {
  VectorNi vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 2;
  }

  int host_data[5];
  vec.CopyToHost(host_data);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(host_data[i], i * 2);
  }
}

// ============================================================================
// Reference and ownership tests
// ============================================================================

// Test MakeRef
TEST(MArrayTest, MakeRef) {
  VectorNi master(10);
  for (int i = 0; i < 10; ++i) {
    master[i] = i;
  }

  VectorNi ref;
  ref.MakeRef(master);

  EXPECT_EQ(ref.GetSize(), master.GetSize());
  EXPECT_EQ(ref.GetData(), master.GetData());

  // Modify through ref and verify master sees the change
  ref[0] = 999;
  EXPECT_EQ(master[0], 999);
}

// Test MakeRef with external data
TEST(MArrayTest, MakeRefExternalData) {
  int external_data[] = {1, 2, 3, 4, 5};
  VectorNi vec;

  vec.MakeRef(external_data, MShape<kDynamicExtent>(5), false);

  EXPECT_EQ(vec.GetSize(), 5);
  EXPECT_EQ(vec.GetData(), external_data);

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], external_data[i]);
  }
}

// ============================================================================
// Comparison operators tests
// ============================================================================

// Test operator==
TEST(MArrayTest, EqualityOperator) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
    vec2[i] = i;
  }

  EXPECT_TRUE(vec1 == vec2);

  vec2[0] = 999;
  EXPECT_FALSE(vec1 == vec2);
}

// Test operator!=
TEST(MArrayTest, InequalityOperator) {
  VectorNi vec1(3);
  VectorNi vec2(3);

  vec1[0] = 1;
  vec1[1] = 2;
  vec1[2] = 3;
  vec2[0] = 1;
  vec2[1] = 2;
  vec2[2] = 4;

  EXPECT_TRUE(vec1 != vec2);

  vec2[2] = 3;
  EXPECT_FALSE(vec1 != vec2);
}

// ============================================================================
// Iterator tests
// ============================================================================

// Test begin/end iterators
TEST(MArrayTest, Iterators) {
  VectorNi vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 2;
  }

  int sum = 0;
  for (int val : vec) {
    sum += val;
  }

  EXPECT_EQ(sum, 20);  // 0 + 2 + 4 + 6 + 8 = 20
}

// ============================================================================
// Print and serialization tests
// ============================================================================

// Test Print for 1D array
TEST(MArrayTest, Print1D) {
  VectorNi vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  std::ostringstream oss;
  vec.Print(oss);

  std::string output = oss.str();
  EXPECT_NE(output.find('['), std::string::npos);
  EXPECT_NE(output.find(']'), std::string::npos);
}

// Test Print for 2D array
TEST(MArrayTest, Print2D) {
  MatrixNi mat(2, 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      mat(i, j) = i * 3 + j;
    }
  }

  std::ostringstream oss;
  mat.Print(oss);

  std::string output = oss.str();
  EXPECT_NE(output.find('['), std::string::npos);
  EXPECT_NE(output.find(']'), std::string::npos);
}

// Test Save and Load
TEST(MArrayTest, SaveLoad) {
  VectorNi vec1(5);
  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 10;
  }

  // Save to stringstream
  std::stringstream ss;
  vec1.Save(ss);

  // Load from stringstream
  VectorNi vec2;
  vec2.Load(ss);

  EXPECT_EQ(vec2.GetSize(), vec1.GetSize());
  for (int i = 0; i < vec1.GetSize(); ++i) {
    EXPECT_EQ(vec2[i], vec1[i]);
  }
}

// ============================================================================
// Different type tests
// ============================================================================

// Test with double
TEST(MArrayTest, DoubleType) {
  VectorNd vec(5);
  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 1.5;
  }

  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(vec[i], i * 1.5);
  }
}

// Test with float
TEST(MArrayTest, FloatType) {
  VectorNf vec(3);
  vec[0] = 3.14f;
  vec[1] = 2.71f;
  vec[2] = 1.41f;

  EXPECT_FLOAT_EQ(vec[0], 3.14f);
  EXPECT_FLOAT_EQ(vec[1], 2.71f);
  EXPECT_FLOAT_EQ(vec[2], 1.41f);
}

// ============================================================================
// Static size array tests
// ============================================================================

// Test static size vector
TEST(MArrayTest, StaticSizeVector) {
  Vector3i vec;

  EXPECT_EQ(vec.GetRank(), 1);
  EXPECT_EQ(vec.GetSize(), 3);
  EXPECT_EQ(vec.GetExtent(0), 3);

  vec[0] = 1;
  vec[1] = 2;
  vec[2] = 3;

  EXPECT_EQ(vec[0], 1);
  EXPECT_EQ(vec[1], 2);
  EXPECT_EQ(vec[2], 3);
}

// Test static size matrix
TEST(MArrayTest, StaticSizeMatrix) {
  Matrix3i mat;

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetSize(), 9);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 3);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      mat(i, j) = i * 3 + j;
    }
  }

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(mat(i, j), i * 3 + j);
    }
  }
}

// ============================================================================
// Edge cases tests
// ============================================================================

// Test empty array
TEST(MArrayTest, EmptyArray) {
  VectorNi vec;

  EXPECT_EQ(vec.GetSize(), 0);
  EXPECT_TRUE(vec.IsEmpty());
}

// Test DeleteAll
TEST(MArrayTest, DeleteAll) {
  VectorNi vec(10);
  vec.DeleteAll();

  EXPECT_EQ(vec.GetSize(), 0);
  EXPECT_TRUE(vec.IsEmpty());
}

// Test large array
TEST(MArrayTest, LargeArray) {
  const int size = 10000;
  VectorNi vec(size);

  for (int i = 0; i < size; ++i) {
    vec[i] = i;
  }

  for (int i = 0; i < size; ++i) {
    EXPECT_EQ(vec[i], i);
  }
}

// Test large matrix
TEST(MArrayTest, LargeMatrix) {
  const int rows = 100;
  const int cols = 100;
  MatrixNi mat(rows, cols);

  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      mat(i, j) = i * cols + j;
    }
  }

  for (int i = 0; i < rows; ++i) {
    for (int j = 0; j < cols; ++j) {
      EXPECT_EQ(mat(i, j), i * cols + j);
    }
  }
}

// ============================================================================
// Swap function tests
// ============================================================================

// Test Swap function
TEST(MArrayTest, SwapFunction) {
  VectorNi vec1(5);
  VectorNi vec2(10);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
  }
  for (int i = 0; i < 10; ++i) {
    vec2[i] = i * 10;
  }

  Swap(vec1, vec2);

  EXPECT_EQ(vec1.GetSize(), 10);
  EXPECT_EQ(vec2.GetSize(), 5);

  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(vec1[i], i * 10);
  }
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec2[i], i);
  }
}

// ============================================================================
// Arithmetic operator tests
// ============================================================================

// Test operator+= with MArray
TEST(MArrayTest, OperatorPlusEqualsArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
    vec2[i] = i * 2;
  }

  vec1 += vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec1[i], i + i * 2);
  }
}

// Test operator+= with scalar
TEST(MArrayTest, OperatorPlusEqualsScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  vec += 10;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], i + 10);
  }
}

// Test operator-= with MArray
TEST(MArrayTest, OperatorMinusEqualsArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 3;
    vec2[i] = i;
  }

  vec1 -= vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec1[i], i * 3 - i);
  }
}

// Test operator-= with scalar
TEST(MArrayTest, OperatorMinusEqualsScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 10;
  }

  vec -= 5;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], i * 10 - 5);
  }
}

// Test operator*= with MArray
TEST(MArrayTest, OperatorTimesEqualsArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i + 1;
    vec2[i] = 2;
  }

  vec1 *= vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec1[i], (i + 1) * 2);
  }
}

// Test operator*= with scalar
TEST(MArrayTest, OperatorTimesEqualsScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  vec *= 3;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], (i + 1) * 3);
  }
}

// Test operator/= with MArray
TEST(MArrayTest, OperatorDivideEqualsArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = (i + 1) * 10;
    vec2[i] = 2;
  }

  vec1 /= vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec1[i], (i + 1) * 10 / 2);
  }
}

// Test operator/= with scalar
TEST(MArrayTest, OperatorDivideEqualsScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = (i + 1) * 10;
  }

  vec /= 2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(vec[i], (i + 1) * 10 / 2);
  }
}

// Test binary operator+ with MArray
TEST(MArrayTest, OperatorPlusArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i;
    vec2[i] = i * 2;
  }

  VectorNi result = vec1 + vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i + i * 2);
  }
}

// Test binary operator+ with scalar (array + scalar)
TEST(MArrayTest, OperatorPlusScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = vec + 10;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i + 10);
  }
}

// Test binary operator+ with scalar (scalar + array)
TEST(MArrayTest, OperatorScalarPlusArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = 10 + vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 10 + i);
  }
}

// Test binary operator- with MArray
TEST(MArrayTest, OperatorMinusArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i * 3;
    vec2[i] = i;
  }

  VectorNi result = vec1 - vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i * 3 - i);
  }
}

// Test binary operator- with scalar (array - scalar)
TEST(MArrayTest, OperatorMinusScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i * 10;
  }

  VectorNi result = vec - 5;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], i * 10 - 5);
  }
}

// Test binary operator- with scalar (scalar - array)
TEST(MArrayTest, OperatorScalarMinusArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i;
  }

  VectorNi result = 20 - vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 20 - i);
  }
}

// Test binary operator* with MArray
TEST(MArrayTest, OperatorTimesArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = i + 1;
    vec2[i] = 2;
  }

  VectorNi result = vec1 * vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 2);
  }
}

// Test binary operator* with scalar (array * scalar)
TEST(MArrayTest, OperatorTimesScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = vec * 3;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 3);
  }
}

// Test binary operator* with scalar (scalar * array)
TEST(MArrayTest, OperatorScalarTimesArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = 3 * vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 3 * (i + 1));
  }
}

// Test binary operator/ with MArray
TEST(MArrayTest, OperatorDivideArray) {
  VectorNi vec1(5);
  VectorNi vec2(5);

  for (int i = 0; i < 5; ++i) {
    vec1[i] = (i + 1) * 10;
    vec2[i] = 2;
  }

  VectorNi result = vec1 / vec2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 10 / 2);
  }
}

// Test binary operator/ with scalar (array / scalar)
TEST(MArrayTest, OperatorDivideScalar) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = (i + 1) * 10;
  }

  VectorNi result = vec / 2;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], (i + 1) * 10 / 2);
  }
}

// Test binary operator/ with scalar (scalar / array)
TEST(MArrayTest, OperatorScalarDivideArray) {
  VectorNi vec(5);

  for (int i = 0; i < 5; ++i) {
    vec[i] = i + 1;
  }

  VectorNi result = 100 / vec;

  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(result[i], 100 / (i + 1));
  }
}

// Test arithmetic operators with double
TEST(MArrayTest, ArithmeticOperatorsDouble) {
  VectorNd vec1(3);
  VectorNd vec2(3);

  vec1[0] = 1.5;
  vec1[1] = 2.5;
  vec1[2] = 3.5;
  vec2[0] = 0.5;
  vec2[1] = 1.0;
  vec2[2] = 1.5;

  VectorNd result_add = vec1 + vec2;
  EXPECT_DOUBLE_EQ(result_add[0], 2.0);
  EXPECT_DOUBLE_EQ(result_add[1], 3.5);
  EXPECT_DOUBLE_EQ(result_add[2], 5.0);

  VectorNd result_sub = vec1 - vec2;
  EXPECT_DOUBLE_EQ(result_sub[0], 1.0);
  EXPECT_DOUBLE_EQ(result_sub[1], 1.5);
  EXPECT_DOUBLE_EQ(result_sub[2], 2.0);

  VectorNd result_mul = vec1 * vec2;
  EXPECT_DOUBLE_EQ(result_mul[0], 0.75);
  EXPECT_DOUBLE_EQ(result_mul[1], 2.5);
  EXPECT_DOUBLE_EQ(result_mul[2], 5.25);

  VectorNd result_div = vec1 / vec2;
  EXPECT_DOUBLE_EQ(result_div[0], 3.0);
  EXPECT_DOUBLE_EQ(result_div[1], 2.5);
  EXPECT_DOUBLE_EQ(result_div[2], 7.0 / 3.0);
}

// Test chained arithmetic operations
TEST(MArrayTest, ChainedArithmeticOperations) {
  VectorNi vec1(3);
  VectorNi vec2(3);
  VectorNi vec3(3);

  vec1[0] = 10;
  vec1[1] = 20;
  vec1[2] = 30;
  vec2[0] = 2;
  vec2[1] = 3;
  vec2[2] = 4;
  vec3[0] = 1;
  vec3[1] = 1;
  vec3[2] = 1;

  VectorNi result = (vec1 + vec2) * vec3 - 5;

  EXPECT_EQ(result[0], (10 + 2) * 1 - 5);
  EXPECT_EQ(result[1], (20 + 3) * 1 - 5);
  EXPECT_EQ(result[2], (30 + 4) * 1 - 5);
}

}  // namespace mdecpp
