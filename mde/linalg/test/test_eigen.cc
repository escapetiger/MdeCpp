#include <gtest/gtest.h>  // NOLINT [legal/copyright]

#include "mde/linalg/eigen_api.h"

namespace mde {
namespace linalg {

TEST(TestEigenAPI, DenseMatrix) {
  DenseMatrix<double, 2, 2> mat;
  mat(0, 0) = 3;
  mat(1, 0) = 2.5;
  mat(0, 1) = -1;
  mat(1, 1) = mat(1, 0) + mat(0, 1);

  EXPECT_EQ(mat(0, 0), 3.0);
  EXPECT_EQ(mat(1, 0), 2.5);
  EXPECT_EQ(mat(0, 1), -1.0);
  EXPECT_EQ(mat(1, 1), 1.5);
}

TEST(TestEigenAPI, PlainArrayToDynamicSizeEigenVector) {
  double src[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  DenseVector<double> dest;
  PlainArrayToDynamicSizeEigenVector(src, &dest);
  ASSERT_EQ(dest.size(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(dest[i], src[i]);
  }
}

TEST(TestEigenAPI, PlainArrayToFixedSizeEigenVector) {
  double src[3] = {1.0, 2.0, 3.0};
  DenseVector<double, 3> dest;
  PlainArrayToFixedSizeEigenVector(src, &dest);
  ASSERT_EQ(dest.size(), 3);
  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(dest[i], src[i]);
  }
}

TEST(TestEigenAPI, STLArrayToDynamicSizeEigenVector) {
  std::array<double, 4> src = {1.0, 2.0, 3.0, 4.0};
  DenseVector<double> dest;
  STLArrayToDynamicSizeEigenVector(&src, &dest);
  ASSERT_EQ(dest.size(), 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(dest[i], src[i]);
  }
}

TEST(TestEigenAPI, STLArrayToFixedSizeEigenVector) {
  std::array<double, 4> src = {1.0, 2.0, 3.0, 4.0};
  DenseVector<double, 4> dest;
  STLArrayToFixedSizeEigenVector<double, 4>(&src, &dest);
  ASSERT_EQ(dest.size(), 4);
  for (int i = 0; i < 4; ++i) {
    EXPECT_DOUBLE_EQ(dest[i], src[i]);
  }
}

TEST(TestEigenAPI, STLVectorToDynamicSizeEigenVector) {
  std::vector<double> src = {1.0, 2.0, 3.0};
  DenseVector<double> dest;
  STLVectorToDynamicSizeEigenVector(&src, &dest);
  ASSERT_EQ(dest.size(), 3);
  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(dest[i], src[i]);
  }
}

TEST(TestEigenAPI, NestedPlainArrayToDynamicSizeEigenMatrix) {
  double src[2][3] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  DenseMatrix<double> dest;
  NestedPlainArrayToDynamicSizeEigenMatrix(src, &dest);
  ASSERT_EQ(dest.rows(), 2);
  ASSERT_EQ(dest.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(dest(i, j), src[i][j]);
    }
  }
}

TEST(TestEigenAPI, NestedPlainArrayToFixedSizeEigenMatrix) {
  double src[2][3] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  DenseMatrix<double, 2, 3> dest;
  NestedPlainArrayToFixedSizeEigenMatrix(src, &dest);
  ASSERT_EQ(dest.rows(), 2);
  ASSERT_EQ(dest.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(dest(i, j), src[i][j]);
    }
  }
}

TEST(TestEigenAPI, NestedSTLArrayToDynamicSizeEigenMatrix) {
  std::array<std::array<double, 3>, 2> src;
  src[0] = {1.0, 2.0, 3.0};
  src[1] = {4.0, 5.0, 6.0};
  DenseMatrix<double> dest;
  // NestedSTLArrayToFixedSizeEigenMatrix(&src, &dest);
  NestedSTLArrayToDynamicSizeEigenMatrix(&src, &dest);
  ASSERT_EQ(dest.rows(), 2);
  ASSERT_EQ(dest.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(dest(i, j), src[i][j]);
    }
  }
}

TEST(TestEigenAPI, NestedSTLArrayToFixedSizeEigenMatrix) {
  std::array<std::array<double, 3>, 2> src;
  src[0] = {1.0, 2.0, 3.0};
  src[1] = {4.0, 5.0, 6.0};
  DenseMatrix<double, 2, 3> dest;
  // NestedSTLArrayToFixedSizeEigenMatrix(&src, &dest);
  NestedSTLArrayToFixedSizeEigenMatrix(&src, &dest);
  ASSERT_EQ(dest.rows(), 2);
  ASSERT_EQ(dest.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(dest(i, j), src[i][j]);
    }
  }
}

TEST(TestEigenAPI, NestedSTLVectorToDynamicSizeEigenMatrix) {
  std::vector<std::vector<double>> src = {{1.0, 2.0}, {3.0, 4.0}};
  DenseMatrix<double> dest;
  NestedSTLVectorToDynamicSizeEigenMatrix(&src, &dest);
  ASSERT_EQ(dest.rows(), 2);
  ASSERT_EQ(dest.cols(), 2);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 2; ++j) {
      EXPECT_DOUBLE_EQ(dest(i, j), src[i][j]);
    }
  }
}

TEST(TestEigenAPI, DynamicSizeEigenVectorToPlainArray) {
  DenseVector<double> src(3);
  src << 1, 2, 3;
  double dest[3];
  DynamicSizeEigenVectorToPlainArray(&src, dest);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dest[i], src(i));
  }
}

TEST(TestEigenAPI, FixedSizeEigenVectorToPlainArray) {
  DenseVector<double, 3> src;
  src << 1, 2, 3;
  double dest[3];
  FixedSizeEigenVectorToPlainArray(&src, dest);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dest[i], src(i));
  }
}

TEST(TestEigenAPI, DynamicSizeEigenVectorToSTLArray) {
  DenseVector<double> src(3);
  src << 1, 2, 3;
  std::array<double, 3> dest;
  DynamicSizeEigenVectorToSTLArray(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dest[i], src(i));
  }
}

TEST(TestEigenAPI, FixedSizeEigenVectorToSTLArray) {
  DenseVector<double, 3> src;
  src << 1, 2, 3;
  std::array<double, 3> dest;
  FixedSizeEigenVectorToSTLArray(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dest[i], src(i));
  }
}

TEST(TestEigenAPI, DynamicSizeEigenVectorToSTLVector) {
  DenseVector<double> src(3);
  src << 1, 2, 3;
  std::vector<double> dest;
  DynamicSizeEigenVectorToSTLVector(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(dest[i], src(i));
  }
}

TEST(TestEigenAPI, DynamicSizeEigenMatrixToPlainArray) {
  DenseMatrix<double> src(3, 3);
  src << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  double dest[3][3];
  DynamicSizeEigenMatrixToPlainArray(&src, dest);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(dest[i][j], src(i, j));
    }
  }
}

TEST(TestEigenAPI, FixedSizeEigenMatrixToPlainArray) {
  DenseMatrix<double, 3, 3> src;
  src << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  double dest[3][3];
  FixedSizeEigenMatrixToPlainArray(&src, dest);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(dest[i][j], src(i, j));
    }
  }
}

TEST(TestEigenAPI, DynamicSizeEigenMatrixToNestedSTLArray) {
  DenseMatrix<double> src(3, 3);
  src << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  std::array<std::array<double, 3>, 3> dest;
  DynamicSizeEigenMatrixToNestedSTLArray(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(dest[i][j], src(i, j));
    }
  }
}

TEST(TestEigenAPI, FixedSizeEigenMatrixToNestedSTLArray) {
  DenseMatrix<double, 3, 3> src;
  src << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  std::array<std::array<double, 3>, 3> dest;
  FixedSizeEigenMatrixToNestedSTLArray(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(dest[i][j], src(i, j));
    }
  }
}

TEST(TestEigenAPI, DynamicSizeEigenMatrixToNestedSTLVector) {
  DenseMatrix<double> src(3, 3);
  src << 1, 2, 3, 4, 5, 6, 7, 8, 9;
  std::vector<std::vector<double>> dest;
  DynamicSizeEigenMatrixToNestedSTLVector(&src, &dest);

  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_EQ(dest[i][j], src(i, j));
    }
  }
}

}  // namespace linalg

}  // namespace mde
