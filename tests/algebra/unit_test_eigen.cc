// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/algebra/unit_test_eigen.cc
// Author: Yi Cai
// ============================================================================

#include <gtest/gtest.h>
#include <cmath>
#include "common/common.h"

#ifdef MDECPP_USE_EIGEN
#include "algebra/eigen.h"

namespace mdecpp {

// ============================================================================
// C Array ↔ Eigen Conversion Tests
// ============================================================================

TEST(EigenTest, ToEigenCArrayToEDVector) {
  double arr[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  EDVector<double> vec;

  CVectorToEigen(arr, vec);

  EXPECT_EQ(vec.size(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(vec(i), arr[i]);
  }
}

TEST(EigenTest, ToEigenCArrayToESVector) {
  double arr[3] = {1.0, 2.0, 3.0};
  ESVector<double, 3> vec;

  CVectorToEigen(arr, vec);

  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(vec(i), arr[i]);
  }
}

TEST(EigenTest, ToEigenCArrayToEDMatrix) {
  double arr[2][3] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  EDMatrix<double> mat;

  CMatrixToEigen(arr, mat);

  EXPECT_EQ(mat.rows(), 2);
  EXPECT_EQ(mat.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(mat(i, j), arr[i][j]);
    }
  }
}

TEST(EigenTest, ToEigenCArrayToESMatrix) {
  double arr[2][3] = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
  ESMatrix<double, 2, 3> mat;

  CMatrixToEigen(arr, mat);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(mat(i, j), arr[i][j]);
    }
  }
}

TEST(EigenTest, FromEigenEDVectorToCArray) {
  EDVector<double> vec(5);
  vec << 1.0, 2.0, 3.0, 4.0, 5.0;
  double arr[5];

  CVectorFromEigen(vec, arr);

  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(arr[i], vec(i));
  }
}

TEST(EigenTest, FromEigenESVectorToCArray) {
  ESVector<double, 3> vec;
  vec << 1.0, 2.0, 3.0;
  double arr[3];

  CVectorFromEigen(vec, arr);

  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(arr[i], vec(i));
  }
}

TEST(EigenTest, FromEigenEDMatrixToCArray) {
  EDMatrix<double> mat(2, 3);
  mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
  double arr[2][3];

  CMatrixFromEigen(mat, arr);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(arr[i][j], mat(i, j));
    }
  }
}

TEST(EigenTest, FromEigenESMatrixToCArray) {
  ESMatrix<double, 2, 3> mat;
  mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;
  double arr[2][3];

  CMatrixFromEigen(mat, arr);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(arr[i][j], mat(i, j));
    }
  }
}

// ============================================================================
// MdeCpp <--> Eigen Conversion Tests
// ============================================================================

TEST(EigenTest, ToEigenDVectorToEDVector) {
  DVector<double> mdecpp_vec(5);
  for (int i = 0; i < 5; ++i) {
    mdecpp_vec[i] = static_cast<double>(i + 1);
  }

  EDVector<double> eigen_vec;
  DVectorToEigen(mdecpp_vec, eigen_vec);

  EXPECT_EQ(eigen_vec.size(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(eigen_vec(i), mdecpp_vec[i]);
  }
}

TEST(EigenTest, ToEigenSVectorToESVector) {
  SVector<double, 3> mdecpp_vec;
  mdecpp_vec[0] = 1.0;
  mdecpp_vec[1] = 2.0;
  mdecpp_vec[2] = 3.0;

  ESVector<double, 3> eigen_vec;
  SVectorToEigen(mdecpp_vec, eigen_vec);

  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(eigen_vec(i), mdecpp_vec[i]);
  }
}

TEST(EigenTest, ToEigenDMatrixToEDMatrix) {
  DMatrix<double> mdecpp_mat(2, 3);
  int count = 1;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      mdecpp_mat(i, j) = static_cast<double>(count++);
    }
  }

  EDMatrix<double> eigen_mat;
  DMatrixToEigen(mdecpp_mat, eigen_mat);

  EXPECT_EQ(eigen_mat.rows(), 2);
  EXPECT_EQ(eigen_mat.cols(), 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(eigen_mat(i, j), mdecpp_mat(i, j));
    }
  }
}

TEST(EigenTest, ToEigenSMatrixToESMatrix) {
  SMatrix<double, 2, 3> mdecpp_mat;
  int count = 1;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      mdecpp_mat(i, j) = static_cast<double>(count++);
    }
  }

  ESMatrix<double, 2, 3> eigen_mat;
  SMatrixToEigen(mdecpp_mat, eigen_mat);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(eigen_mat(i, j), mdecpp_mat(i, j));
    }
  }
}

TEST(EigenTest, FromEigenEDVectorToDVector) {
  EDVector<double> eigen_vec(5);
  eigen_vec << 1.0, 2.0, 3.0, 4.0, 5.0;

  DVector<double> mdecpp_vec;
  DVectorFromEigen(eigen_vec, mdecpp_vec);

  EXPECT_EQ(mdecpp_vec.GetSize(), 5);
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(mdecpp_vec[i], eigen_vec(i));
  }
}

TEST(EigenTest, FromEigenESVectorToSVector) {
  ESVector<double, 3> eigen_vec;
  eigen_vec << 1.0, 2.0, 3.0;

  SVector<double, 3> mdecpp_vec;
  SVectorFromEigen(eigen_vec, mdecpp_vec);

  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(mdecpp_vec[i], eigen_vec(i));
  }
}

TEST(EigenTest, FromEigenEDMatrixToDMatrix) {
  EDMatrix<double> eigen_mat(2, 3);
  eigen_mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

  DMatrix<double> mdecpp_mat;
  DMatrixFromEigen(eigen_mat, mdecpp_mat);

  auto shape = mdecpp_mat.GetShape();
  EXPECT_EQ(shape[0], 2);
  EXPECT_EQ(shape[1], 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(mdecpp_mat(i, j), eigen_mat(i, j));
    }
  }
}

TEST(EigenTest, FromEigenESMatrixToSMatrix) {
  ESMatrix<double, 2, 3> eigen_mat;
  eigen_mat << 1.0, 2.0, 3.0, 4.0, 5.0, 6.0;

  SMatrix<double, 2, 3> mdecpp_mat;
  SMatrixFromEigen(eigen_mat, mdecpp_mat);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(mdecpp_mat(i, j), eigen_mat(i, j));
    }
  }
}

// ============================================================================
// Round-trip Conversion Tests
// ============================================================================

TEST(EigenTest, RoundTripDVector) {
  DVector<double> original(5);
  for (int i = 0; i < 5; ++i) {
    original[i] = static_cast<double>(i + 1) * 1.5;
  }

  EDVector<double> eigen_vec;
  DVectorToEigen(original, eigen_vec);

  DVector<double> result;
  DVectorFromEigen(eigen_vec, result);

  EXPECT_EQ(result.GetSize(), original.GetSize());
  for (int i = 0; i < 5; ++i) {
    EXPECT_DOUBLE_EQ(result[i], original[i]);
  }
}

TEST(EigenTest, RoundTripSVector) {
  SVector<double, 3> original;
  original[0] = 1.5;
  original[1] = 2.5;
  original[2] = 3.5;

  ESVector<double, 3> eigen_vec;
  SVectorToEigen(original, eigen_vec);

  SVector<double, 3> result;
  SVectorFromEigen(eigen_vec, result);

  for (int i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(result[i], original[i]);
  }
}

TEST(EigenTest, RoundTripDMatrix) {
  DMatrix<double> original(2, 3);
  double val = 1.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      original(i, j) = val;
      val += 0.5;
    }
  }

  EDMatrix<double> eigen_mat;
  DMatrixToEigen(original, eigen_mat);

  DMatrix<double> result;
  DMatrixFromEigen(eigen_mat, result);

  auto shape = result.GetShape();
  EXPECT_EQ(shape[0], 2);
  EXPECT_EQ(shape[1], 3);
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(result(i, j), original(i, j));
    }
  }
}

TEST(EigenTest, RoundTripSMatrix) {
  SMatrix<double, 2, 3> original;
  double val = 1.0;
  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      original(i, j) = val;
      val += 0.5;
    }
  }

  ESMatrix<double, 2, 3> eigen_mat;
  SMatrixToEigen(original, eigen_mat);

  SMatrix<double, 2, 3> result;
  SMatrixFromEigen(eigen_mat, result);

  for (int i = 0; i < 2; ++i) {
    for (int j = 0; j < 3; ++j) {
      EXPECT_DOUBLE_EQ(result(i, j), original(i, j));
    }
  }
}

// ============================================================================
// Data Layout Tests (Column-Major)
// ============================================================================

TEST(EigenTest, DataLayoutConsistencyMatrix) {
  // Both MdeCpp and Eigen use column-major layout by default
  DMatrix<double> mdecpp_mat(2, 3);

  // Fill in column-major order: [col0_row0, col0_row1, col1_row0, col1_row1,
  // ...]
  double* data = mdecpp_mat.ReadWrite();
  for (int i = 0; i < 6; ++i) {
    data[i] = static_cast<double>(i + 1);
  }

  // Convert to Eigen
  EDMatrix<double> eigen_mat;
  DMatrixToEigen(mdecpp_mat, eigen_mat);

  // Check that Eigen reads the same data in column-major order
  EXPECT_DOUBLE_EQ(eigen_mat(0, 0), 1.0);  // col0, row0
  EXPECT_DOUBLE_EQ(eigen_mat(1, 0), 2.0);  // col0, row1
  EXPECT_DOUBLE_EQ(eigen_mat(0, 1), 3.0);  // col1, row0
  EXPECT_DOUBLE_EQ(eigen_mat(1, 1), 4.0);  // col1, row1
  EXPECT_DOUBLE_EQ(eigen_mat(0, 2), 5.0);  // col2, row0
  EXPECT_DOUBLE_EQ(eigen_mat(1, 2), 6.0);  // col2, row1
}

// ============================================================================
// Type Alias Tests
// ============================================================================

TEST(EigenTest, TypeAliases) {
  // Test that type aliases compile correctly
  EDVector<double> ed_vec(5);
  ESVector<double, 3> es_vec;
  EDMatrix<double> ed_mat(2, 3);
  ESMatrix<double, 2, 3> es_mat;
  SpMatrix<double> sp_mat(10, 10);

  // Just verify they compile and have expected properties
  EXPECT_EQ(ed_vec.size(), 5);
  EXPECT_EQ(es_vec.size(), 3);
  EXPECT_EQ(ed_mat.rows(), 2);
  EXPECT_EQ(ed_mat.cols(), 3);
  EXPECT_EQ(es_mat.rows(), 2);
  EXPECT_EQ(es_mat.cols(), 3);
  EXPECT_EQ(sp_mat.rows(), 10);
  EXPECT_EQ(sp_mat.cols(), 10);
}

}  // namespace mdecpp

#endif  // MDECPP_USE_EIGEN
