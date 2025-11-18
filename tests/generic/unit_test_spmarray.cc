// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/generic/unit_test_spmarray.cc
// Unit tests for N-dimensional sparse arrays (SparseMArray)
// ============================================================================

#include <gtest/gtest.h>
#include <vector>
#include <algorithm>

#include "common/common.h"
#include "generic/spmarray.h"
#include "generic/typedefs.h"

namespace mdecpp {

// ============================================================================
// SparseMArray Basic Tests - Constructors and Properties
// ============================================================================

template <typename MemType>
using SparseMArrayTest = BaseTest<MemType>;

TYPED_TEST_SUITE(SparseMArrayTest, AllMemoryTypes);

TYPED_TEST(SparseMArrayTest, COO_DefaultConstruction) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(5, 5));

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 5);
  EXPECT_EQ(mat.GetExtent(1), 5);
  EXPECT_EQ(mat.GetSize(), 25);
  EXPECT_EQ(mat.GetNNZ(), 0);
  EXPECT_FALSE(mat.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, COO_InsertElements) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(3, 3));

  mat.Insert(UArray<int>{0, 0}, 1.0);
  mat.Insert(UArray<int>{1, 1}, 2.0);
  mat.Insert(UArray<int>{2, 2}, 3.0);

  EXPECT_EQ(mat.GetNNZ(), 3);
  EXPECT_FALSE(mat.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, COO_Insert2DConvenience) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(3, 3));

  mat.Insert(0, 0, 1.0);
  mat.Insert(1, 1, 2.0);
  mat.Insert(2, 2, 3.0);

  EXPECT_EQ(mat.GetNNZ(), 3);
}

TYPED_TEST(SparseMArrayTest, COO_SetFromTuples) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(3, 3));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{2, 2}, 3.0);
  tuples.emplace_back(UArray<int>{0, 2}, 4.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(mat.GetNNZ(), 4);

  // Verify values using sparse accessors
  const auto& values = mat.GetValues();
  const double* val_data = values.HostRead();
  EXPECT_REAL_EQ(val_data[0], 1.0);
  EXPECT_REAL_EQ(val_data[1], 2.0);
  EXPECT_REAL_EQ(val_data[2], 3.0);
  EXPECT_REAL_EQ(val_data[3], 4.0);
}

TYPED_TEST(SparseMArrayTest, COO_InitializerListInterface) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(3, 3));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(std::initializer_list<int>{0, 0}, 1.0);
  tuples.emplace_back(std::initializer_list<int>{1, 1}, 2.0);
  tuples.emplace_back(std::initializer_list<int>{2, 2}, 3.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(mat.GetNNZ(), 3);
}

TYPED_TEST(SparseMArrayTest, COO_Finalize) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(3, 3));

  // Insert in non-sorted order
  mat.Insert(2, 2, 3.0);
  mat.Insert(0, 0, 1.0);
  mat.Insert(1, 1, 2.0);

  mat.Finalize();

  EXPECT_EQ(mat.GetNNZ(), 3);
  EXPECT_TRUE(mat.IsCompressed());
}

// ============================================================================
// CSR Format (SparseLayoutRight) Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, CSR_Construction) {
  SparseMArray<double, DShape<2>, SparseLayoutRight> mat(
      DShape<2>(3, 4));

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
  EXPECT_EQ(mat.GetNNZ(), 0);
}

TYPED_TEST(SparseMArrayTest, CSR_SetFromTuples) {
  SparseMArray<double, DShape<2>, SparseLayoutRight> mat(
      DShape<2>(3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 1}, 1.0);
  tuples.emplace_back(UArray<int>{0, 3}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2}, 3.0);
  tuples.emplace_back(UArray<int>{2, 0}, 4.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(mat.GetNNZ(), 4);
  EXPECT_TRUE(mat.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, CSR_RowPointers) {
  SparseMArray<double, DShape<2>, SparseLayoutRight> mat(
      DShape<2>(3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 1}, 1.0);
  tuples.emplace_back(UArray<int>{0, 3}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2}, 3.0);
  tuples.emplace_back(UArray<int>{2, 0}, 4.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  const auto& row_ptr = mat.GetMap().GetRowPtr();
  const int* ptr_data = row_ptr.HostRead();

  // Row 0 has 2 elements, row 1 has 1 element, row 2 has 1 element
  EXPECT_EQ(ptr_data[0], 0);
  EXPECT_EQ(ptr_data[1], 2);
  EXPECT_EQ(ptr_data[2], 3);
  EXPECT_EQ(ptr_data[3], 4);
}

// ============================================================================
// CSC Format (SparseLayoutLeft) Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, CSC_Construction) {
  SparseMArray<double, DShape<2>, SparseLayoutLeft> mat(
      DShape<2>(3, 4));

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
  EXPECT_EQ(mat.GetNNZ(), 0);
}

TYPED_TEST(SparseMArrayTest, CSC_SetFromTuples) {
  SparseMArray<double, DShape<2>, SparseLayoutLeft> mat(
      DShape<2>(3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 1}, 1.0);
  tuples.emplace_back(UArray<int>{2, 1}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2}, 3.0);
  tuples.emplace_back(UArray<int>{0, 3}, 4.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(mat.GetNNZ(), 4);
  EXPECT_TRUE(mat.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, CSC_ColumnPointers) {
  SparseMArray<double, DShape<2>, SparseLayoutLeft> mat(
      DShape<2>(3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 1}, 1.0);
  tuples.emplace_back(UArray<int>{2, 1}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2}, 3.0);
  tuples.emplace_back(UArray<int>{0, 3}, 4.0);

  mat.SetFromTuples(tuples.begin(), tuples.end());

  const auto& col_ptr = mat.GetMap().GetColPtr();
  const int* ptr_data = col_ptr.HostRead();

  // Col 0: 0 elements, col 1: 2 elements, col 2: 1 element, col 3: 1 element
  EXPECT_EQ(ptr_data[0], 0);
  EXPECT_EQ(ptr_data[1], 0);
  EXPECT_EQ(ptr_data[2], 2);
  EXPECT_EQ(ptr_data[3], 3);
  EXPECT_EQ(ptr_data[4], 4);
}

// ============================================================================
// Format Conversion Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, ConvertCOOtoCSR) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> coo_mat(
      DShape<2>(3, 3));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{2, 2}, 3.0);
  coo_mat.SetFromTuples(tuples.begin(), tuples.end());

  auto csr_mat = coo_mat.ToLayout<SparseLayoutRight>();

  EXPECT_EQ(csr_mat.GetNNZ(), 3);
  EXPECT_TRUE(csr_mat.IsCompressed());

  // Verify values using sparse accessors
  const auto& values = csr_mat.GetValues();
  const double* val_data = values.HostRead();
  EXPECT_REAL_EQ(val_data[0], 1.0);
  EXPECT_REAL_EQ(val_data[1], 2.0);
  EXPECT_REAL_EQ(val_data[2], 3.0);
}

TYPED_TEST(SparseMArrayTest, ConvertCOOtoCSC) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> coo_mat(
      DShape<2>(3, 3));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{2, 2}, 3.0);
  coo_mat.SetFromTuples(tuples.begin(), tuples.end());

  auto csc_mat = coo_mat.ToLayout<SparseLayoutLeft>();

  EXPECT_EQ(csc_mat.GetNNZ(), 3);
  EXPECT_TRUE(csc_mat.IsCompressed());

  // Verify values using sparse accessors
  const auto& values = csc_mat.GetValues();
  const double* val_data = values.HostRead();
  EXPECT_REAL_EQ(val_data[0], 1.0);
  EXPECT_REAL_EQ(val_data[1], 2.0);
  EXPECT_REAL_EQ(val_data[2], 3.0);
}

TYPED_TEST(SparseMArrayTest, ConvertCSRtoCSC) {
  SparseMArray<double, DShape<2>, SparseLayoutRight> csr_mat(
      DShape<2>(3, 3));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{0, 2}, 4.0);
  tuples.emplace_back(UArray<int>{1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{2, 2}, 3.0);
  csr_mat.SetFromTuples(tuples.begin(), tuples.end());

  auto csc_mat = csr_mat.ToLayout<SparseLayoutLeft>();

  EXPECT_EQ(csc_mat.GetNNZ(), 4);
  EXPECT_TRUE(csc_mat.IsCompressed());

  // Verify values using sparse accessors
  const auto& values = csc_mat.GetValues();
  const double* val_data = values.HostRead();
  // Values are reordered in CSC format, but count should match
  EXPECT_EQ(values.GetSize(), 4);
}

// ============================================================================
// 3D Sparse Tensor Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, COO_3D_DefaultConstruction) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> tensor(
      DShape<3>(2, 3, 4));

  EXPECT_EQ(tensor.GetRank(), 3);
  EXPECT_EQ(tensor.GetExtent(0), 2);
  EXPECT_EQ(tensor.GetExtent(1), 3);
  EXPECT_EQ(tensor.GetExtent(2), 4);
  EXPECT_EQ(tensor.GetSize(), 24);
  EXPECT_EQ(tensor.GetNNZ(), 0);
}

TYPED_TEST(SparseMArrayTest, COO_3D_InsertElements) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> tensor(
      DShape<3>(2, 3, 4));

  tensor.Insert(UArray<int>{0, 0, 0}, 1.0);
  tensor.Insert(UArray<int>{1, 1, 1}, 2.0);
  tensor.Insert(UArray<int>{1, 2, 3}, 3.0);

  EXPECT_EQ(tensor.GetNNZ(), 3);
}

TYPED_TEST(SparseMArrayTest, COO_3D_SetFromTuples) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2, 3}, 3.0);

  tensor.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(tensor.GetNNZ(), 3);

  // Verify values using sparse accessors
  const auto& values = tensor.GetValues();
  const double* val_data = values.HostRead();
  EXPECT_REAL_EQ(val_data[0], 1.0);
  EXPECT_REAL_EQ(val_data[1], 2.0);
  EXPECT_REAL_EQ(val_data[2], 3.0);
}

TYPED_TEST(SparseMArrayTest, COO_3D_Finalize) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> tensor(
      DShape<3>(2, 3, 4));

  tensor.Insert(UArray<int>{1, 2, 3}, 3.0);
  tensor.Insert(UArray<int>{0, 0, 0}, 1.0);
  tensor.Insert(UArray<int>{1, 1, 1}, 2.0);

  tensor.Finalize();

  EXPECT_EQ(tensor.GetNNZ(), 3);
  EXPECT_TRUE(tensor.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, CompressFirst_3D_SetFromTuples) {
  SparseMArray<double, DShape<3>, SparseLayoutRight> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{0, 1, 2}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2, 3}, 3.0);

  tensor.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(tensor.GetNNZ(), 3);
  EXPECT_TRUE(tensor.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, CompressFirst_3D_Structure) {
  SparseMArray<double, DShape<3>, SparseLayoutRight> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{0, 1, 2}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2, 3}, 3.0);

  tensor.SetFromTuples(tuples.begin(), tuples.end());

  const auto& outer_ptr = tensor.GetMap().GetOuterPtr();
  const int* ptr_data = outer_ptr.HostRead();

  // First dimension has extent 2, so outer_ptr has size 3
  EXPECT_EQ(ptr_data[0], 0);
  EXPECT_EQ(ptr_data[1], 2);  // First slab has 2 elements
  EXPECT_EQ(ptr_data[2], 3);  // Second slab has 1 element
}

TYPED_TEST(SparseMArrayTest, CompressLast_3D_SetFromTuples) {
  SparseMArray<double, DShape<3>, SparseLayoutLeft> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2, 3}, 3.0);

  tensor.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(tensor.GetNNZ(), 3);
  EXPECT_TRUE(tensor.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, CompressLast_3D_Structure) {
  SparseMArray<double, DShape<3>, SparseLayoutLeft> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);
  tuples.emplace_back(UArray<int>{1, 2, 3}, 3.0);

  tensor.SetFromTuples(tuples.begin(), tuples.end());

  const auto& outer_ptr = tensor.GetMap().GetOuterPtr();
  const int* ptr_data = outer_ptr.HostRead();

  // Last dimension has extent 4, so outer_ptr has size 5
  EXPECT_EQ(ptr_data[0], 0);
  EXPECT_EQ(ptr_data[1], 1);  // k=0 has 1 element
  EXPECT_EQ(ptr_data[2], 2);  // k=1 has 1 element
  EXPECT_EQ(ptr_data[3], 2);  // k=2 has 0 elements
  EXPECT_EQ(ptr_data[4], 3);  // k=3 has 1 element
}

TYPED_TEST(SparseMArrayTest, Convert3D_COOtoCompressFirst) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> coo_tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);

  coo_tensor.SetFromTuples(tuples.begin(), tuples.end());

  auto compressed = coo_tensor.ToLayout<SparseLayoutRight>();

  EXPECT_EQ(compressed.GetNNZ(), 2);
  EXPECT_TRUE(compressed.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, Convert3D_COOtoCompressLast) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> coo_tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);

  coo_tensor.SetFromTuples(tuples.begin(), tuples.end());

  auto compressed = coo_tensor.ToLayout<SparseLayoutLeft>();

  EXPECT_EQ(compressed.GetNNZ(), 2);
  EXPECT_TRUE(compressed.IsCompressed());
}

TYPED_TEST(SparseMArrayTest, Convert3D_CompressFirstToCompressLast) {
  SparseMArray<double, DShape<3>, SparseLayoutRight> tensor1(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tuples.emplace_back(UArray<int>{0, 0, 0}, 1.0);
  tuples.emplace_back(UArray<int>{1, 1, 1}, 2.0);

  tensor1.SetFromTuples(tuples.begin(), tuples.end());

  auto tensor2 = tensor1.ToLayout<SparseLayoutLeft>();

  EXPECT_EQ(tensor2.GetNNZ(), 2);
  EXPECT_TRUE(tensor2.IsCompressed());
}

// ============================================================================
// Utility Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, Sparsity) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(10, 10));

  std::vector<SparseTuple<double>> tuples;
  for (int i = 0; i < 5; ++i) {
    tuples.emplace_back(UArray<int>{i, i}, 1.0);
  }
  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_REAL_EQ(mat.GetSparsity(), 0.05);
}

TYPED_TEST(SparseMArrayTest, Clear) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(5, 5));

  mat.Insert(0, 0, 1.0);
  mat.Insert(1, 1, 2.0);

  EXPECT_EQ(mat.GetNNZ(), 2);

  mat.Clear();

  EXPECT_EQ(mat.GetNNZ(), 0);
}

TYPED_TEST(SparseMArrayTest, Reserve) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(10, 10));

  mat.Reserve(100);

  for (int i = 0; i < 10; ++i) {
    mat.Insert(i, i, static_cast<double>(i));
  }

  EXPECT_EQ(mat.GetNNZ(), 10);
}

TYPED_TEST(SparseMArrayTest, EmptyMatrix) {
  SparseMArray<double, DShape<2>, SparseLayoutStride> mat(
      DShape<2>(5, 5));

  std::vector<SparseTuple<double>> tuples;
  mat.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(mat.GetNNZ(), 0);
  EXPECT_REAL_EQ(mat.GetSparsity(), 0.0);
}

TYPED_TEST(SparseMArrayTest, EmptyTensor) {
  SparseMArray<double, DShape<3>, SparseLayoutStride> tensor(
      DShape<3>(2, 3, 4));

  std::vector<SparseTuple<double>> tuples;
  tensor.SetFromTuples(tuples.begin(), tuples.end());

  EXPECT_EQ(tensor.GetNNZ(), 0);
  EXPECT_REAL_EQ(tensor.GetSparsity(), 0.0);
}

// ============================================================================
// Type Alias Tests
// ============================================================================

TYPED_TEST(SparseMArrayTest, SpDMatrix_TypeAlias) {
  SpDMatrix<double> mat(DShape<2>(3, 4));

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

TYPED_TEST(SparseMArrayTest, SpDTensor_TypeAlias) {
  SpDTensor<double, 3> tensor(DShape<3>(2, 3, 4));

  EXPECT_EQ(tensor.GetRank(), 3);
  EXPECT_EQ(tensor.GetExtent(0), 2);
  EXPECT_EQ(tensor.GetExtent(1), 3);
  EXPECT_EQ(tensor.GetExtent(2), 4);
}

TYPED_TEST(SparseMArrayTest, SpSMatrix_TypeAlias) {
  SpSMatrix<double, 3, 4> mat;

  EXPECT_EQ(mat.GetRank(), 2);
  EXPECT_EQ(mat.GetExtent(0), 3);
  EXPECT_EQ(mat.GetExtent(1), 4);
}

}  // namespace mdecpp
