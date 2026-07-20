// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/indexer.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_INDEXER_H_
#define MDECPP_MESH_INDEXER_H_

#include "generic/array/marray.h"
#include "generic/array/uarray.h"

namespace mdecpp {

enum class MeshPadding {
  kEmpty,
  kWrap,
};

class TensorIndexer {
 public:
  TensorIndexer() = default;

  explicit TensorIndexer(const DVector<int>& shape);

  void SetShape(const DVector<int>& shape);

  int GetNDims() const { return shape_.GetSize(); }
  int GetSize() const { return size_; }
  const UArray<int>& GetShape() const { return shape_; }

  DVector<int> LinearToMulti(int linear) const;

  int MultiToLinear(const DVector<int>& multi,
                    MeshPadding padding = MeshPadding::kEmpty) const;

 private:
  UArray<int> shape_;
  UArray<int> strides_;
  int size_ = 0;

  static bool IsColumnMajor();

  void ValidateShape() const;

  void ValidateLinearIndex(int linear) const;

  void BuildStrides();

  static int ApplyPadding(int index, int extent, MeshPadding padding);

  static int PositiveMod(int value, int modulus);

  static void CheckProduct(int left, int right);

  static UArray<int> ToUArray(const DVector<int>& values);

  static DVector<int> ToDVector(const UArray<int>& values);
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_INDEXER_H_
