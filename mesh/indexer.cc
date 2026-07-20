// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/indexer.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "mesh/indexer.h"

#include <limits>
#include <type_traits>

#include "generic/core/error.h"

namespace mdecpp {

TensorIndexer::TensorIndexer(const DVector<int>& shape) { SetShape(shape); }

void TensorIndexer::SetShape(const DVector<int>& shape) {
  MDECPP_VERIFY(shape.GetSize() > 0, "Tensor shape must be nonempty");
  shape_ = ToUArray(shape);
  const int* extents = shape_.HostRead();
  for (int d = 0; d < shape_.GetSize(); ++d) {
    MDECPP_VERIFY(extents[d] > 0, "Tensor shape extents must be positive");
  }
  BuildStrides();
}

DVector<int> TensorIndexer::LinearToMulti(int linear) const {
  ValidateLinearIndex(linear);
  UArray<int> result(GetNDims());
  int* out = result.HostWrite();
  const int* shape = shape_.HostRead();
  const int* strides = strides_.HostRead();
  for (int d = 0; d < GetNDims(); ++d) {
    out[d] = (linear / strides[d]) % shape[d];
  }
  return ToDVector(result);
}

int TensorIndexer::MultiToLinear(const DVector<int>& multi,
                                 MeshPadding padding) const {
  ValidateShape();
  MDECPP_VERIFY(multi.GetSize() == GetNDims(),
                "Multi-index dimension mismatch");
  const int* in = multi.HostRead();
  const int* shape = shape_.HostRead();
  const int* strides = strides_.HostRead();
  int linear = 0;
  for (int d = 0; d < GetNDims(); ++d) {
    const int value = ApplyPadding(in[d], shape[d], padding);
    if (value < 0) {
      return -1;
    }
    linear += value * strides[d];
  }
  return linear;
}

bool TensorIndexer::IsColumnMajor() {
  return std::is_same_v<DefaultLayout, LayoutLeft>;
}

void TensorIndexer::ValidateShape() const {
  MDECPP_VERIFY(shape_.GetSize() > 0, "Tensor shape has not been set");
}

void TensorIndexer::ValidateLinearIndex(int linear) const {
  ValidateShape();
  MDECPP_VERIFY(linear >= 0 && linear < size_, "Linear index out of bounds");
}

void TensorIndexer::BuildStrides() {
  strides_.SetSize(GetNDims());
  int* strides = strides_.HostWrite();
  const int* shape = shape_.HostRead();
  const int nd = GetNDims();

  if (IsColumnMajor()) {
    strides[0] = 1;
    for (int d = 1; d < nd; ++d) {
      CheckProduct(strides[d - 1], shape[d - 1]);
      strides[d] = strides[d - 1] * shape[d - 1];
    }
  } else {
    strides[nd - 1] = 1;
    for (int d = nd - 2; d >= 0; --d) {
      CheckProduct(strides[d + 1], shape[d + 1]);
      strides[d] = strides[d + 1] * shape[d + 1];
    }
  }

  size_ = 1;
  for (int d = 0; d < nd; ++d) {
    CheckProduct(size_, shape[d]);
    size_ *= shape[d];
  }
}

int TensorIndexer::ApplyPadding(int index, int extent, MeshPadding padding) {
  if (index >= 0 && index < extent) {
    return index;
  }
  if (padding == MeshPadding::kEmpty) {
    return -1;
  }
  return PositiveMod(index, extent);
}

int TensorIndexer::PositiveMod(int value, int modulus) {
  MDECPP_VERIFY(modulus > 0, "Modulus must be positive");
  int result = value % modulus;
  if (result < 0) {
    result += modulus;
  }
  return result;
}

void TensorIndexer::CheckProduct(int left, int right) {
  MDECPP_VERIFY(left <= std::numeric_limits<int>::max() / right,
                "Tensor shape product overflows int");
}

UArray<int> TensorIndexer::ToUArray(const DVector<int>& values) {
  UArray<int> result(values.GetSize());
  int* out = result.HostWrite();
  const int* in = values.HostRead();
  for (int i = 0; i < values.GetSize(); ++i) {
    out[i] = in[i];
  }
  return result;
}

DVector<int> TensorIndexer::ToDVector(const UArray<int>& values) {
  DVector<int> result(values.GetSize());
  int* out = result.HostWrite();
  const int* in = values.HostRead();
  for (int i = 0; i < values.GetSize(); ++i) {
    out[i] = in[i];
  }
  return result;
}

}  // namespace mdecpp
