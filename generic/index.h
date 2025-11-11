// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/index.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INDEX_H_
#define MDECPP_INDEX_H_

/// @file index.h
/// @brief Multi-dimensional index iterators for array traversal

#include <algorithm>

#include "generic/globals.h"
#include "generic/error.h"
#include "generic/numeric.h"
#include "generic/uarray.h"

namespace mdecpp {

/// @brief Multi-dimensional index iterator
/// @tparam Style = {'C', 'F'}
/// @note Storage order:
///   - In C-style, indices generated with shape (2, 3) are
///     (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)
///   - In F-style, indices generated with shape (2, 3) are
///     (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)
template <char Style = 'F'>
class IndexIterator {
 public:
  // Construct with UArray shape
  explicit IndexIterator(const UArray<int>& shape)
      : count_(0),
        index_(shape.GetSize()),
        shape_(shape.GetSize()),
        n_dims_(shape.GetSize()) {
    Reset();
    SetShape(shape);
  }

  // Construct with uniform shape
  IndexIterator(int n_dims, int shape)
      : count_(0), index_(n_dims), shape_(n_dims), n_dims_(n_dims) {
    Reset();
    SetShape(n_dims, shape);
  }

  IndexIterator(const IndexIterator& src) = delete;

  IndexIterator(IndexIterator&& src) = delete;

  IndexIterator& operator=(const IndexIterator& src) = delete;

  IndexIterator& operator=(IndexIterator&& src) = delete;

  void Reset() noexcept {
    count_ = 0;
    for (int i = 0; i < n_dims_; i++) {
      index_[i] = 0;
    }
  }

  void SetShape(const UArray<int>& extent) {
    MDECPP_VERIFY(n_dims_ == extent.GetSize(), "index n_dims dismatch");
    for (int i = 0; i < n_dims_; i++) {
      shape_[i] = extent[i];
    }
    limit_ = Product<int>{}(n_dims_, extent_.GetData());
  }

  void SetShape(int n_dims, int shape) {
    MDECPP_VERIFY(n_dims_ == n_dims, "index n_dims dismatch");
    for (int i = 0; i < n_dims; i++) {
      shape_[i] = shape;
    }
    limit_ = Pow<int>(shape, n_dims);
  }

  int GetCount() const noexcept { return count_; }

  int GetLimit() const noexcept { return limit_; }

  bool IsExhausted() const noexcept { return (count_ >= limit_); }

  UArray<int>& GetIndex() noexcept { return index_; }

  const UArray<int>& GetIndex() const noexcept { return index_; }

  UArray<int>& GetShape() noexcept { return shape_; }

  const UArray<int>& GetShape() const noexcept { return shape_; }

  int GetNDims() const noexcept { return n_dims_; }

  // Pre-increment operator (++it)
  IndexIterator& operator++() {
    Increment();
    return *this;
  }

  // Post-increment operator deleted (use pre-increment instead)
  IndexIterator operator++(int) = delete;

  IndexIterator& operator*() noexcept { return *this; }

  const IndexIterator& operator*() const noexcept { return *this; }

  IndexIterator* operator->() noexcept { return this; }

  const IndexIterator* operator->() const noexcept { return this; }

 private:
  int count_;
  int limit_;
  UArray<int> index_;
  UArray<int> shape_;
  int n_dims_;

  void Increment() {
    if constexpr (Style == 'F') {
      // F-style: increment from first dimension
      MDECPP_VERIFY(index_[n_dims_ - 1] < shape_[n_dims_ - 1],
                    "index out of range");

      int i = 0;

      // increment
      ++index_[0];

      // carry
      while (index_[i] == shape_[i]) {
        // overflow, we're done
        if (i == n_dims_ - 1) {
          ++count_;
          return;
        }

        index_[i++] = 0;
        ++index_[i];
      }

      ++count_;
    } else {
      // C-style: increment from last dimension
      MDECPP_VERIFY(index_[0] < shape_[0], "index out of range");
      int i = n_dims_ - 1;

      // increment
      ++index_[n_dims_ - 1];

      // carry
      while (index_[i] == shape_[i]) {
        // overflow, we're done
        if (i == 0) {
          ++count_;
          return;
        }

        index_[i--] = 0;
        ++index_[i];
      }

      ++count_;
    }
  }
};

/// @brief n-index <-> 1-index
///
/// @tparam Style = {'C', 'F'}
///
/// @note Denote multi-index as (i_0, i_1 , ... , i_{n-1}) with
/// n-bound (b_0, b_1, ... , b_{n-1}).
///   - 2D C-style: j = i_0*b_1+i_1
///   - 2D F-style: j = i_0+i_1*b_0
///   - 3D C-style: j = (b_2*i_0+i_1)*b_1+i_2 = i_0*b_2*b_1+i_1*b_2+i_2
///   - 3D F-style: j = i_0+b_0*(i_1+b_1*i_2) = i_0+i_1*b_0+i_2*(b_1*b_0)
///   - nD C-style:
///        j = ((i_0*b_{n-1}+i_1)*b_{n-2}+i_2)...+i_{n-2})*b_{n-2}+i_{n-1}
///          = i_0*b_{n-1}*...*b_1+i_1*b_{n-2}*...*b_1+...+i_{n-1}
///          = i_0*l_0+i_1*l_1+...+i_{n-1}*l_{n-1}
///   - nD F-style:
///        j = i_0+b_0*(i_1+b_1*(i_2+...(i_{n-2}+b_{n-1}*i_{n-1})))
///          = i_0+i_1*b_0+...+i_{n-1}*b_0*...*b_{n-1}
///          = i_0*l_0+i_1*l_1+...+i_{n-1}*l_{n-1}
template <char Style = 'F'>
class IndexMap {
 public:
  explicit IndexMap(const UArray<int>& shape)
      : shape_(shape), stride_(shape.GetSize()) {
    const int N = shape.GetSize();
    if constexpr (Style == 'C') {
      stride_[N - 1] = 1;
      for (int i = N - 2; i >= 0; --i) {
        stride_[i] = shape[i + 1] * stride_[i + 1];
      }
    } else if constexpr (Style == 'F') {
      stride_[0] = 1;
      for (int i = 1; i < N; ++i) {
        stride_[i] = shape[i - 1] * stride_[i - 1];
      }
    }
  }

  int MultiToLinear(const UArray<int>& m) const {
    const int N = shape_.GetSize();
    int result = 0;
    for (int i = 0; i < N; ++i) {
      result += m[i] * stride_[i];
    }
    return result;
  }

  UArray<int> LinearToMulti(int l) const {
    const int N = shape_.GetSize();
    UArray<int> m(N);
    int tmp = l;
    if constexpr (Style == 'C') {
      for (int i = N - 1; i >= 0; --i) {
        m[i] = tmp % shape_[i];
        tmp /= shape_[i];
      }
    } else if constexpr (Style == 'F') {
      for (int i = 0; i < N; ++i) {
        m[i] = tmp % shape_[i];
        tmp /= shape_[i];
      }
    }
  }

  int GetNDims() const { return shape_.GetSize(); }

  UArray<int>& GetShape() { return shape_; }

  const UArray<int>& GetShape() const { return shape_; }

  UArray<int>& GetStride() { return stride_; }

  const UArray<int>& GetStride() const { return stride_; }

 private:
  UArray<int> shape_;
  UArray<int> stride_;
};

}  // namespace mdecpp

#endif  // MDECPP_INDEX_H_
