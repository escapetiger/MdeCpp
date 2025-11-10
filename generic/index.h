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

/********************************************************************************
 * @brief Multi-dimensional index iterator.
 *
 * In C-style, indices generated with 2-extent (2, 3) are
 *
 *   (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)
 *
 * In F-style, indices generated with 2-extent (2, 3) are
 *
 *   (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)
 *
 *******************************************************************************/
template <char Style = 'C'>
class IndexIterator {
 public:
  // Construct with UArray shape
  explicit IndexIterator(const UArray<int>& shape)
      : count_(0),
        index_(shape.Size()),
        shape_(shape.Size()),
        n_dims_(shape.Size()) {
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
    MDECPP_VERIFY(n_dims_ == extent.Size(), "index n_dims dismatch");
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

  int Count() const noexcept { return count_; }

  int Limit() const noexcept { return limit_; }

  bool Exhausted() const noexcept { return (count_ >= limit_); }

  int* Index() noexcept { return index_.GetData(); }

  const int* Index() const noexcept { return index_.GetData(); }

  int* extent() noexcept { return shape_.GetData(); }

  const int* extent() const noexcept { return shape_.GetData(); }

  int n_dims() const noexcept { return n_dims_; }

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

}  // namespace mdecpp

#endif  // MDECPP_INDEX_H_
