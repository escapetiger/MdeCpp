/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-01
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-01
 */

#ifndef MDE_UTILS_INDEX_ITERATOR_H_
#define MDE_UTILS_INDEX_ITERATOR_H_

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "./cast.h"
#include "./error.h"
#include "./macros.h"
#include "./mathext.h"
#include "./static_assert.h"

namespace mde {

/********************************************************************************
 * @brief Multi-dimensional index iterator.
 *
 * In C-style, indices generated with 2-bound (2, 3) are
 *
 *   (0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)
 *
 * In F-style, indices generated with 2-bound (2, 3) are
 *
 *   (0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)
 *
 *******************************************************************************/
template <std::integral _T, char _Style> struct IndexIncrementOperator {
  static void Increment(const int rank, const _T *bound, _T *index, _T *order);
};

template <std::integral _T> struct IndexIncrementOperator<_T, 'C'> {
  static void Increment(const int rank, const _T *bound, _T *index, _T *count) {
    MDE_THROW(index[0] >= bound[0], std::out_of_range("invalid increment"));
    _T i = rank - 1;

    // increment
    ++index[rank - 1];

    // carry
    while (index[i] == bound[i]) {
      // overflow, we're done
      if (i == 0) {
        ++(*count);
        return;
      }

      index[i--] = 0;
      ++index[i];
    }

    ++(*count);
  }
};

template <std::integral _T> struct IndexIncrementOperator<_T, 'F'> {
  static void Increment(const int rank, const _T *bound, _T *index, _T *count) {
    MDE_THROW((index[rank - 1] >= bound[rank - 1]),
              std::out_of_range("invalid increment"));
    _T i = 0;

    // increment
    ++index[0];

    // carry
    while (index[i] == bound[i]) {
      // overflow, we're done
      if (i == rank - 1) {
        ++(*count);
        return;
      }

      index[i++] = 0;
      ++index[i];
    }

    ++(*count);
  }
};

template <std::integral _T> class IndexIteratorBase {
 public:
  explicit IndexIteratorBase(int limit = 0) : count_(0), limit_(limit) {}

  IndexIteratorBase(const IndexIteratorBase &src) = delete;

  IndexIteratorBase(IndexIteratorBase &&src) = delete;

  IndexIteratorBase &operator=(const IndexIteratorBase &src) = delete;

  IndexIteratorBase &operator=(IndexIteratorBase &&src) = delete;

  void Reset() MDE_NOEXCEPT { count_ = 0; }

  _T Count() const MDE_NOEXCEPT { return count_; }

  _T Limit() const MDE_NOEXCEPT { return limit_; }

  bool Exhausted() const MDE_NOEXCEPT { return (count_ >= limit_); }

  IndexIteratorBase &operator*() MDE_NOEXCEPT { return *this; }

  const IndexIteratorBase &operator*() const MDE_NOEXCEPT { return *this; }

  IndexIteratorBase *operator->() MDE_NOEXCEPT { return this; }

  const IndexIteratorBase *operator->() const MDE_NOEXCEPT { return this; }

 protected:
  _T count_;
  _T limit_;
};

template <std::integral _T, char _Style = 'C'>
class IndexIterator : public IndexIteratorBase<_T> {
 private:
  using Base = IndexIteratorBase<_T>;

 public:
  explicit IndexIterator(const std::vector<_T> &bound)
      : Base(),
        index_(bound.size(), 0),
        bound_(bound),
        rank_(SizeToInt::Map(bound.size())) {
    Reset();
    SetBound(bound);
  }

  explicit IndexIterator(const int rank, const _T *bound)
      : Base(), index_(rank, 0), bound_(bound, bound + rank), rank_(rank) {
    Reset();
    SetBound(rank, bound);
  }

  explicit IndexIterator(const int rank, const _T bound)
      : Base(), index_(rank, 0), bound_(rank, bound), rank_(rank) {
    Reset();
    SetBound(bound);
  }

  void Reset() {
    Base::Reset();
    std::fill(index_.begin(), index_.end(), 0);
  }

  void SetBound(const std::vector<_T> &bound) {
    rank_ = SizeToInt::Map(bound.size());
    std::copy(bound.begin(), bound.end(), bound_.begin());
    this->limit_ =
        std::accumulate(bound.begin(), bound.end(), 1, std::multiplies<>());
  }

  void SetBound(const int rank, const _T *bound) {
    rank_ = rank;
    std::copy(bound, bound + rank, bound_.begin());
    this->limit_ = std::accumulate(bound, bound + rank, 1, std::multiplies<>());
  }

  void SetBound(const int rank, const _T bound) {
    rank_ = rank;
    std::fill(bound_.begin(), bound_.end(), bound);
    this->limit_ = Pow(bound, rank);
  }

  _T Index(int d) const MDE_NOEXCEPT { return index_[d]; }

  std::vector<_T> &Index() MDE_NOEXCEPT { return index_; }

  const std::vector<_T> &Index() const MDE_NOEXCEPT { return index_; }

  _T Bound(int d) const MDE_NOEXCEPT { return bound_[d]; }

  std::vector<_T> &Bound() MDE_NOEXCEPT { return bound_; }

  const std::vector<_T> &Bound() const MDE_NOEXCEPT { return bound_; }

  int Rank() const MDE_NOEXCEPT { return rank_; }

  void Increment() {
    IndexIncrementOperator<_T, _Style>::Increment(rank_, bound_.data(),
                                                  index_.data(), &this->count_);
  }

  IndexIterator &operator++() {
    Increment();
    return *this;
  }

  IndexIterator operator++(int) {
    IndexIterator tmp = *this;
    ++(*this);
    return tmp;
  }

 protected:
  std::vector<_T> index_;
  std::vector<_T> bound_;
  int rank_;
};

template <std::integral _T, int _Rank, char _Style = 'C'>
class StackIndexIterator : public IndexIteratorBase<_T> {
  MDE_STATIC_ASSERT_STRICT_LOWER_BOUND(_Rank, 0);

 private:
  using Base = IndexIteratorBase<_T>;

 public:
  explicit StackIndexIterator(const std::array<_T, _Rank> &bound) : Base() {
    Reset();
    SetBound(bound);
  }

  explicit StackIndexIterator(const _T (&bound)[_Rank]) : Base() {
    Reset();
    SetBound(bound);
  }

  explicit StackIndexIterator(const _T bound) : Base() {
    Reset();
    SetBound(bound);
  }

  void Reset() {
    Base::Reset();
    std::fill(index_.begin(), index_.end(), 0);
  }

  void SetBound(const std::array<_T, _Rank> &bound) {
    std::copy(bound.begin(), bound.end(), bound_.begin());
    this->limit_ =
        std::accumulate(bound.begin(), bound.end(), 1, std::multiplies<>());
  }

  void SetBound(const _T (&bound)[_Rank]) {
    std::copy(bound, bound + _Rank, bound_.begin());
    this->limit_ =
        std::accumulate(bound, bound + _Rank, 1, std::multiplies<>());
  }

  void SetBound(const _T bound) {
    std::fill(bound_.begin(), bound_.end(), bound);
    this->limit_ = Pow(bound, _Rank);
  }

  _T Index(int d) const MDE_NOEXCEPT { return index_[d]; }

  std::array<_T, _Rank> &Index() MDE_NOEXCEPT { return index_; }

  const std::array<_T, _Rank> &Index() const MDE_NOEXCEPT { return index_; }

  _T Bound(int d) const MDE_NOEXCEPT { return bound_[d]; }

  std::array<_T, _Rank> &Bound() MDE_NOEXCEPT { return bound_; }

  const std::array<_T, _Rank> &Bound() const MDE_NOEXCEPT { return bound_; }

  constexpr int Rank() const MDE_NOEXCEPT { return _Rank; }

  void Increment() {
    IndexIncrementOperator<_T, _Style>::Increment(_Rank, bound_.data(),
                                                  index_.data(), &this->count_);
  }

  StackIndexIterator &operator++() {
    Increment();
    return *this;
  }

  StackIndexIterator operator++(int) {
    StackIndexIterator tmp = *this;
    ++(*this);
    return tmp;
  }

 protected:
  std::array<_T, _Rank> index_;
  std::array<_T, _Rank> bound_;
};

}  // namespace mde

#endif  // MDE_UTILS_INDEX_ITERATOR_H_
