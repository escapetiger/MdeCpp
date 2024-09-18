/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-09-18
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-09-18
 */

#ifndef MDE_UTILS_INDEX_MAP_H_
#define MDE_UTILS_INDEX_MAP_H_

#include <numeric>
#include <vector>

#include "cast.h"
#include "error.h"
#include "macros.h"
#include "mathext.h"
#include "meta.h"
#include "static_assert.h"

namespace mde {

template <std::integral _T> class IndexMapBase {
  virtual _T Forward(const _T rank, const _T *index_n) const = 0;
  virtual void Backward(const _T rank, const _T index_1, _T *index_n) const = 0;
};

/********************************************************************************
 * @brief n-index <-> 1-index
 *
 * @tparam _Style = {'C', 'F'}
 *
 * Denote n-index as (i_0, i_1 , ... , i_{n-1}) and
 * n-bound as (b_0, b_1, ... , b_{n-1}).
 *
 * 2D C-style:
 *  j = i_0*b_1+i_1
 *
 * 3D C-style:
 *  j = (b_2*i_0+i_1)*b_1+i_2
 *    = i_0*b_2*b_1+i_1*b_2+i_2
 *
 * nD C-style:
 *  j = ((i_0*b_{n-1}+i_1)*b_{n-2}+i_2)...+i_{n-2})*b_{n-2}+i_{n-1}
 *    = i_0*b_{n-1}*...*b_1+i_1*b_{n-2}*...*b_1+...+i_{n-1}
 *    = i_0*l_0+i_1*l_1+...+i_{n-1}*l_{n-1}
 *
 * 2D F-style:
 *  j = i_0+i_1*b_0
 *
 * 3D F-style:
 *  j = i_0+b_0*(i_1+b_1*i_2)
 *    = i_0+i_1*b_0+i_2*(b_1*b_0)
 *
 * nD F-style:
 *  j = i_0+b_0*(i_1+b_1*(i_2+...(i_{n-2}+b_{n-1}*i_{n-1})))
 *    = i_0+i_1*b_0+...+i_{n-1}*b_0*...*b_{n-1}
 *    = i_0*l_0+i_1*l_1+...+i_{n-1}*l_{n-1}
 *
 *******************************************************************************/
template <std::integral _T, char _Style = 'C'> class IndexMap;

template <std::integral _T> class IndexMap<_T, 'C'> : public IndexMapBase<_T> {
 public:
  IndexMap(const _T rank, const _T *bound)
      : bound_(bound, bound + rank), offset_(rank) {
    offset_[rank - 1] = 1;
    for (_T i = rank - 2; i >= 0; --i) {
      offset_[i] = bound[i + 1] * offset_[i + 1];
    }
  }

  _T Forward(const _T rank, const _T *index_n) const {
    MDE_THROW((rank != Cast<size_t, _T>::Map(offset_.size())),
              std::invalid_argument("index rank dismatches"));
    return std::inner_product(index_n, index_n + rank, offset_.begin(), 0);
  }

  void Backward(const _T rank, const _T index_1, _T *index_n) const {
    MDE_THROW((rank != Cast<size_t, _T>::Map(bound_.size())),
              std::invalid_argument("index rank dismatches"));
    _T tmp = index_1;
    for (_T i = rank - 1; i >= 0; --i) {
      index_n[i] = tmp % bound_[i];
      tmp /= bound_[i];
    }
  }

 private:
  std::vector<_T> bound_;
  std::vector<_T> offset_;
};

template <std::integral _T> class IndexMap<_T, 'F'> : public IndexMapBase<_T> {
 public:
  IndexMap(const _T rank, const _T *bound)
      : bound_(bound, bound + rank), offset_(rank) {
    offset_[0] = 1;
    for (_T i = 1; i < rank; ++i) {
      offset_[i] = bound[i - 1] * offset_[i - 1];
    }
  }

  _T Forward(const _T rank, const _T *index_n) const {
    MDE_THROW((rank != Cast<size_t, _T>::Map(offset_.size())),
              std::invalid_argument("index rank dismatches"));
    return std::inner_product(index_n, index_n + rank, offset_.begin(), 0);
  }

  void Backward(const _T rank, const _T index_1, _T *index_n) const {
    MDE_THROW((rank != Cast<size_t, _T>::Map(bound_.size())),
              std::invalid_argument("index rank dismatches"));
    _T tmp = index_1;
    for (_T i = 0; i < rank; ++i) {
      index_n[i] = tmp % bound_[i];
      tmp /= bound_[i];
    }
  }

 private:
  std::vector<_T> bound_;
  std::vector<_T> offset_;
};

/********************************************************************************
 * @brief n-index <-> 1-index, with \|index\|_{p} < bound.
 *
 * @tparam _Style = {'C', 'F'}
 *
 *******************************************************************************/
template <std::integral _T> class LpIndexMapBase : public IndexMapBase<_T> {
 protected:
  using Base = IndexMapBase<_T>;

 public:
  explicit LpIndexMapBase(const _T bound) : Base(), bound_(bound) {}

  _T Bound() const MDE_NOEXCEPT { return bound_; }

 protected:
  _T bound_;
};

template <std::integral _T, char _Style = 'C'> class LinfIndexMap;

template <std::integral _T>
class LinfIndexMap<_T, 'C'> : public LpIndexMapBase<_T> {
 protected:
  using Base = LpIndexMapBase<_T>;

 public:
  explicit LinfIndexMap(const _T bound) : Base(bound) {}

  _T Forward(const _T rank, const _T *index_n) const {
    _T result = 0;
    _T factor = 1;
    for (_T i = rank - 1; i >= 0; --i) {
      result += index_n[i] * factor;
      factor *= this->bound_;
    }
    return result;
  }

  void Backward(const _T rank, _T index_1, _T *index_n) const {
    for (_T i = rank - 1; i >= 0; --i) {
      index_n[i] = index_1 % this->bound_;
      index_1 /= this->bound_;
    }
  }
};

template <std::integral _T>
class LinfIndexMap<_T, 'F'> : public LpIndexMapBase<_T> {
 protected:
  using Base = LpIndexMapBase<_T>;

 public:
  explicit LinfIndexMap(const _T bound) : Base(bound) {}

  _T Forward(const _T rank, const _T *index_n) const {
    _T result = 0;
    _T factor = 1;
    for (_T i = 0; i < rank; ++i) {
      result += index_n[i] * factor;
      factor *= this->bound_;
    }
    return result;
  }

  void Backward(const _T rank, _T index_1, _T *index_n) const {
    for (_T i = 0; i < rank; ++i) {
      index_n[i] = index_1 % this->bound_;
      index_1 /= this->bound_;
    }
  }
};

template <std::integral _T, char _Style = 'C'> class L1IndexMap;

template <std::integral _T>
class L1IndexMap<_T, 'C'> : public LpIndexMapBase<_T> {
 protected:
  using Base = LpIndexMapBase<_T>;

 public:
  explicit L1IndexMap(const _T bound) : Base(bound) {}

  _T Forward(const _T rank, const _T *index_n) const {
    _T sum = std::accumulate(index_n, index_n + rank, 0);
    MDE_THROW(sum >= this->bound_, "invalid n-index");
    _T index_1 = 0;
    for (_T n = 0; n < sum; ++n) {
      index_1 += Binomial(n + rank - 1, rank - 1);
    }
    return index_1 + ForwardImpl(rank, sum, 0, index_n);
  }

  _T ForwardImpl(const _T rank, const _T sum, const _T offset,
                 const _T *index) const {
    if (offset == rank - 1) return 0;
    _T count = 0;
    for (_T i = 0; i < index[offset]; ++i) {
      count += Binomial(sum - i + rank - offset - 2, rank - offset - 2);
    }
    return count + ForwardImpl(rank, sum - index[offset], offset + 1, index);
  }

  void Backward(const _T rank, const _T index_1, _T *index_n) const {
    _T j0, j1, l;
    for (l = j0 = j1 = 0; l < this->bound_; ++l) {
      j0 = j1;
      j1 += mde::Binomial(l + rank - 1, rank - 1);
      if ((j0 <= index_1) && (index_1 < j1)) break;
    }
    MDE_THROW(index_1 >= j1, std::invalid_argument("invalid index"));
    BackwardImpl(rank, l, 0, index_1 - j0, index_n);
  }

  void BackwardImpl(const _T rank, const _T sum, const _T offset, _T index_1,
                    _T *index_n) const {
    if (offset == rank - 1) {
      index_n[offset] = sum;
      return;
    }
    _T n = 0;
    while (n <= sum) {
      _T count = Binomial(sum - n + rank - offset - 2, rank - offset - 2);
      if (index_1 < count) break;
      index_1 -= count;
      ++n;
    }

    index_n[offset] = n;

    BackwardImpl(rank, sum - n, offset + 1, index_1, index_n);
  }
};

template <std::integral _T>
class L1IndexMap<_T, 'F'> : public LpIndexMapBase<_T> {
 protected:
  using Base = LpIndexMapBase<_T>;

 public:
  explicit L1IndexMap(const _T bound) : Base(bound) {}

  _T Forward(const _T rank, const _T *index_n) const {
    _T sum = std::accumulate(index_n, index_n + rank, 0);
    MDE_THROW(sum >= this->bound_, "invalid n-index");
    _T index_1 = 0;
    for (_T n = 0; n < sum; ++n) {
      index_1 += Binomial(n + rank - 1, rank - 1);
    }
    return index_1 + ForwardImpl(rank, sum, rank - 1, index_n);
  }

  _T ForwardImpl(const _T rank, const _T sum, const _T offset,
                 const _T *index) const {
    if (offset == 0) return 0;
    _T count = 0;
    for (_T i = 0; i < index[offset]; ++i) {
      count += Binomial(sum - i + offset - 1, offset - 1);
    }
    return count + ForwardImpl(rank, sum - index[offset], offset - 1, index);
  }

  void Backward(const _T rank, const _T index_1, _T *index_n) const {
    _T j0, j1, l;
    for (l = j0 = j1 = 0; l < this->bound_; ++l) {
      j0 = j1;
      j1 += mde::Binomial(l + rank - 1, rank - 1);
      if ((j0 <= index_1) && (index_1 < j1)) break;
    }
    MDE_THROW(index_1 >= j1, std::invalid_argument("invalid index"));
    BackwardImpl(rank, l, rank - 1, index_1 - j0, index_n);
  }

  void BackwardImpl(const _T rank, const _T sum, const _T offset, _T index_1,
                    _T *index_n) const {
    if (offset == 0) {
      index_n[offset] = sum;
      return;
    }
    _T n = 0;
    while (n <= sum) {
      _T count = Binomial(sum - n + offset - 1, offset - 1);
      if (index_1 < count) break;
      index_1 -= count;
      ++n;
    }

    index_n[offset] = n;

    BackwardImpl(rank, sum - n, offset - 1, index_1, index_n);
  }
};

}  // namespace mde

#endif  // MDE_UTILS_INDEX_MAP_H_
