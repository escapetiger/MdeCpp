/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-13
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-13
 */

#ifndef MDE_RANDOM_PERMUTATION_H_
#define MDE_RANDOM_PERMUTATION_H_

#include <vector>

#include "prime.h"

namespace mde {

namespace random {

template <std::floating_point _T> _T RadicalInverse(int base, int value) {
  assert(base >= 2 && "base must be >= 2");
  const _T inv_base = 1 / static_cast<_T>(base);
  _T inv_base_n = 1;
  int inverse = 0;
  for (int n; value > 0; value = n) {
    n = value / base;
    int d = static_cast<int>(value - n * base);
    inverse = inverse * base + d;
    inv_base_n *= inv_base;
  }
  return static_cast<_T>(inverse) * inv_base_n;
}

template <std::floating_point _T>
_T RadicalInverseScrambled(int base, const int* perm, int value) {
  assert(base >= 2 && "base must be >= 2");
  const _T inv_base = 1. / static_cast<_T>(base);
  _T inv_base_n = 1.;
  int inverse = 0;
  for (int n, d; value > 0; value = n) {
    n = value / base;
    d = value % base;
    inverse = inverse * base + perm[d];
    inv_base_n *= inv_base;
  }
  return static_cast<_T>(inverse) * inv_base_n;
}

template <std::floating_point _T>
_T RadicalInverse(int dim, int base, const int* permutation, int value) {
  // Halton & Hammersley sequences for bases 2 and 3 exhibit reasonably good
  // distribution and don't need to be scrambled.
  if (dim == 0) {
    return RadicalInverse<_T>(2, value);
  } else if (dim == 1) {
    return RadicalInverse<_T>(3, value);
  } else {
    return RadicalInverseScrambled<_T>(Prime<int>::Find(dim + 1), permutation,
                                       value);
  }
}

template <std::integral _T> class LowDiscrepencyPermutation {
 public:
  LowDiscrepencyPermutation(const LowDiscrepencyPermutation&) = delete;
  LowDiscrepencyPermutation(LowDiscrepencyPermutation&&) = delete;
  std::vector<_T>& Buffer() { return buffer_; }
  const std::vector<_T>& Buffer() const { return buffer_; }
  static LowDiscrepencyPermutation<_T>& Get() {
    static LowDiscrepencyPermutation<_T> instance;
    return instance;
  }

 private:
  std::vector<_T> buffer_;
  LowDiscrepencyPermutation() {
    const Prime<_T>& p = Prime<_T>::Get();
    buffer_.resize(p.SumBuffer().back());
    _T* offset = buffer_.data();
    for (int i = 0; i < p.Buffer().size(); ++i) {
      const _T pi = p.Buffer()[i];
      for (_T j = 0; j < pi; ++j) offset[j] = j;
      if (i >= 2) std::random_shuffle(offset + 1, offset + pi);
      offset += pi;
    }
  }
};

}  // namespace random

}  // namespace mde

#endif  // MDE_RANDOM_PERMUTATION_H_
