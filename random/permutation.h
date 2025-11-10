// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: random/permutation.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_PERMUTATION_H_
#define MDECPP_PERMUTATION_H_

#include <algorithm>

#include "generic/error.h"
#include "random/prime.h"

namespace mdecpp {

template <typename T>
T RadicalInverse(int base, int value) {
  MDECPP_VERIFY(base >= 2, "base must be >= 2");
  const T inv_base = 1 / static_cast<T>(base);
  T inv_base_n = 1;
  int inverse = 0;
  for (int n; value > 0; value = n) {
    n = value / base;
    int d = static_cast<int>(value - n * base);
    inverse = inverse * base + d;
    inv_base_n *= inv_base;
  }
  return static_cast<T>(inverse) * inv_base_n;
}

template <typename T>
T RadicalInverseScrambled(int base, const int* perm, int value) {
  MDECPP_VERIFY(base >= 2, "base must be >= 2");
  const T inv_base = 1. / static_cast<T>(base);
  T inv_base_n = 1.;
  int inverse = 0;
  for (int n, d; value > 0; value = n) {
    n = value / base;
    d = value % base;
    inverse = inverse * base + perm[d];
    inv_base_n *= inv_base;
  }
  return static_cast<T>(inverse) * inv_base_n;
}

template <typename T>
T RadicalInverse(int dim, int base, const int* perm, int value) {
  // Halton & Hammersley sequences for bases 2 and 3 exhibit reasonably good
  // distribution and don't need to be scrambled.
  if (dim == 0) {
    return RadicalInverse<T>(2, value);
  } else if (dim == 1) {
    return RadicalInverse<T>(3, value);
  } else {
    return RadicalInverseScrambled<T>(Prime<int>::Get().Find(dim + 1), perm,
                                      value);
  }
}

class LowDiscrepencyPermutation {
 public:
  int* Cache() noexcept { return cache_; }
  const int* Cache() const noexcept { return cache_; }
  static LowDiscrepencyPermutation& Get() {
    static LowDiscrepencyPermutation instance;
    return instance;
  }

 private:
  int* cache_;

  LowDiscrepencyPermutation() {
    Prime& p = Prime::Get();
    int* primes = p.Cache();
    int* prime_sums = p.CacheSum();
    int prime_count = p.CacheSize();
    cache_ = new int[prime_sums[prime_count - 1]];

    int* offset = cache_;
    for (int i = 0; i < prime_count; ++i) {
      const int pi = primes[i];
      for (int j = 0; j < pi; ++j) {
        offset[j] = j;
      }
      if (i >= 2) {
        std::random_shuffle(offset + 1, offset + pi);
      }
      offset += pi;
    }
  }

  ~LowDiscrepencyPermutation() { delete[] cache_; }

  LowDiscrepencyPermutation(const LowDiscrepencyPermutation&) = delete;

  LowDiscrepencyPermutation(LowDiscrepencyPermutation&&) = delete;
};

}  // namespace mdecpp

#endif  // MDECPP_PERMUTATION_H_
