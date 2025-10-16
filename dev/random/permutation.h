// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: random/permutation.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef RANDOM_PERMUTATION_H_
#define RANDOM_PERMUTATION_H_

#include <algorithm>

#include "utilities/error.h"
#include "random/prime.h"

namespace mde {

template <typename Real>
Real RadicalInverse(int base, int value) {
#ifndef MDE_USE_EXCEPTIONS
  MDE_ASSERT(base >= 2, "base must be >= 2");
#else
  MDE_THROW(base < 2, "base must be >= 2");
#endif
  const Real inv_base = 1 / static_cast<Real>(base);
  Real inv_base_n = 1;
  int inverse = 0;
  for (int n; value > 0; value = n) {
    n = value / base;
    int d = static_cast<int>(value - n * base);
    inverse = inverse * base + d;
    inv_base_n *= inv_base;
  }
  return static_cast<Real>(inverse) * inv_base_n;
}

template <typename Real>
Real RadicalInverseScrambled(int base, const int* perm, int value) {
#ifndef MDE_USE_EXCEPTIONS
  MDE_ASSERT(base >= 2, "base must be >= 2");
#else
  MDE_THROW(base < 2, "base must be >= 2");
#endif
  const Real inv_base = 1. / static_cast<Real>(base);
  Real inv_base_n = 1.;
  int inverse = 0;
  for (int n, d; value > 0; value = n) {
    n = value / base;
    d = value % base;
    inverse = inverse * base + perm[d];
    inv_base_n *= inv_base;
  }
  return static_cast<Real>(inverse) * inv_base_n;
}

template <typename Real>
Real RadicalInverse(int dim, int base, const int* perm, int value) {
  // Halton & Hammersley sequences for bases 2 and 3 exhibit reasonably good
  // distribution and don't need to be scrambled.
  if (dim == 0) {
    return RadicalInverse<Real>(2, value);
  } else if (dim == 1) {
    return RadicalInverse<Real>(3, value);
  } else {
    return RadicalInverseScrambled<Real>(Prime<int>::Get().Find(dim + 1),
                                         perm, value);
  }
}

template <typename Integer>
class LowDiscrepencyPermutation {
 public:
  Integer* Cache() noexcept { return cache_; }
  const Integer* Cache() const noexcept { return cache_; }
  static LowDiscrepencyPermutation<Integer>& Get() {
    static LowDiscrepencyPermutation<Integer> instance;
    return instance;
  }

 private:
  Integer* cache_;

  LowDiscrepencyPermutation() {
    Prime<Integer>& p = Prime<Integer>::Get();
    Integer* primes = p.Cache();
    Integer* prime_sums = p.CacheSum();
    Integer prime_count = p.CacheSize();
    cache_ = new Integer[prime_sums[prime_count - 1]];

    Integer* offset = cache_;
    for (int i = 0; i < prime_count; ++i) {
      const Integer pi = primes[i];
      for (Integer j = 0; j < pi; ++j) {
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

}  // namespace mde

#endif  // RANDOM_PERMUTATION_H_
