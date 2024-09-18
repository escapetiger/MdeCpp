/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-13
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-13
 */

#ifndef MDE_RANDOM_PRIME_H_
#define MDE_RANDOM_PRIME_H_

#include <algorithm>
#include <vector>

namespace mde {

namespace random {

template <std::integral _T> class Prime {
 public:
  Prime(const Prime&) = delete;
  Prime(Prime&&) = delete;
  std::vector<_T>& Buffer() { return buffer_; }
  const std::vector<_T>& Buffer() const { return buffer_; }
  std::vector<_T>& SumBuffer() { return sum_buffer_; }
  const std::vector<_T>& SumBuffer() const { return sum_buffer_; }
  static Prime<_T>& Get() {
    static Prime<_T> instance;
    return instance;
  }
  static _T Find(_T n, bool cached = false) {
    auto& buffer = Get().Buffer();
    if (!buffer.empty() && static_cast<_T>(buffer.size()) >= n)
      return buffer[n - 1];

    auto& sum_buffer = Get().SumBuffer();
    if (cached) {
      buffer.clear();
      buffer.reserve(n);
      sum_buffer.clear();
      sum_buffer.reserve(n + 1);
      sum_buffer.push_back(0);
    }
    if (n >= 1) {
      if (cached) {
        buffer.push_back(2);
        sum_buffer.push_back(2);
      }
      if (n == 1) return 2;
    }
    if (n >= 2) {
      if (cached) {
        buffer.push_back(3);
        sum_buffer.push_back(5);
      }
      if (n == 2) return 3;
    }

    _T limit = EstimateUpperBound(n);
    _T sqrt_limit = std::sqrt(limit);

    // Get all primes up to sqrt(limit)
    std::vector<_T> primes = SimpleSieve(sqrt_limit);

    // Segmented sieve
    _T low = sqrt_limit + 1;
    _T high = limit;

    std::vector<bool> is_prime(high - low + 1, true);

    for (_T prime : primes) {
      _T lo_limit = std::max(prime * prime, (low + prime - 1) / prime * prime);
      for (_T j = lo_limit; j <= high; j += prime) is_prime[j - low] = false;
    }

    // Count primes and find the n-th one
    _T i;
    _T count = static_cast<_T>(primes.size());
    for (i = low; i <= high && (count < n); ++i) {
      if (is_prime[i - low]) {
        ++count;
        if (cached) {
          buffer.push_back(i);
          sum_buffer.push_back(sum_buffer.back() + i);
        }
      }
    }

    return i;
  }

 private:
  std::vector<_T> buffer_;
  std::vector<_T> sum_buffer_;
  Prime() = default;

  static _T EstimateUpperBound(_T n) {
    if (n < 6) {
      return 15;
    }
    return static_cast<_T>(n * (std::log(n) + std::log(std::log(n))));
  }

  static std::vector<_T> SimpleSieve(_T limit) {
    std::vector<bool> is_prime(limit + 1, true);
    std::vector<_T> primes;
    is_prime[0] = is_prime[1] = false;

    for (_T p = 2; p <= limit; ++p) {
      if (is_prime[p]) {
        primes.push_back(p);
        for (_T i = p * p; i <= limit; i += p) {
          is_prime[i] = false;
        }
      }
    }

    return primes;
  }
};

}  // namespace random

}  // namespace mde

#endif  // MDE_RANDOM_PRIME_H_
