// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: random/prime.h
// Author: Yi Cai
// Date: 2025-11-10
// ============================================================================

#ifndef RANDOM_PRIME_H_
#define RANDOM_PRIME_H_

#include <cmath>

namespace mde {

template <typename Integer>
class Prime {
 public:
  // Getters
  Integer* Cache() noexcept { return cache_; }
  const Integer* Cache() const noexcept { return cache_; }
  Integer* CacheSum() noexcept { return cache_sum_; }
  const Integer* CacheSum() const noexcept { return cache_sum_; }
  Integer CacheSize() const noexcept { return cache_size_; }
  Integer CacheCapacity() const noexcept { return cache_capacity_; }

  // Public method to access the singleton instance of Prime
  static Prime& Get() {
    static Prime instance;
    return instance;
  }

  // Find the nth prime, optionally caching the found primes
  Integer Find(Integer n, bool enable_cache = true) {
    // If cache is enabled and the prime is already cached, return it
    if (enable_cache && n <= cache_size_) {
      return cache_[n - 1];
    }

    // Start with an estimated upper bound using the prime number theorem
    Integer limit = EstimateUpperBound(n);

    while (true) {
      // Allocate sieve array dynamically
      bool* sieve = new bool[limit + 1];
      for (Integer i = 0; i <= limit; ++i) {
        sieve[i] = true;
      }
      sieve[0] = sieve[1] = false;  // 0 and 1 are not prime

      // Sieve of Eratosthenes
      for (Integer i = 2; i * i <= limit; ++i) {
        if (sieve[i]) {
          for (Integer j = i * i; j <= limit; j += i) {
            sieve[j] = false;
          }
        }
      }

      // Collect all primes
      Integer* primes = new Integer[limit];  // max primes we can store
      Integer prime_count = 0;

      for (Integer i = 2; i <= limit; ++i) {
        if (sieve[i]) {
          if (prime_count < n) {
            primes[prime_count++] = i;
          }
        }
      }

      // If we have enough primes, return the nth prime
      if (prime_count >= n) {
        Integer result = primes[n - 1];

        // Cache primes if necessary
        if (enable_cache) {
          // Double the size of the cache if necessary
          while (cache_size_ + prime_count > cache_capacity_) {
            cache_capacity_ *= 2;
            Integer* new_cache = new Integer[cache_capacity_];
            Integer* new_cache_sum = new Integer[cache_capacity_];
            for (Integer i = 0; i < cache_size_; ++i) {
              new_cache[i] = cache_[i];
              new_cache_sum[i] = cache_sum_[i];
            }
            delete[] cache_;
            delete[] cache_sum_;
            cache_ = new_cache;
            cache_sum_ = new_cache_sum;
          }

          // Copy the newly found primes to the cache and caculate the new sum
          for (Integer i = 0; i < prime_count; ++i) {
            cache_[cache_size_] = primes[i];
            cache_sum_[cache_size_] = cache_sum_[cache_size_ - 1] + primes[i];
            ++cache_size_;
          }
        }

        // Cleanup memory before returning
        delete[] sieve;
        delete[] primes;

        return result;
      } else {
        // Double the limit and try again if not enough primes were found
        limit *= 2;

        // Cleanup memory for next iteration
        delete[] sieve;
        delete[] primes;
      }
    }
  }

 private:
  // Private constructor to prevent multiple instances of the singleton
  Prime()
      : cache_(new Integer[32]),
        cache_sum_(new Integer[32]),
        cache_size_(0),
        cache_capacity_(32) {
    cache_sum_[0] = 0;
  }

  // Private destructor to clean up cache_
  ~Prime() { delete[] cache_; }

  // Copy constructor and assignment operator are deleted to prevent copying
  Prime(const Prime&) = delete;
  Prime& operator=(const Prime&) = delete;

  Integer* cache_;          // Cache to store found primes
  Integer* cache_sum_;      // Cache to store the sum of found primes
  Integer cache_size_;      // Current size of cached primes
  Integer cache_capacity_;  // Current capacity of cache

  // Estimate upper bound for nth prime using the prime number theorem
  Integer EstimateUpperBound(Integer n) {
    if (n < 6) {
      return 15;
    }
    return static_cast<Integer>(n * (std::log(n) + std::log(std::log(n))));
  }
};

}  // namespace mde

#endif  // RANDOM_PRIME_H_
