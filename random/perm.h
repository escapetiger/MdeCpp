// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: random/perm.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_PERM_H_
#define MDECPP_PERM_H_

#include <algorithm>
#include <cmath>

#include "generic/error.h"

namespace mdecpp {

// ============================================================================
// Prime Number Generator
// ============================================================================

/// @brief Singleton class for prime number generation and caching
///
/// This class implements the Sieve of Eratosthenes algorithm to efficiently
/// find prime numbers and cache them for repeated use. It uses lazy evaluation
/// and automatic cache expansion to handle arbitrarily large prime searches.
///
/// The Prime class maintains an internal cache of found primes and their
/// cumulative sums, which is particularly useful for quasi-random sequence
/// generation (e.g., Halton, Hammersley sequences).
///
/// @note This is a singleton class - use Prime::Get() to access the instance.
/// @note Cache uses 1-based indexing: cache_[n] stores the nth prime,
///       cache_sum_[n] stores the sum of the first n primes.
///
/// ## Example Usage
/// @code
/// // Get the 100th prime number
/// int p = Prime::Get().Find(100);
///
/// // Access cached primes (1-indexed)
/// const int* primes = Prime::Get().Cache();
/// int count = Prime::Get().CacheSize();
/// int first_prime = primes[1];   // Returns 2
/// int second_prime = primes[2];  // Returns 3
/// @endcode
class Prime {
 public:
  /// @brief Get pointer to cached prime numbers (1-indexed array)
  /// @return Pointer to array of cached primes
  int* Cache() noexcept { return cache_; }

  /// @brief Get const pointer to cached prime numbers (1-indexed array)
  /// @return Const pointer to array of cached primes
  const int* Cache() const noexcept { return cache_; }

  /// @brief Get pointer to cumulative sum of cached primes (1-indexed array)
  /// @return Pointer to array of cumulative sums
  int* CacheSum() noexcept { return cache_sum_; }

  /// @brief Get const pointer to cumulative sum of cached primes (1-indexed)
  /// @return Const pointer to array of cumulative sums
  const int* CacheSum() const noexcept { return cache_sum_; }

  /// @brief Get number of primes currently cached
  /// @return Number of cached primes
  int CacheSize() const noexcept { return cache_size_; }

  /// @brief Get current cache capacity
  /// @return Current capacity of cache arrays
  int CacheCapacity() const noexcept { return cache_capacity_; }

  /**
   * @brief Access the singleton instance
   * @return Reference to the Prime singleton
   */
  static Prime& Get() {
    static Prime instance;
    return instance;
  }

  /**
   * @brief Find the nth prime number
   *
   * Uses the Sieve of Eratosthenes algorithm to find prime numbers.
   * The found primes are optionally cached for future queries.
   * If the requested prime is already in cache, returns immediately.
   *
   * The algorithm starts with an estimated upper bound based on the
   * prime number theorem, and doubles the search range if needed.
   *
   * @param n The index of the prime to find (1-indexed: n=1 returns 2)
   * @param enable_cache Whether to cache the found primes (default: true)
   * @return The nth prime number
   *
   * ## Time Complexity
   * - If cached: O(1)
   * - If not cached: O(m log log m) where m is the estimated upper bound
   *
   * ## Example
   * @code
   * int p1 = Prime::Get().Find(1);    // Returns 2
   * int p10 = Prime::Get().Find(10);  // Returns 29
   * int p100 = Prime::Get().Find(100); // Returns 541
   * @endcode
   */
  int Find(int n, bool enable_cache = true) {
    // If cache is enabled and the prime is already cached, return it
    // Cache uses 1-based indexing: cache_[n] stores the nth prime
    if (enable_cache && n <= cache_size_) {
      return cache_[n];
    }

    // Start with an estimated upper bound using the prime number theorem
    int limit = EstimateUpperBound(n);

    while (true) {
      // Allocate sieve array dynamically
      bool* sieve = new bool[limit + 1];
      for (int i = 0; i <= limit; ++i) {
        sieve[i] = true;
      }
      sieve[0] = sieve[1] = false;  // 0 and 1 are not prime

      // Sieve of Eratosthenes
      for (int i = 2; i * i <= limit; ++i) {
        if (sieve[i]) {
          for (int j = i * i; j <= limit; j += i) {
            sieve[j] = false;
          }
        }
      }

      // Collect all primes
      int* primes = new int[limit];  // max primes we can store
      int prime_count = 0;

      for (int i = 2; i <= limit; ++i) {
        if (sieve[i]) {
          if (prime_count < n) {
            primes[prime_count++] = i;
          }
        }
      }

      // If we have enough primes, return the nth prime
      if (prime_count >= n) {
        int result = primes[n - 1];

        // Cache primes if necessary
        if (enable_cache && prime_count > cache_size_) {
          // Number of new primes to cache
          int new_prime_count = prime_count - cache_size_;

          // Expand cache capacity if needed (add 1 for 1-based indexing)
          while (cache_size_ + new_prime_count >= cache_capacity_) {
            cache_capacity_ *= 2;
            int* new_cache = new int[cache_capacity_];
            int* new_cache_sum = new int[cache_capacity_];
            // Copy existing cached values (1-indexed)
            for (int i = 0; i <= cache_size_; ++i) {
              new_cache[i] = cache_[i];
              new_cache_sum[i] = cache_sum_[i];
            }
            delete[] cache_;
            delete[] cache_sum_;
            cache_ = new_cache;
            cache_sum_ = new_cache_sum;
          }

          // Copy only the NEW primes to cache (1-indexed storage)
          // Start from cache_size_ (already cached) and add new ones
          for (int i = cache_size_; i < prime_count; ++i) {
            ++cache_size_;
            cache_[cache_size_] = primes[i];
            cache_sum_[cache_size_] = cache_sum_[cache_size_ - 1] + primes[i];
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
  /**
   * @brief Private constructor for singleton pattern
   *
   * Initializes cache arrays with capacity of 32 primes.
   * The cache is expanded dynamically as needed.
   */
  Prime()
      : cache_(new int[32]),
        cache_sum_(new int[32]),
        cache_size_(0),
        cache_capacity_(32) {
    cache_sum_[0] = 0;
  }

  /// @brief Private destructor to clean up cache arrays
  ~Prime() {
    delete[] cache_;
    delete[] cache_sum_;
  }

  // Delete copy and move constructors/operators
  Prime(const Prime&) = delete;
  Prime& operator=(const Prime&) = delete;
  Prime(Prime&&) = delete;
  Prime& operator=(Prime&&) = delete;

  int* cache_;          ///< Cache to store found primes
  int* cache_sum_;      ///< Cache to store the cumulative sum of primes
  int cache_size_;      ///< Current number of cached primes
  int cache_capacity_;  ///< Current capacity of cache arrays

  /**
   * @brief Estimate upper bound for nth prime using prime number theorem
   *
   * Uses the approximation: p_n ≈ n * (ln(n) + ln(ln(n)))
   * For small n (< 6), returns a conservative estimate of 15.
   *
   * @param n The index of the prime
   * @return Estimated upper bound for the nth prime
   */
  int EstimateUpperBound(int n) {
    if (n < 6) {
      return 15;
    }
    return n * (std::log(n) + std::log(std::log(n)));
  }
};

// ============================================================================
// Radical Inverse Functions for Low-Discrepancy Sequences
// ============================================================================

/// @brief Compute the radical inverse of a value in a given base
///
/// The radical inverse function reverses the base-b representation of an
/// integer. It is a fundamental component of quasi-random sequences like
/// Halton and Hammersley sequences.
///
/// For example, in base 2:
/// - RadicalInverse(2, 5) reverses 101₂ to get 0.101₂ = 0.625
///
/// @tparam T The floating-point type for the result
/// @param base The base for digit expansion (must be >= 2)
/// @param value The integer value to convert
/// @return The radical inverse as a floating-point number in [0, 1)
///
/// ## Example
/// @code
/// double r = RadicalInverse<double>(2, 5);  // Returns 0.625
/// @endcode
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

/// @brief Compute scrambled radical inverse with permutation
///
/// Similar to RadicalInverse, but applies a digit-wise permutation to
/// improve the distribution quality of quasi-random sequences. This is
/// particularly important for higher-dimensional sequences.
///
/// @tparam T The floating-point type for the result
/// @param base The base for digit expansion (must be >= 2)
/// @param perm Permutation array of length base
/// @param value The integer value to convert
/// @return The scrambled radical inverse in [0, 1)
///
/// ## Example
/// @code
/// int perm[3] = {0, 2, 1};  // Permutation for base 3
/// double r = RadicalInverseScrambled<double>(3, perm, 4);
/// @endcode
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

/// @brief Compute radical inverse for multi-dimensional sequences
///
/// This function automatically selects the appropriate base and applies
/// scrambling for dimensions > 1. The first two dimensions (0, 1) use
/// bases 2 and 3 without scrambling, as they naturally have good
/// distribution. Higher dimensions use prime bases with scrambling.
///
/// @tparam T The floating-point type for the result
/// @param dim The dimension index (0-based)
/// @param base The base for this dimension (from prime cache)
/// @param perm The permutation array for scrambling
/// @param value The integer value to convert
/// @return The radical inverse value in [0, 1)
///
/// ## Usage in Halton Sequences
/// @code
/// // Generate 2D Halton point
/// double x = RadicalInverse<double>(0, 2, nullptr, i);  // Base 2
/// double y = RadicalInverse<double>(1, 3, nullptr, i);  // Base 3
/// @endcode
template <typename T>
T RadicalInverse(int dim, int base, const int* perm, int value) {
  // Halton & Hammersley sequences for bases 2 and 3 exhibit reasonably good
  // distribution and don't need to be scrambled.
  if (dim == 0) {
    return RadicalInverse<T>(2, value);
  } else if (dim == 1) {
    return RadicalInverse<T>(3, value);
  } else {
    return RadicalInverseScrambled<T>(Prime::Get().Find(dim + 1), perm, value);
  }
}

// ============================================================================
// Low-Discrepancy Permutation Generator
// ============================================================================

/// @brief Singleton class for generating and caching permutations
///
/// Generates random permutations for each prime base used in scrambled
/// radical inverse calculations. The permutations are generated once and
/// cached for repeated use across quasi-random sequence generation.
///
/// For each prime p, this class maintains a random permutation of {0, 1, ...,
/// p-1}. The first two primes (2 and 3) are not scrambled as noted in the
/// literature.
///
/// @note This is a singleton class - use LowDiscrepancyPermutation::Get()
///       to access the instance.
///
/// ## Implementation Details
/// - Uses std::random_shuffle for permutation generation
/// - Permutations are stored contiguously in memory
/// - Cache is initialized lazily on first access
///
/// ## Example Usage
/// @code
/// const int* perm = LowDiscrepancyPermutation::Get().Cache();
/// // Access permutation for specific prime using offset from Prime cache
/// @endcode
class LowDiscrepancyPermutation {
 public:
  /// @brief Get pointer to cached permutations
  /// @return Pointer to permutation cache
  int* Cache() noexcept { return cache_; }

  /// @brief Get const pointer to cached permutations
  /// @return Const pointer to permutation cache
  const int* Cache() const noexcept { return cache_; }

  /// @brief Access the singleton instance
  /// @return Reference to the LowDiscrepancyPermutation singleton
  static LowDiscrepancyPermutation& Get() {
    static LowDiscrepancyPermutation instance;
    return instance;
  }

 private:
  int* cache_;  ///< Flattened array of all permutations

  /// @brief Private constructor for singleton pattern
  ///
  /// Generates random permutations for all cached primes.
  /// The permutations are stored contiguously in a single array,
  /// with offsets tracked by the Prime class's cache_sum array.
  ///
  /// Algorithm:
  /// 1. Get all currently cached primes
  /// 2. Allocate memory for sum of all prime values
  /// 3. For each prime p:
  ///    - Initialize permutation as identity {0, 1, ..., p-1}
  ///    - Shuffle if p >= 5 (skip bases 2 and 3)
  ///    - Store in contiguous memory
  ///
  /// @note Prime cache uses 1-based indexing: primes[i] is the ith prime
  LowDiscrepancyPermutation() {
    Prime& p = Prime::Get();
    int* primes = p.Cache();
    int* prime_sums = p.CacheSum();
    int prime_count = p.CacheSize();

    // Allocate memory for all permutations (using 1-indexed prime_sums)
    cache_ = new int[prime_sums[prime_count]];

    int* offset = cache_;
    for (int i = 1; i <= prime_count; ++i) {
      const int pi = primes[i];
      for (int j = 0; j < pi; ++j) {
        offset[j] = j;
      }
      // Don't scramble bases 2 and 3 (first two primes, i=1 and i=2)
      if (i > 2) {
        std::random_shuffle(offset + 1, offset + pi);
      }
      offset += pi;
    }
  }

  /// @brief Private destructor to clean up cache
  ~LowDiscrepancyPermutation() { delete[] cache_; }

  // Delete copy and move constructors/operators
  LowDiscrepancyPermutation(const LowDiscrepancyPermutation&) = delete;
  LowDiscrepancyPermutation& operator=(const LowDiscrepancyPermutation&) =
      delete;
};

}  // namespace mdecpp

#endif  // MDECPP_PERM_H_
