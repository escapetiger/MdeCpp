// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: utils/numeric.h
// Author: Yi Cai
// Date: 2025-11-09
// ============================================================================

#ifndef UTILS_NUMERICS_H_
#define UTILS_NUMERICS_H_

#include <cmath>
#include <limits>
#include <functional>

#include "utils/checks.h"

namespace mde {

template <typename T>
struct Constants {
  static constexpr T kEpsilon = std::numeric_limits<T>::epsilon();
  static constexpr T kInfinity = std::numeric_limits<T>::infinity();
  static constexpr T kNaN = std::numeric_limits<T>::signaling_NaN();
  static constexpr T kMin = std::numeric_limits<T>::min();
  static constexpr T kMax = std::numeric_limits<T>::max();
};

template <typename Input, typename Result>
struct UniaryOperator {};

template <typename Lhs, typename Rhs, typename Result>
struct BinaryOperator {};

// Uniary operator: abs(x)
template <typename T>
struct AbsoluteValue : public UniaryOperator<T, T> {
  constexpr T operator()(T x) { return std::abs(x); }
};

// Fuzzy uniary operator: x == 0
template <typename T>
struct FuzzyVanish : public UniaryOperator<T, bool> {
  constexpr bool operator()(T x) {
    return (AbsoluteValue<T>{}(x) < Constants<T>::kEpsilon);
  }
};

template <>
struct FuzzyVanish<int> : public UniaryOperator<int, bool> {
  constexpr bool operator()(int x) noexcept { return (x == 0); }
};

// Binary operator: lhs == rhs
template <typename T>
struct Equal : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs == rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return (lhs_size == rhs_size) && std::equal(lhs, lhs + lhs_size, rhs);
  }
};

// Binary operator: lhs != rhs
template <typename T>
struct NotEqual : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs != rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return !Equal<T>{}(lhs_size, lhs, rhs_size, rhs);
  }
};

// Binary operator: lhs < rhs
template <typename T>
struct Less : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs < rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return (lhs_size == rhs_size) &&
           std::equal(lhs, lhs + lhs_size, rhs, Less<T>{});
  }
};

// Binary operator: lhs > rhs
template <typename T>
struct Greater : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs > rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return (lhs_size == rhs_size) &&
           std::equal(lhs, lhs + lhs_size, rhs, Greater<T>{});
  }
};

// Binary operator: lhs <= rhs
template <typename T>
struct LessEqual : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs <= rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return (lhs_size == rhs_size) &&
           std::equal(lhs, lhs + lhs_size, rhs, LessEqual<T>{});
  }
};

// Binary operator: lhs >= rhs
template <typename T>
struct GreaterEqual : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) { return (lhs >= rhs); }
  constexpr bool operator()(const int lhs_size, const T *lhs,
                            const int rhs_size, const T *rhs) {
    return (lhs_size == rhs_size) &&
           std::equal(lhs, lhs + lhs_size, rhs, GreaterEqual<T>{});
  }
};

// Fuzzy binary operator: lhs == rhs
template <typename T>
struct FuzzyEqual : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) {
    return (AbsoluteValue<T>{}(lhs - rhs) < Constants<T>::kEpsilon);
  }
};

// Fuzzy binary operator: lhs != rhs
template <typename T>
struct FuzzyNotEqual : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) {
    return (AbsoluteValue<T>{}(lhs - rhs) > Constants<T>::kEpsilon);
  }
};

// Fuzzy binary operator: lhs < rhs
template <typename T>
struct FuzzyLess : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) {
    return (lhs < rhs - Constants<T>::kEpsilon);
  }
};

// Fuzzy binary operator: lhs > rhs
template <typename T>
struct FuzzyGreater : public BinaryOperator<T, T, bool> {
  constexpr bool operator()(T lhs, T rhs) {
    return (lhs > rhs + Constants<T>::kEpsilon);
  }
};

// Binary operator: max(lhs, rhs)
template <typename Lhs, typename Rhs,
          typename Result = std::common_type_t<Lhs, Rhs>>
struct Maximum : public BinaryOperator<Lhs, Rhs, Result> {
  constexpr Result operator()(Lhs lhs, Rhs rhs) {
    return ((lhs < rhs) ? (rhs) : (lhs));
  }
};

// Binary operator: min(lhs, rhs)
template <typename Lhs, typename Rhs,
          typename Result = std::common_type_t<Lhs, Rhs>>
struct Minimum : public BinaryOperator<Lhs, Rhs, Result> {
  constexpr Result operator()(Lhs lhs, Rhs rhs) {
    return ((lhs < rhs) ? (lhs) : (rhs));
  }
};

// Binary operator: sign(lhs, rhs)
template <typename Lhs, typename Rhs,
          typename Result = std::common_type_t<Lhs, Rhs>>
struct Sign : public BinaryOperator<Lhs, Rhs, Result> {
  constexpr Result operator()(Lhs lhs, Rhs rhs) {
    return (rhs >= 0 ? (lhs >= 0 ? lhs : -lhs) : (lhs >= 0 ? -lhs : lhs));
  }
};

// Binary operator: mod(lhs, rhs)
template <typename T>
struct Modulo : public BinaryOperator<T, T, T> {
  constexpr T operator()(T lhs, T rhs) { return lhs % rhs; }
};

template <>
struct Modulo<float> : public BinaryOperator<float, float, float> {
  constexpr float operator()(float lhs, float rhs) {
    return std::fmod(lhs, rhs);
  }
};

template <>
struct Modulo<double> : public BinaryOperator<double, double, double> {
  constexpr double operator()(double lhs, double rhs) {
    return std::fmod(lhs, rhs);
  }
};

// Uniary operator: sqrt(x)
template <typename T>
struct Sqrt : public UniaryOperator<T, T> {
  constexpr T operator()(T x) {
    return (x >= 0 && x < Constants<T>::kInfinity) ? NewtonRaphson(x, x, 0)
                                                   : Constants<T>::kNaN;
  }

  constexpr T NewtonRaphson(T x, T curr, T prev) {
    if (FuzzyEqual<T>{}(curr, prev)) {
      return curr;
    }
    return NewtonRaphson(x, 0.5 * (curr + x / curr), curr);
  }
};

// Binary operator: pow(base,exp)
template <typename T>
struct Pow : public BinaryOperator<T, T, T> {
  constexpr T operator()(T base, T exp) { return std::pow(base, exp); }
};

// Fast algorithm to compute power for int varible
template <>
struct Pow<int> {
  constexpr int operator()(int base, int exp) {
    int result = 1;
    for (;;) {
      if (exp & 1) result *= base;
      exp >>= 1;
      if (!exp) break;
      base *= base;
    }
    return result;
  }
};

// Uniary operator: n!
template <typename T>
struct Factorial : public UniaryOperator<T, T> {
  constexpr T operator()(T n) { return (n <= 1) ? 1 : (n * (*this)(n - 1)); }
};

// Binary operator: binomial(n,k)
template <typename T>
struct Binomial : public BinaryOperator<T, T, T> {
  constexpr T operator()(T n, T k) {
    if (k > n) return 0;
    if (k == 0 || k == n) return 1;
    return (*this)(n - 1, k - 1) + (*this)(n - 1, k);
  }
};

// Binary operator: swap(lhs,rhs)
template <typename T>
struct Swap : public BinaryOperator<T, T, T> {
  void operator()(T &lhs, T &rhs) {
    T tmp = lhs;
    lhs = rhs;
    rhs = tmp;
  }
};

// Uniary operator: sum(n,a)
template <typename T>
struct Sum : UniaryOperator<const T *, T> {
  T operator()(int n, const T *a) {
    T result = T(0);
    for (int i = 0; i < n; ++i) {
      result += a[i];
    }
    return result;
  }
};

// Uniary operator: product(n,a)
template <typename T>
struct Product : UniaryOperator<const T *, T> {
  T operator()(int n, const T *a) {
    T result = T(1);
    for (int i = 0; i < n; ++i) {
      result *= a[i];
    }
    return result;
  }
};

// Binary operator: inner_product(n,a,b)
template <typename T>
struct InnerProduct : BinaryOperator<const T *, const T *, T> {
  T operator()(int n, const T *a, const T *b) {
    T result = T(0);
    for (int i = 0; i < n; ++i) {
      result += (a[i] * b[i]);
    }
    return result;
  }
};

// Explicit template instantiation declarations
extern template struct AbsoluteValue<int>;
extern template struct AbsoluteValue<float>;
extern template struct AbsoluteValue<double>;

extern template struct FuzzyVanish<int>;
extern template struct FuzzyVanish<float>;
extern template struct FuzzyVanish<double>;

extern template struct Equal<int>;
extern template struct Equal<float>;
extern template struct Equal<double>;

extern template struct NotEqual<int>;
extern template struct NotEqual<float>;
extern template struct NotEqual<double>;

extern template struct Less<int>;
extern template struct Less<float>;
extern template struct Less<double>;

extern template struct LessEqual<int>;
extern template struct LessEqual<float>;
extern template struct LessEqual<double>;

extern template struct Greater<int>;
extern template struct Greater<float>;
extern template struct Greater<double>;

extern template struct GreaterEqual<int>;
extern template struct GreaterEqual<float>;
extern template struct GreaterEqual<double>;

extern template struct FuzzyLess<float>;
extern template struct FuzzyLess<double>;

extern template struct FuzzyGreater<float>;
extern template struct FuzzyGreater<double>;

extern template struct Maximum<int, int>;
extern template struct Maximum<float, float>;
extern template struct Maximum<double, double>;

extern template struct Minimum<int, int>;
extern template struct Minimum<float, float>;
extern template struct Minimum<double, double>;

extern template struct Sign<int, int>;
extern template struct Sign<float, float>;
extern template struct Sign<double, double>;

extern template struct Modulo<int>;
extern template struct Modulo<float>;
extern template struct Modulo<double>;

extern template struct Sqrt<float>;
extern template struct Sqrt<double>;

extern template struct Pow<int>;
extern template struct Pow<float>;
extern template struct Pow<double>;

extern template struct Factorial<int>;

extern template struct Binomial<int>;

extern template struct Sum<int>;
extern template struct Sum<float>;
extern template struct Sum<double>;

extern template struct Product<int>;
extern template struct Product<float>;
extern template struct Product<double>;

extern template struct InnerProduct<int>;
extern template struct InnerProduct<float>;
extern template struct InnerProduct<double>;

}  // namespace mde

#endif  // UTILS_NUMERICS_H_
