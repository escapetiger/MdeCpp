// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/casts.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_CASTS_H_
#define MDECPP_CASTS_H_

#include <cstddef>
#include <limits>
#include <memory>
#include <string>

#include "generic/error.h"

namespace mdecpp {

// ----------------------------------------------------------------------
// Static casts
// ----------------------------------------------------------------------
template <typename T>
inline std::string ToString(T x) {
  return static_cast<std::string>(x);
}

template <>
inline std::string ToString<bool>(bool x) {
  return (x ? "true" : "false");
}

template <typename T>
inline T FromString(std::string s) {
  return static_cast<T>(s);
}

template <>
inline int FromString<int>(std::string s) {
  return std::stoi(s);
}

template <>
inline float FromString<float>(std::string s) {
  return std::stof(s);
}

template <>
inline double FromString<double>(std::string s) {
  return std::stod(s);
}

template <>
inline long double FromString<long double>(std::string s) {
  return std::stold(s);
}

template <>
inline bool FromString<bool>(std::string s) {
  return !s.empty();
}

int SizeToInt(size_t);

float UInt32ToFloat(uint32_t);

double UInt64ToDouble(uint64_t);

// ----------------------------------------------------------------------
// Dynamic casts
// ----------------------------------------------------------------------
template <typename From, typename To>
constexpr To *DynamicCast(From *x) noexcept {
  return dynamic_cast<To *>(x);
}

template <typename From, typename To>
constexpr To &DynamicCast(From &x) noexcept {
  return dynamic_cast<To &>(x);
}

template <typename From, typename To>
constexpr std::shared_ptr<To> DynamicCast(std::shared_ptr<From> x) noexcept {
  return std::dynamic_pointer_cast<To>(x);
}

// ----------------------------------------------------------------------
// Reinterpret casts.
// ----------------------------------------------------------------------
template <typename From, typename To>
To ReinterpretCast(From x) {
  return reinterpret_cast<To>(x);
}

// ----------------------------------------------------------------------
// Underlying casts.
// ----------------------------------------------------------------------
template <typename Enumerator>
constexpr typename std::underlying_type<Enumerator>::type UnderlyingCast(
    Enumerator e) noexcept {
  return static_cast<typename std::underlying_type<Enumerator>::type>(e);
}

}  // namespace mdecpp

#endif  // MDECPP_CASTS_H_
