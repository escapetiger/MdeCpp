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
template <typename From, typename To>
To StaticCast(From x) {
  return static_cast<To>(x);
}

// non-inline specializations
template <>
int StaticCast<size_t, int>(size_t);
template <>
float StaticCast<uint32_t, float>(uint32_t);
template <>
double StaticCast<uint64_t, double>(uint64_t);

// inline specializations
template <>
inline std::string StaticCast<bool, std::string>(bool x) {
  return (x ? "true" : "false");
}

template <>
inline std::string StaticCast<int, std::string>(int x) {
  return std::to_string(x);
}

template <>
inline std::string StaticCast<float, std::string>(float x) {
  return std::to_string(x);
}

template <>
inline std::string StaticCast<double, std::string>(double x) {
  return std::to_string(x);
}

template <>
inline std::string StaticCast<long double, std::string>(long double x) {
  return std::to_string(x);
}

template <>
inline int StaticCast<std::string, int>(std::string s) {
  return std::stoi(s);
}

template <>
inline float StaticCast<std::string, float>(std::string s) {
  return std::stof(s);
}

template <>
inline double StaticCast<std::string, double>(std::string s) {
  return std::stod(s);
}

template <>
inline long double StaticCast<std::string, long double>(std::string s) {
  return std::stold(s);
}

template <>
inline bool StaticCast<std::string, bool>(std::string s) {
  return !s.empty();
}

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
