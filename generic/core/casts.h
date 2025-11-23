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

#include "generic/core/error.h"

namespace mdecpp {

// ----------------------------------------------------------------------
// Static casts
// ----------------------------------------------------------------------

/// @brief Convert a value to a string.
/// @tparam T Type of the value
/// @param x Value to convert
/// @return String representation of the value
template <typename T>
inline std::string ToString(T x) {
  return static_cast<std::string>(x);
}

/// @brief Convert a boolean value to a string.
/// @param x Boolean value to convert
/// @return "true" if x is true, "false" otherwise
template <>
inline std::string ToString<bool>(bool x) {
  return (x ? "true" : "false");
}

/// @brief Convert a string to a value of type T.
/// @tparam T Type to convert to
/// @param s String to convert
/// @return Value of type T
template <typename T>
inline T FromString(std::string s) {
  return static_cast<T>(s);
}

/// @brief Convert a string to an int.
/// @param s String to convert
/// @return Converted int value
template <>
inline int FromString<int>(std::string s) {
  return std::stoi(s);
}

/// @brief Convert a string to a float.
/// @param s String to convert
/// @return Converted float value
template <>
inline float FromString<float>(std::string s) {
  return std::stof(s);
}

/// @brief Convert a string to a double.
/// @param s String to convert
/// @return Converted double value
template <>
inline double FromString<double>(std::string s) {
  return std::stod(s);
}

/// @brief Convert a string to a long double.
/// @param s String to convert
/// @return Converted long double value
template <>
inline long double FromString<long double>(std::string s) {
  return std::stold(s);
}

/// @brief Convert a string to a boolean.
/// @param s String to convert
/// @return Converted boolean value
template <>
inline bool FromString<bool>(std::string s) {
  return !s.empty();
}

/// @brief Convert a size_t value to an int.
/// @param s Size value to convert
/// @return Converted int value
int SizeToInt(size_t);

/// @brief Convert a uint32_t value to a float in [0, 1).
/// @param x Value to convert
/// @return Converted float value
float UInt32ToFloat(uint32_t);

/// @brief Convert a uint64_t value to a double in [0, 1).
/// @param x Value to convert
/// @return Converted double value
double UInt64ToDouble(uint64_t);

// ----------------------------------------------------------------------
// Dynamic casts
// ----------------------------------------------------------------------
/// @brief Perform dynamic cast from From* to To*.
/// @tparam From Source type
/// @tparam To Target type
/// @param x Pointer to source object
/// @return Pointer to target object, or nullptr if cast fails
template <typename From, typename To>
constexpr To* DynamicCast(From* x) noexcept {
  return dynamic_cast<To*>(x);
}

/// @brief Perform dynamic cast from From& to To&.
/// @tparam From Source type
/// @tparam To Target type
/// @param x Reference to source object
/// @return Reference to target object
template <typename From, typename To>
constexpr To& DynamicCast(From& x) noexcept {
  return dynamic_cast<To&>(x);
}

/// @brief Perform dynamic cast from std::shared_ptr<From> to
/// std::shared_ptr<To>.
/// @tparam From Source type
/// @tparam To Target type
/// @param x Shared pointer to source object
/// @return Shared pointer to target object or nullptr if cast fails
template <typename From, typename To>
constexpr std::shared_ptr<To> DynamicCast(std::shared_ptr<From> x) noexcept {
  return std::dynamic_pointer_cast<To>(x);
}

// ----------------------------------------------------------------------
// Underlying casts.
// ----------------------------------------------------------------------
/// @brief Convert an enumerator to its underlying type.
/// @tparam Enum Type of the enumerator
/// @param e Enum to convert
/// @return Value of the underlying type
template <typename Enum>
constexpr typename std::underlying_type<Enum>::type UnderlyingCast(
    Enum e) noexcept {
  return static_cast<typename std::underlying_type<Enum>::type>(e);
}

}  // namespace mdecpp

#endif  // MDECPP_CASTS_H_
