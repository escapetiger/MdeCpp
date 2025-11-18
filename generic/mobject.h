// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/mobject.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_GENERIC_MOBJECT_H_
#define MDECPP_GENERIC_MOBJECT_H_

/// @file mobject.h
/// @brief CRTP base class for all mathematical objects (dense/sparse arrays)
///
/// This module provides the MObject class, which serves as the common base
/// for all mathematical object types in MdeCpp using the Curiously Recurring
/// Template Pattern (CRTP). It implements all common operations (arithmetic,
/// reductions, comparisons, memory access) that work uniformly across
/// different storage types.
///
/// @par Architecture:
/// @code
/// MObject<Derived>  (CRTP base - operations + memory interface)
///   ↓
///   ├─ DenseMArray<T, Shape, Layout>       (dense storage)
///   └─ SparseMArray<T, Shape, Format>     (sparse storage)
/// @endcode
///
/// @par Design Principles:
/// - Static polymorphism via CRTP (zero runtime overhead)
/// - Operations implemented once, work for all derived types
/// - Unified memory access interface (Read/Write/HostRead/etc.)
/// - Derived classes provide minimal interface (GetSize, data access, etc.)
/// - Similar to Eigen's DenseBase and xtensor's xexpression
///
/// @par Required Derived Class Interface:
/// Derived classes must implement:
/// - `GetSize() const -> int` - Total number of elements
/// - `GetRank() const -> int` - Number of dimensions
/// - `GetExtent(int) const -> int` - Extent along dimension
/// - `Read(bool on_dev = false) const -> const T*` - Read-only data pointer
/// - `Write(bool on_dev = false) -> T*` - Write-only data pointer
/// - `ReadWrite(bool on_dev = false) -> T*` - Read-write data pointer
/// - `HostRead() const -> const T*` - Host read pointer
/// - `HostWrite() -> T*` - Host write pointer
/// - `HostReadWrite() -> T*` - Host read-write pointer
/// - `UseDevice() const -> bool` - Query device usage
/// - `UseDevice(bool) -> void` - Set device usage

#include "generic/concepts.h"
#include "generic/typedefs.h"

namespace mdecpp {

/// @brief CRTP base class for all mathematical objects
///
/// MObject provides common operations for all array types through static
/// polymorphism. It defines a unified interface for memory access and
/// mathematical operations that work across dense and sparse storage.
///
/// @tparam Derived Most derived class (DenseMArray, SparseMArray, etc.)
template <typename Derived>
class MObject {
 public:
  /// @brief Get reference to derived class (CRTP pattern)
  inline Derived& derived() { return static_cast<Derived&>(*this); }

  /// @brief Get const reference to derived class (CRTP pattern)
  inline const Derived& derived() const {
    return static_cast<const Derived&>(*this);
  }

  // ==========================================================================
  // Shape and Size Query Interface
  // ==========================================================================

  /// @brief Get total number of elements
  inline int GetSize() const { return derived().GetSize(); }

  /// @brief Get rank (number of dimensions)
  inline int GetRank() const { return derived().GetRank(); }

  /// @brief Get extent along given dimension
  inline int GetExtent(int dim) const { return derived().GetExtent(dim); }

  /// @brief Check if array is empty
  inline bool IsEmpty() const { return GetSize() == 0; }

  // ==========================================================================
  // Unified Memory Access Interface
  // ==========================================================================
  // These methods provide a uniform interface for accessing data across
  // dense and sparse storage types, with support for heterogeneous computing
  // ==========================================================================

  /// @brief Get read-only pointer to data
  /// @param on_dev If true, returns device pointer; otherwise host pointer
  /// @return Const pointer to data
  inline const auto* Read(bool on_dev = false) const {
    return derived().Read(on_dev);
  }

  /// @brief Get write-only pointer to data
  /// @param on_dev If true, returns device pointer; otherwise host pointer
  /// @return Mutable pointer to data
  inline auto* Write(bool on_dev = false) { return derived().Write(on_dev); }

  /// @brief Get read-write pointer to data
  /// @param on_dev If true, returns device pointer; otherwise host pointer
  /// @return Mutable pointer to data
  inline auto* ReadWrite(bool on_dev = false) {
    return derived().ReadWrite(on_dev);
  }

  /// @brief Get read-only pointer to host data
  /// @return Const pointer to host data
  inline const auto* HostRead() const { return derived().HostRead(); }

  /// @brief Get write-only pointer to host data
  /// @return Mutable pointer to host data
  inline auto* HostWrite() { return derived().HostWrite(); }

  /// @brief Get read-write pointer to host data
  /// @return Mutable pointer to host data
  inline auto* HostReadWrite() { return derived().HostReadWrite(); }

  /// @brief Query whether object uses device memory
  /// @return True if using device memory
  inline bool UseDevice() const { return derived().UseDevice(); }

  /// @brief Set device usage
  /// @param use_dev If true, use device memory; otherwise host memory
  inline void UseDevice(bool use_dev) { derived().UseDevice(use_dev); }

  // ==========================================================================
  // Arithmetic Operations (returns expressions)
  // ==========================================================================

  /// @brief Unary negation: -object
  inline auto operator-() const { return derived().operator-(); }

  /// @brief Binary addition: object + object
  template <typename Other>
  inline auto operator+(const MObject<Other>& other) const {
    return derived().operator+(other);
  }

  /// @brief Binary subtraction: object - object
  template <typename Other>
  inline auto operator-(const MObject<Other>& other) const {
    return derived().operator-(other);
  }

  /// @brief Binary multiplication: object * object (element-wise)
  template <typename Other>
  inline auto operator*(const MObject<Other>& other) const {
    return derived().operator*(other);
  }

  /// @brief Binary division: object / object (element-wise)
  template <typename Other>
  inline auto operator/(const MObject<Other>& other) const {
    return derived().operator/(other);
  }

  /// @brief Scalar addition: object + scalar
  template <Arithmetic U>
  inline auto operator+(U scalar) const {
    return derived().operator+(scalar);
  }

  /// @brief Scalar subtraction: object - scalar
  template <Arithmetic U>
  inline auto operator-(U scalar) const {
    return derived().operator-(scalar);
  }

  /// @brief Scalar multiplication: object * scalar
  template <Arithmetic U>
  inline auto operator*(U scalar) const {
    return derived().operator*(scalar);
  }

  /// @brief Scalar division: object / scalar
  template <Arithmetic U>
  inline auto operator/(U scalar) const {
    return derived().operator/(scalar);
  }

  // ==========================================================================
  // Compound Assignment Operations
  // ==========================================================================

  /// @brief Compound assignment: +=
  template <typename Other>
  inline Derived& operator+=(const MObject<Other>& other) {
    return derived().operator+=(other);
  }

  /// @brief Compound assignment: -=
  template <typename Other>
  inline Derived& operator-=(const MObject<Other>& other) {
    return derived().operator-=(other);
  }

  /// @brief Compound assignment: *=
  template <typename Other>
  inline Derived& operator*=(const MObject<Other>& other) {
    return derived().operator*=(other);
  }

  /// @brief Compound assignment: /=
  template <typename Other>
  inline Derived& operator/=(const MObject<Other>& other) {
    return derived().operator/=(other);
  }

  /// @brief Scalar compound assignment: += scalar
  template <Arithmetic U>
  inline Derived& operator+=(U scalar) {
    return derived().operator+=(scalar);
  }

  /// @brief Scalar compound assignment: -= scalar
  template <Arithmetic U>
  inline Derived& operator-=(U scalar) {
    return derived().operator-=(scalar);
  }

  /// @brief Scalar compound assignment: *= scalar
  template <Arithmetic U>
  inline Derived& operator*=(U scalar) {
    return derived().operator*=(scalar);
  }

  /// @brief Scalar compound assignment: /= scalar
  template <Arithmetic U>
  inline Derived& operator/=(U scalar) {
    return derived().operator/=(scalar);
  }

 protected:
  // Protected constructor to prevent direct instantiation
  MObject() = default;
  ~MObject() = default;
};

// ============================================================================
// Free Function Operators (scalar on left)
// ============================================================================

/// @brief Scalar addition: scalar + object
template <Arithmetic U, typename Derived>
inline auto operator+(U scalar, const MObject<Derived>& object) {
  return object + scalar;
}

/// @brief Scalar subtraction: scalar - object
template <Arithmetic U, typename Derived>
inline auto operator-(U scalar, const MObject<Derived>& object);

/// @brief Scalar multiplication: scalar * object
template <Arithmetic U, typename Derived>
inline auto operator*(U scalar, const MObject<Derived>& object) {
  return object * scalar;
}

/// @brief Scalar division: scalar / object
template <Arithmetic U, typename Derived>
inline auto operator/(U scalar, const MObject<Derived>& object);

}  // namespace mdecpp

// Include implementation
#include "generic/mobject_impl.h"

#endif  // MDECPP_GENERIC_MOBJECT_H_
