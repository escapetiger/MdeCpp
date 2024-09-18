/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-20
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-20
 */

#ifndef MDE_UTILS_ALLOCATOR_H_
#define MDE_UTILS_ALLOCATOR_H_

#include "pointer.h"

namespace mde {

template <typename _T, int _Rank, bool _NegativeIndex = false> struct Allocator;

template <typename _T, int _Rank> struct Allocator<_T, _Rank, false> {
  using InnerPointerType = Pointer<_T, _Rank - 1>;
  using PointerType = Pointer<_T, _Rank>;

  template <typename... _Shape>
  static PointerType New(int first, _Shape... shape) {
    PointerType ptr = new InnerPointerType[first];
    for (int i = 0; i < first; ++i) {
      ptr[i] = Allocator<_T, _Rank - 1, false>::New(shape...);
    }
    return ptr;
  }

  template <typename... _Shape>
  static void Delete(PointerType ptr, int first, _Shape... shape) {
    for (int i = 0; i < first; ++i) {
      Allocator<_T, _Rank - 1, false>::Delete(ptr[i], shape...);
    }
    delete[] ptr;
  }
};

template <typename _T> struct Allocator<_T, 0, false> {
  using PointerType = Pointer<_T, 0>;

  static PointerType New() { return new _T; }

  static void Delete(PointerType ptr) { delete ptr; }
};

template <typename _T> struct Allocator<_T, 1, false> {
  using PointerType = Pointer<_T, 1>;

  static PointerType New(int size) { return new _T[size]; }

  static void Delete(PointerType ptr, int size) { delete[] ptr; }
};

template <typename _T, int _Rank> struct Allocator<_T, _Rank, true> {
  using InnerPointerType = Pointer<_T, _Rank - 1>;
  using PointerType = Pointer<_T, _Rank>;

  template <typename... _Shape>
  static PointerType New(int lower, int upper, _Shape... shape) {
    int first = upper - lower + 1;
    PointerType ptr = new InnerPointerType[first];
    for (int i = 0; i < first; ++i) {
      ptr[i] = Allocator<_T, _Rank - 1, true>::New(shape...);
    }
    return ptr - lower;
  }

  template <typename... _Shape>
  static void Delete(PointerType ptr, int lower, int upper, _Shape... shape) {
    for (int i = lower; i < upper; ++i) {
      Allocator<_T, _Rank - 1, true>::Delete(ptr[i], shape...);
    }
    delete[] (ptr + lower);
  }
};

template <typename _T> struct Allocator<_T, 0, true> {
  using PointerType = Pointer<_T, 0>;

  static PointerType New() { return new _T; }

  static void Delete(PointerType ptr) { delete ptr; }
};

template <typename _T> struct Allocator<_T, 1, true> {
  using PointerType = Pointer<_T, 1>;

  static PointerType New(int lower, int upper) {
    return new _T[upper - lower + 1] - lower;
  }

  static void Delete(PointerType ptr, int lower, int upper) {
    delete[] (ptr + lower);
  }
};

}  // namespace mde

#endif  // MDE_UTILS_ALLOCATOR_H_
