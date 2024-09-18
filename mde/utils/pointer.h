/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-21
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-21
 */

#ifndef MDE_UTILS_POINTER_H_
#define MDE_UTILS_POINTER_H_

#include "macros.h"
#include "static_assert.h"

namespace mde {

template <typename _T, int _Rank> struct PointerBase {
  MDE_STATIC_ASSERT_LOWER_BOUND(_Rank, 0);
  using Type = typename PointerBase<_T, _Rank - 1>::Type *;
};

template <typename _T> struct PointerBase<_T, 0> {
  using Type = _T *;
};

template <typename _T> struct PointerBase<_T, 1> {
  using Type = _T *;
};

template <typename _T, int _Rank> using Pointer = PointerBase<_T, _Rank>::Type;

}  // namespace mde

#endif  // MDE_UTILS_POINTER_H_
