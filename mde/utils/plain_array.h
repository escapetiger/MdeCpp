/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-21
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-21
 */

#ifndef MDE_UTILS_PLAIN_ARRAY_H_
#define MDE_UTILS_PLAIN_ARRAY_H_

#include "meta.h"
#include "static_assert.h"

namespace mde {

template <typename _T, int _Rank> struct InitializerList {
  using InnerType = typename InitializerList<_T, _Rank - 1>::ValueType;
  using Type = std::initializer_list<InnerType>;
};

template <typename _T> struct InitializerList<_T, 0> {
  using Type = _T;
};

template <typename _T, int _Rank, int... _Shape> struct PlainArrayTraits {
  using Shape = internal::parameter_pack<int, (_Shape)...>;
  static constexpr int kSize = Shape::storage[Shape::rank::value - _Rank];

  MDE_STATIC_ASSERT_UPPER_BOUND(_Rank, Shape::rank::value);
};

template <typename _T, int _Rank, int... _Shape> struct PlainArrayBase {
  using InnerType = PlainArrayBase<_T, _Rank - 1, (_Shape)...>::Type;
  using Type = InnerType[PlainArrayTraits<_T, _Rank, (_Shape)...>::kSize];
};

template <typename _T> struct PlainArrayBase<_T, 0> {
  using Type = _T;
};

template <typename _T, int... _Shape>
struct PlainArrayBase<_T, 1, (_Shape)...> {
  using Type = _T[PlainArrayTraits<_T, 1, (_Shape)...>::kSize];
};

template <typename _T, int... _Shape>
using PlainArray =
    PlainArrayBase<_T, internal::compile_time_rank<int, (_Shape)...>::value,
                   (_Shape)...>::Type;

}  // namespace mde

#endif  // MDE_UTILS_PLAIN_ARRAY_H_
