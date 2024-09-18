/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-20
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-20
 */

#ifndef MDE_UTILS_WRITER_H_
#define MDE_UTILS_WRITER_H_

#define MDE_SPACE ' '

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <utility>

#include "meta.h"
#include "plain_array.h"
#include "pointer.h"

namespace mde {

namespace internal {

template <typename _T> struct ios;

template <std::integral _T> struct ios<_T> {
  enum { value = 8, precision = -1 };
};

template <std::floating_point _T> struct ios<_T> {
  enum { value = 14, precision = 8 };
};

}  // namespace internal

template <typename _T> void Write(std::ostream &os, const _T &v) {
  using ios = internal::ios<_T>;
  os << std::right;
  if (ios::precision >= 0) {
    os << std::fixed << std::setprecision(ios::precision);
  }
  os << std::setw(ios::value) << v;
}

template <internal::iterable _T> void Write(std::ostream &os, const _T &v) {
  for (auto const &x : v) {
    Write(os, x);
  }
  os << std::endl;
}

template <typename _T, int _Rank, bool _NegativeIndex = false> struct Writer;

template <typename _T, int _Rank> struct Writer<_T, _Rank, false> {
  using PointerType = Pointer<_T, _Rank>;

  template <typename... _Shape>
  static void Write(std::ostream &os, const PointerType ptr, _Shape... shape) {
    using Rank = internal::compile_time_type_rank<_Shape...>;
    MDE_STATIC_ASSERT((Rank::value >= _Rank),
                      "shape size should be not smaller than rank");
    int size = std::get<Rank::value - _Rank>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));
    os << '[';
    for (int i = 0; i < size; ++i) {
      Writer<_T, _Rank - 1, false>::Write(os, ptr[i], shape...);
      if (i < size - 1) {
        os << ',' << std::string(_Rank - 1, '\n')
           << std::string(Rank::value - _Rank + 1, ' ');
      }
    }
    os << ']';
    if (Rank::value == _Rank) os << '\n';
  }
};

template <typename _T> struct Writer<_T, 0, false> {
  using PointerType = Pointer<_T, 0>;

  static void Write(std::ostream &os, const PointerType ptr) {
    mde::Write(os, *ptr);
  }
};

template <typename _T> struct Writer<_T, 1, false> {
  using PointerType = Pointer<_T, 1>;

  template <typename... _Shape>
  static void Write(std::ostream &os, const PointerType ptr, _Shape... shape) {
    using Rank = internal::compile_time_type_rank<_Shape...>;
    MDE_STATIC_ASSERT((Rank::value >= 1),
                      "shape size should not be smaller than rank");
    int size = std::get<Rank::value - 1>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));
    os << '[';
    for (int i = 0; i < size; ++i) {
      Writer<_T, 0>::Write(os, &ptr[i]);
      if (i < size - 1) os << ", ";
    }
    os << ']';
    if (Rank::value == 1) os << '\n';
  }
};

template <typename _T, int _Rank> struct Writer<_T, _Rank, true> {
  using PointerType = Pointer<_T, _Rank>;

  template <typename... _Shape>
  static void Write(std::ostream &os, const PointerType ptr, _Shape... shape) {
    using Rank = internal::compile_time_type_rank<_Shape...>;
    MDE_STATIC_ASSERT((Rank::value >= _Rank),
                      "shape size should be not smaller than rank");
    int lower = std::get<Rank::value - 2 * _Rank>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));
    int upper = std::get<Rank::value - 2 * _Rank + 1>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));

    os << '[';
    for (int i = lower; i < upper; ++i) {
      Writer<_T, _Rank - 1, true>::Write(os, ptr[i], shape...);
      if (i < upper - 1) {
        os << ',' << std::string(_Rank - 1, '\n')
           << std::string((Rank::value - 2 * _Rank) / 2 + 1, ' ');
      }
    }
    os << ']';
    if (Rank::value == 2 * _Rank) os << '\n';
  }
};

template <typename _T> struct Writer<_T, 0, true> {
  using PointerType = Pointer<_T, 0>;

  static void Write(std::ostream &os, const PointerType ptr) {
    mde::Write(os, *ptr);
  }
};

template <typename _T> struct Writer<_T, 1, true> {
  using PointerType = Pointer<_T, 1>;

  template <typename... _Shape>
  static void Write(std::ostream &os, const PointerType ptr, _Shape... shape) {
    using Rank = internal::compile_time_type_rank<_Shape...>;
    MDE_STATIC_ASSERT((Rank::value >= 1),
                      "shape size should not be smaller than rank");
    int lower = std::get<Rank::value - 2>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));
    int upper = std::get<Rank::value - 1>(
        std::forward_as_tuple(std::forward<_Shape>(shape)...));
    os << '[';
    for (int i = lower; i < upper; ++i) {
      Writer<_T, 0>::Write(os, &ptr[i]);
      if (i < upper - 1) os << ", ";
    }
    os << ']';
    if (Rank::value == 2) os << '\n';
  }
};

template <typename _T, int _Rank, int... _Shape> struct PlainArrayWriterBase {
  using Rank = internal::compile_time_rank<int, (_Shape)...>;
  using PlainArrayType = PlainArray<_T, (_Shape)...>;
  template <int _Head, int... _Tail> struct InnerWriterBase {
    using Type = PlainArrayWriterBase<_T, _Rank, (_Tail)...>;
  };
  using InnerWriter = InnerWriterBase<(_Shape)...>::Type;

  static void Write(std::ostream &os, const PlainArrayType &ptr) {
    int size = std::get<0>(std::forward_as_tuple(std::forward<int>(_Shape)...));
    os << '[';
    for (int i = 0; i < size; ++i) {
      InnerWriter::Write(os, ptr[i]);
      if (i < size - 1) {
        os << ',' << std::string((_Rank == Rank::value) * (_Rank - 2) + 1, '\n')
           << std::string(_Rank - Rank::value + 1, ' ');
      }
    }
    os << ']';
    if (_Rank == Rank::value) os << '\n';
  }
};

template <typename _T, int _Rank, int _Shape>
struct PlainArrayWriterBase<_T, _Rank, _Shape> {
  using PlainArrayType = PlainArray<_T, _Shape>;

  static void Write(std::ostream &os, const PlainArrayType &ptr) {
    os << '[';
    for (int i = 0; i < _Shape; ++i) {
      PlainArrayWriterBase<_T, _Rank>::Write(os, ptr[i]);
      if (i < _Shape - 1) os << ',' << ' ';
    }
    os << ']';
    if (_Rank == 1) os << '\n';
  }
};

template <typename _T, int _Rank> struct PlainArrayWriterBase<_T, _Rank> {
  using PlainArrayType = PlainArray<_T>;

  static void Write(std::ostream &os, const PlainArrayType &ptr) {
    mde::Write(os, ptr);
  }
};

template <typename _T, int... _Shape>
using PlainArrayWriter = PlainArrayWriterBase<
    _T, internal::compile_time_rank<int, (_Shape)...>::value, (_Shape)...>;

}  // namespace mde

#endif  // MDE_UTILS_WRITER_H_
