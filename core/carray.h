// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/carray.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_CARRAY_H_
#define CORE_CARRAY_H_

#include <utility>
#include <string>

#include "core/globals.h"
#include "core/error.h"

namespace mde {

// Get the size of a parameter pack at compile time
template <typename T, T... Args>
struct MetaNumArgs {
  enum { value = 0 };
};

template <typename T, T Head, T... Tail>
struct MetaNumArgs<T, Head, (Tail)...> {
  enum { value = 1 + sizeof...(Tail) };
};

template <typename... Ts>
struct MetaNumTypes {
  enum { value = 0 };
};

template <typename Head, typename... Tail>
struct MetaNumTypes<Head, Tail...> {
  enum { value = 1 + sizeof...(Tail) };
};

// Store compile-time arguments.
template <typename T, T... Args>
struct MetaArray {
  static constexpr int size = MetaNumArgs<int, Args...>::value;
  static constexpr int data[size] = {Args...};
};

// Calculate the product of values at compile time.
template <typename T, T...>
struct MetaProduct {
  static constexpr T value = 1;
};

template <typename T, T Head>
struct MetaProduct<T, Head> {
  static constexpr T value = Head;
};

template <typename T, T Head, T... Tail>
struct MetaProduct<T, Head, Tail...> {
  static constexpr T value = Head * (... * Tail);
};

// Nested C pointer
template <typename T, int N>
struct CPointerBase {
  static constexpr int kDepth = N;
  using DType = typename CPointerBase<T, kDepth - 1>::DType*;

  MDE_STATIC_ASSERT_LOWER_BOUND(kDepth, 1);
};

template <typename T>
struct CPointerBase<T, 1> {
  static constexpr int kDepth = 1;
  using DType = T*;
};

template <typename T, int N = 1>
using CPointer = typename CPointerBase<T, N>::DType;

template <typename T, int N>
struct CPointerManager {
  template <typename... Extents>
  static int GetSize(Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    return std::get<M - N>(
        std::forward_as_tuple(std::forward<Extents>(shape)...));
  }

  template <typename... Extents>
  static void New(CPointer<T, N>& ptr, Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    int size = GetSize(shape...);
    ptr = new CPointer<T, N - 1>[size];
    for (int i = 0; i < size; ++i) {
      CPointerManager<T, N - 1>::New(ptr[i], shape...);
    }
  }

  template <typename... Extents>
  static void Delete(CPointer<T, N>& ptr, Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    int size = GetSize(shape...);
    for (int i = 0; i < size; ++i) {
      CPointerManager<T, N - 1>::Delete(ptr[i], shape...);
    }
    delete[] ptr;
  }

  template <typename... Extents>
  static void Print(std::ostream& os, const CPointer<T, N>& ptr,
                    Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    int size = GetSize(shape...);
    os << '[';
    for (int i = 0; i < size; ++i) {
      CPointerManager<T, N - 1>::Print(os, ptr[i], shape...);
      if (i < size - 1) {
        os << ',' << std::string(N - 1, '\n') << std::string(M - N + 1, ' ');
      }
    }
    os << ']';
    if (M == N) os << '\n';
  }
};

template <typename T>
struct CPointerManager<T, 1> {
  template <typename... Extents>
  static int GetSize(Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    return std::get<M - 1>(
        std::forward_as_tuple(std::forward<Extents>(shape)...));
  }

  template <typename... Extents>
  static void New(CPointer<T, 1>& ptr, Extents... shape) {
    int size = GetSize(shape...);
    ptr = new T[size];
    for (int i = 0; i < size; ++i) {
      ptr[i] = T();
    }
  }

  template <typename... Extents>
  static void Delete(CPointer<T, 1>& ptr, Extents... shape) {
    delete[] ptr;
  }

  template <typename... Extents>
  static void Print(std::ostream& os, const CPointer<T, 1>& ptr,
                    Extents... shape) {
    constexpr int M = MetaNumTypes<Extents...>::value;
    int size = GetSize(shape...);
    os << '[';
    for (int i = 0; i < size; ++i) {
      MdePrint<T, false>(os, ptr[i]);
      if (i < size - 1) os << ", ";
    }
    os << ']';
    if (M == 1) os << '\n';
  }
};

template <typename T, typename... Extents>
void New(CPointer<T, MetaNumTypes<Extents...>::value>& a, Extents... shape) {
  CPointerManager<T, MetaNumTypes<Extents...>::value>::New(a, shape...);
}

template <typename T, typename... Extents>
void Delete(CPointer<T, MetaNumTypes<Extents...>::value>& a, Extents... shape) {
  CPointerManager<T, MetaNumTypes<Extents...>::value>::Delete(a, shape...);
}

template <typename T, typename... Extents>
void Print(std::ostream& os,
           const CPointer<T, MetaNumTypes<Extents...>::value>& a,
           Extents... shape) {
  CPointerManager<T, MetaNumTypes<Extents...>::value>::Print(os, a, shape...);
}

// Nested C array
template <typename T, int... Sizes>
struct CArrayBase;

template <typename T, int HeadSize, int... TailSizes>
struct CArrayBase<T, HeadSize, (TailSizes)...> {
  using Inner = typename CArrayBase<T, (TailSizes)...>::DType;
  using DType = Inner[HeadSize];
};

template <typename T>
struct CArrayBase<T> {
  using DType = T;
};

template <typename T, int Size>
struct CArrayBase<T, Size> {
  using DType = T[Size];
};

template <typename T, int... Sizes>
using CArray = typename CArrayBase<T, (Sizes)...>::DType;

template <typename T, int N, int... Sizes>
struct CArrayManager {
  static constexpr int M = MetaNumArgs<int, Sizes...>::value;

  template <int HeadSize, int... TailSizes>
  struct InnerManagerBase {
    using Type = CArrayManager<T, N, (TailSizes)...>;
  };
  using InnerManager = typename InnerManagerBase<Sizes...>::Type;

  static void Print(std::ostream& os, const CArray<T, Sizes...>& a) {
    int size = std::get<0>(std::forward_as_tuple(std::forward<int>(Sizes)...));
    os << '[';
    for (int i = 0; i < size; ++i) {
      InnerManager::Print(os, a[i]);
      if (i < size - 1) {
        os << ',' << std::string((N == M) * (N - 2) + 1, '\n')
           << std::string(N - M + 1, ' ');
      }
    }
    os << ']';
    if (N == M) os << '\n';
  }
};

template <typename T, int N, int Size>
struct CArrayManager<T, N, Size> {
  static void Print(std::ostream& os, const CArray<T, Size>& a) {
    os << '[';
    for (int i = 0; i < Size; ++i) {
      MdePrint(os, a[i]);
      if (i < Size - 1) os << ',' << ' ';
    }
    os << ']';
    if (N == 1) os << '\n';
  }
};

template <typename T, int... Sizes>
void Print(std::ostream& os, const CArray<T, Sizes...>& a) {
  constexpr int N = MetaNumArgs<int, Sizes...>::value;
  CArrayManager<T, N, Sizes...>::Print(os, a);
}

}  // namespace mde

#endif  // CORE_CARRAY_H_
