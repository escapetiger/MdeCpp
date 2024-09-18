/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-01
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-01
 */

#ifndef MDE_UTILS_META_H_
#define MDE_UTILS_META_H_

#include <array>
#include <concepts>  // NOLINT
#include <cstddef>
#include <iterator>
#include <tuple>
#include <type_traits>

namespace mde {

namespace internal {

/********************************************************************************
 * @brief Requires a type to be scalar
 *******************************************************************************/
template <typename _T>
concept scalar = std::integral<_T> || std::floating_point<_T>;

/********************************************************************************
 * @brief Check a type whether has a subscript operator [].
 *******************************************************************************/
template <typename _T, typename = void>
struct has_subscript : std::false_type {};

template <typename _T>
struct has_subscript<
    _T, std::void_t<decltype(std::declval<_T>()[std::declval<int>()])>>
    : std::true_type {};

template <typename _T>
concept subscriptable = has_subscript<_T>::value;

/********************************************************************************
 * @brief Check a type whether supports iterator-base loop.
 *******************************************************************************/
template <typename _T, typename = void>
struct has_iterator : std::false_type {};
template <typename _T>
struct has_iterator<_T, std::void_t<decltype(std::begin(std::declval<_T &>())),
                                    decltype(std::end(std::declval<_T &>()))>>
    : std::true_type {};

template <typename _T>
concept iterable = has_iterator<_T>::value;

/********************************************************************************
 * @brief Check a type whether supports reverse iterator-base loop.
 *******************************************************************************/
template <typename _T, typename = void>
struct has_reverse_iterator : std::false_type {};
template <typename _T>
struct has_reverse_iterator<
    _T, std::void_t<decltype(std::rbegin(std::declval<_T &>())),
                    decltype(std::rend(std::declval<_T &>()))>>
    : std::true_type {};

template <typename _T>
concept reverse_iterable = has_reverse_iterator<_T>::value;

/********************************************************************************
 * @brief Check a type whether iterable and subscriptable
 *******************************************************************************/
template <typename _T>
concept iterable_and_subscriptable = iterable<_T> && subscriptable<_T>;

/********************************************************************************
 * @brief Check a type whether reverse iterable and subscriptable
 *******************************************************************************/
template <typename _T>
concept reverse_iterable_and_subscriptable =
    reverse_iterable<_T> && subscriptable<_T>;

/********************************************************************************
 * @brief Check a type whether has a 'value_type' alias
 *******************************************************************************/
template <typename _T, typename = void>
struct has_value_type : std::false_type {};

template <typename _T>
struct has_value_type<_T, std::void_t<typename _T::value_type>>
    : std::true_type {};

template <typename _T>
concept valuable = has_value_type<_T>::value;

/********************************************************************************
 * @brief Check a valuable type whether uses a floating_point value_type
 *******************************************************************************/
template <typename _T>
concept floating_point_valuable =
    valuable<_T> && std::floating_point<typename _T::value_type>;

/********************************************************************************
 * @brief Check a valuable type whether uses an integral value_type
 *******************************************************************************/
template <typename _T>
concept integral_valuable =
    valuable<_T> && std::integral<typename _T::value_type>;

/********************************************************************************
 * @brief Check a valuable type whether uses an subscriptable value_type
 *******************************************************************************/
template <typename _T>
concept iterable_valuable = valuable<_T> && iterable<typename _T::value_type>;

/********************************************************************************
 * @brief Check a valuable type whether uses an subscriptable value_type
 *******************************************************************************/
template <typename _T>
concept subscriptable_valuable =
    valuable<_T> && subscriptable<typename _T::value_type>;

/********************************************************************************
 * @brief Generate a compile-time sequence {0, 1, ..., N - 1}
 *******************************************************************************/
template <int... _N> struct index_sequence {};

template <int _N, int... _S>
struct index_range_base : index_range_base<_N - 1, _N - 1, _S...> {};

template <int... _S> struct index_range_base<0, _S...> {
  using type = index_sequence<_S...>;
};

template <int _N, int... _S>
using index_range = typename index_range_base<_N, _S...>::type;

/********************************************************************************
 * @brief Get the subset of a tuple at compile time with given indices.
 *******************************************************************************/
template <int... _Indices, typename _Tuple>
auto tuple_subset(const _Tuple &tpl, index_sequence<_Indices...>)
    -> decltype(std::make_tuple(std::get<_Indices>(tpl)...)) {
  return std::make_tuple(std::get<_Indices>(tpl)...);
}

/********************************************************************************
 * @brief Get the tail of a tuple at compile time.
 *******************************************************************************/
template <typename _Head, typename... _Tail>
std::tuple<_Tail...> tuple_tail(const std::tuple<_Head, _Tail...> &tpl) {
  return tuple_subset(tpl, index_range<sizeof...(_Tail)>());
}

/********************************************************************************
 * @brief Get the rank of parameter pack at compile time.
 *******************************************************************************/
template <typename _T, _T... _Args> struct compile_time_rank {
  enum { value = 0 };
};

template <typename _T, _T _Head, _T... _Tail>
struct compile_time_rank<_T, _Head, (_Tail)...> {
  enum { value = 1 + sizeof...(_Tail) };
};

template <typename... _Ts> struct compile_time_type_rank {
  enum { value = 0 };
};

template <typename _Head, typename... _Tail>
struct compile_time_type_rank<_Head, _Tail...> {
  enum { value = 1 + sizeof...(_Tail) };
};

/********************************************************************************
 * @brief Parse a parameter pack at compile time.
 *******************************************************************************/
template <typename _T, _T... _Args> struct parameter_pack {
  using rank = internal::compile_time_rank<int, (_Args)...>;
  static constexpr int storage[rank::value] = {(_Args)...};
};

}  // namespace internal

}  // namespace mde

#endif  // MDE_UTILS_META_H_
