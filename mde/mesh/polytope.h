/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 22:41:19
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 22:41:19
 */

#ifndef MDE_MESH_POLYTOPE_H_
#define MDE_MESH_POLYTOPE_H_

#include <algorithm>
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace mde {

namespace mesh {

namespace internal {

/** @brief Transform scoped enumerator to underlying type. */
template <typename _E>
constexpr typename std::underlying_type<_E>::type underlying_cast(
    _E enumerator) noexcept {
  return static_cast<typename std::underlying_type<_E>::type>(enumerator);
}

struct pair_hash {
  template <typename _T1, typename _T2>
  size_t operator()(const std::pair<_T1, _T2>& p) const {
    auto h1 = std::hash<_T1>{}(p.first);
    auto h2 = std::hash<_T2>{}(p.second);
    return h1 ^ h2;
  }
};

}  // namespace internal

struct PolytopeType {
  static constexpr std::pair<int, int> kPoint = std::make_pair(0, 1);
  static constexpr std::pair<int, int> kLine = std::make_pair(1, 2);
  static constexpr std::pair<int, int> kTriangle = std::make_pair(2, 3);
  static constexpr std::pair<int, int> kQuadraliteral = std::make_pair(2, 4);
  static constexpr std::pair<int, int> kTetrahedron = std::make_pair(3, 4);
  static constexpr std::pair<int, int> kHexahedron = std::make_pair(3, 8);
};

static const std::unordered_map<std::pair<int, int>, int, internal::pair_hash>
    kEdgeCount = {
        {PolytopeType::kPoint, 0},       {PolytopeType::kLine, 0},
        {PolytopeType::kTriangle, 3},    {PolytopeType::kQuadraliteral, 4},
        {PolytopeType::kTetrahedron, 6}, {PolytopeType::kHexahedron, 12}};

static const std::unordered_map<std::pair<int, int>, int, internal::pair_hash>
    kFaceCount = {
        {PolytopeType::kPoint, 0},       {PolytopeType::kLine, 0},
        {PolytopeType::kTriangle, 0},    {PolytopeType::kQuadraliteral, 0},
        {PolytopeType::kTetrahedron, 4}, {PolytopeType::kHexahedron, 6}};

template <std::integral _T, int _Dimension, int _VertexCount> class Polytope {
 public:
  using Index = std::array<_T, _VertexCount>;
  Polytope() = default;
  explicit Polytope(const Index& index) : index_(index) {}
  explicit Polytope(std::initializer_list<_T> index) {
    std::copy(index.begin(), index.end(), index_.begin());
  }
  void SetVertices(const Index& index) { index_ = index; }
  Index& Vertices() { return index_; }
  const Index& Vertices() const { return index_; }
  constexpr int Dimension() const { return _Dimension; }
  constexpr int VertexCount() const { return _VertexCount; }
  int EdgeCount() const {
    return kEdgeCount.at(std::make_pair(_Dimension, _VertexCount));
  }
  int FaceCount() const {
    return kFaceCount.at(std::make_pair(_Dimension, _VertexCount));
  }

 private:
  Index index_;
};

template <std::integral _T> using Point = Polytope<_T, 0, 1>;
template <std::integral _T> using Line = Polytope<_T, 1, 2>;
template <std::integral _T> using Triangle = Polytope<_T, 2, 3>;
template <std::integral _T> using Quadraliteral = Polytope<_T, 2, 4>;
template <std::integral _T> using Tetrahedron = Polytope<_T, 3, 4>;
template <std::integral _T> using Hexahedron = Polytope<_T, 3, 8>;

}  // namespace mesh

}  // namespace mde

#endif  // MDE_MESH_POLYTOPE_H_
