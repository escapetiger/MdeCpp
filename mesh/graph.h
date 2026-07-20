// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/graph.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_GRAPH_H_
#define MDECPP_MESH_GRAPH_H_

#include <algorithm>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "mesh/indexer.h"

namespace mdecpp {

template <FloatingPoint T>
class Graph {
 public:
  Graph() = default;

  Graph(const DMatrix<T>& vertices, const DMatrix<int>& edges) {
    SetVertices(vertices);
    SetEdges(edges);
  }

  const DMatrix<T>& GetVertices() const { return vertices_; }
  const DMatrix<int>& GetEdges() const { return edges_; }

  int GetNDims() const {
    return vertices_.GetSize() > 0 ? vertices_.GetExtent(0) : 0;
  }

  int GetNVertices() const {
    return vertices_.GetSize() > 0 ? vertices_.GetExtent(1) : 0;
  }

  int GetNEdges() const {
    return edges_.GetSize() > 0 ? edges_.GetExtent(1) : 0;
  }

  void SetVertices(const DMatrix<T>& vertices) {
    vertices_.SetShape(DShape<2>(vertices.GetExtent(0), vertices.GetExtent(1)));
    vertices_ = vertices;
    if (edges_.GetSize() > 0) ValidateEdges(edges_);
  }

  void SetEdges(const DMatrix<int>& edges) {
    ValidateEdges(edges);
    edges_.SetShape(DShape<2>(edges.GetExtent(0), edges.GetExtent(1)));
    edges_ = edges;
  }

 private:
  DMatrix<T> vertices_;
  DMatrix<int> edges_;

  void ValidateEdges(const DMatrix<int>& edges) const {
    if (edges.GetSize() == 0) return;
    MDECPP_VERIFY(edges.GetExtent(0) == 2,
                  "Graph edges must have shape (2, n_edges)");
    const int* data = edges.HostRead();
    const int n_edges = edges.GetExtent(1);
    const auto& map = edges.GetMap();
    const int n_vertices = GetNVertices();
    for (int e = 0; e < n_edges; ++e) {
      const int i = data[map(0, e)];
      const int j = data[map(1, e)];
      MDECPP_VERIFY(i >= 0 && i < n_vertices && j >= 0 && j < n_vertices,
                    "Graph edge indices must reference existing vertices");
    }
  }
};

template <FloatingPoint T>
class SeparableGraph {
 public:
  SeparableGraph() = default;

  SeparableGraph(const DVector<int>& vertex_counts,
                 const DVector<T>& factor_vertices,
                 const DVector<int>& edge_counts,
                 const DMatrix<int>& factor_edges) {
    SetFactors(vertex_counts, factor_vertices, edge_counts, factor_edges);
  }

  static SeparableGraph<T> FromAxisVertices(
      const DVector<int>& vertex_counts, const DVector<T>& factor_vertices) {
    const int n_dims = vertex_counts.GetSize();
    const int* counts = vertex_counts.HostRead();

    int total_edges = 0;
    DVector<int> edge_counts(n_dims);
    int* edge_count_data = edge_counts.HostWrite();
    for (int d = 0; d < n_dims; ++d) {
      MDECPP_VERIFY(counts[d] >= 2, "Each graph factor needs at least 2 vertices");
      edge_count_data[d] = counts[d] - 1;
      total_edges += edge_count_data[d];
    }

    DMatrix<int> edges(2, total_edges);
    int* edge_data = edges.HostWrite();
    const auto& map = edges.GetMap();
    int offset = 0;
    for (int d = 0; d < n_dims; ++d) {
      for (int e = 0; e < edge_count_data[d]; ++e) {
        edge_data[map(0, offset + e)] = e;
        edge_data[map(1, offset + e)] = e + 1;
      }
      offset += edge_count_data[d];
    }

    return SeparableGraph<T>(vertex_counts, factor_vertices, edge_counts,
                             edges);
  }

  int GetNDims() const { return vertex_counts_.GetSize(); }
  const DVector<int>& GetNVertices() const { return vertex_counts_; }
  const DVector<int>& GetNEdges() const { return edge_counts_; }

  int GetNTotalVertices() const {
    const int* counts = vertex_counts_.HostRead();
    int total = 1;
    for (int d = 0; d < GetNDims(); ++d) total *= counts[d];
    return GetNDims() > 0 ? total : 0;
  }

  int GetNTotalEdges() const {
    const int* n_vertices = vertex_counts_.HostRead();
    const int* n_edges = edge_counts_.HostRead();
    const int total_vertices = GetNTotalVertices();
    int total_edges = 0;
    for (int d = 0; d < GetNDims(); ++d) {
      total_edges += n_edges[d] * total_vertices / n_vertices[d];
    }
    return total_edges;
  }

  DVector<T> GetFactorVertices(int dim) const {
    ValidateDim(dim);
    const int* offsets = vertex_offsets_.HostRead();
    DVector<T> result(offsets[dim + 1] - offsets[dim]);
    const T* src = factor_vertices_.HostRead();
    T* dst = result.HostWrite();
    for (int i = 0; i < result.GetSize(); ++i) {
      dst[i] = src[offsets[dim] + i];
    }
    return result;
  }

  DMatrix<int> GetFactorEdges(int dim) const {
    ValidateDim(dim);
    const int* offsets = edge_offsets_.HostRead();
    const int n_edges = offsets[dim + 1] - offsets[dim];
    DMatrix<int> result(2, n_edges);
    const int* src = factor_edges_.HostRead();
    int* dst = result.HostWrite();
    const auto& src_map = factor_edges_.GetMap();
    const auto& dst_map = result.GetMap();
    for (int e = 0; e < n_edges; ++e) {
      dst[dst_map(0, e)] = src[src_map(0, offsets[dim] + e)];
      dst[dst_map(1, e)] = src[src_map(1, offsets[dim] + e)];
    }
    return result;
  }

  Graph<T> Full() const {
    const int n_dims = GetNDims();
    DMatrix<T> vertices(n_dims, GetNTotalVertices());
    T* vertex_data = vertices.HostWrite();
    const auto& vertex_map = vertices.GetMap();

    TensorIndexer indexer(vertex_counts_);
    for (int p = 0; p < GetNTotalVertices(); ++p) {
      DVector<int> multi = indexer.LinearToMulti(p);
      const int* idx = multi.HostRead();
      for (int d = 0; d < n_dims; ++d) {
        vertex_data[vertex_map(d, p)] = FactorVertex(d, idx[d]);
      }
    }

    DMatrix<int> edges(2, GetNTotalEdges());
    int* edge_data = edges.HostWrite();
    const auto& edge_map = edges.GetMap();
    int edge_offset = 0;
    const int* n_edges = edge_counts_.HostRead();
    for (int d = 0; d < n_dims; ++d) {
      DMatrix<int> factor_edges = GetFactorEdges(d);
      const int* factor_edge_data = factor_edges.HostRead();
      const auto& factor_edge_map = factor_edges.GetMap();
      DVector<int> other_shape = MakeOtherShape(d);
      const int n_batches = Product(other_shape);
      TensorIndexer other_indexer(other_shape);

      for (int batch = 0; batch < n_batches; ++batch) {
        DVector<int> other_multi =
            n_dims == 1 ? DVector<int>(1) : other_indexer.LinearToMulti(batch);
        for (int e = 0; e < n_edges[d]; ++e) {
          DVector<int> first = ExpandOtherMulti(d, other_multi);
          DVector<int> second = first;
          int* first_data = first.HostReadWrite();
          int* second_data = second.HostReadWrite();
          first_data[d] = factor_edge_data[factor_edge_map(0, e)];
          second_data[d] = factor_edge_data[factor_edge_map(1, e)];
          edge_data[edge_map(0, edge_offset)] = indexer.MultiToLinear(first);
          edge_data[edge_map(1, edge_offset)] = indexer.MultiToLinear(second);
          ++edge_offset;
        }
      }
    }

    return Graph<T>(vertices, edges);
  }

 private:
  DVector<int> vertex_counts_;
  DVector<int> vertex_offsets_;
  DVector<T> factor_vertices_;
  DVector<int> edge_counts_;
  DVector<int> edge_offsets_;
  DMatrix<int> factor_edges_;

  void SetFactors(const DVector<int>& vertex_counts,
                  const DVector<T>& factor_vertices,
                  const DVector<int>& edge_counts,
                  const DMatrix<int>& factor_edges) {
    const int n_dims = vertex_counts.GetSize();
    MDECPP_VERIFY(n_dims > 0, "SeparableGraph needs at least one factor");
    MDECPP_VERIFY(edge_counts.GetSize() == n_dims,
                  "Vertex and edge factor counts must have the same length");
    MDECPP_VERIFY(factor_edges.GetExtent(0) == 2,
                  "Factor edges must have shape (2, n_edges)");

    vertex_counts_.SetShape(DShape<1>(vertex_counts.GetSize()));
    vertex_counts_ = vertex_counts;
    factor_vertices_.SetShape(DShape<1>(factor_vertices.GetSize()));
    factor_vertices_ = factor_vertices;
    edge_counts_.SetShape(DShape<1>(edge_counts.GetSize()));
    edge_counts_ = edge_counts;
    factor_edges_.SetShape(
        DShape<2>(factor_edges.GetExtent(0), factor_edges.GetExtent(1)));
    factor_edges_ = factor_edges;

    DVector<int> vertex_offsets = BuildOffsets(vertex_counts_);
    vertex_offsets_.SetShape(DShape<1>(vertex_offsets.GetSize()));
    vertex_offsets_ = vertex_offsets;
    DVector<int> edge_offsets = BuildOffsets(edge_counts_);
    edge_offsets_.SetShape(DShape<1>(edge_offsets.GetSize()));
    edge_offsets_ = edge_offsets;
    MDECPP_VERIFY(vertex_offsets_.HostRead()[n_dims] == factor_vertices.GetSize(),
                  "Packed factor vertex count mismatch");
    MDECPP_VERIFY(edge_offsets_.HostRead()[n_dims] == factor_edges.GetExtent(1),
                  "Packed factor edge count mismatch");

    ValidateFactorEdges();
  }

  static DVector<int> BuildOffsets(const DVector<int>& counts) {
    DVector<int> offsets(counts.GetSize() + 1);
    const int* count_data = counts.HostRead();
    int* offset_data = offsets.HostWrite();
    offset_data[0] = 0;
    for (int d = 0; d < counts.GetSize(); ++d) {
      MDECPP_VERIFY(count_data[d] >= 0, "Factor counts must be nonnegative");
      offset_data[d + 1] = offset_data[d] + count_data[d];
    }
    return offsets;
  }

  void ValidateFactorEdges() const {
    const int* edge_offsets = edge_offsets_.HostRead();
    const int* vertex_counts = vertex_counts_.HostRead();
    const int* edges = factor_edges_.HostRead();
    const auto& map = factor_edges_.GetMap();
    for (int d = 0; d < GetNDims(); ++d) {
      MDECPP_VERIFY(vertex_counts[d] > 0, "Factor vertex counts must be positive");
      for (int e = edge_offsets[d]; e < edge_offsets[d + 1]; ++e) {
        const int i = edges[map(0, e)];
        const int j = edges[map(1, e)];
        MDECPP_VERIFY(i >= 0 && i < vertex_counts[d] && j >= 0 &&
                          j < vertex_counts[d],
                      "Factor edge indices must reference local vertices");
      }
    }
  }

  void ValidateDim(int dim) const {
    MDECPP_VERIFY(dim >= 0 && dim < GetNDims(), "Dimension index out of bounds");
  }

  T FactorVertex(int dim, int local_index) const {
    const int* offsets = vertex_offsets_.HostRead();
    return factor_vertices_.HostRead()[offsets[dim] + local_index];
  }

  DVector<int> MakeOtherShape(int dim) const {
    const int n_dims = GetNDims();
    DVector<int> shape(std::max(1, n_dims - 1));
    int* dst = shape.HostWrite();
    const int* counts = vertex_counts_.HostRead();
    if (n_dims == 1) {
      dst[0] = 1;
      return shape;
    }
    int j = 0;
    for (int d = 0; d < n_dims; ++d) {
      if (d == dim) continue;
      dst[j++] = counts[d];
    }
    return shape;
  }

  DVector<int> ExpandOtherMulti(int dim, const DVector<int>& other) const {
    DVector<int> result(GetNDims());
    int* dst = result.HostWrite();
    const int* src = other.HostRead();
    int j = 0;
    for (int d = 0; d < GetNDims(); ++d) {
      if (d == dim) {
        dst[d] = 0;
      } else {
        dst[d] = src[j++];
      }
    }
    return result;
  }

  static int Product(const DVector<int>& values) {
    const int* data = values.HostRead();
    int result = 1;
    for (int i = 0; i < values.GetSize(); ++i) result *= data[i];
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_GRAPH_H_
