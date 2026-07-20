// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/grid.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_GRID_H_
#define MDECPP_MESH_GRID_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "mesh/boundary_condition.h"
#include "mesh/graph.h"
#include "mesh/indexer.h"

namespace mdecpp {

template <FloatingPoint T>
class Grid {
 public:
  Grid() = default;

  Grid(const DVector<int>& vertex_counts, const DVector<T>& vertices) {
    SetAxes(vertex_counts, vertices);
  }

  int GetNDims() const { return vertex_counts_.GetSize(); }
  const DVector<int>& GetVertexCounts() const { return vertex_counts_; }
  const DVector<int>& GetResolution() const { return resolution_; }

  int GetNVertices() const { return Product(vertex_counts_); }
  int GetNElements() const { return Product(resolution_); }

  int GetNVerticesPerElement() const {
    int result = 1;
    for (int d = 0; d < GetNDims(); ++d) result *= 2;
    return result;
  }

  DVector<T> GetAxisVertices(int dim) const {
    ValidateDim(dim);
    return CopyPackedRange(vertices_, axis_offsets_, dim);
  }

  DVector<T> GetAxisCentroids(int dim) const {
    ValidateDim(dim);
    return CopyPackedRange(centroids_, element_offsets_, dim);
  }

  DVector<T> GetAxisSpacings(int dim) const {
    ValidateDim(dim);
    return CopyPackedRange(spacings_, element_offsets_, dim);
  }

  DMatrix<T> GetBBox() const {
    DMatrix<T> bbox(2, GetNDims());
    T* data = bbox.HostWrite();
    const auto& map = bbox.GetMap();
    for (int d = 0; d < GetNDims(); ++d) {
      DVector<T> axis = GetAxisVertices(d);
      const T* axis_data = axis.HostRead();
      data[map(0, d)] = axis_data[0];
      data[map(1, d)] = axis_data[axis.GetSize() - 1];
    }
    return bbox;
  }

  DVector<int> LinearToMultiIndex(int element) const {
    return TensorIndexer(resolution_).LinearToMulti(element);
  }

  int MultiToLinearIndex(const DVector<int>& multi,
                         MeshPadding padding = MeshPadding::kEmpty) const {
    return TensorIndexer(resolution_).MultiToLinear(multi, padding);
  }

  DVector<int> GetInternalElements() const {
    int count = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (!IsBoundaryElement(e)) ++count;
    }

    DVector<int> result(count);
    int* data = result.HostWrite();
    int offset = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (!IsBoundaryElement(e)) data[offset++] = e;
    }
    return result;
  }

  DVector<int> GetBoundaryElements() const {
    int count = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (IsBoundaryElement(e)) ++count;
    }

    DVector<int> result(count);
    int* data = result.HostWrite();
    int offset = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (IsBoundaryElement(e)) data[offset++] = e;
    }
    return result;
  }

  DVector<int> GetBoundaryElements(int local_face) const {
    ValidateLocalFace(local_face);
    const int dim = local_face / 2;
    const bool lower = local_face % 2 == 0;
    const int n = GetNElements() / resolution_.HostRead()[dim];
    DVector<int> result(n);
    int* data = result.HostWrite();
    int offset = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<int> multi = LinearToMultiIndex(e);
      const int index = multi.HostRead()[dim];
      if ((lower && index == 0) ||
          (!lower && index == resolution_.HostRead()[dim] - 1)) {
        data[offset++] = e;
      }
    }
    return result;
  }

  DVector<int> FindInternalElements(const DVector<int>& elements,
                                    int local_face) const {
    ValidateLocalFace(local_face);
    int count = 0;
    const int* src = elements.HostRead();
    for (int i = 0; i < elements.GetSize(); ++i) {
      if (!IsBoundaryFace(src[i], local_face)) ++count;
    }
    DVector<int> result(count);
    int* out = result.HostWrite();
    int offset = 0;
    for (int i = 0; i < elements.GetSize(); ++i) {
      if (!IsBoundaryFace(src[i], local_face)) out[offset++] = src[i];
    }
    return result;
  }

  DVector<int> FindBoundaryElements(const DVector<int>& elements,
                                    int local_face) const {
    ValidateLocalFace(local_face);
    int count = 0;
    const int* src = elements.HostRead();
    for (int i = 0; i < elements.GetSize(); ++i) {
      if (IsBoundaryFace(src[i], local_face)) ++count;
    }
    DVector<int> result(count);
    int* out = result.HostWrite();
    int offset = 0;
    for (int i = 0; i < elements.GetSize(); ++i) {
      if (IsBoundaryFace(src[i], local_face)) out[offset++] = src[i];
    }
    return result;
  }

  bool IsBoundaryFace(int element, int local_face) const {
    ValidateLocalFace(local_face);
    DVector<int> multi = LinearToMultiIndex(element);
    const int* index = multi.HostRead();
    const int dim = local_face / 2;
    const bool lower = local_face % 2 == 0;
    return lower ? index[dim] == 0
                 : index[dim] == resolution_.HostRead()[dim] - 1;
  }

  DVector<int> FindNeighborElements(
      const DVector<int>& elements, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateLocalFace(local_face);
    DVector<int> result(elements.GetSize());
    const int* src = elements.HostRead();
    int* dst = result.HostWrite();
    for (int i = 0; i < elements.GetSize(); ++i) {
      dst[i] = FindNeighborElement(src[i], local_face, bc);
    }
    return result;
  }

  int FindNeighborElement(
      int element, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateLocalFace(local_face);
    DVector<int> multi = LinearToMultiIndex(element);
    int* index = multi.HostReadWrite();
    const int dim = local_face / 2;
    const bool lower = local_face % 2 == 0;
    index[dim] += lower ? -1 : 1;
    const MeshPadding padding =
        bc == MeshBoundaryCondition::kPeriodic ? MeshPadding::kWrap
                                               : MeshPadding::kEmpty;
    return MultiToLinearIndex(multi, padding);
  }

  DVector<int> FindNeighborLocalFaces(
      const DVector<int>& elements, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateLocalFace(local_face);
    DVector<int> result(elements.GetSize());
    const int* src = elements.HostRead();
    int* dst = result.HostWrite();
    for (int i = 0; i < elements.GetSize(); ++i) {
      dst[i] = FindNeighborElement(src[i], local_face, bc) < 0
                   ? -1
                   : OppositeLocalFace(local_face);
    }
    return result;
  }

  int FindNeighborLocalFace(
      int element, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    return FindNeighborElement(element, local_face, bc) < 0
               ? -1
               : OppositeLocalFace(local_face);
  }

  SeparableGraph<T> Graphify() const {
    return SeparableGraph<T>::FromAxisVertices(vertex_counts_, vertices_);
  }

  DMatrix<T> Collocate(const DMatrix<T>& reference_nodes) const {
    DVector<int> elements(GetNElements());
    int* data = elements.HostWrite();
    for (int e = 0; e < elements.GetSize(); ++e) data[e] = e;
    return Collocate(reference_nodes, elements);
  }

  DMatrix<T> Collocate(const DMatrix<T>& reference_nodes,
                       const DVector<int>& elements) const {
    MDECPP_VERIFY(reference_nodes.GetExtent(0) == GetNDims(),
                  "Reference node dimension mismatch");
    const int n_points = reference_nodes.GetExtent(1);
    DMatrix<T> result(GetNDims(), n_points * elements.GetSize());
    const T* x = reference_nodes.HostRead();
    T* y = result.HostWrite();
    const auto& x_map = reference_nodes.GetMap();
    const auto& y_map = result.GetMap();

    const int* element_data = elements.HostRead();
    for (int ie = 0; ie < elements.GetSize(); ++ie) {
      DVector<int> multi = LinearToMultiIndex(element_data[ie]);
      const int* index = multi.HostRead();
      for (int p = 0; p < n_points; ++p) {
        const int out_point = ie * n_points + p;
        for (int d = 0; d < GetNDims(); ++d) {
          y[y_map(d, out_point)] =
              AxisCentroid(d, index[d]) + AxisSpacing(d, index[d]) *
                                             x[x_map(d, p)];
        }
      }
    }
    return result;
  }

  Grid<T> Refine(int n_levels = 1) const {
    MDECPP_VERIFY(n_levels >= 0, "Refinement levels must be nonnegative");
    if (n_levels == 0) return *this;

    int factor = 1;
    for (int i = 0; i < n_levels; ++i) factor *= 2;

    DVector<int> new_counts(GetNDims());
    int* new_count_data = new_counts.HostWrite();
    const int* resolution = resolution_.HostRead();
    int total_vertices = 0;
    for (int d = 0; d < GetNDims(); ++d) {
      new_count_data[d] = resolution[d] * factor + 1;
      total_vertices += new_count_data[d];
    }

    DVector<T> new_vertices(total_vertices);
    T* dst = new_vertices.HostWrite();
    int offset = 0;
    for (int d = 0; d < GetNDims(); ++d) {
      DVector<T> axis = GetAxisVertices(d);
      const T* axis_data = axis.HostRead();
      for (int e = 0; e < resolution[d]; ++e) {
        const T a = axis_data[e];
        const T b = axis_data[e + 1];
        const T h = (b - a) / T(factor);
        if (e == 0) dst[offset++] = a;
        for (int j = 1; j <= factor; ++j) dst[offset++] = a + T(j) * h;
      }
    }

    return Grid<T>(new_counts, new_vertices);
  }

  T ComputeMeasure() const {
    const T* h = spacings_.HostRead();
    T result = std::numeric_limits<T>::infinity();
    for (int i = 0; i < spacings_.GetSize(); ++i) result = std::min(result, h[i]);
    return result;
  }

  DVector<T> ComputeElementJacobianDeterminants() const {
    DVector<T> det(GetNElements());
    T* data = det.HostWrite();
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<int> multi = LinearToMultiIndex(e);
      const int* index = multi.HostRead();
      T value = T(1);
      for (int d = 0; d < GetNDims(); ++d) {
        value *= AxisSpacing(d, index[d]);
      }
      data[e] = value;
    }
    return det;
  }

  DTensor<T, 3> ComputeElementJacobians() const {
    DTensor<T, 3> jac(GetNDims(), GetNDims(), GetNElements());
    jac = T(0);
    T* data = jac.HostReadWrite();
    const auto& map = jac.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<int> multi = LinearToMultiIndex(e);
      const int* index = multi.HostRead();
      for (int d = 0; d < GetNDims(); ++d) {
        data[map(d, d, e)] = AxisSpacing(d, index[d]);
      }
    }
    return jac;
  }

  DTensor<T, 3> ComputeElementInverseJacobians() const {
    DTensor<T, 3> inv(GetNDims(), GetNDims(), GetNElements());
    inv = T(0);
    T* data = inv.HostReadWrite();
    const auto& map = inv.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<int> multi = LinearToMultiIndex(e);
      const int* index = multi.HostRead();
      for (int d = 0; d < GetNDims(); ++d) {
        data[map(d, d, e)] = T(1) / AxisSpacing(d, index[d]);
      }
    }
    return inv;
  }

  DVector<T> ComputeFaceJacobianDeterminants(int local_face) const {
    ValidateLocalFace(local_face);
    const int normal_dim = local_face / 2;
    DVector<T> det(GetNElements());
    T* data = det.HostWrite();
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<int> multi = LinearToMultiIndex(e);
      const int* index = multi.HostRead();
      T value = T(1);
      for (int d = 0; d < GetNDims(); ++d) {
        if (d == normal_dim) continue;
        value *= AxisSpacing(d, index[d]);
      }
      data[e] = value;
    }
    return det;
  }

  DVector<T> ComputeFaceScalingFactors(int local_face) const {
    DVector<T> face = ComputeFaceJacobianDeterminants(local_face);
    DVector<T> element = ComputeElementJacobianDeterminants();
    DVector<T> result(GetNElements());
    T* out = result.HostWrite();
    const T* f = face.HostRead();
    const T* e = element.HostRead();
    for (int i = 0; i < result.GetSize(); ++i) {
      MDECPP_VERIFY(e[i] != T(0),
                    "Element Jacobian determinant must be nonzero");
      out[i] = f[i] / e[i];
    }
    return result;
  }

  DVector<T> ComputeOutwardNormal(int local_face) const {
    ValidateLocalFace(local_face);
    DVector<T> normal(GetNDims());
    normal = T(0);
    T* data = normal.HostReadWrite();
    const int dim = local_face / 2;
    data[dim] = local_face % 2 == 0 ? T(-1) : T(1);
    return normal;
  }

  DVector<T> ComputeDirection() const {
    DVector<T> direction(GetNDims());
    T* data = direction.HostWrite();
    if (GetNDims() == 1) {
      data[0] = T(1);
      return direction;
    }
    const T value = T(1) / std::sqrt(T(GetNDims()));
    for (int d = 0; d < GetNDims(); ++d) data[d] = value;
    return direction;
  }

 protected:
  DVector<int> vertex_counts_;
  DVector<int> axis_offsets_;
  DVector<T> vertices_;
  DVector<int> resolution_;
  DVector<int> element_offsets_;
  DVector<T> centroids_;
  DVector<T> spacings_;

  void SetAxes(const DVector<int>& vertex_counts, const DVector<T>& vertices) {
    const int n_dims = vertex_counts.GetSize();
    MDECPP_VERIFY(n_dims > 0, "Grid dimension must be positive");
    vertex_counts_.SetShape(DShape<1>(vertex_counts.GetSize()));
    vertex_counts_ = vertex_counts;
    vertices_.SetShape(DShape<1>(vertices.GetSize()));
    vertices_ = vertices;

    DVector<int> new_axis_offsets = BuildOffsets(vertex_counts_);
    axis_offsets_.SetShape(DShape<1>(new_axis_offsets.GetSize()));
    axis_offsets_ = new_axis_offsets;
    MDECPP_VERIFY(axis_offsets_.HostRead()[n_dims] == vertices.GetSize(),
                  "Packed grid vertex count mismatch");

    resolution_.SetShape(DShape<1>(n_dims));
    int* resolution = resolution_.HostWrite();
    const int* vertex_counts_data = vertex_counts_.HostRead();
    int total_elements_1d = 0;
    for (int d = 0; d < n_dims; ++d) {
      MDECPP_VERIFY(vertex_counts_data[d] >= 2,
                    "Each grid axis needs at least two vertices");
      resolution[d] = vertex_counts_data[d] - 1;
      total_elements_1d += resolution[d];
      ValidateAxis(d);
    }

    DVector<int> new_element_offsets = BuildOffsets(resolution_);
    element_offsets_.SetShape(DShape<1>(new_element_offsets.GetSize()));
    element_offsets_ = new_element_offsets;
    centroids_.SetShape(DShape<1>(total_elements_1d));
    spacings_.SetShape(DShape<1>(total_elements_1d));
    T* c = centroids_.HostWrite();
    T* h = spacings_.HostWrite();
    const T* v = vertices_.HostRead();
    const int* axis_offsets = axis_offsets_.HostRead();
    const int* element_offsets = element_offsets_.HostRead();
    for (int d = 0; d < n_dims; ++d) {
      for (int i = 0; i < resolution[d]; ++i) {
        const T left = v[axis_offsets[d] + i];
        const T right = v[axis_offsets[d] + i + 1];
        c[element_offsets[d] + i] = (left + right) / T(2);
        h[element_offsets[d] + i] = right - left;
      }
    }
  }

  static DVector<int> BuildOffsets(const DVector<int>& counts) {
    DVector<int> offsets(counts.GetSize() + 1);
    const int* count_data = counts.HostRead();
    int* offset_data = offsets.HostWrite();
    offset_data[0] = 0;
    for (int d = 0; d < counts.GetSize(); ++d) {
      MDECPP_VERIFY(count_data[d] >= 0, "Counts must be nonnegative");
      offset_data[d + 1] = offset_data[d] + count_data[d];
    }
    return offsets;
  }

  void ValidateAxis(int dim) const {
    const T* vertices = vertices_.HostRead();
    const int* offsets = axis_offsets_.HostRead();
    for (int i = offsets[dim] + 1; i < offsets[dim + 1]; ++i) {
      MDECPP_VERIFY(vertices[i] > vertices[i - 1],
                    "Grid axis vertices must be strictly ascending");
    }
  }

  void ValidateDim(int dim) const {
    MDECPP_VERIFY(dim >= 0 && dim < GetNDims(), "Dimension index out of bounds");
  }

  void ValidateLocalFace(int local_face) const {
    MDECPP_VERIFY(local_face >= 0 && local_face < 2 * GetNDims(),
                  "Local face index out of bounds");
  }

  static int OppositeLocalFace(int local_face) {
    return local_face % 2 == 0 ? local_face + 1 : local_face - 1;
  }

  bool IsBoundaryElement(int element) const {
    DVector<int> multi = LinearToMultiIndex(element);
    const int* index = multi.HostRead();
    const int* resolution = resolution_.HostRead();
    for (int d = 0; d < GetNDims(); ++d) {
      if (index[d] == 0 || index[d] == resolution[d] - 1) return true;
    }
    return false;
  }

  T AxisCentroid(int dim, int local_element) const {
    return centroids_.HostRead()[element_offsets_.HostRead()[dim] +
                                 local_element];
  }

  T AxisSpacing(int dim, int local_element) const {
    return spacings_.HostRead()[element_offsets_.HostRead()[dim] +
                                local_element];
  }

  static int Product(const DVector<int>& values) {
    if (values.GetSize() == 0) return 0;
    const int* data = values.HostRead();
    int result = 1;
    for (int i = 0; i < values.GetSize(); ++i) result *= data[i];
    return result;
  }

  DVector<T> CopyPackedRange(const DVector<T>& packed,
                             const DVector<int>& offsets, int dim) const {
    const int* offset_data = offsets.HostRead();
    DVector<T> result(offset_data[dim + 1] - offset_data[dim]);
    const T* src = packed.HostRead();
    T* dst = result.HostWrite();
    for (int i = 0; i < result.GetSize(); ++i) {
      dst[i] = src[offset_data[dim] + i];
    }
    return result;
  }
};

template <FloatingPoint T>
class UniformGrid : public Grid<T> {
 public:
  UniformGrid(const DVector<T>& low, const DVector<T>& high,
              const DVector<int>& resolution)
      : Grid<T>(BuildVertexCounts(resolution),
                BuildVertices(low, high, resolution)) {}

  UniformGrid<T> Refine(int n_levels = 1) const {
    MDECPP_VERIFY(n_levels >= 0, "Refinement levels must be nonnegative");
    int factor = 1;
    for (int i = 0; i < n_levels; ++i) factor *= 2;

    const int nd = this->GetNDims();
    DVector<T> low(nd);
    DVector<T> high(nd);
    DVector<int> resolution(nd);
    T* low_data = low.HostWrite();
    T* high_data = high.HostWrite();
    int* resolution_data = resolution.HostWrite();
    DMatrix<T> bbox = this->GetBBox();
    const T* bbox_data = bbox.HostRead();
    const auto& bbox_map = bbox.GetMap();
    const int* old_resolution = this->GetResolution().HostRead();
    for (int d = 0; d < nd; ++d) {
      low_data[d] = bbox_data[bbox_map(0, d)];
      high_data[d] = bbox_data[bbox_map(1, d)];
      resolution_data[d] = old_resolution[d] * factor;
    }
    return UniformGrid<T>(low, high, resolution);
  }

 private:
  static DVector<int> BuildVertexCounts(const DVector<int>& resolution) {
    DVector<int> counts(resolution.GetSize());
    const int* r = resolution.HostRead();
    int* data = counts.HostWrite();
    for (int d = 0; d < resolution.GetSize(); ++d) {
      MDECPP_VERIFY(r[d] > 0, "Grid resolution must be positive");
      data[d] = r[d] + 1;
    }
    return counts;
  }

  static DVector<T> BuildVertices(const DVector<T>& low, const DVector<T>& high,
                                  const DVector<int>& resolution) {
    MDECPP_VERIFY(low.GetSize() == high.GetSize() &&
                      low.GetSize() == resolution.GetSize(),
                  "UniformGrid dimension mismatch");
    const T* a = low.HostRead();
    const T* b = high.HostRead();
    const int* r = resolution.HostRead();
    int total = 0;
    for (int d = 0; d < resolution.GetSize(); ++d) {
      MDECPP_VERIFY(r[d] > 0, "Grid resolution must be positive");
      MDECPP_VERIFY(b[d] > a[d], "Grid bounds must be strictly ascending");
      total += r[d] + 1;
    }

    DVector<T> vertices(total);
    T* data = vertices.HostWrite();
    int offset = 0;
    for (int d = 0; d < resolution.GetSize(); ++d) {
      const T h = (b[d] - a[d]) / T(r[d]);
      for (int i = 0; i <= r[d]; ++i) data[offset++] = a[d] + T(i) * h;
    }
    return vertices;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_GRID_H_
