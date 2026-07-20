// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/triangulation.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_TRIANGULATION_H_
#define MDECPP_MESH_TRIANGULATION_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "mesh/boundary_condition.h"
#include "mesh/graph.h"

namespace mdecpp {

template <FloatingPoint T>
class Triangulation {
 public:
  Triangulation() = default;

  Triangulation(const Triangulation& other) { CopyFrom(other); }

  Triangulation(Triangulation&& other) noexcept = default;

  Triangulation(const DMatrix<T>& vertices, const DMatrix<int>& elements) {
    SetMesh(vertices, elements);
  }

  Triangulation& operator=(const Triangulation& other) {
    if (this != &other) CopyFrom(other);
    return *this;
  }

  Triangulation& operator=(Triangulation&& other) noexcept = default;

  const DMatrix<T>& GetVertices() const { return vertices_; }
  const DMatrix<int>& GetElements() const { return elements_; }
  const DMatrix<int>& GetFaces() const { return faces_; }
  const DMatrix<int>& GetElementFaces() const { return element_faces_; }
  const DMatrix<int>& GetFaceElements() const { return face_elements_; }
  const DVector<int>& GetBoundaryFaces() const { return boundary_faces_; }
  const DVector<int>& GetPeriodicFaceMap() const { return periodic_face_map_; }

  int GetNDims() const { return vertices_.GetSize() > 0 ? vertices_.GetExtent(0) : 0; }
  int GetNVertices() const { return vertices_.GetSize() > 0 ? vertices_.GetExtent(1) : 0; }
  int GetNElements() const { return elements_.GetSize() > 0 ? elements_.GetExtent(1) : 0; }
  int GetNVerticesPerElement() const { return elements_.GetSize() > 0 ? elements_.GetExtent(0) : 0; }
  int GetNFaces() const { return faces_.GetSize() > 0 ? faces_.GetExtent(1) : 0; }
  int GetNVerticesPerFace() const { return faces_.GetSize() > 0 ? faces_.GetExtent(0) : 0; }
  int GetNBoundaryFaces() const { return boundary_faces_.GetSize(); }
  bool HasPeriodicFaceMap() const {
    return periodic_face_map_.GetSize() == GetNFaces();
  }

  Graph<T> Graphify() const {
    const int nve = GetNVerticesPerElement();
    const int candidates = GetNElements() * nve * (nve - 1) / 2;
    DMatrix<int> edges(2, candidates);
    int* edge_data = edges.HostWrite();
    const auto& edge_map = edges.GetMap();
    int n_edges = 0;

    const int* element_data = elements_.HostRead();
    const auto& elem_map = elements_.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      for (int i = 0; i < nve; ++i) {
        for (int j = i + 1; j < nve; ++j) {
          int a = element_data[elem_map(i, e)];
          int b = element_data[elem_map(j, e)];
          if (a > b) std::swap(a, b);
          if (ContainsEdge(edges, n_edges, a, b)) continue;
          edge_data[edge_map(0, n_edges)] = a;
          edge_data[edge_map(1, n_edges)] = b;
          ++n_edges;
        }
      }
    }

    DMatrix<int> compact_edges(2, n_edges);
    CopyMatrixColumns(edges, compact_edges, n_edges);
    return Graph<T>(vertices_, compact_edges);
  }

  DTensor<T, 3> FindElementVertices() const {
    DVector<int> elements(GetNElements());
    int* data = elements.HostWrite();
    for (int e = 0; e < elements.GetSize(); ++e) data[e] = e;
    return FindElementVertices(elements);
  }

  DTensor<T, 3> FindElementVertices(const DVector<int>& elements) const {
    DTensor<T, 3> result(GetNDims(), GetNVerticesPerElement(),
                         elements.GetSize());
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const int* selected = elements.HostRead();
    const int* elem_data = elements_.HostRead();
    const auto& elem_map = elements_.GetMap();
    const T* vert_data = vertices_.HostRead();
    const auto& vert_map = vertices_.GetMap();

    for (int k = 0; k < elements.GetSize(); ++k) {
      const int e = selected[k];
      ValidateElementIndex(e);
      for (int lv = 0; lv < GetNVerticesPerElement(); ++lv) {
        const int gv = elem_data[elem_map(lv, e)];
        for (int d = 0; d < GetNDims(); ++d) {
          out[out_map(d, lv, k)] = vert_data[vert_map(d, gv)];
        }
      }
    }
    return result;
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
    const T* xi = reference_nodes.HostRead();
    const auto& xi_map = reference_nodes.GetMap();
    T* y = result.HostWrite();
    const auto& y_map = result.GetMap();
    const int* selected = elements.HostRead();

    for (int k = 0; k < elements.GetSize(); ++k) {
      const int e = selected[k];
      ValidateElementIndex(e);
      for (int p = 0; p < n_points; ++p) {
        const int out_point = k * n_points + p;
        for (int d = 0; d < GetNDims(); ++d) {
          T value = VertexCoord(e, 0, d);
          for (int j = 0; j < GetNDims(); ++j) {
            value += (VertexCoord(e, j + 1, d) - VertexCoord(e, 0, d)) *
                     xi[xi_map(j, p)];
          }
          y[y_map(d, out_point)] = value;
        }
      }
    }
    return result;
  }

  DVector<T> ComputeElementJacobianDeterminants() const {
    DVector<T> det(GetNElements());
    T* data = det.HostWrite();
    for (int e = 0; e < GetNElements(); ++e) {
      data[e] = ElementJacobianDeterminant(e);
    }
    return det;
  }

  DTensor<T, 3> ComputeElementJacobians() const {
    DTensor<T, 3> jac(GetNDims(), GetNDims(), GetNElements());
    T* data = jac.HostWrite();
    const auto& map = jac.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      for (int j = 0; j < GetNDims(); ++j) {
        for (int d = 0; d < GetNDims(); ++d) {
          data[map(d, j, e)] =
              VertexCoord(e, j + 1, d) - VertexCoord(e, 0, d);
        }
      }
    }
    return jac;
  }

  DTensor<T, 3> ComputeElementInverseJacobians() const {
    DTensor<T, 3> inv(GetNDims(), GetNDims(), GetNElements());
    T* data = inv.HostWrite();
    const auto& map = inv.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      DMatrix<T> jac = ElementJacobian(e);
      LinearSolver<T> solver;
      solver.SetOperator(jac);
      for (int col = 0; col < GetNDims(); ++col) {
        DVector<T> rhs(GetNDims());
        rhs = T(0);
        rhs.HostReadWrite()[col] = T(1);
        DVector<T> x(GetNDims());
        solver.LinearSolve(rhs, x);
        const T* x_data = x.HostRead();
        for (int row = 0; row < GetNDims(); ++row) {
          data[map(row, col, e)] = x_data[row];
        }
      }
    }
    return inv;
  }

  DVector<T> ComputeFaceJacobianDeterminants(int local_face) const {
    ValidateLocalFace(local_face);
    DVector<T> det(GetNElements());
    T* data = det.HostWrite();
    for (int e = 0; e < GetNElements(); ++e) {
      data[e] = FaceJacobianDeterminant(e, local_face);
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

  DMatrix<T> ComputeOutwardNormals(int local_face) const {
    ValidateLocalFace(local_face);
    DMatrix<T> normals(GetNDims(), GetNElements());
    T* data = normals.HostWrite();
    const auto& map = normals.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      DVector<T> normal = FaceNormal(e, local_face);
      const T* normal_data = normal.HostRead();
      for (int d = 0; d < GetNDims(); ++d) {
        data[map(d, e)] = normal_data[d];
      }
    }
    return normals;
  }

  DVector<T> ComputeDirection() const {
    DVector<T> direction(GetNDims());
    T* data = direction.HostWrite();
    if (GetNDims() == 1) {
      data[0] = T(1);
      return direction;
    }

    for (int attempt = 0; attempt < 16; ++attempt) {
      T norm = T(0);
      for (int d = 0; d < GetNDims(); ++d) {
        data[d] = T((d + 1) * (attempt + 1) + 1);
        norm += data[d] * data[d];
      }
      norm = std::sqrt(norm);
      for (int d = 0; d < GetNDims(); ++d) data[d] /= norm;
      if (!IsDirectionOrthogonalToAnyFace(direction)) return direction;
    }

    const T value = T(1) / std::sqrt(T(GetNDims()));
    for (int d = 0; d < GetNDims(); ++d) data[d] = value;
    return direction;
  }

  T ComputeMeasure() const {
    T h = std::numeric_limits<T>::infinity();
    const int nve = GetNVerticesPerElement();
    for (int e = 0; e < GetNElements(); ++e) {
      for (int i = 0; i < nve; ++i) {
        for (int j = i + 1; j < nve; ++j) {
          h = std::min(h, EdgeLength(e, i, j));
        }
      }
    }
    return h;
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
    int count = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (IsBoundaryFace(e, local_face)) ++count;
    }
    DVector<int> result(count);
    int* data = result.HostWrite();
    int offset = 0;
    for (int e = 0; e < GetNElements(); ++e) {
      if (IsBoundaryFace(e, local_face)) data[offset++] = e;
    }
    return result;
  }

  DVector<int> FindInternalElements(const DVector<int>& elements,
                                    int local_face) const {
    ValidateLocalFace(local_face);
    const int* src = elements.HostRead();
    int count = 0;
    for (int i = 0; i < elements.GetSize(); ++i) {
      ValidateElementIndex(src[i]);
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
    const int* src = elements.HostRead();
    int count = 0;
    for (int i = 0; i < elements.GetSize(); ++i) {
      ValidateElementIndex(src[i]);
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

  int FindNeighborElement(int element, int local_face) const {
    ValidateElementIndex(element);
    ValidateLocalFace(local_face);
    const int face = ElementFace(element, local_face);
    const int e0 = face_elements_.HostRead()[face_elements_.GetMap()(0, face)];
    const int e1 = face_elements_.HostRead()[face_elements_.GetMap()(1, face)];
    if (e0 == element) return e1;
    return e0;
  }

  int FindNeighborElement(
      int element, int local_face,
      MeshBoundaryCondition bc) const {
    const int neighbor = FindNeighborElement(element, local_face);
    if (neighbor >= 0 || bc != MeshBoundaryCondition::kPeriodic) {
      return neighbor;
    }
    if (!HasPeriodicFaceMap()) return -1;

    const int face = ElementFace(element, local_face);
    const int paired_face = periodic_face_map_.HostRead()[face];
    if (paired_face < 0) return -1;
    const int e0 =
        face_elements_.HostRead()[face_elements_.GetMap()(0, paired_face)];
    const int e1 =
        face_elements_.HostRead()[face_elements_.GetMap()(1, paired_face)];
    return e0 >= 0 ? e0 : e1;
  }

  DVector<int> FindNeighborElements(
      const DVector<int>& elements, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateLocalFace(local_face);
    DVector<int> result(elements.GetSize());
    const int* src = elements.HostRead();
    int* out = result.HostWrite();
    for (int i = 0; i < elements.GetSize(); ++i) {
      out[i] = FindNeighborElement(src[i], local_face, bc);
    }
    return result;
  }

  int FindNeighborLocalFace(
      int element, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateElementIndex(element);
    ValidateLocalFace(local_face);
    const int neighbor = FindNeighborElement(element, local_face, bc);
    if (neighbor < 0) return -1;

    int face = ElementFace(element, local_face);
    if (FindNeighborElement(element, local_face) < 0 &&
        bc == MeshBoundaryCondition::kPeriodic && HasPeriodicFaceMap()) {
      const int paired_face = periodic_face_map_.HostRead()[face];
      if (paired_face >= 0) face = paired_face;
    }

    const int* face_elements = face_elements_.HostRead();
    const int* face_local_faces = face_local_faces_.HostRead();
    const auto& elem_map = face_elements_.GetMap();
    const auto& lf_map = face_local_faces_.GetMap();
    for (int side = 0; side < 2; ++side) {
      if (face_elements[elem_map(side, face)] == neighbor) {
        return face_local_faces[lf_map(side, face)];
      }
    }
    return -1;
  }

  DVector<int> FindNeighborLocalFaces(
      const DVector<int>& elements, int local_face,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kEmpty) const {
    ValidateLocalFace(local_face);
    DVector<int> result(elements.GetSize());
    const int* src = elements.HostRead();
    int* out = result.HostWrite();
    for (int i = 0; i < elements.GetSize(); ++i) {
      out[i] = FindNeighborLocalFace(src[i], local_face, bc);
    }
    return result;
  }

  Triangulation<T>& SetPeriodic(const DMatrix<T>& bbox,
                                T tol = Sqrt(std::numeric_limits<T>::epsilon())) {
    MDECPP_VERIFY(bbox.GetExtent(0) == 2 && bbox.GetExtent(1) == GetNDims(),
                  "Periodic bounding box must have shape 2 x n_dims");
    DVector<T> lengths(GetNDims());
    T* length_data = lengths.HostWrite();
    const T* bbox_data = bbox.HostRead();
    const auto& bbox_map = bbox.GetMap();
    for (int d = 0; d < GetNDims(); ++d) {
      const T length = bbox_data[bbox_map(1, d)] - bbox_data[bbox_map(0, d)];
      MDECPP_VERIFY(length > T(0), "Periodic bounding box must have positive widths");
      length_data[d] = length;
    }

    periodic_face_map_.SetShape(DShape<1>(GetNFaces()));
    periodic_face_map_ = -1;
    DVector<T> shift(GetNDims());
    shift = T(0);
    BuildPeriodicFaceMap(lengths, 0, shift, tol);
    return *this;
  }

  Triangulation<T> Refine(int n_levels = 1) const {
    MDECPP_VERIFY(n_levels >= 0, "Refinement levels must be nonnegative");
    Triangulation<T> result = *this;
    for (int level = 0; level < n_levels; ++level) {
      result = result.RefineOnce();
    }
    return result;
  }

 private:
  DMatrix<T> vertices_;
  DMatrix<int> elements_;
  DMatrix<int> faces_;
  DMatrix<int> element_faces_;
  DMatrix<int> face_elements_;
  DMatrix<int> face_local_faces_;
  DVector<int> boundary_faces_;
  DVector<int> periodic_face_map_;

  void CopyFrom(const Triangulation& other) {
    CopyDenseArray(vertices_, other.vertices_);
    CopyDenseArray(elements_, other.elements_);
    CopyDenseArray(faces_, other.faces_);
    CopyDenseArray(element_faces_, other.element_faces_);
    CopyDenseArray(face_elements_, other.face_elements_);
    CopyDenseArray(face_local_faces_, other.face_local_faces_);
    CopyDenseArray(boundary_faces_, other.boundary_faces_);
    CopyDenseArray(periodic_face_map_, other.periodic_face_map_);
  }

  void SetMesh(const DMatrix<T>& vertices, const DMatrix<int>& elements) {
    MDECPP_VERIFY(vertices.GetExtent(0) > 0, "Vertex dimension must be positive");
    MDECPP_VERIFY(vertices.GetExtent(1) > 0, "Vertices must be nonempty");
    MDECPP_VERIFY(elements.GetExtent(0) == vertices.GetExtent(0) + 1,
                  "Simplicial elements need n_dims + 1 vertices");
    MDECPP_VERIFY(elements.GetExtent(1) > 0, "Elements must be nonempty");

    vertices_.SetShape(DShape<2>(vertices.GetExtent(0), vertices.GetExtent(1)));
    vertices_ = vertices;
    elements_.SetShape(DShape<2>(elements.GetExtent(0), elements.GetExtent(1)));
    elements_ = elements;

    ValidateElements();
    ForcePositiveOrientation();
    BuildFaces();
  }

  void ValidateElements() const {
    const int* data = elements_.HostRead();
    const auto& map = elements_.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      for (int lv = 0; lv < GetNVerticesPerElement(); ++lv) {
        const int v = data[map(lv, e)];
        MDECPP_VERIFY(v >= 0 && v < GetNVertices(),
                      "Element vertex index out of bounds");
        for (int other = 0; other < lv; ++other) {
          MDECPP_VERIFY(v != data[map(other, e)],
                        "Simplex element has duplicate vertices");
        }
      }
    }
  }

  void ForcePositiveOrientation() {
    int* elem = elements_.HostReadWrite();
    const auto& map = elements_.GetMap();
    for (int e = 0; e < GetNElements(); ++e) {
      const T det = ElementJacobianDeterminant(e);
      const T tol = Sqrt(std::numeric_limits<T>::epsilon());
      MDECPP_VERIFY(std::abs(det) > tol, "Degenerate simplex element");
      if (det < T(0)) {
        std::swap(elem[map(GetNVerticesPerElement() - 2, e)],
                  elem[map(GetNVerticesPerElement() - 1, e)]);
      }
      MDECPP_VERIFY(ElementJacobianDeterminant(e) > T(0),
                    "Could not orient simplex element positively");
    }
  }

  void BuildFaces() {
    const int nvpf = GetNDims();
    const int nve = GetNVerticesPerElement();
    const int n_candidates = GetNElements() * nve;

    DMatrix<int> temp_faces(nvpf, n_candidates);
    DMatrix<int> temp_face_elements(2, n_candidates);
    DMatrix<int> temp_face_local_faces(2, n_candidates);
    DMatrix<int> element_faces(nve, GetNElements());
    temp_face_elements = -1;
    temp_face_local_faces = -1;

    int* face_data = temp_faces.HostWrite();
    int* face_elem_data = temp_face_elements.HostReadWrite();
    int* face_lf_data = temp_face_local_faces.HostReadWrite();
    int* elem_face_data = element_faces.HostWrite();
    const auto& face_map = temp_faces.GetMap();
    const auto& face_elem_map = temp_face_elements.GetMap();
    const auto& face_lf_map = temp_face_local_faces.GetMap();
    const auto& elem_face_map = element_faces.GetMap();
    int n_faces = 0;

    for (int e = 0; e < GetNElements(); ++e) {
      for (int lf = 0; lf < nve; ++lf) {
        int local_face[8];
        MDECPP_VERIFY(nvpf <= 8, "Simplex dimension too high for local stack");
        FillSortedFace(e, lf, local_face);
        const int existing = FindFace(temp_faces, n_faces, local_face);
        const int face = existing >= 0 ? existing : n_faces++;
        if (existing < 0) {
          for (int i = 0; i < nvpf; ++i) face_data[face_map(i, face)] = local_face[i];
          face_elem_data[face_elem_map(0, face)] = e;
          face_lf_data[face_lf_map(0, face)] = lf;
        } else {
          MDECPP_VERIFY(face_elem_data[face_elem_map(1, face)] < 0,
                        "A simplex face belongs to more than two elements");
          face_elem_data[face_elem_map(1, face)] = e;
          face_lf_data[face_lf_map(1, face)] = lf;
        }
        elem_face_data[elem_face_map(lf, e)] = face;
      }
    }

    faces_.SetShape(DShape<2>(nvpf, n_faces));
    face_elements_.SetShape(DShape<2>(2, n_faces));
    face_local_faces_.SetShape(DShape<2>(2, n_faces));
    element_faces_.SetShape(DShape<2>(nve, GetNElements()));
    CopyMatrixColumns(temp_faces, faces_, n_faces);
    CopyMatrixColumns(temp_face_elements, face_elements_, n_faces);
    CopyMatrixColumns(temp_face_local_faces, face_local_faces_, n_faces);
    element_faces_ = element_faces;

    int n_boundary = 0;
    const int* fe = face_elements_.HostRead();
    const auto& fe_map = face_elements_.GetMap();
    for (int f = 0; f < n_faces; ++f) {
      if (fe[fe_map(1, f)] < 0) ++n_boundary;
    }
    boundary_faces_.SetShape(DShape<1>(n_boundary));
    int* boundary = boundary_faces_.HostWrite();
    int offset = 0;
    for (int f = 0; f < n_faces; ++f) {
      if (fe[fe_map(1, f)] < 0) boundary[offset++] = f;
    }
    periodic_face_map_.SetShape(DShape<1>(0));
  }

  void BuildPeriodicFaceMap(const DVector<T>& lengths, int dim,
                            DVector<T>& shift, T tol) {
    if (dim == GetNDims()) {
      const T* shift_data = shift.HostRead();
      bool nonzero = false;
      for (int d = 0; d < GetNDims(); ++d) {
        if (shift_data[d] != T(0)) {
          nonzero = true;
          break;
        }
      }
      if (!nonzero) return;

      int* periodic = periodic_face_map_.HostReadWrite();
      for (int f = 0; f < GetNFaces(); ++f) {
        const int paired = MapShiftedFace(f, shift, tol);
        if (paired >= 0 && paired != f) {
          periodic[f] = paired;
          periodic[paired] = f;
        }
      }
      return;
    }

    const T length = lengths.HostRead()[dim];
    T* shift_data = shift.HostReadWrite();
    shift_data[dim] = -length;
    BuildPeriodicFaceMap(lengths, dim + 1, shift, tol);
    shift_data = shift.HostReadWrite();
    shift_data[dim] = T(0);
    BuildPeriodicFaceMap(lengths, dim + 1, shift, tol);
    shift_data = shift.HostReadWrite();
    shift_data[dim] = length;
    BuildPeriodicFaceMap(lengths, dim + 1, shift, tol);
    shift.HostReadWrite()[dim] = T(0);
  }

  int MapShiftedFace(int face, const DVector<T>& shift, T tol) const {
    int mapped[8];
    MDECPP_VERIFY(GetNDims() <= 8, "Simplex dimension too high for local stack");
    const int* face_data = faces_.HostRead();
    const auto& face_map = faces_.GetMap();
    for (int i = 0; i < GetNVerticesPerFace(); ++i) {
      const int vertex = face_data[face_map(i, face)];
      const int shifted = FindShiftedVertex(vertex, shift, tol);
      if (shifted < 0) return -1;
      mapped[i] = shifted;
    }
    SortSmall(mapped, GetNVerticesPerFace());
    return FindFace(faces_, GetNFaces(), mapped);
  }

  int FindShiftedVertex(int vertex, const DVector<T>& shift, T tol) const {
    const T* shift_data = shift.HostRead();
    const T* vertex_data = vertices_.HostRead();
    const auto& vertex_map = vertices_.GetMap();
    for (int candidate = 0; candidate < GetNVertices(); ++candidate) {
      bool same = true;
      for (int d = 0; d < GetNDims(); ++d) {
        const T target = vertex_data[vertex_map(d, vertex)] + shift_data[d];
        if (std::abs(vertex_data[vertex_map(d, candidate)] - target) > tol) {
          same = false;
          break;
        }
      }
      if (same) return candidate;
    }
    return -1;
  }

  Triangulation<T> RefineOnce() const {
    if (GetNDims() == 1) return RefineLines();
    if (GetNDims() == 2) return RefineTriangles();
    MDECPP_VERIFY(GetNDims() == 3,
                  "Triangulation refinement is currently implemented for 1D, 2D, and 3D");
    return RefineTetrahedra();
  }

  Triangulation<T> RefineLines() const {
    const int max_vertices = GetNVertices() + GetNElements();
    DMatrix<T> new_vertices(GetNDims(), max_vertices);
    CopyMatrixColumns(vertices_, new_vertices, GetNVertices());
    DMatrix<int> new_elements(2, GetNElements() * 2);

    T* v = new_vertices.HostReadWrite();
    int* elem = new_elements.HostWrite();
    const auto& v_map = new_vertices.GetMap();
    const auto& elem_map = new_elements.GetMap();
    int n_vertices = GetNVertices();

    for (int e = 0; e < GetNElements(); ++e) {
      const int a = ElementVertex(e, 0);
      const int b = ElementVertex(e, 1);
      v[v_map(0, n_vertices)] =
          (vertices_.HostRead()[vertices_.GetMap()(0, a)] +
           vertices_.HostRead()[vertices_.GetMap()(0, b)]) /
          T(2);
      elem[elem_map(0, 2 * e)] = a;
      elem[elem_map(1, 2 * e)] = n_vertices;
      elem[elem_map(0, 2 * e + 1)] = n_vertices;
      elem[elem_map(1, 2 * e + 1)] = b;
      ++n_vertices;
    }

    DMatrix<T> compact_vertices(GetNDims(), n_vertices);
    CopyMatrixColumns(new_vertices, compact_vertices, n_vertices);
    return Triangulation<T>(compact_vertices, new_elements);
  }

  Triangulation<T> RefineTriangles() const {
    const int max_vertices = GetNVertices() + 3 * GetNElements();
    DMatrix<T> new_vertices(GetNDims(), max_vertices);
    CopyMatrixColumns(vertices_, new_vertices, GetNVertices());
    DMatrix<int> midpoint_edges(2, 3 * GetNElements());
    DVector<int> midpoint_vertices(3 * GetNElements());
    DMatrix<int> new_elements(3, 4 * GetNElements());
    int n_vertices = GetNVertices();
    int n_midpoints = 0;

    for (int e = 0; e < GetNElements(); ++e) {
      const int a = ElementVertex(e, 0);
      const int b = ElementVertex(e, 1);
      const int c = ElementVertex(e, 2);
      const int ab = GetOrCreateMidpoint(a, b, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int ac = GetOrCreateMidpoint(a, c, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int bc = GetOrCreateMidpoint(b, c, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);

      const int base = 4 * e;
      SetElementColumn(new_elements, base + 0, a, ab, ac);
      SetElementColumn(new_elements, base + 1, ab, b, bc);
      SetElementColumn(new_elements, base + 2, ac, bc, c);
      SetElementColumn(new_elements, base + 3, ab, bc, ac);
    }

    DMatrix<T> compact_vertices(GetNDims(), n_vertices);
    CopyMatrixColumns(new_vertices, compact_vertices, n_vertices);
    return Triangulation<T>(compact_vertices, new_elements);
  }

  Triangulation<T> RefineTetrahedra() const {
    const int max_vertices = GetNVertices() + 6 * GetNElements();
    DMatrix<T> new_vertices(GetNDims(), max_vertices);
    CopyMatrixColumns(vertices_, new_vertices, GetNVertices());
    DMatrix<int> midpoint_edges(2, 6 * GetNElements());
    DVector<int> midpoint_vertices(6 * GetNElements());
    DMatrix<int> new_elements(4, 8 * GetNElements());
    int n_vertices = GetNVertices();
    int n_midpoints = 0;

    for (int e = 0; e < GetNElements(); ++e) {
      const int a = ElementVertex(e, 0);
      const int b = ElementVertex(e, 1);
      const int c = ElementVertex(e, 2);
      const int d = ElementVertex(e, 3);
      const int ab = GetOrCreateMidpoint(a, b, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int ac = GetOrCreateMidpoint(a, c, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int ad = GetOrCreateMidpoint(a, d, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int bc = GetOrCreateMidpoint(b, c, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int bd = GetOrCreateMidpoint(b, d, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);
      const int cd = GetOrCreateMidpoint(c, d, new_vertices, midpoint_edges,
                                         midpoint_vertices, &n_vertices,
                                         &n_midpoints);

      const int base = 8 * e;
      SetElementColumn(new_elements, base + 0, a, ab, ac, ad);
      SetElementColumn(new_elements, base + 1, b, ab, bc, bd);
      SetElementColumn(new_elements, base + 2, c, ac, bc, cd);
      SetElementColumn(new_elements, base + 3, d, ad, bd, cd);
      SetElementColumn(new_elements, base + 4, ab, ac, bc, ad);
      SetElementColumn(new_elements, base + 5, ab, bc, bd, ad);
      SetElementColumn(new_elements, base + 6, ac, bc, cd, ad);
      SetElementColumn(new_elements, base + 7, bc, bd, cd, ad);
    }

    DMatrix<T> compact_vertices(GetNDims(), n_vertices);
    CopyMatrixColumns(new_vertices, compact_vertices, n_vertices);
    return Triangulation<T>(compact_vertices, new_elements);
  }

  int GetOrCreateMidpoint(int i, int j, DMatrix<T>& new_vertices,
                          DMatrix<int>& midpoint_edges,
                          DVector<int>& midpoint_vertices, int* n_vertices,
                          int* n_midpoints) const {
    if (i > j) std::swap(i, j);
    int* edge_data = midpoint_edges.HostReadWrite();
    int* vertex_data = midpoint_vertices.HostReadWrite();
    const auto& edge_map = midpoint_edges.GetMap();
    for (int k = 0; k < *n_midpoints; ++k) {
      if (edge_data[edge_map(0, k)] == i && edge_data[edge_map(1, k)] == j) {
        return vertex_data[k];
      }
    }

    const int mid = *n_vertices;
    T* new_vertex_data = new_vertices.HostReadWrite();
    const auto& new_vertex_map = new_vertices.GetMap();
    const T* old_vertex_data = vertices_.HostRead();
    const auto& old_vertex_map = vertices_.GetMap();
    for (int d = 0; d < GetNDims(); ++d) {
      new_vertex_data[new_vertex_map(d, mid)] =
          (old_vertex_data[old_vertex_map(d, i)] +
           old_vertex_data[old_vertex_map(d, j)]) /
          T(2);
    }
    edge_data[edge_map(0, *n_midpoints)] = i;
    edge_data[edge_map(1, *n_midpoints)] = j;
    vertex_data[*n_midpoints] = mid;
    ++(*n_midpoints);
    ++(*n_vertices);
    return mid;
  }

  void SetElementColumn(DMatrix<int>& elements, int col, int a, int b,
                        int c) const {
    int* data = elements.HostReadWrite();
    const auto& map = elements.GetMap();
    data[map(0, col)] = a;
    data[map(1, col)] = b;
    data[map(2, col)] = c;
  }

  void SetElementColumn(DMatrix<int>& elements, int col, int a, int b,
                        int c, int d) const {
    int* data = elements.HostReadWrite();
    const auto& map = elements.GetMap();
    data[map(0, col)] = a;
    data[map(1, col)] = b;
    data[map(2, col)] = c;
    data[map(3, col)] = d;
  }

  T ElementJacobianDeterminant(int element) const {
    DMatrix<T> jac = ElementJacobian(element);
    return Determinant(jac, Sqrt(std::numeric_limits<T>::epsilon()));
  }

  DMatrix<T> ElementJacobian(int element) const {
    DMatrix<T> jac(GetNDims(), GetNDims());
    T* data = jac.HostWrite();
    const auto& map = jac.GetMap();
    for (int j = 0; j < GetNDims(); ++j) {
      for (int d = 0; d < GetNDims(); ++d) {
        data[map(d, j)] = VertexCoord(element, j + 1, d) -
                          VertexCoord(element, 0, d);
      }
    }
    return jac;
  }

  T FaceJacobianDeterminant(int element, int local_face) const {
    if (GetNDims() == 1) return T(1);
    DMatrix<T> edges = FaceEdgeMatrix(element, local_face);
    DMatrix<T> gram(GetNDims() - 1, GetNDims() - 1);
    T* gram_data = gram.HostWrite();
    const auto& gram_map = gram.GetMap();
    const T* edge_data = edges.HostRead();
    const auto& edge_map = edges.GetMap();
    for (int i = 0; i < GetNDims() - 1; ++i) {
      for (int j = 0; j < GetNDims() - 1; ++j) {
        T value = T(0);
        for (int d = 0; d < GetNDims(); ++d) {
          value += edge_data[edge_map(d, i)] * edge_data[edge_map(d, j)];
        }
        gram_data[gram_map(i, j)] = value;
      }
    }
    const T det = Determinant(gram, Sqrt(std::numeric_limits<T>::epsilon()));
    return std::sqrt(std::max(T(0), det));
  }

  DVector<T> FaceNormal(int element, int local_face) const {
    DMatrix<T> edges = FaceEdgeMatrix(element, local_face);
    DVector<T> normal = NullVector(edges);
    T* normal_data = normal.HostReadWrite();

    int face_vertices[8];
    MDECPP_VERIFY(GetNDims() <= 8, "Simplex dimension too high for local stack");
    FillLocalFaceVertices(local_face, face_vertices);
    const int base_local = face_vertices[0];
    T dot = T(0);
    for (int d = 0; d < GetNDims(); ++d) {
      const T to_vertex =
          VertexCoord(element, local_face, d) - VertexCoord(element, base_local, d);
      dot += to_vertex * normal_data[d];
    }
    if (dot > T(0)) {
      for (int d = 0; d < GetNDims(); ++d) normal_data[d] = -normal_data[d];
    }
    return normal;
  }

  DMatrix<T> FaceEdgeMatrix(int element, int local_face) const {
    DMatrix<T> edges(GetNDims(), std::max(1, GetNDims() - 1));
    if (GetNDims() == 1) {
      edges.HostWrite()[0] = T(1);
      return edges;
    }
    int face_vertices[8];
    MDECPP_VERIFY(GetNDims() <= 8, "Simplex dimension too high for local stack");
    FillLocalFaceVertices(local_face, face_vertices);
    const int base = face_vertices[0];
    T* data = edges.HostWrite();
    const auto& map = edges.GetMap();
    for (int j = 1; j < GetNDims(); ++j) {
      for (int d = 0; d < GetNDims(); ++d) {
        data[map(d, j - 1)] =
            VertexCoord(element, face_vertices[j], d) - VertexCoord(element, base, d);
      }
    }
    return edges;
  }

  DVector<T> NullVector(const DMatrix<T>& edges) const {
    DVector<T> normal(GetNDims());
    T* normal_data = normal.HostWrite();
    if (GetNDims() == 1) {
      normal_data[0] = T(1);
      return normal;
    }

    const T tol = Sqrt(std::numeric_limits<T>::epsilon());
    for (int skipped = 0; skipped < GetNDims(); ++skipped) {
      DMatrix<T> minor(GetNDims() - 1, GetNDims() - 1);
      T* minor_data = minor.HostWrite();
      const auto& minor_map = minor.GetMap();
      const T* edge_data = edges.HostRead();
      const auto& edge_map = edges.GetMap();
      int row = 0;
      for (int r = 0; r < GetNDims(); ++r) {
        if (r == skipped) continue;
        for (int c = 0; c < GetNDims() - 1; ++c) {
          minor_data[minor_map(row, c)] = edge_data[edge_map(r, c)];
        }
        ++row;
      }
      const T cofactor = Determinant(minor, tol);
      normal_data[skipped] = skipped % 2 == 0 ? cofactor : -cofactor;
    }

    const T norm = normal.Norm();
    MDECPP_VERIFY(norm > tol, "Degenerate simplex face");
    normal_data = normal.HostReadWrite();
    for (int d = 0; d < GetNDims(); ++d) normal_data[d] /= norm;
    return normal;
  }

  bool IsBoundaryElement(int element) const {
    for (int lf = 0; lf < GetNVerticesPerElement(); ++lf) {
      if (IsBoundaryFace(element, lf)) return true;
    }
    return false;
  }

  bool IsBoundaryFace(int element, int local_face) const {
    return FindNeighborElement(element, local_face) < 0;
  }

  bool IsDirectionOrthogonalToAnyFace(const DVector<T>& direction) const {
    const T tol = T(128) * std::numeric_limits<T>::epsilon();
    const T* dir = direction.HostRead();
    for (int lf = 0; lf < GetNVerticesPerElement(); ++lf) {
      DMatrix<T> normals = ComputeOutwardNormals(lf);
      const T* normal = normals.HostRead();
      const auto& map = normals.GetMap();
      for (int e = 0; e < GetNElements(); ++e) {
        T dot = T(0);
        for (int d = 0; d < GetNDims(); ++d) {
          dot += dir[d] * normal[map(d, e)];
        }
        if (std::abs(dot) <= tol) return true;
      }
    }
    return false;
  }

  int ElementFace(int element, int local_face) const {
    return element_faces_.HostRead()[element_faces_.GetMap()(local_face, element)];
  }

  int ElementVertex(int element, int local_vertex) const {
    return elements_.HostRead()[elements_.GetMap()(local_vertex, element)];
  }

  T VertexCoord(int element, int local_vertex, int dim) const {
    const int vertex = ElementVertex(element, local_vertex);
    return vertices_.HostRead()[vertices_.GetMap()(dim, vertex)];
  }

  T EdgeLength(int element, int local_i, int local_j) const {
    T sum = T(0);
    for (int d = 0; d < GetNDims(); ++d) {
      const T diff = VertexCoord(element, local_i, d) -
                     VertexCoord(element, local_j, d);
      sum += diff * diff;
    }
    return std::sqrt(sum);
  }

  void ValidateElementIndex(int element) const {
    MDECPP_VERIFY(element >= 0 && element < GetNElements(),
                  "Element index out of bounds");
  }

  void ValidateLocalFace(int local_face) const {
    MDECPP_VERIFY(local_face >= 0 && local_face < GetNVerticesPerElement(),
                  "Local face index out of bounds");
  }

  void FillLocalFaceVertices(int local_face, int* local_vertices) const {
    int offset = 0;
    for (int lv = 0; lv < GetNVerticesPerElement(); ++lv) {
      if (lv == local_face) continue;
      local_vertices[offset++] = lv;
    }
  }

  void FillSortedFace(int element, int local_face, int* face) const {
    int offset = 0;
    for (int lv = 0; lv < GetNVerticesPerElement(); ++lv) {
      if (lv == local_face) continue;
      face[offset++] = ElementVertex(element, lv);
    }
    SortSmall(face, GetNDims());
  }

  static void SortSmall(int* values, int n) {
    for (int i = 1; i < n; ++i) {
      const int value = values[i];
      int j = i - 1;
      while (j >= 0 && values[j] > value) {
        values[j + 1] = values[j];
        --j;
      }
      values[j + 1] = value;
    }
  }

  int FindFace(const DMatrix<int>& faces, int n_faces, const int* face) const {
    const int* data = faces.HostRead();
    const auto& map = faces.GetMap();
    for (int f = 0; f < n_faces; ++f) {
      bool same = true;
      for (int i = 0; i < GetNDims(); ++i) {
        if (data[map(i, f)] != face[i]) {
          same = false;
          break;
        }
      }
      if (same) return f;
    }
    return -1;
  }

  static bool ContainsEdge(const DMatrix<int>& edges, int n_edges, int a,
                           int b) {
    const int* data = edges.HostRead();
    const auto& map = edges.GetMap();
    for (int e = 0; e < n_edges; ++e) {
      if (data[map(0, e)] == a && data[map(1, e)] == b) return true;
    }
    return false;
  }

  template <typename U>
  static void CopyMatrixColumns(const DMatrix<U>& src, DMatrix<U>& dst,
                                int n_cols) {
    MDECPP_VERIFY(dst.GetExtent(0) == src.GetExtent(0),
                  "Matrix row count mismatch");
    const U* src_data = src.HostRead();
    U* dst_data = dst.HostWrite();
    const auto& src_map = src.GetMap();
    const auto& dst_map = dst.GetMap();
    for (int j = 0; j < n_cols; ++j) {
      for (int i = 0; i < src.GetExtent(0); ++i) {
        dst_data[dst_map(i, j)] = src_data[src_map(i, j)];
      }
    }
  }

  template <typename Array>
  static void CopyDenseArray(Array& dst, const Array& src) {
    dst.SetShape(src.GetShape());
    if (src.GetSize() > 0) dst = src;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_TRIANGULATION_H_
