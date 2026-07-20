// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/polytope.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_POLYTOPE_H_
#define MDECPP_POLYTOPE_H_

#include <cmath>
#include <utility>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/numeric.h"
#include "geometry/gobject.h"

namespace mdecpp {
namespace geometry_detail {

struct FaceTopology {
  DVector<int> offsets;
  DVector<int> indices;
};

}  // namespace geometry_detail

template <FloatingPoint T, typename Derived>
class PolytopeBase : public GShape<T, Derived> {
 public:
  using Self = PolytopeBase<T, Derived>;
  using Base = GShape<T, Derived>;

  PolytopeBase() : Base() {}

  PolytopeBase(const DMatrix<T>& vertices, const DVector<int>& face_offsets,
               const DVector<int>& face_indices)
      : Base(vertices.GetExtent(0)),
        vertices_(vertices),
        face_offsets_(face_offsets),
        face_indices_(face_indices) {
    ValidatePolytope();
  }

  PolytopeBase(const DMatrix<T>& vertices,
               const geometry_detail::FaceTopology& faces)
      : PolytopeBase(vertices, faces.offsets, faces.indices) {}

  DMatrix<T>& GetVertices() { return vertices_; }
  const DMatrix<T>& GetVertices() const { return vertices_; }

  DVector<int>& GetFaceOffsets() { return face_offsets_; }
  const DVector<int>& GetFaceOffsets() const { return face_offsets_; }

  DVector<int>& GetFaceIndices() { return face_indices_; }
  const DVector<int>& GetFaceIndices() const { return face_indices_; }

  int GetNFaces() const { return face_offsets_.GetSize() - 1; }

 protected:
  DMatrix<T> vertices_;
  DVector<int> face_offsets_;
  DVector<int> face_indices_;

  void ResetPolytopeData(const DMatrix<T>& vertices,
                         const DVector<int>& face_offsets,
                         const DVector<int>& face_indices) {
    vertices_ = vertices;
    face_offsets_ = face_offsets;
    face_indices_ = face_indices;
    this->n_dims_ = vertices_.GetExtent(0);
    ValidatePolytope();
  }

  void ResetPolytopeData(const DMatrix<T>& vertices,
                         const geometry_detail::FaceTopology& faces) {
    ResetPolytopeData(vertices, faces.offsets, faces.indices);
  }

  DVector<T> CalcEdgeNormal(const DMatrix<T>& edges, T tol) const {
    const int n_rows = edges.GetExtent(0);
    const int n_cols = edges.GetExtent(1);
    DVector<T> normal(n_rows);
    T* normal_data = normal.HostWrite();
    for (int i = 0; i < n_rows; ++i) normal_data[i] = T(0);

    if (n_rows == 1) {
      normal_data[0] = T(1);
      return normal;
    }

    MDECPP_VERIFY(n_cols == n_rows - 1,
                  "Expected codimension-one edge matrix");
    const auto& e_map = edges.GetMap();
    const T* e_data = edges.HostRead();
    for (int skipped = 0; skipped < n_rows; ++skipped) {
      DMatrix<T> minor(n_rows - 1, n_rows - 1);
      T* minor_data = minor.HostWrite();
      const auto& minor_map = minor.GetMap();
      int mr = 0;
      for (int r = 0; r < n_rows; ++r) {
        if (r == skipped) continue;
        for (int c = 0; c < n_cols; ++c) {
          minor_data[minor_map(mr, c)] = e_data[e_map(r, c)];
        }
        ++mr;
      }
      const T cofactor = Determinant(minor, tol);
      normal_data[skipped] = (skipped % 2 == 0) ? cofactor : -cofactor;
    }

    const T normal_norm = normal.Norm();
    MDECPP_VERIFY(normal_norm > tol, "Face vertices are degenerate");
    normal_data = normal.HostReadWrite();
    for (int i = 0; i < n_rows; ++i) normal_data[i] /= normal_norm;
    return normal;
  }

  void ValidatePolytope() const {
    MDECPP_VERIFY(vertices_.GetRank() == 2, "Vertices must be a matrix");
    MDECPP_VERIFY(vertices_.GetExtent(0) > 0,
                  "Vertices dimension must be positive");
    MDECPP_VERIFY(vertices_.GetExtent(1) > 0, "Vertices must not be empty");
    const int nd = this->n_dims_;
    const int nv = vertices_.GetExtent(1);
    MDECPP_VERIFY(nv >= nd + 1, "A polytope in "
                                    << nd << " dimensions needs at least "
                                    << nd + 1 << " vertices");
    MDECPP_VERIFY(face_offsets_.GetSize() >= 1,
                  "Face offsets must contain at least one entry");

    const int* offsets = face_offsets_.HostRead();
    const int* indices = face_indices_.HostRead();
    const int n_faces = GetNFaces();
    MDECPP_VERIFY(offsets[0] == 0, "Face offsets must start at zero");
    for (int f = 0; f < n_faces; ++f) {
      MDECPP_VERIFY(offsets[f + 1] >= offsets[f],
                    "Face offsets must be nondecreasing");
      const int face_size = offsets[f + 1] - offsets[f];
      MDECPP_VERIFY(face_size >= nd,
                    "A face must contain at least " << nd << " vertices");
      for (int k = offsets[f]; k < offsets[f + 1]; ++k) {
        MDECPP_VERIFY(indices[k] >= 0 && indices[k] < nv,
                      "Face contains an invalid vertex index");
      }
    }
    MDECPP_VERIFY(offsets[n_faces] == face_indices_.GetSize(),
                  "Last face offset must equal the face-index count");
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsidePolytopeImpl(const Input& X, Output& Y) const {
    const int nd = this->n_dims_;
    const int nv = vertices_.GetExtent(1);
    const int np = X.GetExtent(1);
    const T tol = GObject<T>::Tolerance();
    const auto& y_map = Y.GetMap();
    const auto& v_map = vertices_.GetMap();
    const T* v_data = vertices_.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();

    if (GetNFaces() > 0) {
      DVector<T> centroid(nd);
      T* centroid_data = centroid.HostWrite();
      for (int d = 0; d < nd; ++d) centroid_data[d] = T(0);
      for (int k = 0; k < nv; ++k) {
        for (int d = 0; d < nd; ++d) {
          centroid_data[d] += v_data[v_map(d, k)] / T(nv);
        }
      }
      const int* offsets = face_offsets_.HostRead();
      const int* indices = face_indices_.HostRead();
      for (int p = 0; p < np; ++p) {
        bool inside = true;
        for (int f = 0; f < GetNFaces(); ++f) {
          if (!IsOnInnerSideOfFace(X, p, f, offsets, indices, centroid, tol)) {
            inside = false;
            break;
          }
        }
        y_data[y_map(p)] = inside ? OutT(1) : OutT(0);
      }
      return;
    }

    const auto& x_map = X.GetMap();
    const T* x_data = X.HostRead();

    DMatrix<T> gram(nd + 1, nd + 1);
    T* gram_data = gram.HostWrite();
    const auto& gram_map = gram.GetMap();
    for (int r = 0; r < nd + 1; ++r) {
      for (int c = 0; c < nd + 1; ++c) {
        T value = T(0);
        for (int k = 0; k < nv; ++k) {
          const T ar = (r == nd) ? T(1) : v_data[v_map(r, k)];
          const T ac = (c == nd) ? T(1) : v_data[v_map(c, k)];
          value += ar * ac;
        }
        gram_data[gram_map(r, c)] = value;
      }
    }

    DVector<T> rhs(nd + 1);
    DVector<T> z(nd + 1);
    DVector<T> weights(nv);
    LinearSolver<T> solver;
    solver.SetOperator(gram);
    for (int p = 0; p < np; ++p) {
      T* rhs_data = rhs.HostWrite();
      for (int d = 0; d < nd; ++d) rhs_data[d] = x_data[x_map(d, p)];
      rhs_data[nd] = T(1);

      solver.LinearSolve(rhs, z);
      bool inside = true;
      const T* z_data = z.HostRead();
      T* w_data = weights.HostWrite();
      for (int k = 0; k < nv; ++k) {
        w_data[k] = z_data[nd];
        for (int d = 0; d < nd; ++d) {
          w_data[k] += v_data[v_map(d, k)] * z_data[d];
        }
        if (w_data[k] < -tol) inside = false;
      }
      T sum_weights = T(0);
      for (int k = 0; k < nv; ++k) sum_weights += w_data[k];
      if (std::abs(sum_weights - T(1)) >= tol) inside = false;
      T residual = T(0);
      for (int d = 0; d < nd; ++d) {
        T value = T(0);
        for (int k = 0; k < nv; ++k) {
          value += v_data[v_map(d, k)] * w_data[k];
        }
        residual += Square(value - x_data[x_map(d, p)]);
      }
      if (residual >= tol) inside = false;
      y_data[y_map(p)] = inside ? OutT(1) : OutT(0);
    }
  }

  template <DenseTensorLike Input>
  bool IsOnInnerSideOfFace(const Input& X, int point_index, int face_index,
                           const int* offsets, const int* indices,
                           const DVector<T>& centroid, T tol) const {
    const int nd = this->n_dims_;
    const int face_begin = offsets[face_index];
    const auto& x_map = X.GetMap();
    const auto& v_map = vertices_.GetMap();
    const T* x_data = X.HostRead();
    const T* v_data = vertices_.HostRead();
    const T* centroid_data = centroid.HostRead();
    const int i0 = indices[face_begin];

    DMatrix<T> edges(nd, nd - 1);
    T* e_data = edges.HostWrite();
    const auto& e_map = edges.GetMap();
    for (int c = 0; c < nd - 1; ++c) {
      const int ic = indices[face_begin + c + 1];
      for (int d = 0; d < nd; ++d) {
        e_data[e_map(d, c)] = v_data[v_map(d, ic)] - v_data[v_map(d, i0)];
      }
    }

    DVector<T> normal = CalcEdgeNormal(edges, tol);
    const T* normal_data = normal.HostRead();
    T centroid_side = T(0);
    T point_side = T(0);
    for (int d = 0; d < nd; ++d) {
      centroid_side +=
          normal_data[d] * (centroid_data[d] - v_data[v_map(d, i0)]);
      point_side += normal_data[d] *
                    (x_data[x_map(d, point_index)] - v_data[v_map(d, i0)]);
    }
    if (centroid_side > T(0)) point_side = -point_side;
    return point_side <= tol;
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryPolytopeImpl(const Input& X, Output& Y) const {
    MDECPP_VERIFY(GetNFaces() > 0,
                  "Faces must be defined to determine boundary points");
    const int np = X.GetExtent(1);
    const auto& y_map = Y.GetMap();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const int* offsets = face_offsets_.HostRead();
    const int* indices = face_indices_.HostRead();
    for (int p = 0; p < np; ++p) {
      bool on_boundary = false;
      for (int f = 0; f < GetNFaces(); ++f) {
        if (IsOnFace(X, p, f, offsets, indices)) {
          on_boundary = true;
          break;
        }
      }
      y_data[y_map(p)] = on_boundary ? OutT(1) : OutT(0);
    }
  }

  template <DenseTensorLike Input>
  bool IsOnFace(const Input& X, int point_index, int face_index,
                const int* offsets, const int* indices) const {
    const int face_begin = offsets[face_index];
    const int face_size = offsets[face_index + 1] - face_begin;
    const T tol = GObject<T>::Tolerance();
    if (this->n_dims_ == 2 && face_size == 2) {
      return IsOnFace2D(X, point_index, face_begin, indices, tol);
    }
    return IsOnFacePlane(X, point_index, face_begin, face_size, indices, tol);
  }

  template <DenseTensorLike Input>
  bool IsOnFace2D(const Input& X, int point_index, int face_begin,
                  const int* indices, T tol) const {
    const auto& x_map = X.GetMap();
    const auto& v_map = vertices_.GetMap();
    const T* x_data = X.HostRead();
    const T* v_data = vertices_.HostRead();
    const int i0 = indices[face_begin];
    const int i1 = indices[face_begin + 1];

    const T v1x = v_data[v_map(0, i0)];
    const T v1y = v_data[v_map(1, i0)];
    const T ex = v_data[v_map(0, i1)] - v1x;
    const T ey = v_data[v_map(1, i1)] - v1y;
    const T rx = x_data[x_map(0, point_index)] - v1x;
    const T ry = x_data[x_map(1, point_index)] - v1y;
    const T edge_len = std::sqrt(ex * ex + ey * ey);
    if (edge_len <= tol) return false;

    const T proj = (ex * rx + ey * ry) / edge_len;
    if (proj < -tol || proj > edge_len + tol) return false;
    const T projected_x = v1x + ex * proj / edge_len;
    const T projected_y = v1y + ey * proj / edge_len;
    const T dx = x_data[x_map(0, point_index)] - projected_x;
    const T dy = x_data[x_map(1, point_index)] - projected_y;
    return std::sqrt(dx * dx + dy * dy) <= tol;
  }

  template <DenseTensorLike Input>
  bool IsOnFacePlane(const Input& X, int point_index, int face_begin,
                     int face_size, const int* indices, T tol) const {
    const int nd = this->n_dims_;
    if (face_size < nd) return false;

    const auto& x_map = X.GetMap();
    const auto& v_map = vertices_.GetMap();
    const T* x_data = X.HostRead();
    const T* v_data = vertices_.HostRead();

    DMatrix<T> edges(nd, nd - 1);
    T* e_data = edges.HostWrite();
    const auto& e_map = edges.GetMap();
    const int i0 = indices[face_begin];
    for (int c = 0; c < nd - 1; ++c) {
      const int ic = indices[face_begin + c + 1];
      for (int d = 0; d < nd; ++d) {
        e_data[e_map(d, c)] = v_data[v_map(d, ic)] - v_data[v_map(d, i0)];
      }
    }
    DVector<T> normal = CalcEdgeNormal(edges, tol);
    const T* normal_data = normal.HostRead();
    T dist = T(0);
    for (int d = 0; d < nd; ++d) {
      dist += normal_data[d] *
              (x_data[x_map(d, point_index)] - v_data[v_map(d, i0)]);
    }
    if (std::abs(dist) > tol) return false;
    return IsInFaceConvexHull(X, point_index, face_begin, face_size, indices,
                              edges, tol);
  }

  template <DenseTensorLike Input>
  bool IsInFaceConvexHull(const Input& X, int point_index, int face_begin,
                          int face_size, const int* indices,
                          const DMatrix<T>& basis, T tol) const {
    const int nd = this->n_dims_;
    const int face_dim = nd - 1;
    if (face_dim == 0) return true;

    const auto& x_map = X.GetMap();
    const auto& v_map = vertices_.GetMap();
    const auto& basis_map = basis.GetMap();
    const T* x_data = X.HostRead();
    const T* v_data = vertices_.HostRead();
    const T* basis_data = basis.HostRead();
    const int i0 = indices[face_begin];

    DMatrix<T> gram(face_dim, face_dim);
    T* gram_data = gram.HostWrite();
    const auto& gram_map = gram.GetMap();
    for (int r = 0; r < face_dim; ++r) {
      for (int c = 0; c < face_dim; ++c) {
        T value = T(0);
        for (int d = 0; d < nd; ++d) {
          value += basis_data[basis_map(d, r)] * basis_data[basis_map(d, c)];
        }
        gram_data[gram_map(r, c)] = value;
      }
    }

    LinearSolver<T> basis_solver;
    basis_solver.SetOperator(gram);
    DVector<T> rhs(face_dim);
    DVector<T> local(face_dim);
    DVector<T> local_point(face_dim);
    DMatrix<T> local_vertices(face_dim, face_size);
    T* local_vertices_data = local_vertices.HostWrite();
    const auto& local_vertices_map = local_vertices.GetMap();

    for (int vertex = 0; vertex < face_size; ++vertex) {
      const int iv = indices[face_begin + vertex];
      T* rhs_data = rhs.HostWrite();
      for (int c = 0; c < face_dim; ++c) {
        T value = T(0);
        for (int d = 0; d < nd; ++d) {
          const T diff = v_data[v_map(d, iv)] - v_data[v_map(d, i0)];
          value += basis_data[basis_map(d, c)] * diff;
        }
        rhs_data[c] = value;
      }
      basis_solver.LinearSolve(rhs, local);
      const T* local_data = local.HostRead();
      for (int c = 0; c < face_dim; ++c) {
        local_vertices_data[local_vertices_map(c, vertex)] = local_data[c];
      }
    }

    T* rhs_data = rhs.HostWrite();
    for (int c = 0; c < face_dim; ++c) {
      T value = T(0);
      for (int d = 0; d < nd; ++d) {
        const T diff = x_data[x_map(d, point_index)] - v_data[v_map(d, i0)];
        value += basis_data[basis_map(d, c)] * diff;
      }
      rhs_data[c] = value;
    }
    basis_solver.LinearSolve(rhs, local_point);

    DMatrix<T> hull_gram(face_dim + 1, face_dim + 1);
    T* hull_gram_data = hull_gram.HostWrite();
    const auto& hull_gram_map = hull_gram.GetMap();
    const T* lv_data = local_vertices.HostRead();
    for (int r = 0; r < face_dim + 1; ++r) {
      for (int c = 0; c < face_dim + 1; ++c) {
        T value = T(0);
        for (int k = 0; k < face_size; ++k) {
          const T ar =
              (r == face_dim) ? T(1) : lv_data[local_vertices_map(r, k)];
          const T ac =
              (c == face_dim) ? T(1) : lv_data[local_vertices_map(c, k)];
          value += ar * ac;
        }
        hull_gram_data[hull_gram_map(r, c)] = value;
      }
    }

    DVector<T> hull_rhs(face_dim + 1);
    DVector<T> z(face_dim + 1);
    T* hull_rhs_data = hull_rhs.HostWrite();
    const T* local_point_data = local_point.HostRead();
    for (int d = 0; d < face_dim; ++d) hull_rhs_data[d] = local_point_data[d];
    hull_rhs_data[face_dim] = T(1);

    LinearSolver<T> hull_solver;
    hull_solver.SetOperator(hull_gram);
    hull_solver.LinearSolve(hull_rhs, z);

    const T* z_data = z.HostRead();
    T sum_weights = T(0);
    for (int k = 0; k < face_size; ++k) {
      T weight = z_data[face_dim];
      for (int d = 0; d < face_dim; ++d) {
        weight += lv_data[local_vertices_map(d, k)] * z_data[d];
      }
      if (weight < -tol) return false;
      sum_weights += weight;
    }
    if (std::abs(sum_weights - T(1)) >= tol) return false;

    T residual = T(0);
    for (int d = 0; d < face_dim; ++d) {
      T value = T(0);
      for (int k = 0; k < face_size; ++k) {
        T weight = z_data[face_dim];
        for (int j = 0; j < face_dim; ++j) {
          weight += lv_data[local_vertices_map(j, k)] * z_data[j];
        }
        value += lv_data[local_vertices_map(d, k)] * weight;
      }
      residual += Square(value - local_point_data[d]);
    }
    return residual < tol;
  }
};

template <FloatingPoint T>
class Polytope : public PolytopeBase<T, Polytope<T>> {
 public:
  using Self = Polytope<T>;
  using Base = PolytopeBase<T, Self>;
  friend class GShape<T, Self>;

  Polytope() : Base() {}

  Polytope(const DMatrix<T>& vertices, const DVector<int>& face_offsets,
           const DVector<int>& face_indices)
      : Base(vertices, face_offsets, face_indices) {}

  Polytope(const DMatrix<T>& vertices,
           const geometry_detail::FaceTopology& faces)
      : Base(vertices, faces.offsets, faces.indices) {}

  T MagnitudeImpl() const {
    MDECPP_ABORT("Magnitude is not implemented for a generic polytope");
    return T(0);
  }

 protected:
  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    this->IsInsidePolytopeImpl(X, Y);
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    this->IsOnBoundaryPolytopeImpl(X, Y);
  }
};

}  // namespace mdecpp

#endif  // MDECPP_POLYTOPE_H_
