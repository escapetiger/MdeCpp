// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/simplex.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SIMPLEX_H_
#define MDECPP_SIMPLEX_H_

#include <cmath>

#include "generic/array/marray.h"
#include "generic/core/numeric.h"
#include "geometry/polytope.h"

namespace mdecpp {

template <FloatingPoint T>
class Simplex : public PolytopeBase<T, Simplex<T>> {
 public:
  using Self = Simplex<T>;
  using Base = PolytopeBase<T, Self>;
  friend class GShape<T, Self>;

  Simplex() : Base() {}

  explicit Simplex(const DMatrix<T>& vertices)
      : Base(vertices, BuildFaces(vertices.GetExtent(0))) {
    ValidateSimplex();
  }

  int GetNFaces() const { return this->n_dims_ + 1; }

  DMatrix<T> GetOuterNormals() const {
    const int nd = this->n_dims_;
    DMatrix<T> normals(nd, nd + 1);
    T* n_data = normals.HostWrite();
    const auto& n_map = normals.GetMap();
    const T* v_data = this->vertices_.HostRead();
    const auto& v_map = this->vertices_.GetMap();
    const T tol = GObject<T>::Tolerance();
    const int* offsets = this->face_offsets_.HostRead();
    const int* indices = this->face_indices_.HostRead();

    for (int face_id = 0; face_id < nd + 1; ++face_id) {
      const int face_begin = offsets[face_id];
      const int excluded = face_id;
      DMatrix<T> edges(nd, nd - 1);
      T* e_data = edges.HostWrite();
      const auto& e_map = edges.GetMap();
      for (int c = 0; c < nd - 1; ++c) {
        for (int d = 0; d < nd; ++d) {
          e_data[e_map(d, c)] =
              v_data[v_map(d, indices[face_begin + c + 1])] -
              v_data[v_map(d, indices[face_begin])];
        }
      }
      DVector<T> normal = this->CalcEdgeNormal(edges, tol);

      T orient = T(0);
      const T* normal_data = normal.HostRead();
      for (int d = 0; d < nd; ++d) {
        orient += (v_data[v_map(d, indices[face_begin])] -
                   v_data[v_map(d, excluded)]) *
                  normal_data[d];
      }
      if (orient < T(0)) {
        T* writable_normal = normal.HostReadWrite();
        for (int d = 0; d < nd; ++d) writable_normal[d] = -writable_normal[d];
        normal_data = normal.HostRead();
      }
      for (int d = 0; d < nd; ++d) n_data[n_map(d, excluded)] = normal_data[d];
    }
    return normals;
  }

  T MagnitudeImpl() const {
    const int nd = this->n_dims_;
    const T* v_data = this->vertices_.HostRead();
    const auto& v_map = this->vertices_.GetMap();
    DMatrix<T> edges(nd, nd);
    T* e_data = edges.HostWrite();
    const auto& e_map = edges.GetMap();
    for (int c = 0; c < nd; ++c) {
      for (int r = 0; r < nd; ++r) {
        e_data[e_map(r, c)] = v_data[v_map(r, c + 1)] - v_data[v_map(r, 0)];
      }
    }
    const T det = Determinant(edges, GObject<T>::Tolerance());
    return std::abs(det) / static_cast<T>(Factorial<int>(nd));
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void CartesianToBarycentric(const Input& C, Output& B) const {
    const int nd = this->n_dims_;
    const int np = C.GetExtent(1);
    MDECPP_VERIFY(C.GetRank() == 2 && B.GetRank() == 2,
                  "Coordinate arrays must have rank 2");
    MDECPP_VERIFY(C.GetExtent(0) == nd, "Point dimension mismatch");
    MDECPP_VERIFY(B.GetExtent(0) == nd + 1 && B.GetExtent(1) == np,
                  "Barycentric coordinate dimension mismatch");

    const auto& c_map = C.GetMap();
    const auto& b_map = B.GetMap();
    const T* c_data = C.HostRead();
    T* b_data = B.HostWrite();

    DMatrix<T> A = BarycentricMatrix();
    DVector<T> rhs(nd + 1);
    DVector<T> weights(nd + 1);
    LinearSolver<T> solver;
    solver.SetOperator(A);
    for (int p = 0; p < np; ++p) {
      T* rhs_data = rhs.HostWrite();
      for (int d = 0; d < nd; ++d) rhs_data[d] = c_data[c_map(d, p)];
      rhs_data[nd] = T(1);
      solver.LinearSolve(rhs, weights);
      const T* weights_data = weights.HostRead();
      for (int i = 0; i < nd + 1; ++i) {
        b_data[b_map(i, p)] = weights_data[i];
      }
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void BarycentricToCartesian(const Input& B, Output& C) const {
    const int nd = this->n_dims_;
    const int np = B.GetExtent(1);
    MDECPP_VERIFY(B.GetRank() == 2 && C.GetRank() == 2,
                  "Coordinate arrays must have rank 2");
    MDECPP_VERIFY(B.GetExtent(0) == nd + 1,
                  "Barycentric coordinate dimension mismatch");
    MDECPP_VERIFY(C.GetExtent(0) == nd && C.GetExtent(1) == np,
                  "Cartesian coordinate dimension mismatch");

    const auto& b_map = B.GetMap();
    const auto& c_map = C.GetMap();
    const auto& v_map = this->vertices_.GetMap();
    const T* b_data = B.HostRead();
    const T* v_data = this->vertices_.HostRead();
    T* c_data = C.HostWrite();
    const T tol = GObject<T>::Tolerance();

    for (int p = 0; p < np; ++p) {
      T sum = T(0);
      for (int i = 0; i < nd + 1; ++i) {
        const T weight = b_data[b_map(i, p)];
        MDECPP_VERIFY(weight >= -tol,
                      "Barycentric coordinates should be non-negative");
        sum += weight;
      }
      MDECPP_VERIFY(std::abs(sum - T(1)) <= tol,
                    "Barycentric coordinates must sum to 1");
      for (int d = 0; d < nd; ++d) {
        T value = T(0);
        for (int i = 0; i < nd + 1; ++i) {
          value += v_data[v_map(d, i)] * b_data[b_map(i, p)];
        }
        c_data[c_map(d, p)] = value;
      }
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Vertices,
            DenseTensorLike Output>
  void Transform(const Input& X, const Vertices& V, Output& Y) const {
    const int nd = this->n_dims_;
    const int np = X.GetExtent(1);
    MDECPP_VERIFY(X.GetRank() == 2, "Input points must have rank 2");
    MDECPP_VERIFY(V.GetRank() == 2 || V.GetRank() == 3,
                  "Target vertices must have rank 2 or 3");
    MDECPP_VERIFY(Y.GetRank() == V.GetRank(),
                  "Output rank must match target vertices rank");
    MDECPP_VERIFY(X.GetExtent(0) == nd && V.GetExtent(0) == nd &&
                      V.GetExtent(1) == nd + 1,
                  "Dimension mismatch");
    const int n_targets = (V.GetRank() == 3) ? V.GetExtent(2) : 1;
    MDECPP_VERIFY(Y.GetExtent(0) == nd && Y.GetExtent(1) == np,
                  "Output dimension mismatch");
    if constexpr (Output::GetRank() == 3) {
      MDECPP_VERIFY(Y.GetExtent(2) == n_targets, "Output count mismatch");
    }

    const auto& x_map = X.GetMap();
    const auto& y_map = Y.GetMap();
    const auto& v_map = V.GetMap();
    const T* x_data = X.HostRead();
    const T* target_data = V.HostRead();
    T* y_data = Y.HostWrite();
    const T* base_data = this->vertices_.HostRead();
    const auto& base_map = this->vertices_.GetMap();

    DMatrix<T> A0(nd, nd);
    T* a0_data = A0.HostWrite();
    const auto& a0_map = A0.GetMap();
    for (int c = 0; c < nd; ++c) {
      for (int d = 0; d < nd; ++d) {
        a0_data[a0_map(d, c)] =
            base_data[base_map(d, c + 1)] - base_data[base_map(d, 0)];
      }
    }

    DVector<T> rhs(nd);
    DVector<T> ref(nd);
    LinearSolver<T> solver;
    solver.SetOperator(A0);
    for (int p = 0; p < np; ++p) {
      T* rhs_data = rhs.HostWrite();
      for (int d = 0; d < nd; ++d) {
        rhs_data[d] = x_data[x_map(d, p)] - base_data[base_map(d, 0)];
      }
      solver.LinearSolve(rhs, ref);
      const T* ref_data = ref.HostRead();

      for (int target = 0; target < n_targets; ++target) {
        for (int d = 0; d < nd; ++d) {
          T b;
          if constexpr (Vertices::GetRank() == 3) {
            b = target_data[v_map(d, 0, target)];
          } else {
            b = target_data[v_map(d, 0)];
          }
          T value = b;
          for (int c = 0; c < nd; ++c) {
            T vdc;
            if constexpr (Vertices::GetRank() == 3) {
              vdc = target_data[v_map(d, c + 1, target)];
            } else {
              vdc = target_data[v_map(d, c + 1)];
            }
            value += (vdc - b) * ref_data[c];
          }
          if constexpr (Output::GetRank() == 3) {
            y_data[y_map(d, p, target)] = value;
          } else {
            y_data[y_map(d, p)] = value;
          }
        }
      }
    }
  }

 protected:
  static geometry_detail::FaceTopology BuildFaces(int nd) {
    const int nv = nd + 1;
    geometry_detail::FaceTopology faces;
    faces.offsets.SetShape(DShape<1>(nv + 1));
    faces.indices.SetShape(DShape<1>(nv * nd));
    int* offsets = faces.offsets.HostWrite();
    int* indices = faces.indices.HostWrite();
    int cursor = 0;
    for (int excluded = 0; excluded < nv; ++excluded) {
      offsets[excluded] = cursor;
      for (int i = 0; i < nv; ++i) {
        if (i != excluded) indices[cursor++] = i;
      }
    }
    offsets[nv] = cursor;
    return faces;
  }

  void ValidateSimplex() const {
    const int nd = this->n_dims_;
    MDECPP_VERIFY(this->vertices_.GetExtent(1) == nd + 1,
                  "Simplex vertices must have shape (n_dims, n_dims + 1)");
    MDECPP_VERIFY(MagnitudeImpl() > GObject<T>::Tolerance(),
                  "Simplex vertices must be affinely independent");
  }

  DMatrix<T> BarycentricMatrix() const {
    const int nd = this->n_dims_;
    const T* v_data = this->vertices_.HostRead();
    const auto& v_map = this->vertices_.GetMap();
    DMatrix<T> A(nd + 1, nd + 1);
    T* a_data = A.HostWrite();
    const auto& a_map = A.GetMap();
    for (int c = 0; c < nd + 1; ++c) {
      for (int r = 0; r < nd; ++r) {
        a_data[a_map(r, c)] = v_data[v_map(r, c)];
      }
      a_data[a_map(nd, c)] = T(1);
    }
    return A;
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsInsideImpl(const Input& X, Output& Y) const {
    const int nd = this->n_dims_;
    const int np = X.GetExtent(1);
    DMatrix<T> bary(nd + 1, np);
    CartesianToBarycentric(X, bary);
    const auto& b_map = bary.GetMap();
    const auto& y_map = Y.GetMap();
    const T* b_data = bary.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const T tol = GObject<T>::Tolerance();
    for (int p = 0; p < np; ++p) {
      bool inside = true;
      for (int i = 0; i < nd + 1; ++i) {
        if (b_data[b_map(i, p)] <= tol) {
          inside = false;
          break;
        }
      }
      y_data[y_map(p)] = inside ? OutT(1) : OutT(0);
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void IsOnBoundaryImpl(const Input& X, Output& Y) const {
    const int nd = this->n_dims_;
    const int np = X.GetExtent(1);
    DMatrix<T> bary(nd + 1, np);
    CartesianToBarycentric(X, bary);
    const auto& b_map = bary.GetMap();
    const auto& y_map = Y.GetMap();
    const T* b_data = bary.HostRead();
    using OutT = typename Output::ValueType;
    OutT* y_data = Y.HostWrite();
    const T tol = GObject<T>::Tolerance();
    for (int p = 0; p < np; ++p) {
      bool in_closure = true;
      bool on_boundary = false;
      for (int i = 0; i < nd + 1; ++i) {
        const T weight = b_data[b_map(i, p)];
        if (weight < -tol) in_closure = false;
        if (std::abs(weight) <= tol) on_boundary = true;
      }
      y_data[y_map(p)] = (in_closure && on_boundary) ? OutT(1) : OutT(0);
    }
  }

};

}  // namespace mdecpp

#endif  // MDECPP_SIMPLEX_H_
