// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: geometry/intersector.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTERSECTOR_H_
#define MDECPP_INTERSECTOR_H_

#include <cmath>

#include "generic/array/marray.h"
#include "geometry/gobject.h"

namespace mdecpp {

template <FloatingPoint T>
class SegmentByPlaneIntersector : public GObject<T> {
 public:
  using Base = GObject<T>;

  explicit SegmentByPlaneIntersector(int n_dims) : Base(n_dims) {
    MDECPP_VERIFY(n_dims > 1, "Dimension must be greater than one");
  }

  template <DenseTensorLike SegmentInput, DenseTensorLike PlaneInput,
            DenseTensorLike OffsetInput>
  void Intersect(const SegmentInput& X1, const SegmentInput& X2,
                 const PlaneInput& a, const OffsetInput& b, DMatrix<T>& X,
                 DVector<int>& TF,
                 T tol = GObject<T>::Tolerance()) const {
    MDECPP_VERIFY(X1.GetRank() == 2 && X2.GetRank() == 2,
                  "Segment endpoints must be matrices");
    MDECPP_VERIFY(a.GetRank() == 2, "Plane normals must be a matrix");
    MDECPP_VERIFY(b.GetRank() == 1, "Plane offsets must be a vector");
    MDECPP_VERIFY(X1.GetExtent(0) == this->n_dims_ &&
                      X2.GetExtent(0) == this->n_dims_,
                  "Segment dimension mismatch");
    MDECPP_VERIFY(a.GetExtent(0) == this->n_dims_, "Plane dimension mismatch");
    MDECPP_VERIFY(X1.GetExtent(1) == X2.GetExtent(1),
                  "X1 and X2 must contain the same number of points");
    MDECPP_VERIFY(a.GetExtent(1) == b.GetSize(),
                  "Plane normals and offsets must have compatible sizes");

    const int nd = this->n_dims_;
    const int n_segments = X1.GetExtent(1);
    const int n_planes = a.GetExtent(1);
    const bool one_to_one = n_segments > 1 && n_planes > 1;
    if (one_to_one) {
      MDECPP_VERIFY(n_segments == n_planes,
                    "Segment and plane counts must match for one-to-one mode");
    }
    const int n_tests = one_to_one ? n_segments : n_segments * n_planes;
    TF.SetShape(DShape<1>(n_tests));

    const auto& x1_map = X1.GetMap();
    const auto& x2_map = X2.GetMap();
    const auto& a_map = a.GetMap();
    const auto& tf_map = TF.GetMap();
    const T* x1_data = X1.HostRead();
    const T* x2_data = X2.HostRead();
    const T* a_data = a.HostRead();
    const T* b_data = b.HostRead();
    int* tf_data = TF.HostWrite();

    DMatrix<T> hit_points(nd, n_tests);
    T* hit_data = hit_points.HostWrite();
    const auto& hit_map = hit_points.GetMap();
    DVector<T> direction(nd);
    int n_hits = 0;
    for (int test = 0; test < n_tests; ++test) {
      const int seg = one_to_one ? test : test % n_segments;
      const int plane = one_to_one ? test : test / n_segments;

      T normal_norm_sq = T(0);
      T U = b_data[plane];
      T V = T(0);
      T d_norm_sq = T(0);
      T* direction_data = direction.HostWrite();
      for (int d = 0; d < nd; ++d) {
        const T normal = a_data[a_map(d, plane)];
        normal_norm_sq += normal * normal;
        const T x1 = x1_data[x1_map(d, seg)];
        direction_data[d] = x2_data[x2_map(d, seg)] - x1;
        U += normal * x1;
        V += normal * direction_data[d];
        d_norm_sq += direction_data[d] * direction_data[d];
      }
      MDECPP_VERIFY(normal_norm_sq > tol * tol,
                    "Normal vector cannot be zero");

      bool hit = false;
      T parameter = T(0);
      if (std::abs(V) > tol) {
        parameter = -U / V;
        if (std::abs(U) <= tol) parameter = T(0);
        hit = (parameter >= T(0) && parameter <= T(1));
      } else if (std::abs(U) <= tol && d_norm_sq < tol) {
        hit = true;
        parameter = T(0);
      }

      tf_data[tf_map(test)] = hit ? 1 : 0;
      if (hit) {
        for (int d = 0; d < nd; ++d) {
          hit_data[hit_map(d, n_hits)] =
              x1_data[x1_map(d, seg)] + direction_data[d] * parameter;
        }
        ++n_hits;
      }
    }

    X.SetShape(DShape<2>(nd, n_hits));
    T* x_data = X.HostWrite();
    const auto& x_map = X.GetMap();
    for (int p = 0; p < n_hits; ++p) {
      for (int d = 0; d < nd; ++d) {
        x_data[x_map(d, p)] = hit_data[hit_map(d, p)];
      }
    }
  }
};

template <FloatingPoint T>
class SegmentBySegmentIntersector : public GObject<T> {
 public:
  using Base = GObject<T>;

  explicit SegmentBySegmentIntersector(int n_dims) : Base(n_dims) {
    MDECPP_VERIFY(n_dims > 1, "Dimension must be greater than one");
  }

  template <DenseTensorLike SegmentInput>
  void Intersect(const SegmentInput& X1, const SegmentInput& X2,
                 const SegmentInput& X3, const SegmentInput& X4,
                 DMatrix<T>& X, DVector<int>& TF,
                 T tol = GObject<T>::Tolerance()) const {
    MDECPP_VERIFY(X1.GetRank() == 2 && X2.GetRank() == 2 &&
                      X3.GetRank() == 2 && X4.GetRank() == 2,
                  "Segment endpoints must be matrices");
    MDECPP_VERIFY(X1.GetExtent(0) == this->n_dims_,
                  "Segment dimension mismatch");
    MDECPP_VERIFY(SameShape(X1, X2) && SameShape(X2, X3) && SameShape(X3, X4),
                  "X1, X2, X3 and X4 must have the same shape");

    const int nd = this->n_dims_;
    const int n_segments = X1.GetExtent(1);
    TF.SetShape(DShape<1>(n_segments));
    int* tf_data = TF.HostWrite();
    const auto& tf_map = TF.GetMap();
    const T* x1_data = X1.HostRead();
    const T* x2_data = X2.HostRead();
    const T* x3_data = X3.HostRead();
    const T* x4_data = X4.HostRead();
    const auto& x1_map = X1.GetMap();
    const auto& x2_map = X2.GetMap();
    const auto& x3_map = X3.GetMap();
    const auto& x4_map = X4.GetMap();

    DVector<T> p1(nd), p2(nd), p3(nd), p4(nd), v1(nd), v2(nd);
    DVector<T> hit_point(nd);
    DMatrix<T> hit_points(nd, n_segments);
    T* hit_data = hit_points.HostWrite();
    const auto& hit_map = hit_points.GetMap();
    int n_hits = 0;

    for (int i = 0; i < n_segments; ++i) {
      T* p1_data = p1.HostWrite();
      T* p2_data = p2.HostWrite();
      T* p3_data = p3.HostWrite();
      T* p4_data = p4.HostWrite();
      T* v1_data = v1.HostWrite();
      T* v2_data = v2.HostWrite();
      for (int d = 0; d < nd; ++d) {
        p1_data[d] = x1_data[x1_map(d, i)];
        p2_data[d] = x2_data[x2_map(d, i)];
        p3_data[d] = x3_data[x3_map(d, i)];
        p4_data[d] = x4_data[x4_map(d, i)];
        v1_data[d] = p2_data[d] - p1_data[d];
        v2_data[d] = p4_data[d] - p3_data[d];
      }

      const bool hit = IntersectPair(p1, p2, p3, p4, v1, v2, hit_point, tol);
      tf_data[tf_map(i)] = hit ? 1 : 0;
      if (hit) {
        const T* hit_point_data = hit_point.HostRead();
        for (int d = 0; d < nd; ++d) {
          hit_data[hit_map(d, n_hits)] = hit_point_data[d];
        }
        ++n_hits;
      }
    }

    X.SetShape(DShape<2>(nd, n_hits));
    T* x_data = X.HostWrite();
    const auto& x_map = X.GetMap();
    for (int p = 0; p < n_hits; ++p) {
      for (int d = 0; d < nd; ++d) {
        x_data[x_map(d, p)] = hit_data[hit_map(d, p)];
      }
    }
  }

 private:
  template <DenseTensorLike A, DenseTensorLike B>
  bool SameShape(const A& lhs, const B& rhs) const {
    return lhs.GetExtent(0) == rhs.GetExtent(0) &&
           lhs.GetExtent(1) == rhs.GetExtent(1);
  }

  bool IntersectPair(const DVector<T>& p1, const DVector<T>& p2,
                     const DVector<T>& p3, const DVector<T>& p4,
                     const DVector<T>& v1, const DVector<T>& v2,
                     DVector<T>& X, T tol) const {
    const int nd = this->n_dims_;
    const T len1 = v1.Norm();
    const T len2 = v2.Norm();

    const bool same_forward =
        Distance(p1, p3) < tol && Distance(p2, p4) < tol;
    const bool same_reverse =
        Distance(p1, p4) < tol && Distance(p2, p3) < tol;
    if (same_forward || same_reverse) {
      if (len1 < tol && len2 < tol) {
        CopyVector(p1, X);
        return true;
      }
      MDECPP_VERIFY(false,
                    "Line segments coincide exactly, resulting in more than "
                    "one intersection point");
    }

    if (len1 < tol && len2 < tol) {
      if (Distance(p1, p3) < tol) {
        CopyVector(p1, X);
        return true;
      }
      return false;
    }
    if (len1 < tol) {
      T parameter = T(0);
      if (PointOnSegment(p1, p3, p4, parameter, tol)) {
        CopyVector(p1, X);
        return true;
      }
      return false;
    }
    if (len2 < tol) {
      T parameter = T(0);
      if (PointOnSegment(p3, p1, p2, parameter, tol)) {
        CopyVector(p3, X);
        return true;
      }
      return false;
    }

    DVector<T> u1(nd), u2(nd);
    T* u1_data = u1.HostWrite();
    T* u2_data = u2.HostWrite();
    const T* v1_data = v1.HostRead();
    const T* v2_data = v2.HostRead();
    for (int d = 0; d < nd; ++d) {
      u1_data[d] = v1_data[d] / len1;
      u2_data[d] = v2_data[d] / len2;
    }
    const T parallel = std::abs(u1.Dot(u2));
    if (parallel > T(1) - tol) {
      DVector<T> q(nd), projection(nd), residual(nd);
      q = p3 - p1;
      const T q_proj = q.Dot(u1);
      const T* q_data = q.HostRead();
      T* projection_data = projection.HostWrite();
      T* residual_data = residual.HostWrite();
      for (int d = 0; d < nd; ++d) {
        projection_data[d] = q_proj * u1_data[d];
        residual_data[d] = q_data[d] - projection_data[d];
      }
      if (residual.Norm() < tol) {
        DVector<T> tmp(nd);
        tmp = p3 - p1;
        const T t3 = tmp.Dot(u1) / len1;
        tmp = p4 - p1;
        const T t4 = tmp.Dot(u1) / len1;

        if (std::abs(t3) < tol) {
          CopyVector(p1, X);
          return true;
        }
        if (std::abs(t3 - T(1)) < tol) {
          CopyVector(p2, X);
          return true;
        }
        if (std::abs(t4) < tol) {
          CopyVector(p1, X);
          return true;
        }
        if (std::abs(t4 - T(1)) < tol) {
          CopyVector(p2, X);
          return true;
        }

        const bool both_inside =
            (t3 >= T(0) && t3 <= T(1) && t4 >= T(0) && t4 <= T(1));
        const bool contains =
            (t3 < T(0) && t4 > T(1)) || (t3 > T(1) && t4 < T(0));
        const bool spans =
            (t3 < T(0) && t4 > T(0) && t4 <= T(1)) ||
            (t3 >= T(0) && t3 <= T(1) && t4 > T(1));
        MDECPP_VERIFY(
            !both_inside && !contains && !spans,
            "Line segments are collinear and overlapping, resulting in more "
            "than one intersection point");
      }
      return false;
    }

    const T a11 = v1.Dot(v1);
    const T a12 = -v1.Dot(v2);
    const T a22 = v2.Dot(v2);
    DVector<T> rhs_vec(nd);
    rhs_vec = p3 - p1;
    const T b1 = v1.Dot(rhs_vec);
    const T b2 = -v2.Dot(rhs_vec);
    const T det = a11 * a22 - a12 * a12;
    if (std::abs(det) <= tol) return false;
    const T s = (b1 * a22 - a12 * b2) / det;
    const T t = (a11 * b2 - a12 * b1) / det;

    DVector<T> y1(nd), y2(nd);
    const T* p1_data = p1.HostRead();
    const T* p3_data = p3.HostRead();
    T* y1_data = y1.HostWrite();
    T* y2_data = y2.HostWrite();
    for (int d = 0; d < nd; ++d) {
      y1_data[d] = p1_data[d] + s * v1_data[d];
      y2_data[d] = p3_data[d] + t * v2_data[d];
    }
    if (Distance(y1, y2) <= tol && s >= T(0) && s <= T(1) && t >= T(0) &&
        t <= T(1)) {
      X.SetShape(DShape<1>(nd));
      T* x_data = X.HostWrite();
      for (int d = 0; d < nd; ++d) x_data[d] = (y1_data[d] + y2_data[d]) / T(2);
      return true;
    }
    return false;
  }

  bool PointOnSegment(const DVector<T>& point, const DVector<T>& line_start,
                      const DVector<T>& line_end, T& parameter, T tol) const {
    DVector<T> line_dir(point.GetSize());
    line_dir = line_end - line_start;
    const T line_length = line_dir.Norm();
    if (line_length < tol) {
      parameter = T(0);
      return Distance(point, line_start) < tol;
    }

    DVector<T> tmp(point.GetSize());
    tmp = point - line_start;
    parameter = tmp.Dot(line_dir) / (line_length * line_length);
    if (parameter < T(0) || parameter > T(1)) return false;

    DVector<T> closest(point.GetSize());
    const T* start_data = line_start.HostRead();
    const T* dir_data = line_dir.HostRead();
    T* closest_data = closest.HostWrite();
    for (int d = 0; d < point.GetSize(); ++d) {
      closest_data[d] = start_data[d] + parameter * dir_data[d];
    }
    return Distance(point, closest) < tol;
  }

  void CopyVector(const DVector<T>& src, DVector<T>& dst) const {
    dst.SetShape(DShape<1>(src.GetSize()));
    const T* src_data = src.HostRead();
    T* dst_data = dst.HostWrite();
    for (int i = 0; i < src.GetSize(); ++i) dst_data[i] = src_data[i];
  }

  T Distance(const DVector<T>& x, const DVector<T>& y) const {
    DVector<T> diff(x.GetSize());
    diff = x - y;
    return diff.Norm();
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTERSECTOR_H_
