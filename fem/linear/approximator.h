// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/linear/approximator.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_LINEAR_APPROXIMATOR_H_
#define MDECPP_FEM_LINEAR_APPROXIMATOR_H_

#include <cmath>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"

namespace mdecpp {

template <FloatingPoint T, typename BasisT>
class LinearApproximator {
 public:
  using ValueType = T;
  using BasisType = BasisT;

  LinearApproximator() = default;
  explicit LinearApproximator(const BasisT& basis) : basis_(basis) {}

  const BasisT& GetBasis() const { return basis_; }
  BasisT& GetBasis() { return basis_; }
  const DMatrix<T>& GetMass() const { return mass_; }
  const DMatrix<T>& GetDesign() const { return design_; }

  int GetNDims() const { return basis_.GetNDims(); }
  int GetNDofs() const { return basis_.GetNCodims(); }

  DMatrix<T> EvaluateBasis(const DMatrix<T>& points) const {
    ValidatePoints(points);
    DMatrix<T> values(GetNDofs(), points.GetExtent(1));
    basis_.Eval(points, values);
    return values;
  }

  DMatrix<T> EvaluateBasisDerivative(const DMatrix<T>& points, int dim) const {
    ValidatePoints(points);
    DMatrix<T> values(GetNDofs(), points.GetExtent(1));
    basis_.Diff(points, values, dim);
    return values;
  }

  DMatrix<T> EvaluateBasisDerivative(
      const DMatrix<T>& points, const DVector<int>& derivative_order) const {
    ValidatePoints(points);
    ValidateDerivativeOrder(derivative_order);
    DMatrix<T> values(GetNDofs(), points.GetExtent(1));
    if (IsZeroDerivativeOrder(derivative_order)) {
      basis_.Eval(points, values);
    } else if constexpr (requires {
                           basis_.DiffK(points, values, derivative_order);
                         }) {
      basis_.DiffK(points, values, derivative_order);
    } else {
      basis_.Diff(points, values, FirstDerivativeDimension(derivative_order));
    }
    return values;
  }

  DMatrix<T> Eval(const DMatrix<T>& points,
                  const DMatrix<T>& coefficients) const {
    DMatrix<T> basis_values = EvaluateBasis(points);
    return Combine(coefficients, basis_values);
  }

  DMatrix<T> Diff(const DMatrix<T>& points, const DMatrix<T>& coefficients,
                  int dim) const {
    DMatrix<T> basis_values = EvaluateBasisDerivative(points, dim);
    return Combine(coefficients, basis_values);
  }

  DMatrix<T> Diff(const DMatrix<T>& points, const DMatrix<T>& coefficients,
                  const DVector<int>& derivative_order) const {
    DMatrix<T> basis_values =
        EvaluateBasisDerivative(points, derivative_order);
    return Combine(coefficients, basis_values);
  }

  void SetMass(const DMatrix<T>& points, const DVector<T>& weights) {
    DMatrix<T> basis_values = EvaluateBasis(points);
    SetMassMatrix(WeightedGram(basis_values, weights));
  }

  DMatrix<T> Project(const DMatrix<T>& rhs) const {
    ValidateOperator(mass_, rhs, "mass");
    return SolveSystem(mass_, rhs);
  }

  DMatrix<T> Fit(const DMatrix<T>& rhs) const {
    ValidateOperator(design_, rhs, "design");
    return SolveSystem(design_, rhs);
  }

  static bool IsWellPosed(const DMatrix<T>& op) {
    return op.GetExtent(0) == op.GetExtent(1);
  }

  static bool IsOverdetermined(const DMatrix<T>& op) {
    return op.GetExtent(0) > op.GetExtent(1);
  }

 protected:
  BasisT basis_;
  DMatrix<T> mass_;
  DMatrix<T> design_;

  void SetMassMatrix(const DMatrix<T>& mass) {
    mass_.SetShape(mass.GetShape());
    mass_ = mass;
  }

  void SetDesignMatrix(const DMatrix<T>& design) {
    design_.SetShape(design.GetShape());
    design_ = design;
  }

  void ValidatePoints(const DMatrix<T>& points) const {
    MDECPP_VERIFY(points.GetExtent(0) == GetNDims(),
                  "Point dimension mismatch");
  }

  void ValidateDerivativeOrder(const DVector<int>& derivative_order) const {
    MDECPP_VERIFY(derivative_order.GetSize() == GetNDims(),
                  "Derivative order dimension mismatch");
    const int* order = derivative_order.HostRead();
    for (int dim = 0; dim < derivative_order.GetSize(); ++dim) {
      MDECPP_VERIFY(order[dim] >= 0,
                    "Derivative order entries must be nonnegative");
    }
  }

  static bool IsZeroDerivativeOrder(const DVector<int>& derivative_order) {
    const int* order = derivative_order.HostRead();
    for (int dim = 0; dim < derivative_order.GetSize(); ++dim) {
      if (order[dim] != 0) return false;
    }
    return true;
  }

  static int FirstDerivativeDimension(const DVector<int>& derivative_order) {
    const int* order = derivative_order.HostRead();
    int dim = -1;
    for (int i = 0; i < derivative_order.GetSize(); ++i) {
      if (order[i] == 0) continue;
      MDECPP_VERIFY(order[i] == 1,
                    "Basis supports only first derivative by dimension");
      MDECPP_VERIFY(dim < 0,
                    "Basis supports only one first-derivative dimension");
      dim = i;
    }
    MDECPP_VERIFY(dim >= 0, "Derivative order must be nonzero");
    return dim;
  }

  void ValidateOperator(const DMatrix<T>& op, const DMatrix<T>& rhs,
                        const char* name) const {
    MDECPP_VERIFY(op.GetSize() > 0, name << " operator has not been set");
    MDECPP_VERIFY(rhs.GetExtent(0) == op.GetExtent(0),
                  "Right-hand side dimension mismatch");
  }

  DMatrix<T> WeightedGram(const DMatrix<T>& basis_values,
                          const DVector<T>& weights) const {
    MDECPP_VERIFY(basis_values.GetExtent(0) == GetNDofs(),
                  "Basis value dimension mismatch");
    MDECPP_VERIFY(basis_values.GetExtent(1) == weights.GetSize(),
                  "Basis value and weight counts must match");

    DMatrix<T> gram(GetNDofs(), GetNDofs());
    T* out = gram.HostWrite();
    const auto& out_map = gram.GetMap();
    const T* values = basis_values.HostRead();
    const auto& value_map = basis_values.GetMap();
    const T* w = weights.HostRead();
    const T tol = T(128) * std::numeric_limits<T>::epsilon();
    for (int i = 0; i < GetNDofs(); ++i) {
      for (int j = 0; j < GetNDofs(); ++j) {
        T value = T(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += values[value_map(i, p)] * w[p] * values[value_map(j, p)];
        }
        out[out_map(i, j)] = std::abs(value) <= tol ? T(0) : value;
      }
    }
    return gram;
  }

  DMatrix<T> Combine(const DMatrix<T>& coefficients,
                     const DMatrix<T>& basis_values) const {
    MDECPP_VERIFY(coefficients.GetExtent(0) == GetNDofs(),
                  "Coefficient dimension mismatch");
    MDECPP_VERIFY(basis_values.GetExtent(0) == GetNDofs(),
                  "Basis value dimension mismatch");

    const int n_fields = coefficients.GetExtent(1);
    const int n_points = basis_values.GetExtent(1);
    DMatrix<T> result(n_fields, n_points);
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* c = coefficients.HostRead();
    const auto& c_map = coefficients.GetMap();
    const T* b = basis_values.HostRead();
    const auto& b_map = basis_values.GetMap();
    for (int f = 0; f < n_fields; ++f) {
      for (int p = 0; p < n_points; ++p) {
        T value = T(0);
        for (int i = 0; i < GetNDofs(); ++i) {
          value += c[c_map(i, f)] * b[b_map(i, p)];
        }
        out[out_map(f, p)] = value;
      }
    }
    return result;
  }

  DMatrix<T> SolveSystem(const DMatrix<T>& op, const DMatrix<T>& rhs) const {
    MDECPP_VERIFY(!IsUnderdetermined(op),
                  "Underdetermined approximation system");
    if (IsWellPosed(op)) return SolveColumns(op, rhs);

    DMatrix<T> normal = Gram(op);
    DMatrix<T> normal_rhs = ApplyTranspose(op, rhs);
    return SolveColumns(normal, normal_rhs);
  }

  static bool IsUnderdetermined(const DMatrix<T>& op) {
    return op.GetExtent(0) < op.GetExtent(1);
  }

  static DMatrix<T> SolveColumns(const DMatrix<T>& op,
                                 const DMatrix<T>& rhs) {
    DMatrix<T> result(op.GetExtent(1), rhs.GetExtent(1));
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* rhs_data = rhs.HostRead();
    const auto& rhs_map = rhs.GetMap();

    LinearSolver<T> solver;
    solver.SetOperator(op);
    for (int col = 0; col < rhs.GetExtent(1); ++col) {
      DVector<T> b(rhs.GetExtent(0));
      T* b_data = b.HostWrite();
      for (int i = 0; i < rhs.GetExtent(0); ++i) {
        b_data[i] = rhs_data[rhs_map(i, col)];
      }
      DVector<T> x(op.GetExtent(1));
      solver.LinearSolve(b, x);
      const T* x_data = x.HostRead();
      for (int i = 0; i < op.GetExtent(1); ++i) {
        out[out_map(i, col)] = x_data[i];
      }
    }
    return result;
  }

  static DMatrix<T> Gram(const DMatrix<T>& op) {
    DMatrix<T> result(op.GetExtent(1), op.GetExtent(1));
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* a = op.HostRead();
    const auto& a_map = op.GetMap();
    for (int i = 0; i < op.GetExtent(1); ++i) {
      for (int j = 0; j < op.GetExtent(1); ++j) {
        T value = T(0);
        for (int k = 0; k < op.GetExtent(0); ++k) {
          value += a[a_map(k, i)] * a[a_map(k, j)];
        }
        out[out_map(i, j)] = value;
      }
    }
    return result;
  }

  static DMatrix<T> ApplyTranspose(const DMatrix<T>& op,
                                   const DMatrix<T>& rhs) {
    DMatrix<T> result(op.GetExtent(1), rhs.GetExtent(1));
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* a = op.HostRead();
    const auto& a_map = op.GetMap();
    const T* b = rhs.HostRead();
    const auto& b_map = rhs.GetMap();
    for (int i = 0; i < op.GetExtent(1); ++i) {
      for (int j = 0; j < rhs.GetExtent(1); ++j) {
        T value = T(0);
        for (int k = 0; k < op.GetExtent(0); ++k) {
          value += a[a_map(k, i)] * b[b_map(k, j)];
        }
        out[out_map(i, j)] = value;
      }
    }
    return result;
  }
};

template <FloatingPoint T, typename BasisT>
class ModalApproximator : public LinearApproximator<T, BasisT> {
 public:
  using Base = LinearApproximator<T, BasisT>;
  using Base::Base;

  void SetDesign(const DMatrix<T>& points, const DVector<T>& weights) {
    DMatrix<T> basis_values = this->EvaluateBasis(points);
    this->SetDesignMatrix(this->WeightedGram(basis_values, weights));
  }

  DMatrix<T> Embed(const DMatrix<T>& values, const DMatrix<T>& basis_values,
                   const DVector<T>& weights) const {
    MDECPP_VERIFY(values.GetExtent(0) == weights.GetSize(),
                  "Value and weight counts must match");
    MDECPP_VERIFY(basis_values.GetExtent(0) == this->GetNDofs() &&
                      basis_values.GetExtent(1) == weights.GetSize(),
                  "Basis value shape mismatch");

    DMatrix<T> result(this->GetNDofs(), values.GetExtent(1));
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* u = values.HostRead();
    const auto& u_map = values.GetMap();
    const T* b = basis_values.HostRead();
    const auto& b_map = basis_values.GetMap();
    const T* w = weights.HostRead();
    for (int i = 0; i < this->GetNDofs(); ++i) {
      for (int f = 0; f < values.GetExtent(1); ++f) {
        T value = T(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += b[b_map(i, p)] * w[p] * u[u_map(p, f)];
        }
        out[out_map(i, f)] = value;
      }
    }
    return result;
  }

  DMatrix<T> EmbedAtPoints(const DMatrix<T>& values, const DMatrix<T>& points,
                           const DVector<T>& weights) const {
    return Embed(values, this->EvaluateBasis(points), weights);
  }
};

template <FloatingPoint T, typename BasisT>
class NodalApproximator : public LinearApproximator<T, BasisT> {
 public:
  using Base = LinearApproximator<T, BasisT>;
  using Base::Base;

  void SetDesign(const DMatrix<T>& points) {
    DMatrix<T> basis_values = this->EvaluateBasis(points);
    DMatrix<T> design(points.GetExtent(1), this->GetNDofs());
    const T* basis_data = basis_values.HostRead();
    const auto& basis_map = basis_values.GetMap();
    T* design_data = design.HostWrite();
    const auto& design_map = design.GetMap();
    for (int p = 0; p < points.GetExtent(1); ++p) {
      for (int i = 0; i < this->GetNDofs(); ++i) {
        design_data[design_map(p, i)] = basis_data[basis_map(i, p)];
      }
    }
    this->SetDesignMatrix(design);
  }

  DMatrix<T> Embed(const DMatrix<T>& values) const {
    MDECPP_VERIFY(this->GetDesign().GetSize() > 0,
                  "design operator has not been set");
    MDECPP_VERIFY(values.GetExtent(0) == this->GetDesign().GetExtent(0),
                  "Value count must match design rows");
    DMatrix<T> result(values.GetExtent(0), values.GetExtent(1));
    result = values;
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_FEM_LINEAR_APPROXIMATOR_H_
