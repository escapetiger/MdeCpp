// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/element/tensor_product_basis.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_ELEMENT_TENSOR_PRODUCT_BASIS_H_
#define MDECPP_FEM_ELEMENT_TENSOR_PRODUCT_BASIS_H_

#include "functional/basis.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"

namespace mdecpp {

enum class TensorBasisPattern {
  kTensorProduct,
  kTotalDegree,
};

template <FloatingPoint T, typename FactorBasisT>
class TensorProductBasis
    : public Basis<TensorProductBasis<T, FactorBasisT>> {
 public:
  using Self = TensorProductBasis<T, FactorBasisT>;
  using Base = Basis<Self>;
  using ValueType = T;
  using FactorBasisType = FactorBasisT;
  friend class Basis<Self>;

  enum class Order {
    kColumnMajor,
    kRowMajor,
  };

  TensorProductBasis(const FactorBasisT& factor_basis, int n_dims,
                     TensorBasisPattern pattern =
                         TensorBasisPattern::kTensorProduct,
                     int max_degree = -1,
                     Order order = Order::kColumnMajor)
      : Base(n_dims,
             CalcNCodims(factor_basis, n_dims, pattern, max_degree)),
        factor_basis_(factor_basis),
        pattern_(pattern),
        max_degree_(NormalizeMaxDegree(factor_basis, n_dims, max_degree)),
        order_(order) {
    BuildMultiIndices();
  }

  const FactorBasisT& GetFactorBasis() const { return factor_basis_; }
  TensorBasisPattern GetPattern() const { return pattern_; }
  int GetMaxDegree() const { return max_degree_; }
  Order GetOrder() const { return order_; }
  const DMatrix<int>& GetMultiIndices() const { return multi_indices_; }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffK(const Input& X, Output& dY,
             const DVector<int>& derivative_order) const {
    ValidateDerivativeOrder(derivative_order);
    EvalOrDiffOrder(X, dY, derivative_order.HostRead());
  }

 protected:
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    EvalOrDiff(X, Y, -1);
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    MDECPP_VERIFY(dim >= 0 && dim < this->GetNDims(),
                  "Derivative dimension is out of range");
    EvalOrDiff(X, dY, dim);
  }

 private:
  FactorBasisT factor_basis_;
  TensorBasisPattern pattern_;
  int max_degree_;
  Order order_;
  DMatrix<int> multi_indices_;

  static int NormalizeMaxDegree(const FactorBasisT& factor_basis, int n_dims,
                                int max_degree) {
    MDECPP_VERIFY(n_dims > 0, "Tensor-product basis dimension must be positive");
    MDECPP_VERIFY(factor_basis.GetNDims() == 1,
                  "Tensor-product factors must be one-dimensional");
    MDECPP_VERIFY(factor_basis.GetNCodims() > 0,
                  "Factor basis must contain at least one function");

    const int degree =
        max_degree < 0 ? factor_basis.GetNCodims() - 1 : max_degree;
    MDECPP_VERIFY(degree >= 0, "Maximum tensor degree must be nonnegative");
    MDECPP_VERIFY(degree < factor_basis.GetNCodims(),
                  "Maximum tensor degree exceeds the factor basis");
    return degree;
  }

  static int CalcNCodims(const FactorBasisT& factor_basis, int n_dims,
                         TensorBasisPattern pattern, int max_degree) {
    const int degree = NormalizeMaxDegree(factor_basis, n_dims, max_degree);
    if (pattern == TensorBasisPattern::kTensorProduct) {
      int n_codims = 1;
      for (int d = 0; d < n_dims; ++d) n_codims *= degree + 1;
      return n_codims;
    }
    return Binomial(n_dims + degree, n_dims);
  }

  void BuildMultiIndices() {
    multi_indices_.SetShape(DShape<2>(this->GetNDims(), this->GetNCodims()));
    int* out = multi_indices_.HostWrite();
    const auto& map = multi_indices_.GetMap();
    UArray<int> values(this->GetNDims());
    int* multi = values.HostWrite();
    int index = 0;

    if (pattern_ == TensorBasisPattern::kTensorProduct) {
      const int extent = max_degree_ + 1;
      for (; index < this->GetNCodims(); ++index) {
        UnfoldBox(index, extent, multi);
        WriteMultiIndex(multi, index, out, map);
      }
      return;
    }

    for (int sum = 0; sum <= max_degree_; ++sum) {
      if (order_ == Order::kColumnMajor) {
        FillTotalDegreeLeft(this->GetNDims() - 1, sum, multi, out, map,
                            &index);
      } else {
        FillTotalDegreeRight(0, sum, multi, out, map, &index);
      }
    }
    MDECPP_VERIFY(index == this->GetNCodims(),
                  "Tensor basis multi-index count mismatch");
  }

  void UnfoldBox(int linear, int extent, int* multi) const {
    int value = linear;
    if (order_ == Order::kColumnMajor) {
      for (int dim = 0; dim < this->GetNDims(); ++dim) {
        multi[dim] = value % extent;
        value /= extent;
      }
      return;
    }

    for (int dim = this->GetNDims() - 1; dim >= 0; --dim) {
      multi[dim] = value % extent;
      value /= extent;
    }
  }

  template <typename Map>
  void FillTotalDegreeLeft(int dim, int remaining, int* multi, int* out,
                           const Map& map, int* index) {
    if (dim == 0) {
      multi[0] = remaining;
      WriteMultiIndex(multi, (*index)++, out, map);
      return;
    }

    for (int value = 0; value <= remaining; ++value) {
      multi[dim] = value;
      FillTotalDegreeLeft(dim - 1, remaining - value, multi, out, map, index);
    }
  }

  template <typename Map>
  void FillTotalDegreeRight(int dim, int remaining, int* multi, int* out,
                            const Map& map, int* index) {
    if (dim == this->GetNDims() - 1) {
      multi[dim] = remaining;
      WriteMultiIndex(multi, (*index)++, out, map);
      return;
    }

    for (int value = 0; value <= remaining; ++value) {
      multi[dim] = value;
      FillTotalDegreeRight(dim + 1, remaining - value, multi, out, map, index);
    }
  }

  template <typename Map>
  void WriteMultiIndex(const int* multi, int index, int* out, const Map& map) {
    for (int dim = 0; dim < this->GetNDims(); ++dim) {
      out[map(dim, index)] = multi[dim];
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalOrDiff(const Input& X, Output& Y, int diff_dim) const {
    DVector<int> derivative_order(this->GetNDims());
    derivative_order = 0;
    if (diff_dim >= 0) derivative_order.HostReadWrite()[diff_dim] = 1;
    EvalOrDiffOrder(X, Y, derivative_order.HostRead());
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalOrDiffOrder(const Input& X, Output& Y,
                       const int* derivative_order) const {
    ValidateEvaluationShape(X, Y);

    const int n_points = X.GetExtent(1);
    T* out = Y.HostWrite();
    const auto& out_map = Y.GetMap();
    for (int i = 0; i < this->GetNCodims(); ++i) {
      for (int p = 0; p < n_points; ++p) {
        out[out_map(i, p)] = T(1);
      }
    }

    DMatrix<T> local_points(1, n_points);
    DMatrix<T> factor_values(factor_basis_.GetNCodims(), n_points);
    const T* x_data = X.HostRead();
    const auto& x_map = X.GetMap();
    const int* index_data = multi_indices_.HostRead();
    const auto& index_map = multi_indices_.GetMap();

    for (int dim = 0; dim < this->GetNDims(); ++dim) {
      T* local_data = local_points.HostWrite();
      const auto& local_map = local_points.GetMap();
      for (int p = 0; p < n_points; ++p) {
        local_data[local_map(0, p)] = x_data[x_map(dim, p)];
      }

      const int order = derivative_order[dim];
      if (order == 0) {
        factor_basis_.Eval(local_points, factor_values);
      } else if constexpr (requires {
                             factor_basis_.DiffK(local_points, factor_values,
                                                 order);
                           }) {
        factor_basis_.DiffK(local_points, factor_values, order);
      } else if (order == 1) {
        factor_basis_.Diff(local_points, factor_values, 0);
      } else {
        MDECPP_VERIFY(false,
                      "Tensor-product factor basis does not support "
                      "higher-order derivatives");
      }

      const T* factor_data = factor_values.HostRead();
      const auto& factor_map = factor_values.GetMap();
      for (int i = 0; i < this->GetNCodims(); ++i) {
        const int local_index = index_data[index_map(dim, i)];
        for (int p = 0; p < n_points; ++p) {
          out[out_map(i, p)] *= factor_data[factor_map(local_index, p)];
        }
      }
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void ValidateEvaluationShape(const Input& X, const Output& Y) const {
    MDECPP_VERIFY(X.GetExtent(0) == this->GetNDims(),
                  "Point dimension mismatch");
    MDECPP_VERIFY(Y.GetExtent(0) == this->GetNCodims(),
                  "Tensor-product basis output dimension mismatch");
    MDECPP_VERIFY(Y.GetExtent(1) == X.GetExtent(1),
                  "Tensor-product basis batch dimension mismatch");
  }

  void ValidateDerivativeOrder(const DVector<int>& derivative_order) const {
    MDECPP_VERIFY(derivative_order.GetSize() == this->GetNDims(),
                  "Derivative order dimension mismatch");
    const int* order = derivative_order.HostRead();
    for (int dim = 0; dim < derivative_order.GetSize(); ++dim) {
      MDECPP_VERIFY(order[dim] >= 0,
                    "Derivative order entries must be nonnegative");
    }
  }
};

template <FloatingPoint T, typename FactorBasisT>
using SeparableBasis = TensorProductBasis<T, FactorBasisT>;

}  // namespace mdecpp

#endif  // MDECPP_FEM_ELEMENT_TENSOR_PRODUCT_BASIS_H_
