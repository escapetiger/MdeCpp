// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/integrator.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_INTEGRATOR_H_
#define MDECPP_INTEGRATE_INTEGRATOR_H_

#include <type_traits>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "integrate/quadrature.h"

namespace mdecpp {

template <FloatingPoint T>
class Integrator {
 public:
  Integrator() = default;

  explicit Integrator(const Quadrature<T>& quadrature) { SetPoints(quadrature); }

  Integrator Copy() const { return *this; }

  void SetPoints(const Quadrature<T>& quadrature) {
    MDECPP_VERIFY(quadrature.nodes.GetRank() == 2,
                  "Integration nodes must be a matrix");
    MDECPP_VERIFY(quadrature.weights.GetRank() == 1,
                  "Integration weights must be a vector");
    MDECPP_VERIFY(quadrature.nodes.GetExtent(1) == quadrature.weights.GetSize(),
                  "Node and weight counts must match");
    nodes_.SetShape(quadrature.nodes.GetShape());
    nodes_.CopyFrom(quadrature.nodes);
    weights_.SetShape(quadrature.weights.GetShape());
    weights_.CopyFrom(quadrature.weights);
  }

  void SetValues(const DMatrix<T>& values) {
    MDECPP_VERIFY(weights_.GetSize() > 0,
                  "Integration points must be set before values");
    MDECPP_VERIFY(values.GetRank() == 2, "Function values must be a matrix");
    MDECPP_VERIFY(values.GetExtent(1) == weights_.GetSize(),
                  "Value and weight counts must match");
    values_.SetShape(values.GetShape());
    values_.CopyFrom(values);
  }

  template <typename Func>
    requires (!std::is_same_v<std::decay_t<Func>, DMatrix<T>>)
  void SetValues(Func&& func) {
    MDECPP_VERIFY(nodes_.GetRank() == 2 && weights_.GetSize() > 0,
                  "Integration points must be set before values");
    SetValues(EvaluateValueFunction(std::forward<Func>(func)));
  }

  template <typename Func, typename... Args>
  void SetValuesWithArgs(Func&& func, const Args&... args) {
    MDECPP_VERIFY(nodes_.GetRank() == 2 && weights_.GetSize() > 0,
                  "Integration points must be set before values");
    SetValues(EvaluateValueFunction(std::forward<Func>(func), args...));
  }

  void SetPartials(const DTensor<T, 3>& partials) {
    MDECPP_VERIFY(partials.GetRank() == 3,
                  "Function partials must be a third-order tensor");
    MDECPP_VERIFY(weights_.GetSize() == 0 ||
                      partials.GetExtent(2) == weights_.GetSize(),
                  "Partial derivative and weight point counts must match");
    partials_.SetShape(partials.GetShape());
    partials_.CopyFrom(partials);
    partial_orders_.SetShape(DShape<2>(0, 0));
    deriv_order_ = partials.GetSize() > 0 ? 1 : 0;
  }

  template <typename Func>
  void SetPartials(const Func& func) {
    SetPartials(func, 1, nodes_);
  }

  template <typename Func>
  void SetPartials(const Func& func, int order) {
    SetPartials(func, order, nodes_);
  }

  template <typename Func>
  void SetPartials(const Func& func, const DMatrix<T>& nodes) {
    SetPartials(func, 1, nodes);
  }

  template <typename Func>
  void SetPartials(const Func& func, int order, const DMatrix<T>& nodes) {
    MDECPP_VERIFY(order > 0, "Derivative order must be positive");
    MDECPP_VERIFY(nodes.GetRank() == 2 && weights_.GetSize() > 0,
                  "Integration points must be set before partials");
    MDECPP_VERIFY(nodes.GetExtent(0) == func.GetNDims(),
                  "Function and integration point dimensions mismatch");
    MDECPP_VERIFY(nodes.GetExtent(1) == weights_.GetSize(),
                  "Partial derivative and weight point counts must match");
    DMatrix<int> derivative_orders =
        GenerateDerivativeOrders(func.GetNDims(), order);
    partials_.SetShape(
        DShape<3>(func.GetNCodims(), derivative_orders.GetExtent(1),
                  NPoints()));
    T* partial_data = partials_.HostWrite();
    const auto& partial_map = partials_.GetMap();
    const int* order_data = derivative_orders.HostRead();
    const auto& order_map = derivative_orders.GetMap();
    for (int j = 0; j < derivative_orders.GetExtent(1); ++j) {
      DVector<int> derivative_order(func.GetNDims());
      int* derivative_order_data = derivative_order.HostWrite();
      for (int dim = 0; dim < func.GetNDims(); ++dim) {
        derivative_order_data[dim] = order_data[order_map(dim, j)];
      }
      DMatrix<T> derivative(func.GetNCodims(), NPoints());
      EvaluateDerivative(func, nodes, derivative_order, derivative);
      const T* derivative_data = derivative.HostRead();
      const auto& derivative_map = derivative.GetMap();
      for (int i = 0; i < func.GetNCodims(); ++i) {
        for (int p = 0; p < NPoints(); ++p) {
          partial_data[partial_map(i, j, p)] =
              derivative_data[derivative_map(i, p)];
        }
      }
    }
    partial_orders_.SetShape(derivative_orders.GetShape());
    partial_orders_ = derivative_orders;
    deriv_order_ = order;
  }

  void AddWeightFunction(const DVector<T>& omega) {
    MDECPP_VERIFY(weights_.GetSize() > 0,
                  "Integration points must be set before weights");
    MDECPP_VERIFY(omega.GetSize() == weights_.GetSize(),
                  "Weight function size mismatch");
    T* weight_data = weights_.HostReadWrite();
    const T* omega_data = omega.HostRead();
    for (int i = 0; i < weights_.GetSize(); ++i) weight_data[i] *= omega_data[i];
  }

  template <typename Func>
    requires (!std::is_same_v<std::decay_t<Func>, DVector<T>>)
  void AddWeightFunction(Func&& func) {
    MDECPP_VERIFY(nodes_.GetRank() == 2 && weights_.GetSize() > 0,
                  "Integration points must be set before weights");
    AddWeightFunction(EvaluateWeightFunction(std::forward<Func>(func)));
  }

  template <typename Func, typename... Args>
  void AddWeightFunctionWithArgs(Func&& func, const Args&... args) {
    MDECPP_VERIFY(nodes_.GetRank() == 2 && weights_.GetSize() > 0,
                  "Integration points must be set before weights");
    AddWeightFunction(EvaluateWeightFunction(std::forward<Func>(func),
                                             args...));
  }

  DVector<T> IntegrateValues() const {
    MDECPP_VERIFY(values_.GetRank() == 2 && values_.GetExtent(1) == NPoints(),
                  "Function values are not set");
    DVector<T> result(values_.GetExtent(0));
    T* result_data = result.HostWrite();
    const T* value_data = values_.HostRead();
    const T* weight_data = weights_.HostRead();
    const auto& value_map = values_.GetMap();
    for (int c = 0; c < values_.GetExtent(0); ++c) {
      T value = T(0);
      for (int p = 0; p < NPoints(); ++p) {
        value += value_data[value_map(c, p)] * weight_data[p];
      }
      result_data[c] = value;
    }
    return result;
  }

  template <typename Func>
  DVector<T> Integrate(Func&& func) {
    SetValues(func);
    return IntegrateValues();
  }

  template <typename Func, typename... Args>
  DVector<T> IntegrateWithArgs(Func&& func, const Args&... args) {
    SetValuesWithArgs(std::forward<Func>(func), args...);
    return IntegrateValues();
  }

  const DMatrix<T>& GetNodes() const { return nodes_; }
  const DVector<T>& GetWeights() const { return weights_; }
  const DMatrix<T>& GetValues() const { return values_; }
  const DTensor<T, 3>& GetPartials() const { return partials_; }
  const DMatrix<int>& GetPartialOrders() const { return partial_orders_; }

  int NDims() const { return nodes_.GetRank() == 2 ? nodes_.GetExtent(0) : 0; }
  int NPoints() const { return weights_.GetSize(); }
  int NCodims() const {
    if (values_.GetSize() > 0 && values_.GetRank() == 2) {
      return values_.GetExtent(0);
    }
    return partials_.GetSize() > 0 ? partials_.GetExtent(0) : 0;
  }
  int NPartials() const {
    return partials_.GetSize() > 0 ? partials_.GetExtent(1) : 0;
  }
  int DerivOrder() const { return deriv_order_; }
  bool HasPartials() const { return partials_.GetSize() > 0; }

 private:
  DMatrix<T> nodes_;
  DVector<T> weights_;
  DMatrix<T> values_;
  DTensor<T, 3> partials_;
  DMatrix<int> partial_orders_;
  int deriv_order_ = 0;

  static DMatrix<int> GenerateDerivativeOrders(int n_dims, int max_order) {
    MDECPP_VERIFY(n_dims > 0, "Function dimension must be positive");
    MDECPP_VERIFY(max_order > 0, "Derivative order must be positive");

    int n_partials = 0;
    for (int order = 1; order <= max_order; ++order) {
      n_partials += CountTotalDegree(n_dims, order, order);
    }

    DMatrix<int> derivative_orders(n_dims, n_partials);
    int* out = derivative_orders.HostWrite();
    const auto& out_map = derivative_orders.GetMap();
    UArray<int> values(n_dims);
    int* multi = values.HostWrite();
    int offset = 0;
    for (int order = 1; order <= max_order; ++order) {
      FillTotalDegree(n_dims - 1, order, multi, out, out_map, &offset);
    }
    MDECPP_VERIFY(offset == n_partials, "Derivative order count mismatch");
    return derivative_orders;
  }

  static int CountTotalDegree(int n_dims, int max_sum, int min_sum = 0) {
    MDECPP_VERIFY(n_dims > 0, "Number of dimensions must be positive");
    MDECPP_VERIFY(min_sum >= 0, "Minimum index sum must be nonnegative");
    MDECPP_VERIFY(max_sum >= 0, "Maximum index sum must be nonnegative");
    MDECPP_VERIFY(min_sum <= max_sum,
                  "Minimum index sum must not exceed maximum index sum");

    int count = 0;
    for (int sum = min_sum; sum <= max_sum; ++sum) {
      count += Binomial(sum + n_dims - 1, n_dims - 1);
    }
    return count;
  }

  template <typename Map>
  static void FillTotalDegree(int dim, int remaining, int* values, int* out,
                              const Map& out_map, int* index) {
    if (dim == 0) {
      values[0] = remaining;
      for (int d = 0; d < out_map.GetExtent(0); ++d) {
        out[out_map(d, *index)] = values[d];
      }
      ++(*index);
      return;
    }

    for (int value = 0; value <= remaining; ++value) {
      values[dim] = value;
      FillTotalDegree(dim - 1, remaining - value, values, out, out_map, index);
    }
  }

  static int FirstDerivativeDimension(const DVector<int>& derivative_order) {
    const int* order = derivative_order.HostRead();
    int dim = -1;
    for (int i = 0; i < derivative_order.GetSize(); ++i) {
      if (order[i] == 0) continue;
      MDECPP_VERIFY(order[i] == 1,
                    "Function supports only first derivative by dimension");
      MDECPP_VERIFY(dim < 0,
                    "Function supports only one first-derivative dimension");
      dim = i;
    }
    MDECPP_VERIFY(dim >= 0, "Derivative order must be nonzero");
    return dim;
  }

  template <typename Func>
  static void EvaluateDerivative(const Func& func, const DMatrix<T>& nodes,
                                 const DVector<int>& derivative_order,
                                 DMatrix<T>& derivative) {
    if constexpr (requires {
                    func.DiffK(nodes, derivative, derivative_order);
                  }) {
      func.DiffK(nodes, derivative, derivative_order);
    } else if constexpr (requires {
                           func.DiffK(nodes, derivative, int{});
                         }) {
      MDECPP_VERIFY(func.GetNDims() == 1,
                    "Scalar-order DiffK is valid only for 1D functions");
      func.DiffK(nodes, derivative, derivative_order.HostRead()[0]);
    } else {
      func.Diff(nodes, derivative, FirstDerivativeDimension(derivative_order));
    }
  }

  template <typename Func, typename... Args>
  DMatrix<T> EvaluateValueFunction(Func&& func, const Args&... args) const {
    DMatrix<T> values;
    if constexpr (std::is_invocable_v<Func, const DMatrix<T>&, DMatrix<T>&,
                                      const Args&...>) {
      func(nodes_, values, args...);
    } else if constexpr (std::is_invocable_v<Func, const DMatrix<T>&,
                                             const Args&..., DMatrix<T>&>) {
      func(nodes_, args..., values);
    } else if constexpr (std::is_invocable_v<Func, const DMatrix<T>&,
                                             const Args&...>) {
      values = func(nodes_, args...);
    } else if constexpr (sizeof...(Args) == 0 &&
                         requires(const std::decay_t<Func>& f,
                                  const DMatrix<T>& nodes,
                                  DMatrix<T>& output) {
                           f.GetNCodims();
                           f.Eval(nodes, output);
                         }) {
      values.SetShape(DShape<2>(func.GetNCodims(), NPoints()));
      func.Eval(nodes_, values);
    } else {
      MDECPP_VERIFY(false,
                    "Value function must return a DMatrix, write one through "
                    "an output argument, or expose Eval");
    }
    return values;
  }

  template <typename Func, typename... Args>
  DVector<T> EvaluateWeightFunction(Func&& func, const Args&... args) const {
    DVector<T> omega(NPoints());
    if constexpr (std::is_invocable_v<Func, const DMatrix<T>&, DVector<T>&,
                                      const Args&...>) {
      func(nodes_, omega, args...);
    } else if constexpr (std::is_invocable_v<Func, const DMatrix<T>&,
                                             const Args&..., DVector<T>&>) {
      func(nodes_, args..., omega);
    } else if constexpr (std::is_invocable_v<Func, const DMatrix<T>&,
                                             const Args&...>) {
      omega = func(nodes_, args...);
    } else {
      MDECPP_VERIFY(false,
                    "Weight function must return a DVector or write one "
                    "through an output argument");
    }
    return omega;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_INTEGRATOR_H_
