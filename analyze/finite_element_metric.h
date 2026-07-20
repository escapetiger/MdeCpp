// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: analyze/finite_element_metric.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ANALYZE_FINITE_ELEMENT_METRIC_H_
#define MDECPP_ANALYZE_FINITE_ELEMENT_METRIC_H_

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <type_traits>

#include "analyze/metric.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "integrate/orthotope_rule.h"

namespace mdecpp {

template <typename SpaceT>
class FiniteElementAbsoluteMetric : public Metric {
 public:
  using SpaceType = SpaceT;
  using ValueType = typename SpaceT::ValueType;

  FiniteElementAbsoluteMetric() = default;

  explicit FiniteElementAbsoluteMetric(const SpaceT& space) : space_(space) {
    UseVolumePoints();
  }

  FiniteElementAbsoluteMetric(
      const SpaceT& space,
      std::initializer_list<MetricReduction> reductions)
      : Metric(reductions), space_(space) {
    UseVolumePoints();
  }

  FiniteElementAbsoluteMetric(
      const SpaceT& space,
      std::initializer_list<std::string_view> reductions)
      : Metric(reductions), space_(space) {
    UseVolumePoints();
  }

  const SpaceT& GetSpace() const { return space_; }
  SpaceT& GetSpace() { return space_; }

  const DMatrix<ValueType>& GetNodes() const { return nodes_; }
  const DVector<ValueType>& GetWeights() const { return weights_; }

  int GetNPoints() const { return weights_.GetSize(); }

  void SetPoints(const DMatrix<ValueType>& nodes,
                 const DVector<ValueType>& weights) {
    MDECPP_VERIFY(nodes.GetExtent(0) == space_.GetNDims(),
                  "Metric quadrature node dimension mismatch");
    MDECPP_VERIFY(nodes.GetExtent(1) == weights.GetSize(),
                  "Metric quadrature node and weight counts must match");
    nodes_.SetShape(nodes.GetShape());
    nodes_ = nodes;
    weights_.SetShape(weights.GetShape());
    weights_ = weights;
  }

  void UseVolumePoints() {
    const auto& volume = space_.GetElement().GetVolume();
    SetPoints(volume.GetNodes(), volume.GetWeights());
  }

  void SetPoints(int density) {
    if (density <= 0) {
      UseVolumePoints();
      return;
    }
    const int n_dims = space_.GetNDims();
    const int n_points_1d = static_cast<int>(
        std::ceil(std::pow(static_cast<ValueType>(density),
                           ValueType(1) / static_cast<ValueType>(n_dims))));
    GaussLegendreRule<ValueType> rule(n_dims);
    auto quadrature = rule.Generate(space_.GetElement().GetGeometry(),
                                    n_points_1d);
    SetPoints(quadrature.nodes, quadrature.weights);
  }

  DMatrix<ValueType> Residual(
      const DMatrix<ValueType>& values,
      const DMatrix<ValueType>& reference_values) const {
    ValidateSameShape(values, reference_values,
                      "Metric value and reference shape mismatch");
    DMatrix<ValueType> result(values.GetShape());
    ValueType* out = result.HostWrite();
    const ValueType* u = values.HostRead();
    const ValueType* v = reference_values.HostRead();
    for (int i = 0; i < result.GetSize(); ++i) {
      out[i] = std::abs(v[i] - u[i]);
    }
    return result;
  }

  DMatrix<ValueType> Evaluate(
      const DMatrix<ValueType>& coefficients,
      const DMatrix<ValueType>& reference_coefficients) const {
    DMatrix<ValueType> values = space_.Eval(nodes_, coefficients);
    DMatrix<ValueType> reference_values =
        space_.Eval(nodes_, reference_coefficients);
    return EvaluatePointValues(values, reference_values);
  }

  template <typename Function>
  DMatrix<ValueType> EvaluateFunction(
      const DMatrix<ValueType>& coefficients,
      const Function& exact_function) const {
    DMatrix<ValueType> values = space_.Eval(nodes_, coefficients);
    DMatrix<ValueType> reference_values =
        ToFieldMajor(space_.EvaluateFunction(exact_function, nodes_));
    return EvaluatePointValues(values, reference_values);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> EvaluateFunctionWithArgs(
      const DMatrix<ValueType>& coefficients,
      const Function& exact_function,
      const Args&... args) const {
    DMatrix<ValueType> values = space_.Eval(nodes_, coefficients);
    DMatrix<ValueType> reference_values =
        ToFieldMajor(space_.EvaluateFunctionWithArgs(exact_function, nodes_,
                                                     args...));
    return EvaluatePointValues(values, reference_values);
  }

  DMatrix<ValueType> EvaluatePointValues(
      const DMatrix<ValueType>& values,
      const DMatrix<ValueType>& reference_values) const {
    DMatrix<ValueType> residual = Residual(values, reference_values);
    if (!HasReductions()) return residual;

    const bool raw_only = GetNReductions() == 1 &&
                          GetReduction(0) == MetricReduction::kNone;
    if (raw_only) return residual;

    for (int i = 0; i < GetNReductions(); ++i) {
      MDECPP_VERIFY(GetReduction(i) != MetricReduction::kNone,
                    "Raw metric output cannot be mixed with reductions");
    }

    DMatrix<ValueType> result(GetNReductions(), residual.GetExtent(0));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    for (int i = 0; i < GetNReductions(); ++i) {
      DVector<ValueType> reduced = ReduceResidual(residual, GetReduction(i));
      const ValueType* data = reduced.HostRead();
      for (int f = 0; f < residual.GetExtent(0); ++f) {
        out[out_map(i, f)] = data[f];
      }
    }
    return result;
  }

  DVector<ValueType> ReducePointValues(
      const DMatrix<ValueType>& values,
      const DMatrix<ValueType>& reference_values,
      MetricReduction reduction) const {
    return ReduceResidual(Residual(values, reference_values), reduction);
  }

  DVector<ValueType> ReduceResidual(
      const DMatrix<ValueType>& residual,
      MetricReduction reduction) const {
    MDECPP_VERIFY(reduction != MetricReduction::kNone,
                  "Raw metric output is not a vector reduction");
    const int n_fields = residual.GetExtent(0);
    const int n_points = weights_.GetSize();
    const int n_elements = space_.GetNMeshElements();
    MDECPP_VERIFY(n_points > 0, "Metric quadrature points are not set");
    MDECPP_VERIFY(residual.GetExtent(1) == n_points * n_elements,
                  "Metric residual point count mismatch");

    DVector<ValueType> result(n_fields);
    result = ValueType(0);
    ValueType* out = result.HostReadWrite();

    const ValueType* r = residual.HostRead();
    const auto& r_map = residual.GetMap();
    const ValueType* w = weights_.HostRead();
    DVector<ValueType> det = space_.GetMesh().ComputeElementJacobianDeterminants();
    const ValueType* jac = det.HostRead();

    for (int f = 0; f < n_fields; ++f) {
      ValueType value = ValueType(0);
      if (reduction == MetricReduction::kMax) {
        for (int e = 0; e < n_elements; ++e) {
          for (int p = 0; p < n_points; ++p) {
            const int col = e * n_points + p;
            value = std::max(value, r[r_map(f, col)]);
          }
        }
      } else {
        for (int e = 0; e < n_elements; ++e) {
          ValueType element_value = ValueType(0);
          for (int p = 0; p < n_points; ++p) {
            const int col = e * n_points + p;
            const ValueType entry = r[r_map(f, col)];
            element_value +=
                w[p] *
                (reduction == MetricReduction::kL2 ? entry * entry : entry);
          }
          value += jac[e] * element_value;
        }
        if (reduction == MetricReduction::kL2) value = std::sqrt(value);
      }
      out[f] = value;
    }
    return result;
  }

 private:
  SpaceT space_;
  DMatrix<ValueType> nodes_;
  DVector<ValueType> weights_;

  static void ValidateSameShape(const DMatrix<ValueType>& lhs,
                                const DMatrix<ValueType>& rhs,
                                const char* message) {
    MDECPP_VERIFY(lhs.GetExtent(0) == rhs.GetExtent(0) &&
                      lhs.GetExtent(1) == rhs.GetExtent(1),
                  message);
  }

  DMatrix<ValueType> ToFieldMajor(
      const DMatrix<ValueType>& element_point_values) const {
    const int n_points = weights_.GetSize();
    const int n_elements = space_.GetNMeshElements();
    MDECPP_VERIFY(element_point_values.GetExtent(0) == n_points,
                  "Function point-value count mismatch");
    MDECPP_VERIFY(element_point_values.GetExtent(1) == n_elements,
                  "Function element count mismatch");
    DMatrix<ValueType> result(1, n_points * n_elements);
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* values = element_point_values.HostRead();
    const auto& value_map = element_point_values.GetMap();
    for (int e = 0; e < n_elements; ++e) {
      for (int p = 0; p < n_points; ++p) {
        out[out_map(0, e * n_points + p)] = values[value_map(p, e)];
      }
    }
    return result;
  }
};

template <typename FineSpaceT, typename CoarseSpaceT>
class FiniteElementRichardsonMetric : public Metric {
 public:
  using FineSpaceType = FineSpaceT;
  using CoarseSpaceType = CoarseSpaceT;
  using ValueType = typename FineSpaceT::ValueType;
  static_assert(std::is_same_v<ValueType, typename CoarseSpaceT::ValueType>,
                "Richardson metric spaces must use the same value type");

  FiniteElementRichardsonMetric() = default;

  FiniteElementRichardsonMetric(const FineSpaceT& fine_space,
                                const CoarseSpaceT& coarse_space)
      : fine_space_(fine_space),
        coarse_metric_(coarse_space) {}

  FiniteElementRichardsonMetric(
      const FineSpaceT& fine_space, const CoarseSpaceT& coarse_space,
      std::initializer_list<MetricReduction> reductions)
      : Metric(reductions),
        fine_space_(fine_space),
        coarse_metric_(coarse_space, reductions) {}

  FiniteElementRichardsonMetric(
      const FineSpaceT& fine_space, const CoarseSpaceT& coarse_space,
      std::initializer_list<std::string_view> reductions)
      : Metric(reductions),
        fine_space_(fine_space),
        coarse_metric_(coarse_space, reductions) {}

  const FineSpaceT& GetFineSpace() const { return fine_space_; }
  const CoarseSpaceT& GetCoarseSpace() const {
    return coarse_metric_.GetSpace();
  }

  const DMatrix<ValueType>& GetNodes() const {
    return coarse_metric_.GetNodes();
  }
  const DVector<ValueType>& GetWeights() const {
    return coarse_metric_.GetWeights();
  }

  void SetReductions(std::initializer_list<MetricReduction> reductions) {
    Metric::SetReductions(reductions);
    coarse_metric_.SetReductions(reductions);
  }

  void SetReductions(std::initializer_list<std::string_view> reductions) {
    Metric::SetReductions(reductions);
    coarse_metric_.SetReductions(reductions);
  }

  void AddReduction(MetricReduction reduction) {
    Metric::AddReduction(reduction);
    coarse_metric_.AddReduction(reduction);
  }

  void SetPoints(const DMatrix<ValueType>& nodes,
                 const DVector<ValueType>& weights) {
    coarse_metric_.SetPoints(nodes, weights);
  }

  void SetPoints(int density) { coarse_metric_.SetPoints(density); }

  DMatrix<ValueType> EvaluateAlignedPointValues(
      const DMatrix<ValueType>& fine_values,
      const DMatrix<ValueType>& coarse_values) const {
    return coarse_metric_.EvaluatePointValues(fine_values, coarse_values);
  }

  DVector<ValueType> ReduceAlignedPointValues(
      const DMatrix<ValueType>& fine_values,
      const DMatrix<ValueType>& coarse_values,
      MetricReduction reduction) const {
    return coarse_metric_.ReducePointValues(fine_values, coarse_values,
                                            reduction);
  }

 private:
  FineSpaceT fine_space_;
  FiniteElementAbsoluteMetric<CoarseSpaceT> coarse_metric_;
};

}  // namespace mdecpp

#endif  // MDECPP_ANALYZE_FINITE_ELEMENT_METRIC_H_
