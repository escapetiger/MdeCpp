// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/space/space.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_SPACE_SPACE_H_
#define MDECPP_FEM_SPACE_SPACE_H_

#include <type_traits>
#include <utility>

#include "generic/array/marray.h"
#include "generic/core/error.h"

namespace mdecpp {

template <typename ElementT>
class SpectralSpace {
 public:
  using ElementType = ElementT;
  using ValueType = typename ElementT::ValueType;

  SpectralSpace() = default;
  explicit SpectralSpace(const ElementT& element) : element_(element) {}

  const ElementT& GetElement() const { return element_; }
  ElementT& GetElement() { return element_; }

  int GetNDims() const { return element_.GetNDims(); }
  int GetNDofs() const { return element_.GetNDofs(); }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients) const {
    return element_.Eval(points, coefficients);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients,
                          int dim) const {
    return element_.Diff(points, coefficients, dim);
  }

  DMatrix<ValueType> DiffOrder(
      const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& coefficients,
      const DVector<int>& derivative_order) const {
    return element_.Diff(points, coefficients, derivative_order);
  }

  DMatrix<ValueType> Project(const DMatrix<ValueType>& rhs) const {
    return element_.GetApproximator().Project(rhs);
  }

  DMatrix<ValueType> Fit(const DMatrix<ValueType>& rhs) const {
    return element_.GetApproximator().Fit(rhs);
  }

 private:
  ElementT element_;
};

template <typename LhsSpaceT, typename RhsSpaceT>
class SumSpace {
 public:
  using LhsSpaceType = LhsSpaceT;
  using RhsSpaceType = RhsSpaceT;
  using ValueType = typename LhsSpaceT::ValueType;
  static_assert(std::is_same_v<ValueType, typename RhsSpaceT::ValueType>,
                "SumSpace requires both spaces to use the same value type");

  SumSpace() = default;
  SumSpace(const LhsSpaceT& lhs, const RhsSpaceT& rhs)
      : lhs_(lhs), rhs_(rhs) {
    ValidateSpaces();
  }

  SumSpace(const LhsSpaceT& lhs, const RhsSpaceT& rhs,
           const DVector<ValueType>& lhs_weights,
           const DVector<ValueType>& rhs_weights)
      : lhs_(lhs), rhs_(rhs) {
    ValidateSpaces();
    SetLhsWeights(lhs_weights);
    SetRhsWeights(rhs_weights);
  }

  const LhsSpaceT& GetLhs() const { return lhs_; }
  const RhsSpaceT& GetRhs() const { return rhs_; }
  LhsSpaceT& GetLhs() { return lhs_; }
  RhsSpaceT& GetRhs() { return rhs_; }

  int GetNDims() const { return lhs_.GetNDims(); }
  int GetNLhsDofs() const { return lhs_.GetNDofs(); }
  int GetNRhsDofs() const { return rhs_.GetNDofs(); }
  int GetNDofs() const { return GetNLhsDofs() + GetNRhsDofs(); }

  const DVector<ValueType>& GetLhsWeights() const { return lhs_weights_; }
  const DVector<ValueType>& GetRhsWeights() const { return rhs_weights_; }

  void SetLhsWeights(const DVector<ValueType>& weights) {
    MDECPP_VERIFY(weights.GetSize() == 0 || weights.GetSize() == GetNLhsDofs(),
                  "Left SumSpace weight count mismatch");
    lhs_weights_.SetShape(weights.GetShape());
    lhs_weights_ = weights;
  }

  void SetRhsWeights(const DVector<ValueType>& weights) {
    MDECPP_VERIFY(weights.GetSize() == 0 || weights.GetSize() == GetNRhsDofs(),
                  "Right SumSpace weight count mismatch");
    rhs_weights_.SetShape(weights.GetShape());
    rhs_weights_ = weights;
  }

  DVector<ValueType> GetWeights() const {
    DVector<ValueType> result(GetNDofs());
    ValueType* out = result.HostWrite();
    WriteWeights(lhs_weights_, GetNLhsDofs(), out);
    WriteWeights(rhs_weights_, GetNRhsDofs(), out + GetNLhsDofs());
    return result;
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& lhs_coefficients,
                          const DMatrix<ValueType>& rhs_coefficients) const {
    DMatrix<ValueType> lhs_value = EvalLhs(points, lhs_coefficients);
    DMatrix<ValueType> rhs_value = EvalRhs(points, rhs_coefficients);
    ValidateSameShape(lhs_value, rhs_value, "SumSpace value shape mismatch");
    lhs_value += rhs_value;
    return lhs_value;
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients) const {
    auto parts = Split(coefficients);
    return Eval(points, parts.first, parts.second);
  }

  DMatrix<ValueType> EvalLhs(
      const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& lhs_coefficients) const {
    return lhs_.Eval(points, ApplyWeights(lhs_coefficients, lhs_weights_,
                                          GetNLhsDofs()));
  }

  DMatrix<ValueType> EvalRhs(
      const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& rhs_coefficients) const {
    return rhs_.Eval(points, ApplyWeights(rhs_coefficients, rhs_weights_,
                                          GetNRhsDofs()));
  }

  std::pair<DMatrix<ValueType>, DMatrix<ValueType>> Split(
      const DMatrix<ValueType>& coefficients) const {
    MDECPP_VERIFY(coefficients.GetExtent(0) == GetNDofs(),
                  "SumSpace coefficient count mismatch");
    DMatrix<ValueType> lhs(GetNLhsDofs(), coefficients.GetExtent(1));
    DMatrix<ValueType> rhs(GetNRhsDofs(), coefficients.GetExtent(1));
    ExtractRows(coefficients, 0, lhs);
    ExtractRows(coefficients, GetNLhsDofs(), rhs);
    return {lhs, rhs};
  }

  DMatrix<ValueType> Combine(
      const DMatrix<ValueType>& lhs_coefficients,
      const DMatrix<ValueType>& rhs_coefficients) const {
    MDECPP_VERIFY(lhs_coefficients.GetExtent(0) == GetNLhsDofs(),
                  "Left SumSpace coefficient count mismatch");
    MDECPP_VERIFY(rhs_coefficients.GetExtent(0) == GetNRhsDofs(),
                  "Right SumSpace coefficient count mismatch");
    MDECPP_VERIFY(lhs_coefficients.GetExtent(1) ==
                      rhs_coefficients.GetExtent(1),
                  "SumSpace coefficient field count mismatch");
    DMatrix<ValueType> result(GetNDofs(), lhs_coefficients.GetExtent(1));
    CopyRows(lhs_coefficients, 0, result);
    CopyRows(rhs_coefficients, GetNLhsDofs(), result);
    return result;
  }

  DMatrix<ValueType> RemoveRhs(
      const DMatrix<ValueType>& values, const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& rhs_coefficients) const {
    DMatrix<ValueType> result(values.GetShape());
    result = values;
    DMatrix<ValueType> rhs = EvalRhs(points, rhs_coefficients);
    ValidateSameShape(result, rhs, "SumSpace right value shape mismatch");
    result -= rhs;
    return result;
  }

  DMatrix<ValueType> RemoveLhs(
      const DMatrix<ValueType>& values, const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& lhs_coefficients) const {
    DMatrix<ValueType> result(values.GetShape());
    result = values;
    DMatrix<ValueType> lhs = EvalLhs(points, lhs_coefficients);
    ValidateSameShape(result, lhs, "SumSpace left value shape mismatch");
    result -= lhs;
    return result;
  }

 private:
  LhsSpaceT lhs_;
  RhsSpaceT rhs_;
  DVector<ValueType> lhs_weights_;
  DVector<ValueType> rhs_weights_;

  void ValidateSpaces() const {
    MDECPP_VERIFY(lhs_.GetNDims() == rhs_.GetNDims(),
                  "SumSpace dimension mismatch");
  }

  static void WriteWeights(const DVector<ValueType>& weights, int n_dofs,
                           ValueType* out) {
    if (weights.GetSize() == 0) {
      for (int i = 0; i < n_dofs; ++i) out[i] = ValueType(1);
      return;
    }
    const ValueType* data = weights.HostRead();
    for (int i = 0; i < n_dofs; ++i) out[i] = data[i];
  }

  static DMatrix<ValueType> ApplyWeights(
      const DMatrix<ValueType>& coefficients,
      const DVector<ValueType>& weights, int n_dofs) {
    MDECPP_VERIFY(coefficients.GetExtent(0) == n_dofs,
                  "SumSpace coefficient count mismatch");
    if (weights.GetSize() == 0) {
      DMatrix<ValueType> result(coefficients.GetShape());
      result = coefficients;
      return result;
    }
    DMatrix<ValueType> result(coefficients.GetShape());
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* in = coefficients.HostRead();
    const auto& in_map = coefficients.GetMap();
    const ValueType* weight = weights.HostRead();
    for (int i = 0; i < coefficients.GetExtent(0); ++i) {
      for (int f = 0; f < coefficients.GetExtent(1); ++f) {
        out[out_map(i, f)] = weight[i] * in[in_map(i, f)];
      }
    }
    return result;
  }

  static void CopyRows(const DMatrix<ValueType>& src, int dst_offset,
                       DMatrix<ValueType>& dst) {
    MDECPP_VERIFY(dst_offset >= 0 &&
                      dst_offset + src.GetExtent(0) <= dst.GetExtent(0),
                  "SumSpace row copy out of bounds");
    MDECPP_VERIFY(src.GetExtent(1) == dst.GetExtent(1),
                  "SumSpace row copy field count mismatch");
    const ValueType* src_data = src.HostRead();
    const auto& src_map = src.GetMap();
    ValueType* dst_data = dst.HostReadWrite();
    const auto& dst_map = dst.GetMap();
    for (int row = 0; row < src.GetExtent(0); ++row) {
      for (int col = 0; col < src.GetExtent(1); ++col) {
        dst_data[dst_map(dst_offset + row, col)] =
            src_data[src_map(row, col)];
      }
    }
  }

  static void ExtractRows(const DMatrix<ValueType>& src, int src_offset,
                          DMatrix<ValueType>& dst) {
    MDECPP_VERIFY(src_offset >= 0 &&
                      src_offset + dst.GetExtent(0) <= src.GetExtent(0),
                  "SumSpace row extraction out of bounds");
    MDECPP_VERIFY(src.GetExtent(1) == dst.GetExtent(1),
                  "SumSpace row extraction field count mismatch");
    const ValueType* src_data = src.HostRead();
    const auto& src_map = src.GetMap();
    ValueType* dst_data = dst.HostWrite();
    const auto& dst_map = dst.GetMap();
    for (int row = 0; row < dst.GetExtent(0); ++row) {
      for (int col = 0; col < dst.GetExtent(1); ++col) {
        dst_data[dst_map(row, col)] =
            src_data[src_map(src_offset + row, col)];
      }
    }
  }

  static void ValidateSameShape(const DMatrix<ValueType>& lhs,
                                const DMatrix<ValueType>& rhs,
                                const char* message) {
    MDECPP_VERIFY(lhs.GetExtent(0) == rhs.GetExtent(0) &&
                      lhs.GetExtent(1) == rhs.GetExtent(1),
                  message);
  }
};

template <typename ElementT>
class AffineSpace {
 public:
  using ElementType = ElementT;
  using ValueType = typename ElementT::ValueType;

  AffineSpace() = default;
  explicit AffineSpace(const ElementT& element) : element_(element) {}

  const ElementT& GetElement() const { return element_; }
  ElementT& GetElement() { return element_; }

  int GetNDims() const { return element_.GetNDims(); }
  int GetNDofs() const { return element_.GetNDofs(); }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients,
                          const DMatrix<ValueType>& direction) const {
    DMatrix<ValueType> result = element_.Eval(points, coefficients);
    ValidateSameShape(result, direction, "Affine direction shape mismatch");
    result += direction;
    return result;
  }

  DMatrix<ValueType> Direction(const DMatrix<ValueType>& target,
                               const DMatrix<ValueType>& points,
                               const DMatrix<ValueType>& coefficients) const {
    DMatrix<ValueType> result(target.GetShape());
    result = target;
    DMatrix<ValueType> value = element_.Eval(points, coefficients);
    ValidateSameShape(result, value, "Affine target shape mismatch");
    result -= value;
    return result;
  }

 protected:
  ElementT element_;

  static void ValidateSameShape(const DMatrix<ValueType>& lhs,
                                const DMatrix<ValueType>& rhs,
                                const char* message) {
    MDECPP_VERIFY(lhs.GetExtent(0) == rhs.GetExtent(0) &&
                      lhs.GetExtent(1) == rhs.GetExtent(1),
                  message);
  }
};

template <typename ElementT>
class ScaledAffineSpace : public AffineSpace<ElementT> {
 public:
  using Base = AffineSpace<ElementT>;
  using ValueType = typename Base::ValueType;

  ScaledAffineSpace() = default;
  ScaledAffineSpace(const ElementT& element, const DVector<ValueType>& scales)
      : Base(element) {
    SetScales(scales);
  }

  const DVector<ValueType>& GetScales() const { return scales_; }

  void SetScales(const DVector<ValueType>& scales) {
    MDECPP_VERIFY(scales.GetSize() == this->GetNDofs() + 1,
                  "Scaled affine space needs one scale per DOF plus one "
                  "direction scale");
    scales_.SetShape(scales.GetShape());
    scales_ = scales;
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients,
                          const DMatrix<ValueType>& direction) const {
    ValidateScales();
    DMatrix<ValueType> scaled_coefficients = ScaleCoefficients(coefficients);
    DMatrix<ValueType> result =
        this->GetElement().Eval(points, scaled_coefficients);
    DMatrix<ValueType> scaled_direction = ScaleDirection(direction);
    Base::ValidateSameShape(result, scaled_direction,
                            "Scaled affine direction shape mismatch");
    result += scaled_direction;
    return result;
  }

  DMatrix<ValueType> Direction(
      const DMatrix<ValueType>& target, const DMatrix<ValueType>& points,
      const DMatrix<ValueType>& coefficients) const {
    ValidateScales();
    DMatrix<ValueType> scaled_coefficients = ScaleCoefficients(coefficients);
    DMatrix<ValueType> result(target.GetShape());
    result = target;
    DMatrix<ValueType> value =
        this->GetElement().Eval(points, scaled_coefficients);
    Base::ValidateSameShape(result, value, "Scaled affine target shape mismatch");
    result -= value;

    const ValueType scale = scales_.HostRead()[this->GetNDofs()];
    MDECPP_VERIFY(scale != ValueType(0),
                  "Direction scale must be nonzero for inverse direction");
    result /= scale;
    return result;
  }

 private:
  DVector<ValueType> scales_;

  void ValidateScales() const {
    MDECPP_VERIFY(scales_.GetSize() == this->GetNDofs() + 1,
                  "Scaled affine space scales have not been set");
  }

  DMatrix<ValueType> ScaleCoefficients(
      const DMatrix<ValueType>& coefficients) const {
    MDECPP_VERIFY(coefficients.GetExtent(0) == this->GetNDofs(),
                  "Coefficient dimension mismatch");
    DMatrix<ValueType> result(coefficients.GetShape());
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* in = coefficients.HostRead();
    const auto& in_map = coefficients.GetMap();
    const ValueType* scale = scales_.HostRead();
    for (int i = 0; i < coefficients.GetExtent(0); ++i) {
      for (int j = 0; j < coefficients.GetExtent(1); ++j) {
        out[out_map(i, j)] = scale[i] * in[in_map(i, j)];
      }
    }
    return result;
  }

  DMatrix<ValueType> ScaleDirection(
      const DMatrix<ValueType>& direction) const {
    DMatrix<ValueType> result(direction.GetShape());
    result = direction;
    result *= scales_.HostRead()[this->GetNDofs()];
    return result;
  }
};

template <typename MeshT>
class MeshSpace {
 public:
  using MeshType = MeshT;

  MeshSpace() = default;
  explicit MeshSpace(const MeshT& mesh) : mesh_(mesh) {}

  const MeshT& GetMesh() const { return mesh_; }
  MeshT& GetMesh() { return mesh_; }

  int GetNDims() const { return mesh_.GetNDims(); }
  int GetNMeshElements() const { return mesh_.GetNElements(); }

  auto Refine(int n_levels = 1) const {
    MDECPP_VERIFY(n_levels >= 0, "Refinement levels must be nonnegative");
    return MeshSpace<decltype(mesh_.Refine(n_levels))>(mesh_.Refine(n_levels));
  }

 protected:
  MeshT mesh_;
};

template <typename MeshT, typename ElementT>
class FiniteElementSpace : public MeshSpace<MeshT> {
 public:
  using Base = MeshSpace<MeshT>;
  using MeshType = MeshT;
  using ElementType = ElementT;
  using ValueType = typename ElementT::ValueType;

  FiniteElementSpace() = default;
  FiniteElementSpace(const MeshT& mesh, const ElementT& element)
      : Base(mesh), element_(element) {
    ValidateMeshAndElement();
  }

  const ElementT& GetElement() const { return element_; }
  ElementT& GetElement() { return element_; }

  int GetNLocalDofs() const { return element_.GetNDofs(); }
  int GetNGlobalDofs() const {
    return GetNLocalDofs() * this->GetNMeshElements();
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& coefficients) const {
    return Eval(VolumeReferencePoints(), coefficients);
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& coefficients,
                          const DVector<int>& elements) const {
    return Eval(VolumeReferencePoints(), coefficients, elements);
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& reference_points,
                          const DMatrix<ValueType>& coefficients) const {
    return Eval(reference_points, coefficients, AllElements());
  }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& reference_points,
                          const DMatrix<ValueType>& coefficients,
                          const DVector<int>& elements) const {
    return EvalOrDiff(reference_points, coefficients, elements, -1);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& reference_points,
                          const DMatrix<ValueType>& coefficients,
                          int dim) const {
    return Diff(reference_points, coefficients, dim, AllElements());
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& reference_points,
                          const DMatrix<ValueType>& coefficients, int dim,
                          const DVector<int>& elements) const {
    MDECPP_VERIFY(dim >= 0 && dim < this->GetNDims(),
                  "Derivative dimension is out of range");
    return EvalOrDiff(reference_points, coefficients, elements, dim);
  }

  DMatrix<ValueType> DiffOrder(
      const DMatrix<ValueType>& reference_points,
      const DMatrix<ValueType>& coefficients,
      const DVector<int>& derivative_order) const {
    return DiffOrder(reference_points, coefficients, AllElements(),
                     derivative_order);
  }

  DMatrix<ValueType> DiffOrder(
      const DMatrix<ValueType>& reference_points,
      const DMatrix<ValueType>& coefficients, const DVector<int>& elements,
      const DVector<int>& derivative_order) const {
    ValidateReferencePoints(reference_points);
    ValidateCoefficients(coefficients);
    ValidateElements(elements);
    ValidateDerivativeOrder(derivative_order);
    return EvalOrDiffOrder(reference_points, coefficients, elements,
                           derivative_order);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& coefficients,
                          int dim) const {
    return Diff(VolumeReferencePoints(), coefficients, dim);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& coefficients, int dim,
                          const DVector<int>& elements) const {
    return Diff(VolumeReferencePoints(), coefficients, dim, elements);
  }

  DMatrix<ValueType> DiffOrder(
      const DMatrix<ValueType>& coefficients,
      const DVector<int>& derivative_order) const {
    return DiffOrder(VolumeReferencePoints(), coefficients, derivative_order);
  }

  DMatrix<ValueType> DiffOrder(
      const DMatrix<ValueType>& coefficients,
      const DVector<int>& derivative_order,
      const DVector<int>& elements) const {
    return DiffOrder(VolumeReferencePoints(), coefficients, elements,
                     derivative_order);
  }

  DMatrix<ValueType> Collocate() const {
    return Collocate(VolumeReferencePoints());
  }

  DMatrix<ValueType> Collocate(
      const DMatrix<ValueType>& reference_points) const {
    return this->mesh_.Collocate(reference_points);
  }

  DMatrix<ValueType> Collocate(const DMatrix<ValueType>& reference_points,
                               const DVector<int>& elements) const {
    ValidateElements(elements);
    return this->mesh_.Collocate(reference_points, elements);
  }

  template <typename Function>
  DMatrix<ValueType> EvaluateFunction(
      const Function& function) const {
    return EvaluateFunction(function, VolumeReferencePoints());
  }

  template <typename Function>
  DMatrix<ValueType> EvaluateFunction(
      const Function& function, const DVector<int>& elements) const {
    return EvaluateFunction(function, VolumeReferencePoints(), elements);
  }

  template <typename Function>
  DMatrix<ValueType> EvaluateFunction(
      const Function& function,
      const DMatrix<ValueType>& reference_points) const {
    return EvaluateFunction(function, reference_points, AllElements());
  }

  template <typename Function>
  DMatrix<ValueType> EvaluateFunction(
      const Function& function, const DMatrix<ValueType>& reference_points,
      const DVector<int>& elements) const {
    ValidateReferencePoints(reference_points);
    ValidateElements(elements);

    DMatrix<ValueType> physical_points = Collocate(reference_points, elements);
    DVector<ValueType> values =
        InvokeScalarFunction(function, physical_points);
    return ReshapePointValues(values, reference_points.GetExtent(1),
                              elements.GetSize());
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> EvaluateFunctionWithArgs(
      const Function& function, const Args&... args) const {
    return EvaluateFunctionWithArgs(function, VolumeReferencePoints(),
                                    AllElements(), args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> EvaluateFunctionWithArgs(
      const Function& function, const DVector<int>& elements,
      const Args&... args) const {
    return EvaluateFunctionWithArgs(function, VolumeReferencePoints(),
                                    elements, args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> EvaluateFunctionWithArgs(
      const Function& function,
      const DMatrix<ValueType>& reference_points,
      const Args&... args) const {
    return EvaluateFunctionWithArgs(function, reference_points,
                                    AllElements(), args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> EvaluateFunctionWithArgs(
      const Function& function, const DMatrix<ValueType>& reference_points,
      const DVector<int>& elements, const Args&... args) const {
    ValidateReferencePoints(reference_points);
    ValidateElements(elements);

    DMatrix<ValueType> physical_points = Collocate(reference_points, elements);
    DVector<ValueType> values =
        InvokeScalarFunctionWithArgs(function, physical_points, args...);
    return ReshapePointValues(values, reference_points.GetExtent(1),
                              elements.GetSize());
  }

  template <typename Function>
  DMatrix<ValueType> Feval(const Function& function,
                           const DVector<int>& elements) const {
    return EvaluateFunction(function, elements);
  }

  template <typename Function>
  DMatrix<ValueType> Feval(const Function& function) const {
    return EvaluateFunction(function);
  }

  template <typename Function>
  DMatrix<ValueType> Feval(const Function& function,
                           const DMatrix<ValueType>& reference_points) const {
    return EvaluateFunction(function, reference_points);
  }

  template <typename Function>
  DMatrix<ValueType> Feval(const Function& function,
                           const DMatrix<ValueType>& reference_points,
                           const DVector<int>& elements) const {
    return EvaluateFunction(function, reference_points, elements);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FevalWithArgs(const Function& function,
                                   const Args&... args) const {
    return EvaluateFunctionWithArgs(function, args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FevalWithArgs(const Function& function,
                                   const DVector<int>& elements,
                                   const Args&... args) const {
    return EvaluateFunctionWithArgs(function, elements, args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FevalWithArgs(
      const Function& function,
      const DMatrix<ValueType>& reference_points,
      const Args&... args) const {
    return EvaluateFunctionWithArgs(function, reference_points, args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FevalWithArgs(
      const Function& function, const DMatrix<ValueType>& reference_points,
      const DVector<int>& elements, const Args&... args) const {
    return EvaluateFunctionWithArgs(function, reference_points, elements,
                                    args...);
  }

  template <typename Function>
  DMatrix<ValueType> Mean(const Function& function) const {
    return Mean(function, AllElements());
  }

  template <typename Function>
  DMatrix<ValueType> Mean(const Function& function,
                          const DVector<int>& elements) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(resolved_elements);
    const auto& volume = element_.GetVolume();
    MDECPP_VERIFY(volume.GetNPoints() > 0,
                  "Element volume points are not set");
    DMatrix<ValueType> values =
        EvaluateFunction(function, volume.GetNodes(), resolved_elements);
    return IntegrateElementPointValues(values, volume.GetWeights());
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> MeanWithArgs(const Function& function,
                                  const Args&... args) const {
    return MeanWithArgs(function, AllElements(), args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> MeanWithArgs(const Function& function,
                                  const DVector<int>& elements,
                                  const Args&... args) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(resolved_elements);
    const auto& volume = element_.GetVolume();
    MDECPP_VERIFY(volume.GetNPoints() > 0,
                  "Element volume points are not set");
    DMatrix<ValueType> values =
        EvaluateFunctionWithArgs(function, volume.GetNodes(),
                                 resolved_elements, args...);
    return IntegrateElementPointValues(values, volume.GetWeights());
  }

  template <typename Function>
  DMatrix<ValueType> FitFunction(const Function& function) const {
    return FitFunction(function, AllElements());
  }

  template <typename Function>
  DMatrix<ValueType> FitFunction(const Function& function,
                                 const DVector<int>& elements) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(resolved_elements);
    const auto& volume = element_.GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    DMatrix<ValueType> values =
        EvaluateFunction(function, volume.GetNodes(), resolved_elements);
    return FitValues(values, resolved_elements);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FitFunctionWithArgs(const Function& function,
                                         const Args&... args) const {
    return FitFunctionWithArgs(function, AllElements(), args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FitFunctionWithArgs(const Function& function,
                                         const DVector<int>& elements,
                                         const Args&... args) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(resolved_elements);
    const auto& volume = element_.GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    DMatrix<ValueType> values =
        EvaluateFunctionWithArgs(function, volume.GetNodes(),
                                 resolved_elements, args...);
    return FitValues(values, resolved_elements);
  }

  DMatrix<ValueType> FitValues(
      const DMatrix<ValueType>& point_values) const {
    return FitValues(point_values, AllElements());
  }

  DMatrix<ValueType> FitValues(const DMatrix<ValueType>& point_values,
                               const DVector<int>& elements) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(resolved_elements);
    MDECPP_VERIFY(point_values.GetExtent(1) == resolved_elements.GetSize(),
                  "Point-value element count mismatch");
    DMatrix<ValueType> local_coefficients = FitPointValues(point_values);
    return ScatterElementCoefficients(local_coefficients, resolved_elements);
  }

  template <typename Function>
  DMatrix<ValueType> Fit(const Function& function) const {
    return FitFunction(function);
  }

  template <typename Function>
  DMatrix<ValueType> Fit(const Function& function,
                         const DVector<int>& elements) const {
    return FitFunction(function, elements);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FitWithArgs(const Function& function,
                                 const Args&... args) const {
    return FitFunctionWithArgs(function, args...);
  }

  template <typename Function, typename... Args>
  DMatrix<ValueType> FitWithArgs(const Function& function,
                                 const DVector<int>& elements,
                                 const Args&... args) const {
    return FitFunctionWithArgs(function, elements, args...);
  }

  DVector<int> LocalToGlobal(const DVector<int>& elements,
                             const DVector<int>& local_dofs) const {
    const DVector<int> resolved_elements =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    const DVector<int> resolved_local_dofs =
        local_dofs.GetSize() > 0 ? CopyVector(local_dofs) : AllLocalDofs();
    ValidateElements(resolved_elements);
    ValidateLocalDofs(resolved_local_dofs);

    DVector<int> result(resolved_elements.GetSize() *
                        resolved_local_dofs.GetSize());
    int* out = result.HostWrite();
    const int* elem = resolved_elements.HostRead();
    const int* local = resolved_local_dofs.HostRead();
    int offset = 0;
    for (int e = 0; e < resolved_elements.GetSize(); ++e) {
      for (int i = 0; i < resolved_local_dofs.GetSize(); ++i) {
        out[offset++] = elem[e] * GetNLocalDofs() + local[i];
      }
    }
    return result;
  }

  DMatrix<int> GlobalToLocal(const DVector<int>& global_dofs) const {
    DMatrix<int> result(2, global_dofs.GetSize());
    int* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const int* global = global_dofs.HostRead();
    for (int i = 0; i < global_dofs.GetSize(); ++i) {
      MDECPP_VERIFY(global[i] >= 0 && global[i] < GetNGlobalDofs(),
                    "Global DOF index out of bounds");
      out[out_map(0, i)] = global[i] / GetNLocalDofs();
      out[out_map(1, i)] = global[i] % GetNLocalDofs();
    }
    return result;
  }

  auto Refine(int n_levels = 1) const {
    MDECPP_VERIFY(n_levels >= 0, "Refinement levels must be nonnegative");
    return FiniteElementSpace<decltype(this->mesh_.Refine(n_levels)), ElementT>(
        this->mesh_.Refine(n_levels), element_);
  }

 private:
  ElementT element_;

  void ValidateMeshAndElement() const {
    MDECPP_VERIFY(this->GetNDims() == element_.GetNDims(),
                  "Mesh and element dimension mismatch");
  }

  const DMatrix<ValueType>& VolumeReferencePoints() const {
    const auto& volume = element_.GetVolume();
    MDECPP_VERIFY(volume.GetNPoints() > 0,
                  "Element volume points are not set");
    return volume.GetNodes();
  }

  DVector<int> AllElements() const {
    DVector<int> elements(this->GetNMeshElements());
    int* data = elements.HostWrite();
    for (int e = 0; e < elements.GetSize(); ++e) data[e] = e;
    return elements;
  }

  DVector<int> AllLocalDofs() const {
    DVector<int> local_dofs(GetNLocalDofs());
    int* data = local_dofs.HostWrite();
    for (int i = 0; i < local_dofs.GetSize(); ++i) data[i] = i;
    return local_dofs;
  }

  static DVector<int> CopyVector(const DVector<int>& values) {
    DVector<int> result(values.GetSize());
    result = values;
    return result;
  }

  void ValidateReferencePoints(const DMatrix<ValueType>& points) const {
    MDECPP_VERIFY(points.GetExtent(0) == this->GetNDims(),
                  "Reference point dimension mismatch");
  }

  void ValidateCoefficients(const DMatrix<ValueType>& coefficients) const {
    MDECPP_VERIFY(coefficients.GetExtent(0) == GetNGlobalDofs(),
                  "Global coefficient dimension mismatch");
  }

  void ValidateElements(const DVector<int>& elements) const {
    const int* data = elements.HostRead();
    for (int i = 0; i < elements.GetSize(); ++i) {
      MDECPP_VERIFY(data[i] >= 0 && data[i] < this->GetNMeshElements(),
                    "Mesh element index out of bounds");
    }
  }

  void ValidateLocalDofs(const DVector<int>& local_dofs) const {
    const int* data = local_dofs.HostRead();
    for (int i = 0; i < local_dofs.GetSize(); ++i) {
      MDECPP_VERIFY(data[i] >= 0 && data[i] < GetNLocalDofs(),
                    "Local DOF index out of bounds");
    }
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

  DMatrix<ValueType> EvalOrDiff(const DMatrix<ValueType>& reference_points,
                                const DMatrix<ValueType>& coefficients,
                                const DVector<int>& elements,
                                int diff_dim) const {
    ValidateReferencePoints(reference_points);
    ValidateCoefficients(coefficients);
    ValidateElements(elements);

    const int n_fields = coefficients.GetExtent(1);
    const int n_points = reference_points.GetExtent(1);
    DMatrix<ValueType> result(n_fields, n_points * elements.GetSize());
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const int* elem = elements.HostRead();
    for (int k = 0; k < elements.GetSize(); ++k) {
      DMatrix<ValueType> local_coefficients =
          ExtractElementCoefficients(coefficients, elem[k]);
      DMatrix<ValueType> local_values =
          diff_dim < 0 ? element_.Eval(reference_points, local_coefficients)
                       : element_.Diff(reference_points, local_coefficients,
                                       diff_dim);
      const ValueType* local_data = local_values.HostRead();
      const auto& local_map = local_values.GetMap();
      for (int f = 0; f < n_fields; ++f) {
        for (int p = 0; p < n_points; ++p) {
          out[out_map(f, k * n_points + p)] = local_data[local_map(f, p)];
        }
      }
    }
    return result;
  }

  DMatrix<ValueType> EvalOrDiffOrder(
      const DMatrix<ValueType>& reference_points,
      const DMatrix<ValueType>& coefficients,
      const DVector<int>& elements,
      const DVector<int>& derivative_order) const {
    const int n_fields = coefficients.GetExtent(1);
    const int n_points = reference_points.GetExtent(1);
    DMatrix<ValueType> result(n_fields, n_points * elements.GetSize());
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const int* elem = elements.HostRead();
    for (int k = 0; k < elements.GetSize(); ++k) {
      DMatrix<ValueType> local_coefficients =
          ExtractElementCoefficients(coefficients, elem[k]);
      DMatrix<ValueType> local_values =
          element_.Diff(reference_points, local_coefficients,
                        derivative_order);
      const ValueType* local_data = local_values.HostRead();
      const auto& local_map = local_values.GetMap();
      for (int f = 0; f < n_fields; ++f) {
        for (int p = 0; p < n_points; ++p) {
          out[out_map(f, k * n_points + p)] = local_data[local_map(f, p)];
        }
      }
    }
    return result;
  }

  DMatrix<ValueType> ExtractElementCoefficients(
      const DMatrix<ValueType>& coefficients, int element) const {
    DMatrix<ValueType> local(GetNLocalDofs(), coefficients.GetExtent(1));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* in = coefficients.HostRead();
    const auto& in_map = coefficients.GetMap();
    const int offset = element * GetNLocalDofs();
    for (int i = 0; i < GetNLocalDofs(); ++i) {
      for (int f = 0; f < coefficients.GetExtent(1); ++f) {
        out[out_map(i, f)] = in[in_map(offset + i, f)];
      }
    }
    return local;
  }

  template <typename Function>
  DVector<ValueType> InvokeScalarFunction(
      const Function& function,
      const DMatrix<ValueType>& physical_points) const {
    if constexpr (std::is_invocable_v<Function,
                                      const DMatrix<ValueType>&>) {
      DVector<ValueType> values = function(physical_points);
      MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                    "Function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&,
                                             DVector<ValueType>&>) {
      DVector<ValueType> values(physical_points.GetExtent(1));
      function(physical_points, values);
      MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                    "Function value count mismatch");
      return values;
    } else {
      MDECPP_VERIFY(false,
                    "Function must return a DVector from physical points "
                    "or write one through an output argument");
      return DVector<ValueType>();
    }
  }

  template <typename Function, typename... Args>
  DVector<ValueType> InvokeScalarFunctionWithArgs(
      const Function& function,
      const DMatrix<ValueType>& physical_points,
      const Args&... args) const {
    if constexpr (std::is_invocable_v<Function,
                                      const DMatrix<ValueType>&,
                                      DVector<ValueType>&,
                                      const Args&...>) {
      DVector<ValueType> values(physical_points.GetExtent(1));
      function(physical_points, values, args...);
      MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                    "Function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&,
                                             const Args&...,
                                             DVector<ValueType>&>) {
      DVector<ValueType> values(physical_points.GetExtent(1));
      function(physical_points, args..., values);
      MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                    "Function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&,
                                             const Args&...>) {
      DVector<ValueType> values = function(physical_points, args...);
      MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                    "Function value count mismatch");
      return values;
    } else {
      MDECPP_VERIFY(false,
                    "Function must return a DVector from physical points "
                    "plus optional arguments or write one through an output "
                    "argument");
      return DVector<ValueType>();
    }
  }

  DMatrix<ValueType> ReshapePointValues(const DVector<ValueType>& values,
                                        int n_points,
                                        int n_elements) const {
    MDECPP_VERIFY(values.GetSize() == n_points * n_elements,
                  "Function value count mismatch");
    DMatrix<ValueType> result(n_points, n_elements);
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* data = values.HostRead();
    for (int e = 0; e < n_elements; ++e) {
      for (int p = 0; p < n_points; ++p) {
        out[out_map(p, e)] = data[e * n_points + p];
      }
    }
    return result;
  }

  DMatrix<ValueType> FitPointValues(
      const DMatrix<ValueType>& point_values) const {
    const auto& approximator = element_.GetApproximator();
    const auto& volume = element_.GetVolume();
    if constexpr (requires {
                    approximator.Embed(point_values, volume.GetValues(),
                                       volume.GetWeights());
                  }) {
      DMatrix<ValueType> embedded =
          approximator.Embed(point_values, volume.GetValues(),
                             volume.GetWeights());
      return approximator.Project(embedded);
    } else if constexpr (requires { approximator.Embed(point_values); }) {
      DMatrix<ValueType> embedded = approximator.Embed(point_values);
      return approximator.Fit(embedded);
    } else {
      MDECPP_VERIFY(false,
                    "Element approximator does not support function fitting");
      return DMatrix<ValueType>();
    }
  }

  DMatrix<ValueType> IntegrateElementPointValues(
      const DMatrix<ValueType>& point_values,
      const DVector<ValueType>& weights) const {
    MDECPP_VERIFY(point_values.GetExtent(0) == weights.GetSize(),
                  "Mean point value count mismatch");
    DMatrix<ValueType> result(1, point_values.GetExtent(1));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* values = point_values.HostRead();
    const auto& value_map = point_values.GetMap();
    const ValueType* w = weights.HostRead();
    for (int e = 0; e < point_values.GetExtent(1); ++e) {
      ValueType value = ValueType(0);
      for (int p = 0; p < weights.GetSize(); ++p) {
        value += w[p] * values[value_map(p, e)];
      }
      out[out_map(0, e)] = value;
    }
    return result;
  }

  DMatrix<ValueType> ScatterElementCoefficients(
      const DMatrix<ValueType>& local_coefficients,
      const DVector<int>& elements) const {
    MDECPP_VERIFY(local_coefficients.GetExtent(0) == GetNLocalDofs(),
                  "Local coefficient dimension mismatch");
    MDECPP_VERIFY(local_coefficients.GetExtent(1) == elements.GetSize(),
                  "Local coefficient element count mismatch");

    DMatrix<ValueType> result(GetNGlobalDofs(), 1);
    result = ValueType(0);
    ValueType* out = result.HostReadWrite();
    const auto& out_map = result.GetMap();
    const ValueType* local = local_coefficients.HostRead();
    const auto& local_map = local_coefficients.GetMap();
    const int* elem = elements.HostRead();
    for (int k = 0; k < elements.GetSize(); ++k) {
      const int offset = elem[k] * GetNLocalDofs();
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        out[out_map(offset + i, 0)] = local[local_map(i, k)];
      }
    }
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_FEM_SPACE_SPACE_H_
