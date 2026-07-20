// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/assembly/assembly.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_ASSEMBLY_ASSEMBLY_H_
#define MDECPP_FEM_ASSEMBLY_ASSEMBLY_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "fem/space/space.h"
#include "generic/array/marray.h"
#include "generic/array/spmarray.h"
#include "generic/core/error.h"
#include "mesh/boundary_condition.h"
#include "mesh/indexer.h"

namespace mdecpp {

template <typename SpaceT>
class Assembly {
 public:
  using SpaceType = SpaceT;
  using ValueType = typename SpaceT::ValueType;

  Assembly() = default;
  explicit Assembly(const SpaceT& space) : space_(space) {}

  const SpaceT& GetSpace() const { return space_; }
  SpaceT& GetSpace() { return space_; }

 protected:
  SpaceT space_;

  template <typename Function, typename... Args>
  auto BindScalarPointFunction(const Function& function,
                               const Args&... args) const {
    return [&function, &args...](const DMatrix<ValueType>& points) {
      DVector<ValueType> values(points.GetExtent(1));
      if constexpr (std::is_invocable_v<Function,
                                        const DMatrix<ValueType>&,
                                        DVector<ValueType>&,
                                        const Args&...>) {
        function(points, values, args...);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...,
                                               DVector<ValueType>&>) {
        function(points, args..., values);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...>) {
        values = function(points, args...);
      } else {
        MDECPP_VERIFY(false,
                      "Point function must return a DVector or write one "
                      "through an output argument");
      }
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Point function value count mismatch");
      return values;
    };
  }

  template <typename Function, typename... Args>
  auto BindTimedScalarPointFunction(const Function& function,
                                    const Args&... args) const {
    return [&function, &args...](const DMatrix<ValueType>& points,
                                 const DVector<ValueType>& times) {
      DVector<ValueType> values(points.GetExtent(1));
      if constexpr (std::is_invocable_v<Function,
                                        const DMatrix<ValueType>&,
                                        const DVector<ValueType>&,
                                        DVector<ValueType>&,
                                        const Args&...>) {
        function(points, times, values, args...);
      } else if constexpr (
          std::is_invocable_v<Function, const DMatrix<ValueType>&,
                              const DVector<ValueType>&, const Args&...,
                              DVector<ValueType>&>) {
        function(points, times, args..., values);
      } else if constexpr (
          std::is_invocable_v<Function, const DMatrix<ValueType>&,
                              const DVector<ValueType>&, const Args&...>) {
        values = function(points, times, args...);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               DVector<ValueType>&,
                                               const Args&...>) {
        function(points, values, args...);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...,
                                               DVector<ValueType>&>) {
        function(points, args..., values);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...>) {
        values = function(points, args...);
      } else {
        MDECPP_VERIFY(false,
                      "Timed point function must return a DVector or write "
                      "one through an output argument");
      }
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Timed point function value count mismatch");
      return values;
    };
  }

  template <typename Function, typename... Args>
  auto BindMatrixPointFunction(const Function& function,
                               const Args&... args) const {
    return [&function, &args...](const DMatrix<ValueType>& points) {
      DMatrix<ValueType> values;
      if constexpr (std::is_invocable_v<Function,
                                        const DMatrix<ValueType>&,
                                        DMatrix<ValueType>&,
                                        const Args&...>) {
        function(points, values, args...);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...,
                                               DMatrix<ValueType>&>) {
        function(points, args..., values);
      } else if constexpr (std::is_invocable_v<Function,
                                               const DMatrix<ValueType>&,
                                               const Args&...>) {
        values = function(points, args...);
      } else {
        MDECPP_VERIFY(false,
                      "Point batch function must return a DMatrix or write "
                      "one through an output argument");
      }
      return values;
    };
  }
};

enum class FiniteElementPenaltyScope {
  kNone,
  kBoundary,
  kBoundaryWeighted,
  kAll,
  kAllWeighted,
};

enum class FiniteElementPenaltyBias {
  kNone,
  kCentral,
  kRight,
  kLeft,
};

struct FiniteElementPenaltyType {
  FiniteElementPenaltyScope scope = FiniteElementPenaltyScope::kAllWeighted;
  FiniteElementPenaltyBias flux_bias = FiniteElementPenaltyBias::kCentral;
  FiniteElementPenaltyBias gradient_bias = FiniteElementPenaltyBias::kCentral;

  constexpr FiniteElementPenaltyType() = default;
  constexpr FiniteElementPenaltyType(FiniteElementPenaltyScope scope_in,
                                     FiniteElementPenaltyBias flux_bias_in,
                                     FiniteElementPenaltyBias gradient_bias_in)
      : scope(scope_in),
        flux_bias(flux_bias_in),
        gradient_bias(gradient_bias_in) {}

  static constexpr FiniteElementPenaltyType None() {
    return FiniteElementPenaltyType(
        FiniteElementPenaltyScope::kNone, FiniteElementPenaltyBias::kNone,
        FiniteElementPenaltyBias::kNone);
  }

  static constexpr FiniteElementPenaltyType InteriorPenalty() {
    return FiniteElementPenaltyType(
        FiniteElementPenaltyScope::kAllWeighted,
        FiniteElementPenaltyBias::kCentral,
        FiniteElementPenaltyBias::kCentral);
  }
};

template <typename T>
struct FiniteElementPenaltyValues {
  T p11 = T(0);
  T p12 = T(0);
  T p21 = T(0);
};

template <typename MatrixT>
class FiniteElementAdjointBlock {
 public:
  using MatrixType = MatrixT;

  FiniteElementAdjointBlock() = default;
  explicit FiniteElementAdjointBlock(int n_dims) { Resize(n_dims); }

  void Resize(int n_dims) {
    MDECPP_VERIFY(n_dims >= 0, "Adjoint block dimension must be nonnegative");
    n_dims_ = n_dims;
    for (int i = 0; i < 2; ++i) {
      for (int j = 0; j < 2; ++j) {
        data_[i][j].clear();
        data_[i][j].resize(static_cast<size_t>(n_dims));
      }
    }
  }

  int GetNDims() const { return n_dims_; }

  const MatrixT& Component(int row, int col, int dim) const {
    ValidateIndex(row, col, dim);
    return data_[row][col][static_cast<size_t>(dim)];
  }

  MatrixT& Component(int row, int col, int dim) {
    ValidateIndex(row, col, dim);
    return data_[row][col][static_cast<size_t>(dim)];
  }

 private:
  int n_dims_ = 0;
  std::array<std::array<std::vector<MatrixT>, 2>, 2> data_;

  void ValidateIndex(int row, int col, int dim) const {
    MDECPP_VERIFY(row >= 0 && row < 2 && col >= 0 && col < 2,
                  "Adjoint block index out of range");
    MDECPP_VERIFY(dim >= 0 && dim < n_dims_,
                  "Adjoint block dimension out of range");
  }
};

template <typename SpaceT>
class FiniteElementAssembly : public Assembly<SpaceT> {
 public:
  using Base = Assembly<SpaceT>;
  using ValueType = typename SpaceT::ValueType;
  using SparseMatrixType = SpDMatrix<ValueType>;
  using CooMatrixType = SpDMatrix<ValueType, SparseLayoutStride>;

  FiniteElementAssembly() = default;
  explicit FiniteElementAssembly(const SpaceT& space) : Base(space) {}

  int GetNLocalDofs() const { return this->space_.GetNLocalDofs(); }
  int GetNGlobalDofs() const { return this->space_.GetNGlobalDofs(); }
  int GetNMeshElements() const { return this->space_.GetNMeshElements(); }

  SparseMatrixType CreateZeros(int n_cols = -1) const {
    const int cols = n_cols < 0 ? GetNGlobalDofs() : n_cols;
    MDECPP_VERIFY(cols >= 0, "Number of columns must be nonnegative");
    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), cols));
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  DMatrix<ValueType> CalcReferenceMassMatrix() const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    return WeightedGram(volume.GetValues(), volume.GetValues(),
                        volume.GetWeights());
  }

  DMatrix<ValueType> CalcReferenceStiffnessMatrix(int dim) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasPartials(), "Element volume partials are not set");
    MDECPP_VERIFY(dim >= 0 && dim < volume.GetNDims(),
                  "Stiffness derivative dimension is out of range");

    DMatrix<ValueType> partials(volume.GetNDofs(), volume.GetNPoints());
    ValueType* out = partials.HostWrite();
    const auto& out_map = partials.GetMap();
    const ValueType* src = volume.GetPartials().HostRead();
    const auto& src_map = volume.GetPartials().GetMap();
    for (int i = 0; i < volume.GetNDofs(); ++i) {
      for (int p = 0; p < volume.GetNPoints(); ++p) {
        out[out_map(i, p)] = src[src_map(i, dim, p)];
      }
    }
    return WeightedGram(partials, partials, volume.GetWeights());
  }

  DMatrix<ValueType> CalcReferenceAdvectionMatrix(int dim) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    MDECPP_VERIFY(volume.HasPartials(), "Element volume partials are not set");
    MDECPP_VERIFY(dim >= 0 && dim < volume.GetNDims(),
                  "Advection derivative dimension is out of range");

    DMatrix<ValueType> partials(volume.GetNDofs(), volume.GetNPoints());
    ValueType* out = partials.HostWrite();
    const auto& out_map = partials.GetMap();
    const ValueType* src = volume.GetPartials().HostRead();
    const auto& src_map = volume.GetPartials().GetMap();
    for (int i = 0; i < volume.GetNDofs(); ++i) {
      for (int p = 0; p < volume.GetNPoints(); ++p) {
        out[out_map(i, p)] = src[src_map(i, dim, p)];
      }
    }
    return WeightedGram(partials, volume.GetValues(), volume.GetWeights());
  }

  DMatrix<ValueType> CalcReferenceGradientMatrix() const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasPartials(), "Element volume partials are not set");
    DMatrix<ValueType> result(GetNLocalDofs(), GetNLocalDofs());
    result = ValueType(0);
    for (int dim = 0; dim < volume.GetNDims(); ++dim) {
      AddInPlace(result, CalcReferenceStiffnessMatrix(dim), ValueType(1));
    }
    return result;
  }

  DMatrix<ValueType> CalcReferenceFluxMassMatrix(int local_flux) const {
    return CalcReferenceFluxMassMatrix(local_flux, local_flux);
  }

  DMatrix<ValueType> CalcReferenceFluxMassMatrix(int test_flux,
                                                 int trial_flux) const {
    const auto& test = this->space_.GetElement().GetFlux(test_flux);
    const auto& trial = this->space_.GetElement().GetFlux(trial_flux);
    MDECPP_VERIFY(test.HasValues() && trial.HasValues(),
                  "Element flux values are not set");
    return WeightedGram(test.GetValues(), trial.GetValues(),
                        test.GetWeights());
  }

  DMatrix<ValueType> CalcSourceLocalVectors(
      const DMatrix<ValueType>& point_values, int n_elements = -1) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    const int expected_elements =
        n_elements < 0 ? GetNMeshElements() : n_elements;
    MDECPP_VERIFY(point_values.GetExtent(0) == volume.GetNPoints(),
                  "Source point value count mismatch");
    MDECPP_VERIFY(point_values.GetExtent(1) == 1 ||
                      point_values.GetExtent(1) == expected_elements,
                  "Source point value element count mismatch");

    DMatrix<ValueType> local(GetNLocalDofs(), point_values.GetExtent(1));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* values = volume.GetValues().HostRead();
    const auto& value_map = volume.GetValues().GetMap();
    const ValueType* weights = volume.GetWeights().HostRead();
    const ValueType* source = point_values.HostRead();
    const auto& source_map = point_values.GetMap();
    for (int col = 0; col < point_values.GetExtent(1); ++col) {
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        ValueType value = ValueType(0);
        for (int p = 0; p < volume.GetNPoints(); ++p) {
          value += values[value_map(i, p)] * weights[p] *
                   source[source_map(p, col)];
        }
        out[out_map(i, col)] = value;
      }
    }
    return local;
  }

  DTensor<ValueType, 3> CalcMultiplierLocalMatrices(
      const DMatrix<ValueType>& point_values, int n_elements = -1) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasValues(), "Element volume values are not set");
    const int expected_elements =
        n_elements < 0 ? GetNMeshElements() : n_elements;
    MDECPP_VERIFY(point_values.GetExtent(0) == volume.GetNPoints(),
                  "Multiplier point value count mismatch");
    MDECPP_VERIFY(point_values.GetExtent(1) == 1 ||
                      point_values.GetExtent(1) == expected_elements,
                  "Multiplier point value element count mismatch");

    DTensor<ValueType, 3> local(GetNLocalDofs(), GetNLocalDofs(),
                                point_values.GetExtent(1));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* values = volume.GetValues().HostRead();
    const auto& value_map = volume.GetValues().GetMap();
    const ValueType* weights = volume.GetWeights().HostRead();
    const ValueType* coefficient = point_values.HostRead();
    const auto& coefficient_map = point_values.GetMap();
    for (int col = 0; col < point_values.GetExtent(1); ++col) {
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        for (int j = 0; j < GetNLocalDofs(); ++j) {
          ValueType value = ValueType(0);
          for (int p = 0; p < volume.GetNPoints(); ++p) {
            value += values[value_map(i, p)] * weights[p] *
                     coefficient[coefficient_map(p, col)] *
                     values[value_map(j, p)];
          }
          out[out_map(i, j, col)] = value;
        }
      }
    }
    return local;
  }

  DMatrix<ValueType> CalcFluxLocalVectors(
      int local_flux, const DMatrix<ValueType>& point_values,
      int n_elements = -1) const {
    const auto& flux = this->space_.GetElement().GetFlux(local_flux);
    MDECPP_VERIFY(flux.HasValues(), "Element flux values are not set");
    const int expected_elements =
        n_elements < 0 ? GetNMeshElements() : n_elements;
    MDECPP_VERIFY(point_values.GetExtent(0) == flux.GetNPoints(),
                  "Flux point value count mismatch");
    MDECPP_VERIFY(point_values.GetExtent(1) == 1 ||
                      point_values.GetExtent(1) == expected_elements,
                  "Flux point value element count mismatch");

    DMatrix<ValueType> local(GetNLocalDofs(), point_values.GetExtent(1));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* values = flux.GetValues().HostRead();
    const auto& value_map = flux.GetValues().GetMap();
    const ValueType* weights = flux.GetWeights().HostRead();
    const ValueType* source = point_values.HostRead();
    const auto& source_map = point_values.GetMap();
    for (int col = 0; col < point_values.GetExtent(1); ++col) {
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        ValueType value = ValueType(0);
        for (int p = 0; p < flux.GetNPoints(); ++p) {
          value += values[value_map(i, p)] * weights[p] *
                   source[source_map(p, col)];
        }
        out[out_map(i, col)] = value;
      }
    }
    return local;
  }

  DMatrix<ValueType> CalcFluxLocalVectorBatch(
      int local_flux, const DMatrix<ValueType>& point_values) const {
    const auto& flux = this->space_.GetElement().GetFlux(local_flux);
    MDECPP_VERIFY(flux.HasValues(), "Element flux values are not set");
    MDECPP_VERIFY(point_values.GetExtent(0) == flux.GetNPoints(),
                  "Flux batch point value count mismatch");

    DMatrix<ValueType> local(GetNLocalDofs(), point_values.GetExtent(1));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* values = flux.GetValues().HostRead();
    const auto& value_map = flux.GetValues().GetMap();
    const ValueType* weights = flux.GetWeights().HostRead();
    const ValueType* source = point_values.HostRead();
    const auto& source_map = point_values.GetMap();
    for (int batch = 0; batch < point_values.GetExtent(1); ++batch) {
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        ValueType value = ValueType(0);
        for (int p = 0; p < flux.GetNPoints(); ++p) {
          value += values[value_map(i, p)] * weights[p] *
                   source[source_map(p, batch)];
        }
        out[out_map(i, batch)] = value;
      }
    }
    return local;
  }

  DTensor<ValueType, 3> CalcFluxLocalVectorBatch(
      int local_flux, const DTensor<ValueType, 3>& point_values,
      int n_elements) const {
    const auto& flux = this->space_.GetElement().GetFlux(local_flux);
    MDECPP_VERIFY(flux.HasValues(), "Element flux values are not set");
    MDECPP_VERIFY(n_elements >= 0, "Element count must be nonnegative");
    MDECPP_VERIFY(point_values.GetExtent(0) == flux.GetNPoints(),
                  "Flux batch point value count mismatch");
    MDECPP_VERIFY(point_values.GetExtent(1) == n_elements,
                  "Flux batch element count mismatch");

    DTensor<ValueType, 3> local(GetNLocalDofs(), n_elements,
                                point_values.GetExtent(2));
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* values = flux.GetValues().HostRead();
    const auto& value_map = flux.GetValues().GetMap();
    const ValueType* weights = flux.GetWeights().HostRead();
    const ValueType* source = point_values.HostRead();
    const auto& source_map = point_values.GetMap();
    for (int batch = 0; batch < point_values.GetExtent(2); ++batch) {
      for (int e = 0; e < n_elements; ++e) {
        for (int i = 0; i < GetNLocalDofs(); ++i) {
          ValueType value = ValueType(0);
          for (int p = 0; p < flux.GetNPoints(); ++p) {
            value += values[value_map(i, p)] * weights[p] *
                     source[source_map(p, e, batch)];
          }
          out[out_map(i, e, batch)] = value;
        }
      }
    }
    return local;
  }

  SparseMatrixType CreateMassMatrix() const {
    return CreateMatrix(CalcReferenceMassMatrix());
  }

  SparseMatrixType CreateStiffnessMatrix(int dim) const {
    return CreateMatrix(CalcReferenceStiffnessMatrix(dim));
  }

  SparseMatrixType CreateGradientMatrix() const {
    return CreateMatrix(CalcReferenceGradientMatrix());
  }

  SparseMatrixType CreateMultiplierMatrix(
      const DVector<ValueType>& element_coefficients) const {
    DMatrix<ValueType> mass = CalcReferenceMassMatrix();
    return CreateMatrix(ScaleLocalMatrixByElements(mass, element_coefficients));
  }

  SparseMatrixType CreateMultiplierMatrix(
      const DMatrix<ValueType>& point_values) const {
    return CreateMatrix(CalcMultiplierLocalMatrices(point_values));
  }

  SparseMatrixType CreateMultiplierMatrix(
      const DMatrix<ValueType>& point_values,
      const DVector<int>& elements) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    return CreateMatrix(CalcMultiplierLocalMatrices(
                            point_values, resolved_elements.GetSize()),
                        resolved_elements);
  }

  SparseMatrixType CreateSourceVector(
      const DMatrix<ValueType>& point_values) const {
    return CreateVector(CalcSourceLocalVectors(point_values));
  }

  SparseMatrixType CreateSourceVector(
      const DMatrix<ValueType>& point_values,
      const DVector<int>& elements) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    return CreateVector(CalcSourceLocalVectors(point_values,
                                               resolved_elements.GetSize()),
                        resolved_elements);
  }

  SparseMatrixType CreateFluxMassMatrix(int local_flux) const {
    return CreateMatrix(CalcReferenceFluxMassMatrix(local_flux));
  }

  SparseMatrixType CreateFluxMassMatrix(
      int local_flux, const DVector<int>& elements) const {
    return CreateMatrix(CalcReferenceFluxMassMatrix(local_flux), elements);
  }

  SparseMatrixType CreateFluxVector(
      int local_flux, const DMatrix<ValueType>& point_values) const {
    return CreateVector(CalcFluxLocalVectors(local_flux, point_values));
  }

  SparseMatrixType CreateFluxVector(
      int local_flux, const DMatrix<ValueType>& point_values,
      const DVector<int>& elements) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    return CreateVector(CalcFluxLocalVectors(local_flux, point_values,
                                            resolved_elements.GetSize()),
                        resolved_elements);
  }

  SparseMatrixType CreateFluxVectorBatch(
      int local_flux, const DMatrix<ValueType>& point_values) const {
    return CreateVectorBatch(CalcFluxLocalVectorBatch(local_flux,
                                                      point_values));
  }

  SparseMatrixType CreateFluxVectorBatch(
      int local_flux, const DMatrix<ValueType>& point_values,
      const DVector<int>& elements) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    return CreateVectorBatch(CalcFluxLocalVectorBatch(local_flux,
                                                      point_values),
                             resolved_elements);
  }

  SparseMatrixType CreateFluxVectorBatch(
      int local_flux, const DTensor<ValueType, 3>& point_values,
      const DVector<int>& elements) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    return CreateVectorBatch(CalcFluxLocalVectorBatch(
                                 local_flux, point_values,
                                 resolved_elements.GetSize()),
                             resolved_elements);
  }

  SparseMatrixType CreateMatrix(const DMatrix<ValueType>& local_matrix) const {
    return CreateMatrix(local_matrix, DVector<int>(), DVector<int>(),
                        DVector<int>(), DVector<int>());
  }

  SparseMatrixType CreateMatrix(const DMatrix<ValueType>& local_matrix,
                                const DVector<int>& elements) const {
    return CreateMatrix(local_matrix, elements, elements, DVector<int>(),
                        DVector<int>());
  }

  SparseMatrixType CreateMatrix(const DMatrix<ValueType>& local_matrix,
                                const DVector<int>& row_elements,
                                const DVector<int>& col_elements,
                                const DVector<int>& row_dofs,
                                const DVector<int>& col_dofs) const {
    ValidateLocalMatrix(local_matrix);
    ElementPair elements = ResolveElementPair(row_elements, col_elements);
    DVector<int> rows = ResolveLocalDofs(row_dofs);
    DVector<int> cols = ResolveLocalDofs(col_dofs);

    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), GetNGlobalDofs()));
    coo.Reserve(elements.rows.GetSize() * rows.GetSize() * cols.GetSize());

    const ValueType* local = local_matrix.HostRead();
    const auto& local_map = local_matrix.GetMap();
    const int* row_element = elements.rows.HostRead();
    const int* col_element = elements.cols.HostRead();
    const int* row_dof = rows.HostRead();
    const int* col_dof = cols.HostRead();
    for (int e = 0; e < elements.rows.GetSize(); ++e) {
      for (int i = 0; i < rows.GetSize(); ++i) {
        const int row = row_element[e] * GetNLocalDofs() + row_dof[i];
        for (int j = 0; j < cols.GetSize(); ++j) {
          const ValueType value = local[local_map(row_dof[i], col_dof[j])];
          if (value == ValueType(0)) continue;
          const int col = col_element[e] * GetNLocalDofs() + col_dof[j];
          coo.Insert(row, col, value);
        }
      }
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  SparseMatrixType CreateMatrix(
      const DTensor<ValueType, 3>& local_matrices) const {
    return CreateMatrix(local_matrices, DVector<int>(), DVector<int>(),
                        DVector<int>(), DVector<int>());
  }

  SparseMatrixType CreateMatrix(const DTensor<ValueType, 3>& local_matrices,
                                const DVector<int>& elements) const {
    return CreateMatrix(local_matrices, elements, elements, DVector<int>(),
                        DVector<int>());
  }

  SparseMatrixType CreateMatrix(const DTensor<ValueType, 3>& local_matrices,
                                const DVector<int>& row_elements,
                                const DVector<int>& col_elements,
                                const DVector<int>& row_dofs,
                                const DVector<int>& col_dofs) const {
    ValidateLocalMatrices(local_matrices);
    ElementPair elements = ResolveElementPair(row_elements, col_elements);
    MDECPP_VERIFY(local_matrices.GetExtent(2) == elements.rows.GetSize(),
                  "Element-wise local matrix count mismatch");
    DVector<int> rows = ResolveLocalDofs(row_dofs);
    DVector<int> cols = ResolveLocalDofs(col_dofs);

    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), GetNGlobalDofs()));
    coo.Reserve(elements.rows.GetSize() * rows.GetSize() * cols.GetSize());

    const ValueType* local = local_matrices.HostRead();
    const auto& local_map = local_matrices.GetMap();
    const int* row_element = elements.rows.HostRead();
    const int* col_element = elements.cols.HostRead();
    const int* row_dof = rows.HostRead();
    const int* col_dof = cols.HostRead();
    for (int e = 0; e < elements.rows.GetSize(); ++e) {
      for (int i = 0; i < rows.GetSize(); ++i) {
        const int row = row_element[e] * GetNLocalDofs() + row_dof[i];
        for (int j = 0; j < cols.GetSize(); ++j) {
          const ValueType value =
              local[local_map(row_dof[i], col_dof[j], e)];
          if (value == ValueType(0)) continue;
          const int col = col_element[e] * GetNLocalDofs() + col_dof[j];
          coo.Insert(row, col, value);
        }
      }
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  SparseMatrixType CreateVector(const DMatrix<ValueType>& local_vectors) const {
    return CreateVector(local_vectors, DVector<int>(), DVector<int>());
  }

  SparseMatrixType CreateVector(const DMatrix<ValueType>& local_vectors,
                                const DVector<int>& elements,
                                const DVector<int>& local_dofs =
                                    DVector<int>()) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    DVector<int> rows = ResolveLocalDofs(local_dofs);
    ValidateLocalVectorMatrix(local_vectors, resolved_elements.GetSize());

    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), 1));
    coo.Reserve(resolved_elements.GetSize() * rows.GetSize());

    const ValueType* local = local_vectors.HostRead();
    const auto& local_map = local_vectors.GetMap();
    const int* element = resolved_elements.HostRead();
    const int* row_dof = rows.HostRead();
    const bool repeat = local_vectors.GetExtent(1) == 1;
    for (int e = 0; e < resolved_elements.GetSize(); ++e) {
      const int source_col = repeat ? 0 : e;
      for (int i = 0; i < rows.GetSize(); ++i) {
        const ValueType value = local[local_map(row_dof[i], source_col)];
        if (value == ValueType(0)) continue;
        const int row = element[e] * GetNLocalDofs() + row_dof[i];
        coo.Insert(row, 0, value);
      }
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  SparseMatrixType CreateVectorBatch(
      const DMatrix<ValueType>& local_vectors) const {
    return CreateVectorBatch(local_vectors, DVector<int>(), DVector<int>());
  }

  SparseMatrixType CreateVectorBatch(const DMatrix<ValueType>& local_vectors,
                                     const DVector<int>& elements,
                                     const DVector<int>& local_dofs =
                                         DVector<int>()) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    DVector<int> rows = ResolveLocalDofs(local_dofs);
    ValidateLocalVectorBatchMatrix(local_vectors);
    const int n_batches = local_vectors.GetExtent(1);

    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), n_batches));
    coo.Reserve(resolved_elements.GetSize() * rows.GetSize() * n_batches);

    const ValueType* local = local_vectors.HostRead();
    const auto& local_map = local_vectors.GetMap();
    const int* element = resolved_elements.HostRead();
    const int* row_dof = rows.HostRead();
    for (int e = 0; e < resolved_elements.GetSize(); ++e) {
      for (int i = 0; i < rows.GetSize(); ++i) {
        const int row = element[e] * GetNLocalDofs() + row_dof[i];
        for (int batch = 0; batch < n_batches; ++batch) {
          const ValueType value = local[local_map(row_dof[i], batch)];
          if (value == ValueType(0)) continue;
          coo.Insert(row, batch, value);
        }
      }
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  SparseMatrixType CreateVectorBatch(
      const DTensor<ValueType, 3>& local_vectors) const {
    return CreateVectorBatch(local_vectors, DVector<int>(), DVector<int>());
  }

  SparseMatrixType CreateVectorBatch(const DTensor<ValueType, 3>& local_vectors,
                                     const DVector<int>& elements,
                                     const DVector<int>& local_dofs =
                                         DVector<int>()) const {
    DVector<int> resolved_elements = ResolveElements(elements);
    DVector<int> rows = ResolveLocalDofs(local_dofs);
    ValidateLocalVectorBatchTensor(local_vectors, resolved_elements.GetSize());
    const int n_batches = local_vectors.GetExtent(2);

    CooMatrixType coo(DShape<2>(GetNGlobalDofs(), n_batches));
    coo.Reserve(resolved_elements.GetSize() * rows.GetSize() * n_batches);

    const ValueType* local = local_vectors.HostRead();
    const auto& local_map = local_vectors.GetMap();
    const int* element = resolved_elements.HostRead();
    const int* row_dof = rows.HostRead();
    for (int e = 0; e < resolved_elements.GetSize(); ++e) {
      for (int i = 0; i < rows.GetSize(); ++i) {
        const int row = element[e] * GetNLocalDofs() + row_dof[i];
        for (int batch = 0; batch < n_batches; ++batch) {
          const ValueType value = local[local_map(row_dof[i], e, batch)];
          if (value == ValueType(0)) continue;
          coo.Insert(row, batch, value);
        }
      }
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

 private:
  struct ElementPair {
    DVector<int> rows;
    DVector<int> cols;
  };

  DVector<int> AllElements() const {
    DVector<int> elements(GetNMeshElements());
    int* data = elements.HostWrite();
    for (int e = 0; e < elements.GetSize(); ++e) data[e] = e;
    return elements;
  }

  DVector<int> AllLocalDofs() const {
    DVector<int> dofs(GetNLocalDofs());
    int* data = dofs.HostWrite();
    for (int i = 0; i < dofs.GetSize(); ++i) data[i] = i;
    return dofs;
  }

  static DVector<int> CopyVector(const DVector<int>& values) {
    DVector<int> result(values.GetSize());
    result = values;
    return result;
  }

  DVector<int> ResolveElements(const DVector<int>& elements) const {
    DVector<int> result =
        elements.GetSize() > 0 ? CopyVector(elements) : AllElements();
    ValidateElements(result);
    return result;
  }

  ElementPair ResolveElementPair(const DVector<int>& row_elements,
                                 const DVector<int>& col_elements) const {
    ElementPair result;
    if (row_elements.GetSize() == 0 && col_elements.GetSize() == 0) {
      result.rows = AllElements();
      result.cols = CopyVector(result.rows);
    } else if (row_elements.GetSize() == 0) {
      result.cols = CopyVector(col_elements);
      result.rows = CopyVector(result.cols);
    } else if (col_elements.GetSize() == 0) {
      result.rows = CopyVector(row_elements);
      result.cols = CopyVector(result.rows);
    } else {
      MDECPP_VERIFY(row_elements.GetSize() == col_elements.GetSize(),
                    "Row and column element counts must match");
      result.rows = CopyVector(row_elements);
      result.cols = CopyVector(col_elements);
    }

    ValidateElements(result.rows);
    ValidateElements(result.cols);
    return result;
  }

  DVector<int> ResolveLocalDofs(const DVector<int>& dofs) const {
    DVector<int> result = dofs.GetSize() > 0 ? CopyVector(dofs) : AllLocalDofs();
    ValidateLocalDofs(result);
    return result;
  }

  void ValidateElements(const DVector<int>& elements) const {
    const int* data = elements.HostRead();
    for (int i = 0; i < elements.GetSize(); ++i) {
      MDECPP_VERIFY(data[i] >= 0 && data[i] < GetNMeshElements(),
                    "Mesh element index out of bounds");
    }
  }

  void ValidateLocalDofs(const DVector<int>& dofs) const {
    const int* data = dofs.HostRead();
    for (int i = 0; i < dofs.GetSize(); ++i) {
      MDECPP_VERIFY(data[i] >= 0 && data[i] < GetNLocalDofs(),
                    "Local DOF index out of bounds");
    }
  }

  void ValidateLocalMatrix(const DMatrix<ValueType>& local_matrix) const {
    MDECPP_VERIFY(local_matrix.GetExtent(0) == GetNLocalDofs() &&
                      local_matrix.GetExtent(1) == GetNLocalDofs(),
                  "Local matrix shape mismatch");
  }

  void ValidateLocalMatrices(
      const DTensor<ValueType, 3>& local_matrices) const {
    MDECPP_VERIFY(local_matrices.GetExtent(0) == GetNLocalDofs() &&
                      local_matrices.GetExtent(1) == GetNLocalDofs(),
                  "Element-wise local matrix shape mismatch");
  }

  void ValidateLocalVectorMatrix(const DMatrix<ValueType>& local_vectors,
                                 int n_elements) const {
    MDECPP_VERIFY(local_vectors.GetExtent(0) == GetNLocalDofs(),
                  "Local vector shape mismatch");
    MDECPP_VERIFY(local_vectors.GetExtent(1) == 1 ||
                      local_vectors.GetExtent(1) == n_elements,
                  "Local vector count mismatch");
  }

  void ValidateLocalVectorBatchMatrix(
      const DMatrix<ValueType>& local_vectors) const {
    MDECPP_VERIFY(local_vectors.GetExtent(0) == GetNLocalDofs(),
                  "Local vector batch shape mismatch");
  }

  void ValidateLocalVectorBatchTensor(
      const DTensor<ValueType, 3>& local_vectors, int n_elements) const {
    MDECPP_VERIFY(local_vectors.GetExtent(0) == GetNLocalDofs(),
                  "Element-wise vector batch shape mismatch");
    MDECPP_VERIFY(local_vectors.GetExtent(1) == n_elements,
                  "Element-wise vector batch element count mismatch");
  }

  static DMatrix<ValueType> WeightedGram(const DMatrix<ValueType>& left,
                                         const DMatrix<ValueType>& right,
                                         const DVector<ValueType>& weights) {
    MDECPP_VERIFY(left.GetExtent(1) == weights.GetSize() &&
                      right.GetExtent(1) == weights.GetSize(),
                  "Weighted gram point count mismatch");
    MDECPP_VERIFY(left.GetExtent(1) == right.GetExtent(1),
                  "Weighted gram basis point count mismatch");
    DMatrix<ValueType> result(left.GetExtent(0), right.GetExtent(0));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* l = left.HostRead();
    const auto& l_map = left.GetMap();
    const ValueType* r = right.HostRead();
    const auto& r_map = right.GetMap();
    const ValueType* w = weights.HostRead();
    for (int i = 0; i < left.GetExtent(0); ++i) {
      for (int j = 0; j < right.GetExtent(0); ++j) {
        ValueType value = ValueType(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += l[l_map(i, p)] * w[p] * r[r_map(j, p)];
        }
        out[out_map(i, j)] = value;
      }
    }
    return result;
  }

  static void AddInPlace(DMatrix<ValueType>& target,
                         const DMatrix<ValueType>& values, ValueType scale) {
    MDECPP_VERIFY(target.GetExtent(0) == values.GetExtent(0) &&
                      target.GetExtent(1) == values.GetExtent(1),
                  "Matrix shape mismatch");
    ValueType* out = target.HostReadWrite();
    const ValueType* src = values.HostRead();
    for (int i = 0; i < target.GetSize(); ++i) out[i] += scale * src[i];
  }

  DTensor<ValueType, 3> ScaleLocalMatrixByElements(
      const DMatrix<ValueType>& local_matrix,
      const DVector<ValueType>& element_coefficients) const {
    MDECPP_VERIFY(element_coefficients.GetSize() == 1 ||
                      element_coefficients.GetSize() == GetNMeshElements(),
                  "Element coefficient count mismatch");
    DTensor<ValueType, 3> local(GetNLocalDofs(), GetNLocalDofs(),
                                GetNMeshElements());
    ValueType* out = local.HostWrite();
    const auto& out_map = local.GetMap();
    const ValueType* base = local_matrix.HostRead();
    const auto& base_map = local_matrix.GetMap();
    const ValueType* coeff = element_coefficients.HostRead();
    const bool repeat = element_coefficients.GetSize() == 1;
    for (int e = 0; e < GetNMeshElements(); ++e) {
      const ValueType scale = repeat ? coeff[0] : coeff[e];
      for (int i = 0; i < GetNLocalDofs(); ++i) {
        for (int j = 0; j < GetNLocalDofs(); ++j) {
          out[out_map(i, j, e)] = scale * base[base_map(i, j)];
        }
      }
    }
    return local;
  }
};

template <typename SpaceT>
class FiniteElementSourceAssembly : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;

  FiniteElementSourceAssembly() = default;
  explicit FiniteElementSourceAssembly(const SpaceT& space) : Base(space) {}

  SparseMatrixType AssembleVector(const DMatrix<ValueType>& point_values) const {
    return this->CreateSourceVector(point_values);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const Function& function) const {
    const auto& nodes = this->space_.GetElement().GetVolume().GetNodes();
    return this->CreateSourceVector(this->space_.EvaluateFunction(function,
                                                                  nodes));
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleVector(bound);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const Function& function,
                                  const DVector<int>& elements) const {
    const auto& nodes = this->space_.GetElement().GetVolume().GetNodes();
    DMatrix<ValueType> values =
        elements.GetSize() == 0
            ? this->space_.EvaluateFunction(function, nodes)
            : this->space_.EvaluateFunction(function, nodes, elements);
    return this->CreateSourceVector(values, elements);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const Function& function,
                                          const DVector<int>& elements,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleVector(bound, elements);
  }
};

template <typename SpaceT>
class FiniteElementMultiplierAssembly : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;

  FiniteElementMultiplierAssembly() = default;
  explicit FiniteElementMultiplierAssembly(const SpaceT& space) : Base(space) {}

  SparseMatrixType AssembleMatrix(ValueType coefficient) const {
    DVector<ValueType> coefficients(1);
    coefficients.HostWrite()[0] = coefficient;
    return this->CreateMultiplierMatrix(coefficients);
  }

  SparseMatrixType AssembleMatrix(
      const DVector<ValueType>& element_coefficients) const {
    return this->CreateMultiplierMatrix(element_coefficients);
  }

  SparseMatrixType AssembleMatrix(
      const DMatrix<ValueType>& point_values) const {
    return this->CreateMultiplierMatrix(point_values);
  }

  SparseMatrixType AssembleMatrix(const DMatrix<ValueType>& point_values,
                                  const DVector<int>& elements) const {
    return this->CreateMultiplierMatrix(point_values, elements);
  }

  template <typename Function>
  SparseMatrixType AssembleMatrix(const Function& function) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    DMatrix<ValueType> values =
        this->space_.EvaluateFunction(function, volume.GetNodes());
    return this->CreateMultiplierMatrix(values);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleMatrixWithArgs(const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleMatrix(bound);
  }

  template <typename Function>
  SparseMatrixType AssembleMatrix(const Function& function,
                                  const DVector<int>& elements) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    DMatrix<ValueType> values =
        elements.GetSize() > 0
            ? this->space_.EvaluateFunction(function, volume.GetNodes(),
                                            elements)
            : this->space_.EvaluateFunction(function, volume.GetNodes());
    return this->CreateMultiplierMatrix(values, elements);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleMatrixWithArgs(const Function& function,
                                          const DVector<int>& elements,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleMatrix(bound, elements);
  }
};

template <typename SpaceT>
class FiniteElementAdjointAssembly : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;
  using CooMatrixType = typename Base::CooMatrixType;
  using MatrixBlockType = FiniteElementAdjointBlock<SparseMatrixType>;
  using VectorBlockType = FiniteElementAdjointBlock<SparseMatrixType>;

  FiniteElementAdjointAssembly() = default;
  explicit FiniteElementAdjointAssembly(
      const SpaceT& space,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kDirichlet,
      FiniteElementPenaltyType penalty =
          FiniteElementPenaltyType::InteriorPenalty())
      : Base(space), bc_(bc), penalty_(penalty) {}

  MeshBoundaryCondition GetBoundaryCondition() const { return bc_; }
  void SetBoundaryCondition(MeshBoundaryCondition bc) { bc_ = bc; }

  FiniteElementPenaltyType GetPenaltyType() const { return penalty_; }
  void SetPenaltyType(FiniteElementPenaltyType penalty) {
    penalty_ = penalty;
  }

  MatrixBlockType AssembleMatrix(const DMatrix<ValueType>& field) const {
    ValidateField(field);
    CooBlock coo = CreateCooBlock(this->GetNGlobalDofs());
    AddConstantVolumeMatrix(field, coo);
    AddConstantFluxMatrix(field, coo);
    return FinalizeCooBlock(coo);
  }

  MatrixBlockType AssembleMatrix(
      const DTensor<ValueType, 3>& field) const {
    ValidateField(field);
    CooBlock coo = CreateCooBlock(this->GetNGlobalDofs());
    AddConstantVolumeMatrix(field, coo);
    AddConstantFluxMatrix(field, coo);
    return FinalizeCooBlock(coo);
  }

  template <typename FieldFunction>
  MatrixBlockType AssembleMatrix(const FieldFunction& field_function) const {
    CooBlock coo = CreateCooBlock(this->GetNGlobalDofs());
    AddPointwiseVolumeMatrix(field_function, coo);
    AddPointwiseFluxMatrix(field_function, coo);
    return FinalizeCooBlock(coo);
  }

  template <typename FieldFunction, typename... Args>
  MatrixBlockType AssembleMatrixWithArgs(
      const FieldFunction& field_function, const Args&... args) const {
    auto field = this->BindScalarPointFunction(field_function, args...);
    return AssembleMatrix(field);
  }

  template <typename Function>
  VectorBlockType AssembleVector(const DMatrix<ValueType>& field,
                                 const Function& function) const {
    ValidateField(field);
    CooBlock coo = CreateCooBlock(1);
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return FinalizeCooBlock(coo);
    }
    AddConstantBoundaryFluxVector(field, function, coo);
    return FinalizeCooBlock(coo);
  }

  template <typename Function, typename... Args>
  VectorBlockType AssembleVectorWithArgs(const DMatrix<ValueType>& field,
                                         const Function& function,
                                         const Args&... args) const {
    auto boundary = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, boundary);
  }

  template <typename Function>
  VectorBlockType AssembleVector(const DTensor<ValueType, 3>& field,
                                 const Function& function) const {
    ValidateField(field);
    CooBlock coo = CreateCooBlock(1);
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return FinalizeCooBlock(coo);
    }
    AddConstantBoundaryFluxVector(field, function, coo);
    return FinalizeCooBlock(coo);
  }

  template <typename Function, typename... Args>
  VectorBlockType AssembleVectorWithArgs(const DTensor<ValueType, 3>& field,
                                         const Function& function,
                                         const Args&... args) const {
    auto boundary = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, boundary);
  }

  template <typename FieldFunction, typename BoundaryFunction>
  VectorBlockType AssembleVector(const FieldFunction& field_function,
                                 const BoundaryFunction& boundary_function)
      const {
    CooBlock coo = CreateCooBlock(1);
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return FinalizeCooBlock(coo);
    }
    AddPointwiseBoundaryFluxVector(field_function, boundary_function, coo);
    return FinalizeCooBlock(coo);
  }

  template <typename FieldFunction, typename BoundaryFunction,
            typename... Args>
  VectorBlockType AssembleVectorWithArgs(
      const FieldFunction& field_function,
      const BoundaryFunction& boundary_function, const Args&... args) const {
    auto field = this->BindScalarPointFunction(field_function, args...);
    auto boundary = this->BindScalarPointFunction(boundary_function, args...);
    return AssembleVector(field, boundary);
  }

 protected:
  MeshBoundaryCondition bc_ = MeshBoundaryCondition::kDirichlet;
  FiniteElementPenaltyType penalty_ =
      FiniteElementPenaltyType::InteriorPenalty();

 private:
  using CooBlock = std::array<std::array<std::vector<CooMatrixType>, 2>, 2>;

  CooBlock CreateCooBlock(int n_cols) const {
    CooBlock block;
    const DShape<2> shape(this->GetNGlobalDofs(), n_cols);
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
        block[row][col].clear();
        block[row][col].reserve(static_cast<size_t>(this->space_.GetNDims()));
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          block[row][col].emplace_back(shape);
        }
      }
    }
    return block;
  }

  MatrixBlockType FinalizeCooBlock(CooBlock& coo) const {
    MatrixBlockType block(this->space_.GetNDims());
    for (int row = 0; row < 2; ++row) {
      for (int col = 0; col < 2; ++col) {
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          coo[row][col][static_cast<size_t>(dim)].Finalize();
          block.Component(row, col, dim) =
              coo[row][col][static_cast<size_t>(dim)]
                  .template ToLayout<DefaultSparseLayout>();
        }
      }
    }
    return block;
  }

  template <typename FieldT>
  void AddConstantVolumeMatrix(const FieldT& field, CooBlock& coo) const {
    const int nd = this->space_.GetNDims();
    const int ne = this->GetNMeshElements();
    DTensor<ValueType, 3> inv_jac =
        this->space_.GetMesh().ComputeElementInverseJacobians();
    const ValueType* inv = inv_jac.HostRead();
    const auto& inv_map = inv_jac.GetMap();

    for (int beta = 0; beta < nd; ++beta) {
      DMatrix<ValueType> reference = this->CalcReferenceAdvectionMatrix(beta);
      for (int e = 0; e < ne; ++e) {
        for (int dim = 0; dim < nd; ++dim) {
          const ValueType g12_scale = -inv[inv_map(beta, dim, e)];
          InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)],
                                  reference, e, e, g12_scale);

          ValueType g21_scale = ValueType(0);
          for (int alpha = 0; alpha < nd; ++alpha) {
            g21_scale += inv[inv_map(beta, alpha, e)] *
                         FieldValue(field, dim, alpha, e);
          }
          InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)],
                                  reference, e, e, -g21_scale);
        }
      }
    }
  }

  template <typename FieldT>
  void AddConstantFluxMatrix(const FieldT& field, CooBlock& coo) const {
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      DMatrix<ValueType> normals = FaceNormals(local_flux);
      DVector<ValueType> scaling = FaceScaling(local_flux);
      DVector<ValueType> direction = FaceDirection();
      for (int e = 0; e < this->GetNMeshElements(); ++e) {
        const int interior_neighbor = this->space_.GetMesh()
                                          .FindNeighborElement(
                                              e, local_flux,
                                              MeshBoundaryCondition::kEmpty);
        if (interior_neighbor >= 0) {
          const int neighbor_flux = this->space_.GetMesh()
                                        .FindNeighborLocalFace(
                                            e, local_flux,
                                            MeshBoundaryCondition::kEmpty);
          AddInternalFluxMatrix(field, coo, local_flux, e, interior_neighbor,
                                neighbor_flux, normals, scaling, direction);
          continue;
        }

        if (bc_ == MeshBoundaryCondition::kPeriodic) {
          const int periodic_neighbor =
              this->space_.GetMesh().FindNeighborElement(
                  e, local_flux, MeshBoundaryCondition::kPeriodic);
          const int periodic_flux =
              this->space_.GetMesh().FindNeighborLocalFace(
                  e, local_flux, MeshBoundaryCondition::kPeriodic);
          if (periodic_neighbor >= 0 && periodic_flux >= 0) {
            AddInternalFluxMatrix(field, coo, local_flux, e,
                                  periodic_neighbor, periodic_flux, normals,
                                  scaling, direction);
          }
          continue;
        }

        if (bc_ == MeshBoundaryCondition::kDirichlet) {
          AddBoundaryFluxMatrix(field, coo, local_flux, e, normals, scaling,
                                direction);
        }
      }
    }
  }

  template <typename FieldFunction>
  void AddPointwiseVolumeMatrix(const FieldFunction& field_function,
                                CooBlock& coo) const {
    const int nd = this->space_.GetNDims();
    const int ne = this->GetNMeshElements();
    const auto& volume = this->space_.GetElement().GetVolume();
    DMatrix<ValueType> point_values =
        this->space_.EvaluateFunction(field_function, volume.GetNodes());
    ValidatePointScalarValues(point_values, volume.GetNPoints(), ne,
                              "Pointwise adjoint volume field shape mismatch");

    DTensor<ValueType, 3> inv_jac =
        this->space_.GetMesh().ComputeElementInverseJacobians();
    const ValueType* inv = inv_jac.HostRead();
    const auto& inv_map = inv_jac.GetMap();

    for (int beta = 0; beta < nd; ++beta) {
      DMatrix<ValueType> partials = VolumePartials(beta);
      for (int e = 0; e < ne; ++e) {
        DMatrix<ValueType> local = WeightedPointGram(
            partials, volume.GetValues(), volume.GetWeights(), point_values,
            PointValueColumn(point_values, e));
        for (int dim = 0; dim < nd; ++dim) {
          const ValueType scale = -inv[inv_map(beta, dim, e)];
          InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)],
                                  local, e, e, scale);
          InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)],
                                  local, e, e, scale);
        }
      }
    }
  }

  template <typename FieldFunction>
  void AddPointwiseFluxMatrix(const FieldFunction& field_function,
                              CooBlock& coo) const {
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      const auto& flux = this->space_.GetElement().GetFlux(local_flux);
      DMatrix<ValueType> point_values =
          this->space_.EvaluateFunction(field_function, flux.GetNodes());
      ValidatePointScalarValues(point_values, flux.GetNPoints(),
                                this->GetNMeshElements(),
                                "Pointwise adjoint flux field shape mismatch");

      DMatrix<ValueType> normals = FaceNormals(local_flux);
      DVector<ValueType> scaling = FaceScaling(local_flux);
      DVector<ValueType> direction = FaceDirection();
      for (int e = 0; e < this->GetNMeshElements(); ++e) {
        const int interior_neighbor = this->space_.GetMesh()
                                          .FindNeighborElement(
                                              e, local_flux,
                                              MeshBoundaryCondition::kEmpty);
        if (interior_neighbor >= 0) {
          const int neighbor_flux = this->space_.GetMesh()
                                        .FindNeighborLocalFace(
                                            e, local_flux,
                                            MeshBoundaryCondition::kEmpty);
          AddPointwiseInternalFluxMatrix(coo, local_flux, e,
                                         interior_neighbor, neighbor_flux,
                                         point_values, normals, scaling,
                                         direction);
          continue;
        }

        if (bc_ == MeshBoundaryCondition::kPeriodic) {
          const int periodic_neighbor =
              this->space_.GetMesh().FindNeighborElement(
                  e, local_flux, MeshBoundaryCondition::kPeriodic);
          const int periodic_flux =
              this->space_.GetMesh().FindNeighborLocalFace(
                  e, local_flux, MeshBoundaryCondition::kPeriodic);
          if (periodic_neighbor >= 0 && periodic_flux >= 0) {
            AddPointwiseInternalFluxMatrix(coo, local_flux, e,
                                           periodic_neighbor, periodic_flux,
                                           point_values, normals, scaling,
                                           direction);
          }
          continue;
        }

        if (bc_ == MeshBoundaryCondition::kDirichlet) {
          AddPointwiseBoundaryFluxMatrix(coo, local_flux, e, point_values,
                                         normals, scaling, direction);
        }
      }
    }
  }

  template <typename FieldT>
  void AddInternalFluxMatrix(const FieldT& field, CooBlock& coo,
                             int local_flux, int element, int neighbor,
                             int neighbor_flux,
                             const DMatrix<ValueType>& normals,
                             const DVector<ValueType>& scaling,
                             const DVector<ValueType>& direction) const {
    if (neighbor < 0 || neighbor_flux < 0) return;
    const ValueType ratio = scaling.HostRead()[element];
    const ValueType side =
        Sign(DirectionDotNormal(direction, normals, element));
    const FiniteElementPenaltyValues<ValueType> penalty =
        ComputeInternalFluxPenalty(side, ratio);
    DMatrix<ValueType> same =
        this->CalcReferenceFluxMassMatrix(local_flux, local_flux);
    DMatrix<ValueType> other =
        this->CalcReferenceFluxMassMatrix(local_flux, neighbor_flux);

    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      const ValueType fc1 = ratio * NormalValue(normals, dim, element);
      const ValueType fc2 =
          ratio * FieldNormalValue(field, normals, dim, element);

      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], same,
                              element, element,
                              fc1 / ValueType(2) - fc1 * penalty.p12);
      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], other,
                              element, neighbor,
                              fc1 / ValueType(2) + fc1 * penalty.p12);

      InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)], same,
                              element, element,
                              fc2 / ValueType(2) - fc2 * penalty.p21);
      InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)], other,
                              element, neighbor,
                              fc2 / ValueType(2) + fc2 * penalty.p21);

      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], same,
                              element, element, -fc1 * penalty.p11);
      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], other,
                              element, neighbor, fc1 * penalty.p11);
    }
  }

  template <typename FieldT>
  void AddBoundaryFluxMatrix(const FieldT& field, CooBlock& coo,
                             int local_flux, int element,
                             const DMatrix<ValueType>& normals,
                             const DVector<ValueType>& scaling,
                             const DVector<ValueType>& direction) const {
    const ValueType ratio = scaling.HostRead()[element];
    const ValueType side =
        Sign(DirectionDotNormal(direction, normals, element));
    const FiniteElementPenaltyValues<ValueType> penalty =
        ComputeDirichletBoundaryFluxPenalty(side, ratio);
    DMatrix<ValueType> same =
        this->CalcReferenceFluxMassMatrix(local_flux, local_flux);

    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      const ValueType fc1 = ratio * NormalValue(normals, dim, element);
      const ValueType fc2 =
          ratio * FieldNormalValue(field, normals, dim, element);
      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], same,
                              element, element, fc1);
      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], same,
                              element, element, -fc2 * penalty.p11);
    }
  }

  void AddPointwiseInternalFluxMatrix(
      CooBlock& coo, int local_flux, int element, int neighbor,
      int neighbor_flux, const DMatrix<ValueType>& point_values,
      const DMatrix<ValueType>& normals, const DVector<ValueType>& scaling,
      const DVector<ValueType>& direction) const {
    if (neighbor < 0 || neighbor_flux < 0) return;
    const ValueType ratio = scaling.HostRead()[element];
    const ValueType side =
        Sign(DirectionDotNormal(direction, normals, element));
    const FiniteElementPenaltyValues<ValueType> penalty =
        ComputeInternalFluxPenalty(side, ratio);
    DMatrix<ValueType> same = FluxPointMatrix(local_flux, local_flux,
                                              point_values, element);
    DMatrix<ValueType> other = FluxPointMatrix(local_flux, neighbor_flux,
                                               point_values, element);

    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      const ValueType fc = ratio * NormalValue(normals, dim, element);

      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], same,
                              element, element,
                              fc / ValueType(2) - fc * penalty.p12);
      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], other,
                              element, neighbor,
                              fc / ValueType(2) + fc * penalty.p12);

      InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)], same,
                              element, element,
                              fc / ValueType(2) - fc * penalty.p21);
      InsertScaledLocalMatrix(coo[1][0][static_cast<size_t>(dim)], other,
                              element, neighbor,
                              fc / ValueType(2) + fc * penalty.p21);

      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], same,
                              element, element, -fc * penalty.p11);
      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], other,
                              element, neighbor, fc * penalty.p11);
    }
  }

  void AddPointwiseBoundaryFluxMatrix(
      CooBlock& coo, int local_flux, int element,
      const DMatrix<ValueType>& point_values,
      const DMatrix<ValueType>& normals, const DVector<ValueType>& scaling,
      const DVector<ValueType>& direction) const {
    const ValueType ratio = scaling.HostRead()[element];
    const ValueType side =
        Sign(DirectionDotNormal(direction, normals, element));
    const FiniteElementPenaltyValues<ValueType> penalty =
        ComputeDirichletBoundaryFluxPenalty(side, ratio);
    DMatrix<ValueType> same = FluxPointMatrix(local_flux, local_flux,
                                              point_values, element);

    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      const ValueType fc = ratio * NormalValue(normals, dim, element);
      InsertScaledLocalMatrix(coo[0][1][static_cast<size_t>(dim)], same,
                              element, element, fc);
      InsertScaledLocalMatrix(coo[0][0][static_cast<size_t>(dim)], same,
                              element, element, -fc * penalty.p11);
    }
  }

  template <typename FieldT, typename Function>
  void AddConstantBoundaryFluxVector(const FieldT& field,
                                     const Function& function,
                                     CooBlock& coo) const {
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      DVector<int> elements =
          this->space_.GetMesh().GetBoundaryElements(local_flux);
      if (elements.GetSize() == 0) continue;

      const auto& flux = this->space_.GetElement().GetFlux(local_flux);
      DMatrix<ValueType> point_values =
          this->space_.EvaluateFunction(function, flux.GetNodes(), elements);
      DMatrix<ValueType> local_vectors = this->CalcFluxLocalVectors(
          local_flux, point_values, elements.GetSize());
      DMatrix<ValueType> normals = FaceNormals(local_flux);
      DVector<ValueType> scaling = FaceScaling(local_flux);
      DVector<ValueType> direction = FaceDirection();

      const int* element_data = elements.HostRead();
      for (int k = 0; k < elements.GetSize(); ++k) {
        const int element = element_data[k];
        const ValueType ratio = scaling.HostRead()[element];
        const ValueType side =
            Sign(DirectionDotNormal(direction, normals, element));
        const FiniteElementPenaltyValues<ValueType> penalty =
            ComputeDirichletBoundaryFluxPenalty(side, ratio);
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          const ValueType fc2 =
              ratio * FieldNormalValue(field, normals, dim, element);
          InsertScaledLocalVector(coo[1][0][static_cast<size_t>(dim)],
                                  local_vectors, k, element, fc2);
          InsertScaledLocalVector(coo[0][0][static_cast<size_t>(dim)],
                                  local_vectors, k, element,
                                  fc2 * penalty.p11);
        }
      }
    }
  }

  template <typename FieldFunction, typename BoundaryFunction>
  void AddPointwiseBoundaryFluxVector(
      const FieldFunction& field_function,
      const BoundaryFunction& boundary_function, CooBlock& coo) const {
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      DVector<int> elements =
          this->space_.GetMesh().GetBoundaryElements(local_flux);
      if (elements.GetSize() == 0) continue;

      const auto& flux = this->space_.GetElement().GetFlux(local_flux);
      DMatrix<ValueType> field_values =
          this->space_.EvaluateFunction(field_function, flux.GetNodes(),
                                        elements);
      DMatrix<ValueType> boundary_values =
          this->space_.EvaluateFunction(boundary_function, flux.GetNodes(),
                                        elements);
      ValidatePointScalarValues(field_values, flux.GetNPoints(),
                                elements.GetSize(),
                                "Pointwise adjoint boundary field shape "
                                "mismatch");
      ValidatePointScalarValues(boundary_values, flux.GetNPoints(),
                                elements.GetSize(),
                                "Pointwise adjoint boundary value shape "
                                "mismatch");
      DMatrix<ValueType> local_vectors = WeightedPointVectorsProduct(
          flux.GetValues(), flux.GetWeights(), field_values, boundary_values);

      DMatrix<ValueType> normals = FaceNormals(local_flux);
      DVector<ValueType> scaling = FaceScaling(local_flux);
      DVector<ValueType> direction = FaceDirection();

      const int* element_data = elements.HostRead();
      for (int k = 0; k < elements.GetSize(); ++k) {
        const int element = element_data[k];
        const ValueType ratio = scaling.HostRead()[element];
        const ValueType side =
            Sign(DirectionDotNormal(direction, normals, element));
        const FiniteElementPenaltyValues<ValueType> penalty =
            ComputeDirichletBoundaryFluxPenalty(side, ratio);
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          const ValueType fc = ratio * NormalValue(normals, dim, element);
          InsertScaledLocalVector(coo[1][0][static_cast<size_t>(dim)],
                                  local_vectors, k, element, fc);
          InsertScaledLocalVector(coo[0][0][static_cast<size_t>(dim)],
                                  local_vectors, k, element,
                                  fc * penalty.p11);
        }
      }
    }
  }

  FiniteElementPenaltyValues<ValueType> ComputeInternalFluxPenalty(
      ValueType side, ValueType ratio) const {
    ValueType eta11 = ValueType(0);
    switch (penalty_.scope) {
      case FiniteElementPenaltyScope::kAll:
        eta11 = ValueType(1);
        break;
      case FiniteElementPenaltyScope::kAllWeighted:
        eta11 = ratio;
        break;
      default:
        eta11 = ValueType(0);
        break;
    }
    return ComputePenalty(side, eta11, ValueType(1), ValueType(1));
  }

  FiniteElementPenaltyValues<ValueType> ComputeDirichletBoundaryFluxPenalty(
      ValueType side, ValueType ratio) const {
    ValueType eta11 = ValueType(0);
    const bool scope_enabled =
        penalty_.scope == FiniteElementPenaltyScope::kBoundary ||
        penalty_.scope == FiniteElementPenaltyScope::kBoundaryWeighted ||
        penalty_.scope == FiniteElementPenaltyScope::kAll ||
        penalty_.scope == FiniteElementPenaltyScope::kAllWeighted;
    if (scope_enabled) {
      ValueType beta = ValueType(0);
      switch (penalty_.flux_bias) {
        case FiniteElementPenaltyBias::kCentral:
          beta = ValueType(0.5);
          break;
        case FiniteElementPenaltyBias::kRight:
          beta = side > ValueType(0) ? ValueType(1) : ValueType(0);
          break;
        case FiniteElementPenaltyBias::kLeft:
          beta = side < ValueType(0) ? ValueType(1) : ValueType(0);
          break;
        default:
          beta = ValueType(0);
          break;
      }
      if (penalty_.scope == FiniteElementPenaltyScope::kBoundaryWeighted ||
          penalty_.scope == FiniteElementPenaltyScope::kAllWeighted) {
        beta *= ratio;
      }
      eta11 = beta;
    }
    return ComputePenalty(side, eta11, ValueType(0), ValueType(0));
  }

  FiniteElementPenaltyValues<ValueType> ComputePenalty(
      ValueType side, ValueType eta11, ValueType eta12,
      ValueType eta21) const {
    FiniteElementPenaltyValues<ValueType> result;
    const ValueType alpha =
        penalty_.scope == FiniteElementPenaltyScope::kNone ? ValueType(0)
                                                           : ValueType(1);
    result.p11 = side * eta11 * alpha;
    result.p12 = side * eta12 * JumpBias(penalty_.flux_bias);
    result.p21 = side * eta21 * JumpBias(penalty_.gradient_bias);
    return result;
  }

  static ValueType JumpBias(FiniteElementPenaltyBias bias) {
    switch (bias) {
      case FiniteElementPenaltyBias::kRight:
        return ValueType(0.5);
      case FiniteElementPenaltyBias::kLeft:
        return ValueType(-0.5);
      default:
        return ValueType(0);
    }
  }

  void ValidateField(const DMatrix<ValueType>& field) const {
    const int nd = this->space_.GetNDims();
    MDECPP_VERIFY(field.GetExtent(0) == nd && field.GetExtent(1) == nd,
                  "Adjoint field must have shape n_dims x n_dims");
  }

  void ValidateField(const DTensor<ValueType, 3>& field) const {
    const int nd = this->space_.GetNDims();
    MDECPP_VERIFY(field.GetExtent(0) == nd && field.GetExtent(1) == nd,
                  "Adjoint tensor field leading shape must be n_dims x n_dims");
    MDECPP_VERIFY(field.GetExtent(2) == 1 ||
                      field.GetExtent(2) == this->GetNMeshElements(),
                  "Adjoint tensor field element count mismatch");
  }

  ValueType FieldValue(const DMatrix<ValueType>& field, int row,
                       int col, int element) const {
    (void)element;
    return field.HostRead()[field.GetMap()(row, col)];
  }

  ValueType FieldValue(const DTensor<ValueType, 3>& field, int row,
                       int col, int element) const {
    const int field_element = field.GetExtent(2) == 1 ? 0 : element;
    return field.HostRead()[field.GetMap()(row, col, field_element)];
  }

  template <typename FieldT>
  ValueType FieldNormalValue(const FieldT& field,
                             const DMatrix<ValueType>& normals, int row,
                             int element) const {
    ValueType result = ValueType(0);
    for (int col = 0; col < this->space_.GetNDims(); ++col) {
      result += FieldValue(field, row, col, element) *
                NormalValue(normals, col, element);
    }
    return result;
  }

  DMatrix<ValueType> VolumePartials(int dim) const {
    const auto& volume = this->space_.GetElement().GetVolume();
    MDECPP_VERIFY(volume.HasPartials(), "Element volume partials are not set");
    MDECPP_VERIFY(dim >= 0 && dim < volume.GetNDims(),
                  "Volume partial dimension is out of range");
    DMatrix<ValueType> partials(this->GetNLocalDofs(),
                                volume.GetNPoints());
    ValueType* out = partials.HostWrite();
    const auto& out_map = partials.GetMap();
    const ValueType* src = volume.GetPartials().HostRead();
    const auto& src_map = volume.GetPartials().GetMap();
    for (int i = 0; i < this->GetNLocalDofs(); ++i) {
      for (int p = 0; p < volume.GetNPoints(); ++p) {
        out[out_map(i, p)] = src[src_map(i, dim, p)];
      }
    }
    return partials;
  }

  DMatrix<ValueType> FluxPointMatrix(
      int test_flux, int trial_flux,
      const DMatrix<ValueType>& point_values, int element) const {
    const auto& test = this->space_.GetElement().GetFlux(test_flux);
    const auto& trial = this->space_.GetElement().GetFlux(trial_flux);
    MDECPP_VERIFY(test.HasValues() && trial.HasValues(),
                  "Element flux values are not set");
    return WeightedPointGram(test.GetValues(), trial.GetValues(),
                             test.GetWeights(), point_values,
                             PointValueColumn(point_values, element));
  }

  static int PointValueColumn(const DMatrix<ValueType>& point_values,
                              int element) {
    return point_values.GetExtent(1) == 1 ? 0 : element;
  }

  static void ValidatePointScalarValues(
      const DMatrix<ValueType>& values, int n_points, int n_elements,
      const char* message) {
    MDECPP_VERIFY(values.GetExtent(0) == n_points &&
                      (values.GetExtent(1) == 1 ||
                       values.GetExtent(1) == n_elements),
                  message);
  }

  static DMatrix<ValueType> WeightedPointGram(
      const DMatrix<ValueType>& left, const DMatrix<ValueType>& right,
      const DVector<ValueType>& weights,
      const DMatrix<ValueType>& point_values, int value_col) {
    MDECPP_VERIFY(left.GetExtent(1) == right.GetExtent(1) &&
                      left.GetExtent(1) == weights.GetSize() &&
                      point_values.GetExtent(0) == weights.GetSize(),
                  "Pointwise weighted gram point count mismatch");
    MDECPP_VERIFY(value_col >= 0 && value_col < point_values.GetExtent(1),
                  "Pointwise weighted gram value column out of range");
    DMatrix<ValueType> result(left.GetExtent(0), right.GetExtent(0));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* l = left.HostRead();
    const ValueType* r = right.HostRead();
    const ValueType* w = weights.HostRead();
    const ValueType* values = point_values.HostRead();
    const auto& l_map = left.GetMap();
    const auto& r_map = right.GetMap();
    const auto& value_map = point_values.GetMap();
    for (int i = 0; i < left.GetExtent(0); ++i) {
      for (int j = 0; j < right.GetExtent(0); ++j) {
        ValueType value = ValueType(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += l[l_map(i, p)] * w[p] *
                   values[value_map(p, value_col)] * r[r_map(j, p)];
        }
        out[out_map(i, j)] = value;
      }
    }
    return result;
  }

  static DMatrix<ValueType> WeightedPointVectorsProduct(
      const DMatrix<ValueType>& basis_values,
      const DVector<ValueType>& weights,
      const DMatrix<ValueType>& field_values,
      const DMatrix<ValueType>& boundary_values) {
    MDECPP_VERIFY(basis_values.GetExtent(1) == weights.GetSize() &&
                      field_values.GetExtent(0) == weights.GetSize() &&
                      boundary_values.GetExtent(0) == weights.GetSize() &&
                      field_values.GetExtent(1) ==
                          boundary_values.GetExtent(1),
                  "Pointwise weighted vector point count mismatch");
    DMatrix<ValueType> result(basis_values.GetExtent(0),
                              field_values.GetExtent(1));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* basis = basis_values.HostRead();
    const ValueType* w = weights.HostRead();
    const ValueType* field = field_values.HostRead();
    const ValueType* boundary = boundary_values.HostRead();
    const auto& basis_map = basis_values.GetMap();
    const auto& field_map = field_values.GetMap();
    const auto& boundary_map = boundary_values.GetMap();
    for (int e = 0; e < field_values.GetExtent(1); ++e) {
      for (int i = 0; i < basis_values.GetExtent(0); ++i) {
        ValueType value = ValueType(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += basis[basis_map(i, p)] * w[p] *
                   field[field_map(p, e)] * boundary[boundary_map(p, e)];
        }
        out[out_map(i, e)] = value;
      }
    }
    return result;
  }

  ValueType NormalValue(const DMatrix<ValueType>& normals, int dim,
                        int element) const {
    return normals.HostRead()[normals.GetMap()(dim, element)];
  }

  ValueType DirectionDotNormal(const DVector<ValueType>& direction,
                               const DMatrix<ValueType>& normals,
                               int element) const {
    ValueType result = ValueType(0);
    const ValueType* dir = direction.HostRead();
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      result += dir[dim] * NormalValue(normals, dim, element);
    }
    return result;
  }

  DMatrix<ValueType> FaceNormals(int local_flux) const {
    const auto& mesh = this->space_.GetMesh();
    if constexpr (requires { mesh.ComputeOutwardNormal(local_flux); }) {
      DVector<ValueType> normal = mesh.ComputeOutwardNormal(local_flux);
      DMatrix<ValueType> normals(this->space_.GetNDims(),
                                 this->GetNMeshElements());
      ValueType* out = normals.HostWrite();
      const auto& out_map = normals.GetMap();
      const ValueType* n = normal.HostRead();
      for (int e = 0; e < this->GetNMeshElements(); ++e) {
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          out[out_map(dim, e)] = n[dim];
        }
      }
      return normals;
    } else {
      return mesh.ComputeOutwardNormals(local_flux);
    }
  }

  DVector<ValueType> FaceScaling(int local_flux) const {
    if constexpr (requires {
                    this->space_.GetMesh().ComputeFaceScalingFactors(
                        local_flux);
                  }) {
      return this->space_.GetMesh().ComputeFaceScalingFactors(local_flux);
    } else {
      DVector<ValueType> face =
          this->space_.GetMesh().ComputeFaceJacobianDeterminants(local_flux);
      DVector<ValueType> element =
          this->space_.GetMesh().ComputeElementJacobianDeterminants();
      DVector<ValueType> result(face.GetSize());
      ValueType* out = result.HostWrite();
      const ValueType* f = face.HostRead();
      const ValueType* e = element.HostRead();
      for (int i = 0; i < result.GetSize(); ++i) {
        MDECPP_VERIFY(e[i] != ValueType(0),
                      "Element Jacobian determinant must be nonzero");
        out[i] = f[i] / e[i];
      }
      return result;
    }
  }

  DVector<ValueType> FaceDirection() const {
    const auto& mesh = this->space_.GetMesh();
    if constexpr (requires { mesh.ComputeDirection(); }) {
      return mesh.ComputeDirection();
    } else {
      DVector<ValueType> direction(this->space_.GetNDims());
      ValueType* out = direction.HostWrite();
      if (this->space_.GetNDims() == 1) {
        out[0] = ValueType(1);
      } else {
        const ValueType value =
            ValueType(1) / std::sqrt(ValueType(this->space_.GetNDims()));
        for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
          out[dim] = value;
        }
      }
      return direction;
    }
  }

  static ValueType Sign(ValueType value) {
    if (value > ValueType(0)) return ValueType(1);
    if (value < ValueType(0)) return ValueType(-1);
    return ValueType(0);
  }

  void InsertScaledLocalMatrix(CooMatrixType& coo,
                               const DMatrix<ValueType>& local,
                               int row_element, int col_element,
                               ValueType scale) const {
    if (scale == ValueType(0) || row_element < 0 || col_element < 0) return;
    const ValueType* values = local.HostRead();
    const auto& map = local.GetMap();
    for (int i = 0; i < this->GetNLocalDofs(); ++i) {
      const int row = row_element * this->GetNLocalDofs() + i;
      for (int j = 0; j < this->GetNLocalDofs(); ++j) {
        const ValueType value = scale * values[map(i, j)];
        if (value == ValueType(0)) continue;
        const int col = col_element * this->GetNLocalDofs() + j;
        coo.Insert(row, col, value);
      }
    }
  }

  void InsertScaledLocalVector(CooMatrixType& coo,
                               const DMatrix<ValueType>& local_vectors,
                               int local_col, int element,
                               ValueType scale) const {
    if (scale == ValueType(0) || element < 0) return;
    const ValueType* values = local_vectors.HostRead();
    const auto& map = local_vectors.GetMap();
    for (int i = 0; i < this->GetNLocalDofs(); ++i) {
      const ValueType value = scale * values[map(i, local_col)];
      if (value == ValueType(0)) continue;
      const int row = element * this->GetNLocalDofs() + i;
      coo.Insert(row, 0, value);
    }
  }
};

template <typename SpaceT>
class FiniteElementEllipticAssembly
    : public FiniteElementAdjointAssembly<SpaceT> {
 public:
  using Base = FiniteElementAdjointAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;
  using CooMatrixType = typename Base::CooMatrixType;
  using MatrixBlockType = typename Base::MatrixBlockType;
  using VectorBlockType = typename Base::VectorBlockType;

  FiniteElementEllipticAssembly() = default;
  explicit FiniteElementEllipticAssembly(
      const SpaceT& space,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kDirichlet,
      FiniteElementPenaltyType penalty =
          FiniteElementPenaltyType::InteriorPenalty())
      : Base(space, bc, penalty) {}

  DVector<ValueType> CalcCompletionConstraint() const {
    const auto& volume = this->space_.GetElement().GetVolume();
    DMatrix<ValueType> ones(volume.GetNPoints(), 1);
    ones = ValueType(1);
    DMatrix<ValueType> local = this->CalcSourceLocalVectors(ones, 1);
    DVector<ValueType> constraint(this->GetNGlobalDofs());
    ValueType* out = constraint.HostWrite();
    const ValueType* local_data = local.HostRead();
    const auto& local_map = local.GetMap();
    for (int e = 0; e < this->GetNMeshElements(); ++e) {
      for (int i = 0; i < this->GetNLocalDofs(); ++i) {
        out[e * this->GetNLocalDofs() + i] = local_data[local_map(i, 0)];
      }
    }
    return constraint;
  }

  std::pair<SparseMatrixType, SparseMatrixType> ForceCompletion(
      const SparseMatrixType& matrix,
      const SparseMatrixType& rhs) const {
    const int n = this->GetNGlobalDofs();
    MDECPP_VERIFY(matrix.GetExtent(0) == n && matrix.GetExtent(1) == n,
                  "Elliptic completion matrix shape mismatch");
    MDECPP_VERIFY(rhs.GetExtent(0) == n && rhs.GetExtent(1) == 1,
                  "Elliptic completion vector shape mismatch");

    DVector<ValueType> constraint = CalcCompletionConstraint();
    SparseMatrixType augmented_matrix =
        BuildCompletedMatrix(matrix, constraint);
    SparseMatrixType augmented_rhs = BuildCompletedVector(rhs);
    return {augmented_matrix, augmented_rhs};
  }

  SparseMatrixType AssembleMatrix() const {
    return this->CreateGradientMatrix();
  }

  SparseMatrixType AssembleMatrix(int dim) const {
    return this->CreateStiffnessMatrix(dim);
  }

  SparseMatrixType AssembleMatrix(const DMatrix<ValueType>& field) const {
    MatrixBlockType adjoint = Base::AssembleMatrix(field);
    SparseMatrixType result = this->CreateZeros();
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      SparseMatrixType product = SparseProduct(
          adjoint.Component(0, 1, dim), adjoint.Component(1, 0, dim));
      result += product;
      result -= adjoint.Component(0, 0, dim);
    }
    return result;
  }

  SparseMatrixType AssembleMatrix(
      const DTensor<ValueType, 3>& field) const {
    MatrixBlockType adjoint = Base::AssembleMatrix(field);
    SparseMatrixType result = this->CreateZeros();
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      SparseMatrixType product = SparseProduct(
          adjoint.Component(0, 1, dim), adjoint.Component(1, 0, dim));
      result += product;
      result -= adjoint.Component(0, 0, dim);
    }
    return result;
  }

  SparseMatrixType AssembleMatrix(ValueType scalar_diffusion) const {
    DMatrix<ValueType> field(this->space_.GetNDims(),
                             this->space_.GetNDims());
    field = ValueType(0);
    ValueType* data = field.HostReadWrite();
    const auto& map = field.GetMap();
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      data[map(dim, dim)] = scalar_diffusion;
    }
    return AssembleMatrix(field);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DMatrix<ValueType>& field,
                                  const Function& function) const {
    if (this->GetBoundaryCondition() == MeshBoundaryCondition::kPeriodic) {
      return this->CreateZeros(1);
    }
    MatrixBlockType adjoint = Base::AssembleMatrix(field);
    VectorBlockType vector = Base::AssembleVector(field, function);
    SparseMatrixType result = this->CreateZeros(1);
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      SparseMatrixType product = SparseProduct(
          adjoint.Component(0, 1, dim), vector.Component(1, 0, dim));
      result += product;
      result -= vector.Component(0, 0, dim);
    }
    return result;
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DMatrix<ValueType>& field,
                                          const Function& function,
                                          const Args&... args) const {
    auto boundary = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, boundary);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DTensor<ValueType, 3>& field,
                                  const Function& function) const {
    if (this->GetBoundaryCondition() == MeshBoundaryCondition::kPeriodic) {
      return this->CreateZeros(1);
    }
    MatrixBlockType adjoint = Base::AssembleMatrix(field);
    VectorBlockType vector = Base::AssembleVector(field, function);
    SparseMatrixType result = this->CreateZeros(1);
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      SparseMatrixType product = SparseProduct(
          adjoint.Component(0, 1, dim), vector.Component(1, 0, dim));
      result += product;
      result -= vector.Component(0, 0, dim);
    }
    return result;
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DTensor<ValueType, 3>& field,
                                          const Function& function,
                                          const Args&... args) const {
    auto boundary = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, boundary);
  }

 private:
  SparseMatrixType BuildCompletedMatrix(
      const SparseMatrixType& matrix,
      const DVector<ValueType>& constraint) const {
    const int n = this->GetNGlobalDofs();
    CooMatrixType coo(DShape<2>(n + 1, n + 1));
    coo.Reserve(matrix.GetNNZ() + 2 * n);

    auto source = matrix.template ToLayout<SparseLayoutStride>();
    const int* rows = source.GetMap().GetIndices(0).HostRead();
    const int* cols = source.GetMap().GetIndices(1).HostRead();
    const ValueType* values = source.GetValues().HostRead();
    for (int k = 0; k < source.GetNNZ(); ++k) {
      coo.Insert(rows[k], cols[k], values[k]);
    }

    const ValueType* c = constraint.HostRead();
    for (int i = 0; i < n; ++i) {
      if (c[i] == ValueType(0)) continue;
      coo.Insert(i, n, c[i]);
      coo.Insert(n, i, c[i]);
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  SparseMatrixType BuildCompletedVector(const SparseMatrixType& rhs) const {
    const int n = this->GetNGlobalDofs();
    CooMatrixType coo(DShape<2>(n + 1, 1));
    coo.Reserve(rhs.GetNNZ());

    auto source = rhs.template ToLayout<SparseLayoutStride>();
    const int* rows = source.GetMap().GetIndices(0).HostRead();
    const int* cols = source.GetMap().GetIndices(1).HostRead();
    const ValueType* values = source.GetValues().HostRead();
    for (int k = 0; k < source.GetNNZ(); ++k) {
      coo.Insert(rows[k], cols[k], values[k]);
    }

    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  static SparseMatrixType SparseProduct(const SparseMatrixType& lhs,
                                        const SparseMatrixType& rhs) {
    MDECPP_VERIFY(lhs.GetExtent(1) == rhs.GetExtent(0),
                  "Sparse matrix product shape mismatch");
    auto lhs_coo = lhs.template ToLayout<SparseLayoutStride>();
    auto rhs_coo = rhs.template ToLayout<SparseLayoutStride>();

    std::vector<std::vector<std::pair<int, ValueType>>> rhs_rows(
        static_cast<size_t>(rhs.GetExtent(0)));
    const int* rhs_i = rhs_coo.GetMap().GetIndices(0).HostRead();
    const int* rhs_j = rhs_coo.GetMap().GetIndices(1).HostRead();
    const ValueType* rhs_v = rhs_coo.GetValues().HostRead();
    for (int k = 0; k < rhs_coo.GetNNZ(); ++k) {
      rhs_rows[static_cast<size_t>(rhs_i[k])].push_back({rhs_j[k], rhs_v[k]});
    }

    CooMatrixType product(DShape<2>(lhs.GetExtent(0), rhs.GetExtent(1)));
    const int* lhs_i = lhs_coo.GetMap().GetIndices(0).HostRead();
    const int* lhs_j = lhs_coo.GetMap().GetIndices(1).HostRead();
    const ValueType* lhs_v = lhs_coo.GetValues().HostRead();
    int reserve_count = 0;
    for (int k = 0; k < lhs_coo.GetNNZ(); ++k) {
      reserve_count +=
          static_cast<int>(rhs_rows[static_cast<size_t>(lhs_j[k])].size());
    }
    product.Reserve(reserve_count);
    for (int k = 0; k < lhs_coo.GetNNZ(); ++k) {
      const int row = lhs_i[k];
      const int inner = lhs_j[k];
      const ValueType left = lhs_v[k];
      for (const auto& [col, right] :
           rhs_rows[static_cast<size_t>(inner)]) {
        const ValueType value = left * right;
        if (value != ValueType(0)) product.Insert(row, col, value);
      }
    }
    product.Finalize();
    return product.template ToLayout<DefaultSparseLayout>();
  }
};

template <typename SpaceT>
class FiniteElementSemiLagrangianAssembly
    : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;

  FiniteElementSemiLagrangianAssembly() = default;
  explicit FiniteElementSemiLagrangianAssembly(
      const SpaceT& space,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kPeriodic)
      : Base(space), bc_(bc) {
    MDECPP_VERIFY(bc == MeshBoundaryCondition::kPeriodic ||
                      bc == MeshBoundaryCondition::kDirichlet,
                  "Semi-Lagrangian assembly supports periodic or Dirichlet "
                  "boundary conditions");
  }

  MeshBoundaryCondition GetBoundaryCondition() const { return bc_; }
  void SetBoundaryCondition(MeshBoundaryCondition bc) {
    MDECPP_VERIFY(bc == MeshBoundaryCondition::kPeriodic ||
                      bc == MeshBoundaryCondition::kDirichlet,
                  "Semi-Lagrangian assembly supports periodic or Dirichlet "
                  "boundary conditions");
    bc_ = bc;
  }

  SparseMatrixType AssembleMatrix(const DVector<ValueType>& velocity,
                                  ValueType t_begin,
                                  ValueType t_end) const {
    DVector<ValueType> mesh_widths = BuildUniformMeshWidths();
    auto pieces = this->space_.GetElement().CalcVolumePieces(
        velocity, t_begin - t_end, mesh_widths);
    return bc_ == MeshBoundaryCondition::kPeriodic
               ? AssembleMatrixFromPieces(pieces, MeshPadding::kWrap)
               : AssembleMatrixFromPieces(pieces, MeshPadding::kEmpty);
  }

  SparseMatrixType AssembleMatrix(const DMatrix<ValueType>& velocity,
                                  ValueType t_begin,
                                  ValueType t_end) const {
    return AssembleMatrix(ResolveVelocity(velocity), t_begin, t_end);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DVector<ValueType>& velocity,
                                  ValueType t_begin, ValueType t_end,
                                  const Function& function) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return this->CreateZeros(1);
    }
    DVector<ValueType> mesh_widths = BuildUniformMeshWidths();
    const ValueType time_step = t_begin - t_end;
    auto pieces = this->space_.GetElement().CalcVolumePieces(
        velocity, time_step, mesh_widths);
    return AssembleDirichletVectorFromPieces(pieces, velocity, t_begin, t_end,
                                             function);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DVector<ValueType>& velocity,
                                          ValueType t_begin, ValueType t_end,
                                          const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindTimedScalarPointFunction(function, args...);
    return AssembleVector(velocity, t_begin, t_end, bound);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DMatrix<ValueType>& velocity,
                                  ValueType t_begin, ValueType t_end,
                                  const Function& function) const {
    return AssembleVector(ResolveVelocity(velocity), t_begin, t_end,
                          function);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DMatrix<ValueType>& velocity,
                                          ValueType t_begin, ValueType t_end,
                                          const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindTimedScalarPointFunction(function, args...);
    return AssembleVector(ResolveVelocity(velocity), t_begin, t_end, bound);
  }

 private:
  MeshBoundaryCondition bc_ = MeshBoundaryCondition::kPeriodic;

  template <typename PiecesT>
  SparseMatrixType AssembleMatrixFromPieces(const PiecesT& pieces,
                                            MeshPadding padding) const {
    SparseMatrixType result = this->CreateZeros();
    for (int piece = 0; piece < pieces.GetNPieces(); ++piece) {
      DMatrix<ValueType> local = WeightedCross(
          pieces.eulerian[static_cast<size_t>(piece)].GetValues(),
          pieces.upstream[static_cast<size_t>(piece)].GetValues(),
          pieces.eulerian[static_cast<size_t>(piece)].GetWeights());
      DVector<int> rows;
      DVector<int> cols;
      BuildShiftedElementPairs(pieces.index_shifts, piece, padding, rows,
                               cols);
      if (rows.GetSize() == 0) continue;
      result += this->CreateMatrix(local, rows, cols, DVector<int>(),
                                   DVector<int>());
    }
    return result;
  }

  template <typename PiecesT, typename Function>
  SparseMatrixType AssembleDirichletVectorFromPieces(
      const PiecesT& pieces, const DVector<ValueType>& velocity,
      ValueType t_begin, ValueType t_end, const Function& function) const {
    SparseMatrixType result = this->CreateZeros(1);
    for (int piece = 0; piece < pieces.GetNPieces(); ++piece) {
      DVector<int> rows;
      DVector<int> ignored_cols;
      BuildShiftedElementPairs(pieces.index_shifts, piece,
                               MeshPadding::kEmpty, rows, ignored_cols,
                               true);
      if (rows.GetSize() == 0) continue;

      const auto& eulerian =
          pieces.eulerian[static_cast<size_t>(piece)];
      DMatrix<ValueType> values = EvalBoundaryFunctionForEscapedPoints(
          eulerian.GetNodes(), rows, velocity, t_begin, t_end, function);
      DMatrix<ValueType> local =
          WeightedLocalVectors(eulerian.GetValues(), eulerian.GetWeights(),
                               values);
      result += this->CreateVector(local, rows);
    }
    return result;
  }

  void BuildShiftedElementPairs(const DMatrix<int>& shifts, int piece,
                                MeshPadding padding, DVector<int>& rows,
                                DVector<int>& cols,
                                bool keep_escaped = false) const {
    int count = 0;
    for (int element = 0; element < this->GetNMeshElements(); ++element) {
      const int shifted = ShiftedElement(element, shifts, piece, padding);
      const bool escaped = shifted < 0;
      if ((keep_escaped && escaped) || (!keep_escaped && !escaped)) ++count;
    }

    rows.SetShape(DShape<1>(count));
    cols.SetShape(DShape<1>(count));
    int* row_data = rows.HostWrite();
    int* col_data = cols.HostWrite();
    int offset = 0;
    for (int element = 0; element < this->GetNMeshElements(); ++element) {
      const int shifted = ShiftedElement(element, shifts, piece, padding);
      const bool escaped = shifted < 0;
      if (keep_escaped && escaped) {
        row_data[offset] = element;
        col_data[offset] = -1;
        ++offset;
      } else if (!keep_escaped && !escaped) {
        row_data[offset] = element;
        col_data[offset] = shifted;
        ++offset;
      }
    }
  }

  int ShiftedElement(int element, const DMatrix<int>& shifts, int piece,
                     MeshPadding padding) const {
    DVector<int> multi = this->space_.GetMesh().LinearToMultiIndex(element);
    int* multi_data = multi.HostReadWrite();
    const int* shift_data = shifts.HostRead();
    const auto& shift_map = shifts.GetMap();
    for (int d = 0; d < this->space_.GetNDims(); ++d) {
      multi_data[d] += shift_data[shift_map(d, piece)];
    }
    return this->space_.GetMesh().MultiToLinearIndex(multi, padding);
  }

  template <typename Function>
  DMatrix<ValueType> EvalBoundaryFunctionForEscapedPoints(
      const DMatrix<ValueType>& reference_nodes, const DVector<int>& elements,
      const DVector<ValueType>& velocity, ValueType t_begin, ValueType t_end,
      const Function& function) const {
    DMatrix<ValueType> eulerian_points =
        this->space_.Collocate(reference_nodes, elements);
    const int n_points = reference_nodes.GetExtent(1);
    DMatrix<ValueType> boundary_points(this->space_.GetNDims(),
                                       eulerian_points.GetExtent(1));
    DVector<ValueType> boundary_times(eulerian_points.GetExtent(1));
    FillBoundaryIntersections(eulerian_points, velocity, t_begin, t_end,
                              boundary_points, boundary_times);
    DVector<ValueType> flat_values =
        InvokeBoundaryFunction(function, boundary_points, boundary_times);

    DMatrix<ValueType> values(n_points, elements.GetSize());
    ValueType* out = values.HostWrite();
    const auto& out_map = values.GetMap();
    const ValueType* flat = flat_values.HostRead();
    for (int e = 0; e < elements.GetSize(); ++e) {
      for (int p = 0; p < n_points; ++p) {
        out[out_map(p, e)] = flat[e * n_points + p];
      }
    }
    return values;
  }

  void FillBoundaryIntersections(const DMatrix<ValueType>& eulerian_points,
                                 const DVector<ValueType>& velocity,
                                 ValueType t_begin, ValueType t_end,
                                 DMatrix<ValueType>& boundary_points,
                                 DVector<ValueType>& boundary_times) const {
    DMatrix<ValueType> bbox = this->space_.GetMesh().GetBBox();
    const ValueType time_step = t_begin - t_end;
    const ValueType* x2 = eulerian_points.HostRead();
    const auto& x2_map = eulerian_points.GetMap();
    const ValueType* vel = velocity.HostRead();
    const ValueType* box = bbox.HostRead();
    const auto& box_map = bbox.GetMap();
    ValueType* xb = boundary_points.HostWrite();
    const auto& xb_map = boundary_points.GetMap();
    ValueType* tb = boundary_times.HostWrite();
    for (int p = 0; p < eulerian_points.GetExtent(1); ++p) {
      ValueType lambda = ValueType(0);
      for (int d = 0; d < this->space_.GetNDims(); ++d) {
        const ValueType current = x2[x2_map(d, p)];
        const ValueType upstream = current - time_step * vel[d];
        const ValueType low = box[box_map(0, d)];
        const ValueType high = box[box_map(1, d)];
        const ValueType delta = current - upstream;
        if (upstream < low && delta != ValueType(0)) {
          lambda = std::max(lambda, (low - upstream) / delta);
        } else if (upstream > high && delta != ValueType(0)) {
          lambda = std::max(lambda, (high - upstream) / delta);
        }
      }
      lambda = std::clamp(lambda, ValueType(0), ValueType(1));
      for (int d = 0; d < this->space_.GetNDims(); ++d) {
        const ValueType current = x2[x2_map(d, p)];
        const ValueType upstream = current - time_step * vel[d];
        xb[xb_map(d, p)] = upstream + lambda * (current - upstream);
      }
      tb[p] = t_end + lambda * time_step;
    }
  }

  template <typename Function>
  DVector<ValueType> InvokeBoundaryFunction(
      const Function& function, const DMatrix<ValueType>& points,
      const DVector<ValueType>& times) const {
    if constexpr (std::is_invocable_v<Function,
                                      const DMatrix<ValueType>&,
                                      const DVector<ValueType>&,
                                      DVector<ValueType>&>) {
      DVector<ValueType> values(points.GetExtent(1));
      function(points, times, values);
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Boundary function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                      const DMatrix<ValueType>&,
                                      const DVector<ValueType>&>) {
      DVector<ValueType> values = function(points, times);
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Boundary function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&,
                                             DVector<ValueType>&>) {
      DVector<ValueType> values(points.GetExtent(1));
      function(points, values);
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Boundary function value count mismatch");
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&>) {
      DVector<ValueType> values = function(points);
      MDECPP_VERIFY(values.GetSize() == points.GetExtent(1),
                    "Boundary function value count mismatch");
      return values;
    } else {
      MDECPP_VERIFY(false,
                    "Boundary function must accept points or points plus "
                    "times, and either return or write a DVector");
      return DVector<ValueType>();
    }
  }

  DVector<ValueType> BuildUniformMeshWidths() const {
    DVector<ValueType> widths(this->space_.GetNDims());
    ValueType* out = widths.HostWrite();
    for (int d = 0; d < this->space_.GetNDims(); ++d) {
      DVector<ValueType> axis = this->space_.GetMesh().GetAxisSpacings(d);
      MDECPP_VERIFY(axis.GetSize() > 0, "Mesh axis has no spacings");
      const ValueType first = axis.HostRead()[0];
      for (int i = 1; i < axis.GetSize(); ++i) {
        MDECPP_VERIFY(std::abs(axis.HostRead()[i] - first) <=
                          ValueType(128) *
                              std::numeric_limits<ValueType>::epsilon() *
                              std::max(ValueType(1), std::abs(first)),
                      "Semi-Lagrangian assembly currently requires a "
                      "uniform grid");
      }
      out[d] = first;
    }
    return widths;
  }

  DVector<ValueType> ResolveVelocity(
      const DMatrix<ValueType>& velocity) const {
    MDECPP_VERIFY(velocity.GetExtent(0) == this->space_.GetNDims(),
                  "Velocity dimension mismatch");
    MDECPP_VERIFY(velocity.GetExtent(1) == 1,
                  "Semi-Lagrangian assembly currently expects one velocity "
                  "column");
    DVector<ValueType> result(this->space_.GetNDims());
    ValueType* out = result.HostWrite();
    const ValueType* in = velocity.HostRead();
    const auto& map = velocity.GetMap();
    for (int d = 0; d < this->space_.GetNDims(); ++d) {
      out[d] = in[map(d, 0)];
    }
    return result;
  }

  static DMatrix<ValueType> WeightedCross(
      const DMatrix<ValueType>& left, const DMatrix<ValueType>& right,
      const DVector<ValueType>& weights) {
    MDECPP_VERIFY(left.GetExtent(1) == right.GetExtent(1) &&
                      left.GetExtent(1) == weights.GetSize(),
                  "Semi-Lagrangian local matrix point count mismatch");
    DMatrix<ValueType> result(left.GetExtent(0), right.GetExtent(0));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* l = left.HostRead();
    const ValueType* r = right.HostRead();
    const ValueType* w = weights.HostRead();
    const auto& l_map = left.GetMap();
    const auto& r_map = right.GetMap();
    for (int i = 0; i < left.GetExtent(0); ++i) {
      for (int j = 0; j < right.GetExtent(0); ++j) {
        ValueType value = ValueType(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += l[l_map(i, p)] * w[p] * r[r_map(j, p)];
        }
        out[out_map(i, j)] = value;
      }
    }
    return result;
  }

  static DMatrix<ValueType> WeightedLocalVectors(
      const DMatrix<ValueType>& basis_values,
      const DVector<ValueType>& weights,
      const DMatrix<ValueType>& point_values) {
    MDECPP_VERIFY(basis_values.GetExtent(1) == weights.GetSize() &&
                      point_values.GetExtent(0) == weights.GetSize(),
                  "Semi-Lagrangian local vector point count mismatch");
    DMatrix<ValueType> result(basis_values.GetExtent(0),
                              point_values.GetExtent(1));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* basis = basis_values.HostRead();
    const ValueType* w = weights.HostRead();
    const ValueType* values = point_values.HostRead();
    const auto& basis_map = basis_values.GetMap();
    const auto& value_map = point_values.GetMap();
    for (int e = 0; e < point_values.GetExtent(1); ++e) {
      for (int i = 0; i < basis_values.GetExtent(0); ++i) {
        ValueType value = ValueType(0);
        for (int p = 0; p < weights.GetSize(); ++p) {
          value += basis[basis_map(i, p)] * w[p] *
                   values[value_map(p, e)];
        }
        out[out_map(i, e)] = value;
      }
    }
    return result;
  }
};

template <typename SpaceT>
class FiniteElementTraceAssembly : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;

  FiniteElementTraceAssembly() = default;
  explicit FiniteElementTraceAssembly(
      const SpaceT& space,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kDirichlet)
      : Base(space), bc_(bc) {}

  MeshBoundaryCondition GetBoundaryCondition() const { return bc_; }
  void SetBoundaryCondition(MeshBoundaryCondition bc) { bc_ = bc; }

  template <typename Function>
  std::vector<SparseMatrixType> AssembleVectorBatch(
      int n_components, const Function& function) const {
    MDECPP_VERIFY(n_components > 0,
                  "Trace vector-batch component count must be positive");
    std::vector<SparseMatrixType> result;
    result.reserve(static_cast<size_t>(this->space_.GetNDims()));
    for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
      result.push_back(this->CreateZeros(n_components));
    }
    if (bc_ == MeshBoundaryCondition::kPeriodic) return result;

    for (int local_flux = 0;
         local_flux < this->space_.GetElement().GetNFluxes(); ++local_flux) {
      DVector<int> elements =
          this->space_.GetMesh().GetBoundaryElements(local_flux);
      if (elements.GetSize() == 0) continue;
      DTensor<ValueType, 3> point_values = EvaluateBoundaryBatchFunction(
          local_flux, elements, n_components, function);
      DTensor<ValueType, 3> local =
          this->CalcFluxLocalVectorBatch(local_flux, point_values,
                                         elements.GetSize());
      DMatrix<ValueType> normals = BoundaryNormals(local_flux, elements);
      DVector<ValueType> scaling = BoundaryScaling(local_flux, elements);
      const ValueType* normal_data = normals.HostRead();
      const auto& normal_map = normals.GetMap();
      const ValueType* scaling_data = scaling.HostRead();
      for (int dim = 0; dim < this->space_.GetNDims(); ++dim) {
        DTensor<ValueType, 3> scaled =
            ScaleLocalVectorBatch(local, [&](int element) {
              return scaling_data[element] *
                     normal_data[normal_map(dim, element)];
            });
        result[static_cast<size_t>(dim)] +=
            this->CreateVectorBatch(scaled, elements);
      }
    }
    return result;
  }

  template <typename Function, typename... Args>
  std::vector<SparseMatrixType> AssembleVectorBatchWithArgs(
      int n_components, const Function& function, const Args&... args) const {
    auto bound = this->BindMatrixPointFunction(function, args...);
    return AssembleVectorBatch(n_components, bound);
  }

  SparseMatrixType AssembleBoundaryMatrix(int local_flux) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) return this->CreateZeros();
    DVector<int> elements =
        this->space_.GetMesh().GetBoundaryElements(local_flux);
    return this->CreateFluxMassMatrix(local_flux, elements);
  }

  SparseMatrixType AssembleBoundaryVector(
      int local_flux, const DMatrix<ValueType>& point_values) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) return this->CreateZeros(1);
    DVector<int> elements =
        this->space_.GetMesh().GetBoundaryElements(local_flux);
    return this->CreateFluxVector(local_flux, point_values, elements);
  }

  SparseMatrixType AssembleBoundaryVectorBatch(
      int local_flux, const DMatrix<ValueType>& point_values) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return this->CreateZeros(point_values.GetExtent(1));
    }
    DVector<int> elements =
        this->space_.GetMesh().GetBoundaryElements(local_flux);
    return this->CreateFluxVectorBatch(local_flux, point_values, elements);
  }

  SparseMatrixType AssembleBoundaryVectorBatch(
      int local_flux, const DTensor<ValueType, 3>& point_values) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) {
      return this->CreateZeros(point_values.GetExtent(2));
    }
    DVector<int> elements =
        this->space_.GetMesh().GetBoundaryElements(local_flux);
    return this->CreateFluxVectorBatch(local_flux, point_values, elements);
  }

 private:
  MeshBoundaryCondition bc_ = MeshBoundaryCondition::kDirichlet;

  template <typename Function>
  DTensor<ValueType, 3> EvaluateBoundaryBatchFunction(
      int local_flux, const DVector<int>& elements, int n_components,
      const Function& function) const {
    const auto& flux = this->space_.GetElement().GetFlux(local_flux);
    const int n_points = flux.GetNPoints();
    DMatrix<ValueType> physical_points =
        this->space_.Collocate(flux.GetNodes(), elements);
    DMatrix<ValueType> flat_values =
        InvokeBatchFunction(function, physical_points, n_components);
    MDECPP_VERIFY(flat_values.GetExtent(0) == physical_points.GetExtent(1),
                  "Trace batch value point count mismatch");
    MDECPP_VERIFY(flat_values.GetExtent(1) == n_components,
                  "Trace batch component count mismatch");

    DTensor<ValueType, 3> values(n_points, elements.GetSize(), n_components);
    ValueType* out = values.HostWrite();
    const auto& out_map = values.GetMap();
    const ValueType* flat = flat_values.HostRead();
    const auto& flat_map = flat_values.GetMap();
    for (int e = 0; e < elements.GetSize(); ++e) {
      for (int p = 0; p < n_points; ++p) {
        const int flat_point = e * n_points + p;
        for (int c = 0; c < n_components; ++c) {
          out[out_map(p, e, c)] = flat[flat_map(flat_point, c)];
        }
      }
    }
    return values;
  }

  template <typename Function>
  DMatrix<ValueType> InvokeBatchFunction(
      const Function& function, const DMatrix<ValueType>& physical_points,
      int n_components) const {
    if constexpr (std::is_invocable_v<Function,
                                      const DMatrix<ValueType>&,
                                      DMatrix<ValueType>&>) {
      DMatrix<ValueType> values;
      function(physical_points, values);
      return values;
    } else if constexpr (std::is_invocable_v<Function,
                                             const DMatrix<ValueType>&>) {
      auto values = function(physical_points);
      if constexpr (std::is_same_v<std::decay_t<decltype(values)>,
                                   DVector<ValueType>>) {
        MDECPP_VERIFY(n_components == 1,
                      "Scalar trace function can only fill one component");
        MDECPP_VERIFY(values.GetSize() == physical_points.GetExtent(1),
                      "Trace scalar value count mismatch");
        DMatrix<ValueType> matrix(values.GetSize(), 1);
        ValueType* out = matrix.HostWrite();
        const auto& out_map = matrix.GetMap();
        const ValueType* src = values.HostRead();
        for (int p = 0; p < values.GetSize(); ++p) {
          out[out_map(p, 0)] = src[p];
        }
        return matrix;
      } else {
        return values;
      }
    } else {
      MDECPP_VERIFY(false,
                    "Trace batch function must return a DMatrix, return a "
                    "DVector for one component, or write a DMatrix through "
                    "an output argument");
      return DMatrix<ValueType>();
    }
  }

  DMatrix<ValueType> BoundaryNormals(int local_flux,
                                     const DVector<int>& elements) const {
    DMatrix<ValueType> result(this->space_.GetNDims(), elements.GetSize());
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const int* element_data = elements.HostRead();
    if constexpr (requires { this->space_.GetMesh().ComputeOutwardNormals(local_flux); }) {
      DMatrix<ValueType> all =
          this->space_.GetMesh().ComputeOutwardNormals(local_flux);
      const ValueType* normal = all.HostRead();
      const auto& normal_map = all.GetMap();
      for (int e = 0; e < elements.GetSize(); ++e) {
        for (int d = 0; d < this->space_.GetNDims(); ++d) {
          out[out_map(d, e)] = normal[normal_map(d, element_data[e])];
        }
      }
    } else {
      DVector<ValueType> normal =
          this->space_.GetMesh().ComputeOutwardNormal(local_flux);
      const ValueType* normal_data = normal.HostRead();
      for (int e = 0; e < elements.GetSize(); ++e) {
        for (int d = 0; d < this->space_.GetNDims(); ++d) {
          out[out_map(d, e)] = normal_data[d];
        }
      }
    }
    return result;
  }

  DVector<ValueType> BoundaryScaling(int local_flux,
                                     const DVector<int>& elements) const {
    DVector<ValueType> all =
        this->space_.GetMesh().ComputeFaceScalingFactors(local_flux);
    DVector<ValueType> result(elements.GetSize());
    ValueType* out = result.HostWrite();
    const ValueType* src = all.HostRead();
    const int* element_data = elements.HostRead();
    for (int e = 0; e < elements.GetSize(); ++e) {
      out[e] = src[element_data[e]];
    }
    return result;
  }

  template <typename Scale>
  DTensor<ValueType, 3> ScaleLocalVectorBatch(
      const DTensor<ValueType, 3>& local, const Scale& scale) const {
    DTensor<ValueType, 3> result(local.GetExtent(0), local.GetExtent(1),
                                 local.GetExtent(2));
    ValueType* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const ValueType* src = local.HostRead();
    const auto& src_map = local.GetMap();
    for (int b = 0; b < local.GetExtent(2); ++b) {
      for (int e = 0; e < local.GetExtent(1); ++e) {
        const ValueType factor = scale(e);
        for (int i = 0; i < local.GetExtent(0); ++i) {
          out[out_map(i, e, b)] = factor * src[src_map(i, e, b)];
        }
      }
    }
    return result;
  }
};

template <typename SpaceT>
class FiniteElementUpwindAssembly : public FiniteElementAssembly<SpaceT> {
 public:
  using Base = FiniteElementAssembly<SpaceT>;
  using ValueType = typename Base::ValueType;
  using SparseMatrixType = typename Base::SparseMatrixType;
  using CooMatrixType = typename Base::CooMatrixType;

  FiniteElementUpwindAssembly() = default;
  explicit FiniteElementUpwindAssembly(
      const SpaceT& space,
      MeshBoundaryCondition bc = MeshBoundaryCondition::kDirichlet)
      : Base(space), bc_(bc) {}

  MeshBoundaryCondition GetBoundaryCondition() const { return bc_; }
  void SetBoundaryCondition(MeshBoundaryCondition bc) { bc_ = bc; }

  SparseMatrixType AssembleMatrix(const DMatrix<ValueType>& field) const {
    return AssembleMatrix(field, DMatrix<ValueType>());
  }

  SparseMatrixType AssembleMatrix(const DMatrix<ValueType>& field,
                                  const DMatrix<ValueType>& bias) const {
    DMatrix<ValueType> resolved_field = ResolveField(field);
    DMatrix<ValueType> resolved_bias =
        bias.GetSize() == 0 ? CopyField(resolved_field) : ResolveField(bias);
    SparseMatrixType result = AssembleFluxMatrix(resolved_field, resolved_bias);
    result -= AssembleVolumeMatrix(resolved_field);
    return result;
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DMatrix<ValueType>& field,
                                  const Function& function) const {
    return AssembleVector(field, DMatrix<ValueType>(), function);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DMatrix<ValueType>& field,
                                          const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, bound);
  }

  template <typename Function>
  SparseMatrixType AssembleVector(const DMatrix<ValueType>& field,
                                  const DMatrix<ValueType>& bias,
                                  const Function& function) const {
    if (bc_ == MeshBoundaryCondition::kPeriodic) return this->CreateZeros(1);
    DMatrix<ValueType> resolved_field = ResolveField(field);
    DMatrix<ValueType> resolved_bias =
        bias.GetSize() == 0 ? CopyField(resolved_field) : ResolveField(bias);
    return AssembleFluxVector(resolved_field, resolved_bias, function);
  }

  template <typename Function, typename... Args>
  SparseMatrixType AssembleVectorWithArgs(const DMatrix<ValueType>& field,
                                          const DMatrix<ValueType>& bias,
                                          const Function& function,
                                          const Args&... args) const {
    auto bound = this->BindScalarPointFunction(function, args...);
    return AssembleVector(field, bias, bound);
  }

 private:
  MeshBoundaryCondition bc_ = MeshBoundaryCondition::kDirichlet;

  DTensor<ValueType, 3> AssembleVolumeLocalMatrices(
      const DMatrix<ValueType>& field) const {
    const int nd = this->space_.GetNDims();
    const int nl = this->GetNLocalDofs();
    const int ne = this->GetNMeshElements();
    DTensor<ValueType, 3> inv_jac =
        this->space_.GetMesh().ComputeElementInverseJacobians();
    DTensor<ValueType, 3> local(nl, nl, ne);
    local = ValueType(0);

    ValueType* out = local.HostReadWrite();
    const auto& out_map = local.GetMap();
    const ValueType* inv = inv_jac.HostRead();
    const auto& inv_map = inv_jac.GetMap();
    for (int beta = 0; beta < nd; ++beta) {
      DMatrix<ValueType> reference =
          this->CalcReferenceAdvectionMatrix(beta);
      const ValueType* ref = reference.HostRead();
      const auto& ref_map = reference.GetMap();
      for (int e = 0; e < ne; ++e) {
        for (int alpha = 0; alpha < nd; ++alpha) {
          const ValueType scale =
              FieldValue(field, alpha, e) * inv[inv_map(beta, alpha, e)];
          if (scale == ValueType(0)) continue;
          for (int i = 0; i < nl; ++i) {
            for (int j = 0; j < nl; ++j) {
              out[out_map(i, j, e)] += scale * ref[ref_map(i, j)];
            }
          }
        }
      }
    }
    return local;
  }

  SparseMatrixType AssembleVolumeMatrix(
      const DMatrix<ValueType>& field) const {
    return this->CreateMatrix(AssembleVolumeLocalMatrices(field));
  }

  SparseMatrixType AssembleFluxMatrix(
      const DMatrix<ValueType>& field,
      const DMatrix<ValueType>& bias) const {
    CooMatrixType coo(DShape<2>(this->GetNGlobalDofs(),
                                this->GetNGlobalDofs()));
    coo.Reserve(this->space_.GetElement().GetNFluxes() *
                this->GetNMeshElements() * this->GetNLocalDofs() *
                this->GetNLocalDofs());
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      DMatrix<ValueType> normals = FaceNormals(local_flux);
      DVector<ValueType> scaling = FaceScaling(local_flux);
      for (int e = 0; e < this->GetNMeshElements(); ++e) {
        const ValueType eta = NormalDot(bias, normals, e);
        const ValueType coefficient =
            scaling.HostRead()[e] * NormalDot(field, normals, e);
        if (coefficient == ValueType(0)) continue;

        int trial_element = e;
        int trial_flux = local_flux;
        if (eta < ValueType(0)) {
          trial_element =
              this->space_.GetMesh().FindNeighborElement(e, local_flux, bc_);
          if (trial_element < 0) continue;
          trial_flux =
              this->space_.GetMesh().FindNeighborLocalFace(e, local_flux, bc_);
          if (trial_flux < 0) continue;
        }

        DMatrix<ValueType> local =
            this->CalcReferenceFluxMassMatrix(local_flux, trial_flux);
        const ValueType* values = local.HostRead();
        const auto& local_map = local.GetMap();
        for (int i = 0; i < this->GetNLocalDofs(); ++i) {
          const int row = e * this->GetNLocalDofs() + i;
          for (int j = 0; j < this->GetNLocalDofs(); ++j) {
            const ValueType value = coefficient * values[local_map(i, j)];
            if (value == ValueType(0)) continue;
            const int col = trial_element * this->GetNLocalDofs() + j;
            coo.Insert(row, col, value);
          }
        }
      }
    }
    coo.Finalize();
    return coo.template ToLayout<DefaultSparseLayout>();
  }

  template <typename Function>
  SparseMatrixType AssembleFluxVector(
      const DMatrix<ValueType>& field, const DMatrix<ValueType>& bias,
      const Function& function) const {
    SparseMatrixType result = this->CreateZeros(1);
    const int n_fluxes = this->space_.GetElement().GetNFluxes();
    for (int local_flux = 0; local_flux < n_fluxes; ++local_flux) {
      DVector<int> boundary_elements =
          this->space_.GetMesh().GetBoundaryElements(local_flux);
      if (boundary_elements.GetSize() == 0) continue;
      result += AssembleBoundaryFluxVector(field, bias, function,
                                           local_flux, boundary_elements);
    }
    return result;
  }

  template <typename Function>
  SparseMatrixType AssembleBoundaryFluxVector(
      const DMatrix<ValueType>& field, const DMatrix<ValueType>& bias,
      const Function& function, int local_flux,
      const DVector<int>& boundary_elements) const {
    DMatrix<ValueType> normals = FaceNormals(local_flux);
    DVector<ValueType> scaling = FaceScaling(local_flux);
    const int* elements = boundary_elements.HostRead();

    int count = 0;
    for (int k = 0; k < boundary_elements.GetSize(); ++k) {
      const int element = elements[k];
      if (NormalDot(bias, normals, element) < ValueType(0)) ++count;
    }
    if (count == 0) return this->CreateZeros(1);

    DVector<int> inflow_elements(count);
    DVector<ValueType> coefficients(count);
    int* inflow = inflow_elements.HostWrite();
    ValueType* coeff = coefficients.HostWrite();
    int offset = 0;
    for (int k = 0; k < boundary_elements.GetSize(); ++k) {
      const int element = elements[k];
      if (NormalDot(bias, normals, element) >= ValueType(0)) continue;
      inflow[offset] = element;
      coeff[offset] =
          scaling.HostRead()[element] * NormalDot(field, normals, element);
      ++offset;
    }

    const auto& flux = this->space_.GetElement().GetFlux(local_flux);
    DMatrix<ValueType> point_values =
        this->space_.EvaluateFunction(function, flux.GetNodes(),
                                      inflow_elements);
    DMatrix<ValueType> local =
        this->CalcFluxLocalVectors(local_flux, point_values, count);
    ScaleLocalVectorColumns(local, coefficients);
    return this->CreateVector(local, inflow_elements);
  }

  DMatrix<ValueType> ResolveField(const DMatrix<ValueType>& field) const {
    MDECPP_VERIFY(field.GetExtent(0) == this->space_.GetNDims(),
                  "Field dimension mismatch");
    MDECPP_VERIFY(field.GetExtent(1) == 1 ||
                      field.GetExtent(1) == this->GetNMeshElements(),
                  "Field element count mismatch");
    return CopyField(field);
  }

  static DMatrix<ValueType> CopyField(const DMatrix<ValueType>& field) {
    DMatrix<ValueType> result(field.GetShape());
    result = field;
    return result;
  }

  static void ScaleLocalVectorColumns(
      DMatrix<ValueType>& local_vectors,
      const DVector<ValueType>& coefficients) {
    MDECPP_VERIFY(local_vectors.GetExtent(1) == coefficients.GetSize(),
                  "Upwind vector coefficient count mismatch");
    ValueType* values = local_vectors.HostReadWrite();
    const auto& map = local_vectors.GetMap();
    const ValueType* coeff = coefficients.HostRead();
    for (int col = 0; col < local_vectors.GetExtent(1); ++col) {
      for (int row = 0; row < local_vectors.GetExtent(0); ++row) {
        values[map(row, col)] *= coeff[col];
      }
    }
  }

  ValueType FieldValue(const DMatrix<ValueType>& field, int dim,
                       int element) const {
    const int col = field.GetExtent(1) == 1 ? 0 : element;
    return field.HostRead()[field.GetMap()(dim, col)];
  }

  ValueType NormalDot(const DMatrix<ValueType>& field,
                      const DMatrix<ValueType>& normals, int element) const {
    ValueType value = ValueType(0);
    const ValueType* normal = normals.HostRead();
    const auto& normal_map = normals.GetMap();
    for (int d = 0; d < this->space_.GetNDims(); ++d) {
      value += FieldValue(field, d, element) * normal[normal_map(d, element)];
    }
    return value;
  }

  DMatrix<ValueType> FaceNormals(int local_flux) const {
    const auto& mesh = this->space_.GetMesh();
    if constexpr (requires { mesh.ComputeOutwardNormal(local_flux); }) {
      DVector<ValueType> normal = mesh.ComputeOutwardNormal(local_flux);
      DMatrix<ValueType> normals(this->space_.GetNDims(),
                                 this->GetNMeshElements());
      ValueType* out = normals.HostWrite();
      const auto& out_map = normals.GetMap();
      const ValueType* n = normal.HostRead();
      for (int e = 0; e < this->GetNMeshElements(); ++e) {
        for (int d = 0; d < this->space_.GetNDims(); ++d) {
          out[out_map(d, e)] = n[d];
        }
      }
      return normals;
    } else {
      return mesh.ComputeOutwardNormals(local_flux);
    }
  }

  DVector<ValueType> FaceScaling(int local_flux) const {
    DVector<ValueType> face =
        this->space_.GetMesh().ComputeFaceJacobianDeterminants(local_flux);
    DVector<ValueType> element =
        this->space_.GetMesh().ComputeElementJacobianDeterminants();
    DVector<ValueType> result(face.GetSize());
    ValueType* out = result.HostWrite();
    const ValueType* f = face.HostRead();
    const ValueType* e = element.HostRead();
    for (int i = 0; i < result.GetSize(); ++i) {
      MDECPP_VERIFY(e[i] != ValueType(0),
                    "Element Jacobian determinant must be nonzero");
      out[i] = f[i] / e[i];
    }
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_FEM_ASSEMBLY_ASSEMBLY_H_
