// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: visualize/visualizer.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_VISUALIZE_VISUALIZER_H_
#define MDECPP_VISUALIZE_VISUALIZER_H_

#include <cmath>
#include <string>
#include <string_view>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "geometry/orthotope.h"
#include "visualize/database.h"

namespace mdecpp {

template <FloatingPoint T>
class Visualizer {
 public:
  using ValueType = T;

  static constexpr int kInitialized = 0b100;
  static constexpr int kRendering = 0b010;
  static constexpr int kFinalized = 0b001;

  Database<T>& GetDatabase() { return database_; }
  const Database<T>& GetDatabase() const { return database_; }

  int GetDensity() const { return density_; }
  void SetDensity(int density) {
    MDECPP_VERIFY(density >= 0, "Visualization density must be nonnegative");
    density_ = density;
  }

  const DMatrix<T>& GetReferenceNodes() const { return reference_nodes_; }
  int GetStatus() const { return status_; }

  void AddDataset(std::string_view name, DatasetType type) {
    database_.SetDataset(name, Dataset<T>(type));
  }

  void AddDataset(std::string_view name, std::string_view type) {
    database_.SetDataset(name, Dataset<T>(type));
  }

  void AddComponent(std::string_view field, const DVector<int>& components) {
    MDECPP_VERIFY(components.GetSize() > 0,
                  "Visualizer component list must not be empty");
    ComponentEntry entry;
    entry.field = std::string(field);
    entry.components.SetShape(components.GetShape());
    entry.components = components;
    const int index = FindComponent(field);
    if (index >= 0) {
      components_[static_cast<std::size_t>(index)] = entry;
    } else {
      components_.push_back(entry);
    }
  }

  bool HasComponent(std::string_view field) const {
    return FindComponent(field) >= 0;
  }

  const DVector<int>& GetComponents(std::string_view field) const {
    const int index = FindComponent(field);
    MDECPP_VERIFY(index >= 0, "Visualizer component field not found");
    return components_[static_cast<std::size_t>(index)].components;
  }

  int GetNComponentFields() const {
    return static_cast<int>(components_.size());
  }

  bool IsEnabled() const {
    if (density_ <= 0 || components_.empty()) return false;
    for (const auto& entry : components_) {
      if (entry.components.GetSize() > 0) return true;
    }
    return false;
  }

  void SetReferenceNodes(const Orthotope<T>& geometry) {
    MDECPP_VERIFY(density_ > 0,
                  "Visualization density must be positive before nodes are set");
    const int n_dims = geometry.GetNDims();
    const int n_1d = static_cast<int>(
        std::floor(std::pow(static_cast<T>(density_),
                            T(1) / static_cast<T>(n_dims))));
    MDECPP_VERIFY(n_1d > 0, "Visualization density is too small");

    DVector<int> shape(n_dims);
    int* shape_data = shape.HostWrite();
    int n_nodes = 1;
    for (int d = 0; d < n_dims; ++d) {
      shape_data[d] = n_1d;
      n_nodes *= n_1d;
    }

    reference_nodes_.SetShape(DShape<2>(n_dims, n_nodes));
    T* out = reference_nodes_.HostWrite();
    const auto& out_map = reference_nodes_.GetMap();
    const DVector<T>& lower = geometry.GetLow();
    const DVector<T>& upper = geometry.GetHigh();
    const T* a = lower.HostRead();
    const T* b = upper.HostRead();
    for (int node = 0; node < n_nodes; ++node) {
      int remainder = node;
      for (int d = 0; d < n_dims; ++d) {
        const int idx = remainder % n_1d;
        remainder /= n_1d;
        const T h = (b[d] - a[d]) / static_cast<T>(n_1d + 1);
        out[out_map(d, node)] = a[d] + static_cast<T>(idx + 1) * h;
      }
    }
  }

  template <typename MeshT>
  void SetPhysicalNodes(const MeshT& mesh) {
    MDECPP_VERIFY(reference_nodes_.GetSize() > 0,
                  "Visualizer reference nodes are not set");
    DMatrix<T> nodes = mesh.Collocate(reference_nodes_);
    for (int i = 0; i < database_.GetNDatasets(); ++i) {
      Dataset<T>& dataset = database_.GetDataset(database_.GetDatasetName(i));
      if (dataset.GetType() != DatasetType::kFixed) dataset.SetData("x", nodes);
    }
  }

  template <typename SpaceT>
  void UpdateNumeric(std::string_view field, const SpaceT& space,
                     const DMatrix<T>& coefficients,
                     std::string_view dataset_name = "numeric") {
    MDECPP_VERIFY(reference_nodes_.GetSize() > 0,
                  "Visualizer reference nodes are not set");
    if (!database_.HasDataset(dataset_name)) {
      database_.SetDataset(dataset_name, Dataset<T>(DatasetType::kNumeric));
    }
    DMatrix<T> values = space.Eval(reference_nodes_, coefficients);
    database_.GetDataset(dataset_name)
        .SetData(field, SelectComponents(field, values));
  }

  template <typename SpaceT, typename Function>
  void UpdateExact(std::string_view field, const SpaceT& space,
                   const Function& function,
                   std::string_view dataset_name = "exact") {
    MDECPP_VERIFY(reference_nodes_.GetSize() > 0,
                  "Visualizer reference nodes are not set");
    if (!database_.HasDataset(dataset_name)) {
      database_.SetDataset(dataset_name, Dataset<T>(DatasetType::kExact));
    }
    DMatrix<T> values =
        ToFieldMajor(space.EvaluateFunction(function, reference_nodes_),
                     space.GetNMeshElements());
    database_.GetDataset(dataset_name)
        .SetData(field, SelectComponents(field, values));
  }

  template <typename SpaceT, typename Function, typename... Args>
  void UpdateExactWithArgs(std::string_view field, const SpaceT& space,
                           const Function& function,
                           std::string_view dataset_name,
                           const Args&... args) {
    MDECPP_VERIFY(reference_nodes_.GetSize() > 0,
                  "Visualizer reference nodes are not set");
    if (!database_.HasDataset(dataset_name)) {
      database_.SetDataset(dataset_name, Dataset<T>(DatasetType::kExact));
    }
    DMatrix<T> values = ToFieldMajor(
        space.EvaluateFunctionWithArgs(function, reference_nodes_, args...),
        space.GetNMeshElements());
    database_.GetDataset(dataset_name)
        .SetData(field, SelectComponents(field, values));
  }

  void Initialize() { status_ |= kInitialized; }
  void BeginRender() { status_ |= kRendering; }
  void EndRender() { status_ &= ~kRendering; }
  void Finalize() {
    database_.Clear();
    status_ |= kFinalized;
  }

 private:
  struct ComponentEntry {
    std::string field;
    DVector<int> components;
  };

  Database<T> database_;
  int density_ = 0;
  std::vector<ComponentEntry> components_;
  DMatrix<T> reference_nodes_;
  int status_ = 0;

  int FindComponent(std::string_view field) const {
    for (std::size_t i = 0; i < components_.size(); ++i) {
      if (components_[i].field == field) return static_cast<int>(i);
    }
    return -1;
  }

  DMatrix<T> SelectComponents(std::string_view field,
                              const DMatrix<T>& values) const {
    DVector<int> selected;
    const int index = FindComponent(field);
    if (index >= 0) {
      selected.SetShape(components_[static_cast<std::size_t>(index)]
                            .components.GetShape());
      selected = components_[static_cast<std::size_t>(index)].components;
    } else {
      selected.SetShape(DShape<1>(values.GetExtent(0)));
      int* data = selected.HostWrite();
      for (int i = 0; i < selected.GetSize(); ++i) data[i] = i + 1;
    }

    DMatrix<T> result(selected.GetSize(), values.GetExtent(1));
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* in = values.HostRead();
    const auto& in_map = values.GetMap();
    const int* component = selected.HostRead();
    for (int i = 0; i < selected.GetSize(); ++i) {
      MDECPP_VERIFY(component[i] >= 1 && component[i] <= values.GetExtent(0),
                    "Visualizer component index out of range");
      for (int j = 0; j < values.GetExtent(1); ++j) {
        out[out_map(i, j)] = in[in_map(component[i] - 1, j)];
      }
    }
    return result;
  }

  DMatrix<T> ToFieldMajor(const DMatrix<T>& point_values,
                          int n_elements) const {
    const int n_points = reference_nodes_.GetExtent(1);
    MDECPP_VERIFY(point_values.GetExtent(0) == n_points,
                  "Visualizer exact point count mismatch");
    MDECPP_VERIFY(point_values.GetExtent(1) == n_elements,
                  "Visualizer exact element count mismatch");
    DMatrix<T> result(1, n_points * n_elements);
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* values = point_values.HostRead();
    const auto& value_map = point_values.GetMap();
    for (int e = 0; e < n_elements; ++e) {
      for (int p = 0; p < n_points; ++p) {
        out[out_map(0, e * n_points + p)] = values[value_map(p, e)];
      }
    }
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_VISUALIZE_VISUALIZER_H_
