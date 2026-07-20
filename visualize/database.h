// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: visualize/database.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_VISUALIZE_DATABASE_H_
#define MDECPP_VISUALIZE_DATABASE_H_

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/string.h"
#include "visualize/dataset.h"

namespace mdecpp {

template <FloatingPoint T>
class Database {
 public:
  using DatasetType = Dataset<T>;

  int GetNDatasets() const { return static_cast<int>(datasets_.size()); }
  bool IsEmpty() const { return datasets_.empty(); }

  bool HasDataset(std::string_view name) const {
    return FindDataset(name) >= 0;
  }

  const std::string& GetDatasetName(int index) const {
    MDECPP_VERIFY(index >= 0 && index < GetNDatasets(),
                  "Database dataset index out of range");
    return datasets_[static_cast<std::size_t>(index)].name;
  }

  void SetDataset(std::string_view name, const Dataset<T>& dataset) {
    const int index = FindDataset(name);
    if (index >= 0) {
      datasets_[static_cast<std::size_t>(index)].dataset = dataset;
      return;
    }
    datasets_.push_back({std::string(name), dataset});
  }

  Dataset<T>& GetDataset(std::string_view name) {
    const int index = FindDataset(name);
    MDECPP_VERIFY(index >= 0, "Database dataset not found");
    return datasets_[static_cast<std::size_t>(index)].dataset;
  }

  const Dataset<T>& GetDataset(std::string_view name) const {
    const int index = FindDataset(name);
    MDECPP_VERIFY(index >= 0, "Database dataset not found");
    return datasets_[static_cast<std::size_t>(index)].dataset;
  }

  bool TryGetDataset(std::string_view name, Dataset<T>& dataset) const {
    const int index = FindDataset(name);
    if (index < 0) return false;
    dataset = datasets_[static_cast<std::size_t>(index)].dataset;
    return true;
  }

  void Clear() { datasets_.clear(); }

  Database<T> GroupBy(std::string_view variable) const {
    const auto split = SplitComponentVariable(variable);
    const std::string_view field_name = split.first;
    const int component = split.second;
    Database<T> result;
    for (const auto& entry : datasets_) {
      const Dataset<T>& dataset = entry.dataset;
      if (!dataset.HasField(field_name)) continue;
      const DMatrix<T>& values = dataset.GetData(field_name);
      if (values.GetExtent(0) < component) continue;

      Dataset<T> grouped(dataset.GetType());
      DMatrix<T> component_values(1, values.GetExtent(1));
      T* out = component_values.HostWrite();
      const auto& out_map = component_values.GetMap();
      const T* in = values.HostRead();
      const auto& in_map = values.GetMap();
      for (int j = 0; j < values.GetExtent(1); ++j) {
        out[out_map(0, j)] = in[in_map(component - 1, j)];
      }
      grouped.SetData("u", component_values);
      if (dataset.HasField("x")) grouped.SetData("x", dataset.GetData("x"));
      if (dataset.HasField("v")) grouped.SetData("v", dataset.GetData("v"));
      result.SetDataset(entry.name, grouped);
    }
    return result;
  }

 private:
  struct Entry {
    std::string name;
    Dataset<T> dataset;
  };

  std::vector<Entry> datasets_;

  int FindDataset(std::string_view name) const {
    for (std::size_t i = 0; i < datasets_.size(); ++i) {
      if (datasets_[i].name == name) return static_cast<int>(i);
    }
    return -1;
  }

  static std::pair<std::string_view, int> SplitComponentVariable(
      std::string_view variable) {
    MDECPP_VERIFY(!variable.empty(), "Variable name must not be empty");
    std::size_t suffix_begin = variable.size();
    while (suffix_begin > 0 && IsDigitAscii(variable[suffix_begin - 1])) {
      --suffix_begin;
    }
    MDECPP_VERIFY(suffix_begin > 0 && suffix_begin < variable.size(),
                  "Variable name must have a field prefix and component index");
    const int component = ParsePositiveInt(variable.substr(suffix_begin));
    MDECPP_VERIFY(component > 0, "Component index must be one-based positive");
    return {variable.substr(0, suffix_begin), component};
  }
};

}  // namespace mdecpp

#endif  // MDECPP_VISUALIZE_DATABASE_H_
