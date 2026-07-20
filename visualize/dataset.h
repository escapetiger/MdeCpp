// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: visualize/dataset.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_VISUALIZE_DATASET_H_
#define MDECPP_VISUALIZE_DATASET_H_

#include <string>
#include <string_view>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/string.h"

namespace mdecpp {

enum class DatasetType {
  kFixed = 0,
  kExact = 1,
  kNumeric = 2,
};

inline DatasetType DatasetTypeFromName(std::string_view name) {
  if (EqualsIgnoreCase(name, "fixed")) {
    return DatasetType::kFixed;
  }
  if (EqualsIgnoreCase(name, "exact")) {
    return DatasetType::kExact;
  }
  if (EqualsIgnoreCase(name, "numeric") || EqualsIgnoreCase(name, "numerical")) {
    return DatasetType::kNumeric;
  }
  MDECPP_VERIFY(false, "Unknown dataset type name");
  return DatasetType::kNumeric;
}

inline std::string_view DatasetTypeName(DatasetType type) {
  switch (type) {
    case DatasetType::kFixed:
      return "fixed";
    case DatasetType::kExact:
      return "exact";
    case DatasetType::kNumeric:
      return "numeric";
  }
  MDECPP_VERIFY(false, "Unknown dataset type");
  return "numeric";
}

template <FloatingPoint T>
class Dataset {
 public:
  using ValueType = T;

  Dataset() = default;
  explicit Dataset(DatasetType type) : type_(type) {}
  explicit Dataset(std::string_view type) : type_(DatasetTypeFromName(type)) {}

  DatasetType GetType() const { return type_; }
  std::string_view GetTypeName() const { return DatasetTypeName(type_); }
  void SetType(DatasetType type) { type_ = type; }
  void SetType(std::string_view type) { type_ = DatasetTypeFromName(type); }

  int GetNFields() const { return static_cast<int>(fields_.size()); }
  bool IsEmpty() const { return fields_.empty(); }

  bool HasField(std::string_view name) const {
    return FindField(name) >= 0;
  }

  const std::string& GetFieldName(int index) const {
    MDECPP_VERIFY(index >= 0 && index < GetNFields(),
                  "Dataset field index out of range");
    return fields_[static_cast<std::size_t>(index)].name;
  }

  void SetData(std::string_view name, const DMatrix<T>& data) {
    const int index = FindField(name);
    if (index >= 0) {
      auto& field = fields_[static_cast<std::size_t>(index)];
      field.data.SetShape(data.GetShape());
      field.data = data;
      return;
    }
    Field field;
    field.name = std::string(name);
    field.data.SetShape(data.GetShape());
    field.data = data;
    fields_.push_back(field);
  }

  const DMatrix<T>& GetData(std::string_view name) const {
    const int index = FindField(name);
    MDECPP_VERIFY(index >= 0, "Dataset field not found");
    return fields_[static_cast<std::size_t>(index)].data;
  }

  DMatrix<T>& GetData(std::string_view name) {
    const int index = FindField(name);
    MDECPP_VERIFY(index >= 0, "Dataset field not found");
    return fields_[static_cast<std::size_t>(index)].data;
  }

  bool TryGetData(std::string_view name, DMatrix<T>& data) const {
    const int index = FindField(name);
    if (index < 0) return false;
    const DMatrix<T>& source = fields_[static_cast<std::size_t>(index)].data;
    data.SetShape(source.GetShape());
    data = source;
    return true;
  }

  void ClearData() { fields_.clear(); }

 private:
  struct Field {
    std::string name;
    DMatrix<T> data;
  };

  DatasetType type_ = DatasetType::kNumeric;
  std::vector<Field> fields_;

  int FindField(std::string_view name) const {
    for (std::size_t i = 0; i < fields_.size(); ++i) {
      if (fields_[i].name == name) return static_cast<int>(i);
    }
    return -1;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_VISUALIZE_DATASET_H_
