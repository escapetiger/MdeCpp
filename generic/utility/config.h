// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/config.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_CONFIG_PARSER_H_
#define MDECPP_CONFIG_PARSER_H_

#include <functional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "generic/array/marray.h"

namespace mdecpp {

class ConfigValue {
 public:
  using Storage = std::variant<std::monostate, bool, int, double, std::string,
                               DVector<real_t>, DMatrix<real_t>>;

  ConfigValue();
  ConfigValue(bool value);
  ConfigValue(int value);
  ConfigValue(double value);
  ConfigValue(const char* value);
  ConfigValue(std::string value);
  ConfigValue(const DVector<real_t>& value);
  ConfigValue(const DMatrix<real_t>& value);

  bool IsEmpty() const { return std::holds_alternative<std::monostate>(value_); }
  bool IsBool() const { return std::holds_alternative<bool>(value_); }
  bool IsInt() const { return std::holds_alternative<int>(value_); }
  bool IsDouble() const { return std::holds_alternative<double>(value_); }
  bool IsString() const { return std::holds_alternative<std::string>(value_); }
  bool IsVector() const { return std::holds_alternative<DVector<real_t>>(value_); }
  bool IsMatrix() const { return std::holds_alternative<DMatrix<real_t>>(value_); }
  bool IsNumeric() const { return IsInt() || IsDouble(); }

  bool AsBool() const;

  int AsInt() const;

  double AsDouble() const;

  const std::string& AsString() const;

  const DVector<real_t>& AsVector() const;

  const DMatrix<real_t>& AsMatrix() const;

 private:
  Storage value_;
};

class ConfigParser {
 public:
  using Validator = std::function<bool(const ConfigValue&)>;

  ConfigParser();

  void AddConfig(std::string_view name, ConfigValue default_value = {},
                 Validator validator = {});

  bool HasConfig(std::string_view name) const { return Find(name) >= 0; }

  const ConfigValue& GetConfig(std::string_view name) const;

  void SetConfig(std::string_view name, ConfigValue value);

  void LoadFromFile(const std::string& filename);

  int GetNConfigs() const { return static_cast<int>(entries_.size()); }

  const std::string& GetConfigName(int index) const;

  static ConfigValue ParseValue(const std::string& text);

 private:
  struct Entry {
    std::string name;
    ConfigValue value;
    Validator validator;
  };

  std::vector<Entry> entries_;

  int Find(std::string_view name) const;

  static void Validate(const Entry& entry);
};

}  // namespace mdecpp

#endif  // MDECPP_CONFIG_PARSER_H_
