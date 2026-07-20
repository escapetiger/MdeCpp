// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/config.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/utility/config.h"

#include <cstdlib>
#include <fstream>
#include <limits>
#include <utility>

#include "generic/core/error.h"
#include "generic/core/string.h"

namespace mdecpp {

ConfigValue::ConfigValue() = default;

ConfigValue::ConfigValue(bool value) : value_(value) {}

ConfigValue::ConfigValue(int value) : value_(value) {}

ConfigValue::ConfigValue(double value) : value_(value) {}

ConfigValue::ConfigValue(const char* value) : value_(std::string(value)) {}

ConfigValue::ConfigValue(std::string value) : value_(std::move(value)) {}

ConfigValue::ConfigValue(const DVector<real_t>& value) : value_(value) {}

ConfigValue::ConfigValue(const DMatrix<real_t>& value) : value_(value) {}

bool ConfigValue::AsBool() const {
  MDECPP_VERIFY(IsBool(), "Configuration value is not bool");
  return std::get<bool>(value_);
}

int ConfigValue::AsInt() const {
  if (IsInt()) {
    return std::get<int>(value_);
  }
  if (IsDouble()) {
    return static_cast<int>(std::get<double>(value_));
  }
  MDECPP_VERIFY(false, "Configuration value is not numeric");
  return 0;
}

double ConfigValue::AsDouble() const {
  if (IsDouble()) {
    return std::get<double>(value_);
  }
  if (IsInt()) {
    return static_cast<double>(std::get<int>(value_));
  }
  MDECPP_VERIFY(false, "Configuration value is not numeric");
  return 0.0;
}

const std::string& ConfigValue::AsString() const {
  MDECPP_VERIFY(IsString(), "Configuration value is not string");
  return std::get<std::string>(value_);
}

const DVector<real_t>& ConfigValue::AsVector() const {
  MDECPP_VERIFY(IsVector(), "Configuration value is not vector");
  return std::get<DVector<real_t>>(value_);
}

const DMatrix<real_t>& ConfigValue::AsMatrix() const {
  MDECPP_VERIFY(IsMatrix(), "Configuration value is not matrix");
  return std::get<DMatrix<real_t>>(value_);
}

ConfigParser::ConfigParser() = default;

void ConfigParser::AddConfig(std::string_view name, ConfigValue default_value,
                             Validator validator) {
  const int index = Find(name);
  Entry entry;
  entry.name = std::string(name);
  entry.value = std::move(default_value);
  entry.validator = std::move(validator);
  Validate(entry);
  if (index >= 0) {
    entries_[static_cast<std::size_t>(index)] = std::move(entry);
  } else {
    entries_.push_back(std::move(entry));
  }
}

const ConfigValue& ConfigParser::GetConfig(std::string_view name) const {
  const int index = Find(name);
  MDECPP_VERIFY(index >= 0, "Configuration option not found");
  return entries_[static_cast<std::size_t>(index)].value;
}

void ConfigParser::SetConfig(std::string_view name, ConfigValue value) {
  const int index = Find(name);
  if (index < 0) {
    AddConfig(name, std::move(value));
    return;
  }

  Entry& entry = entries_[static_cast<std::size_t>(index)];
  ConfigValue old = entry.value;
  entry.value = std::move(value);
#ifdef MDECPP_USE_EXCEPTION
  try {
    Validate(entry);
  } catch (...) {
    entry.value = std::move(old);
    throw;
  }
#else
  Validate(entry);
#endif
  (void)old;
}

void ConfigParser::LoadFromFile(const std::string& filename) {
  std::ifstream input(filename);
  MDECPP_VERIFY(input.good(), "Cannot open configuration file");

  std::string line;
  while (std::getline(input, line)) {
    line = Trim(RemoveComment(line));
    if (line.empty()) {
      continue;
    }

    const std::size_t eq = line.find('=');
    MDECPP_VERIFY(eq != std::string::npos, "Invalid configuration line");
    const std::string key = Trim(line.substr(0, eq));
    const std::string rest = Trim(line.substr(eq + 1));

    if (key == "OPTION") {
      const std::size_t nested_eq = rest.find('=');
      MDECPP_VERIFY(nested_eq != std::string::npos,
                    "Invalid OPTION configuration line");
      const std::string name = Trim(rest.substr(0, nested_eq));
      const std::string value = Trim(rest.substr(nested_eq + 1));
      SetConfig(name, ParseValue(value));
    } else {
      SetConfig(key, ParseValue(rest));
    }
  }
}

const std::string& ConfigParser::GetConfigName(int index) const {
  MDECPP_VERIFY(index >= 0 && index < GetNConfigs(),
                "Configuration index out of range");
  return entries_[static_cast<std::size_t>(index)].name;
}

ConfigValue ConfigParser::ParseValue(const std::string& text) {
  const std::string value = Trim(text);
  if (EqualsIgnoreCase(value, "true")) {
    return ConfigValue(true);
  }
  if (EqualsIgnoreCase(value, "false")) {
    return ConfigValue(false);
  }

  char* end = nullptr;
  const long integer = std::strtol(value.c_str(), &end, 10);
  if (end != nullptr && *end == '\0') {
    MDECPP_VERIFY(integer >= std::numeric_limits<int>::min() &&
                      integer <= std::numeric_limits<int>::max(),
                  "Configuration integer is out of int range");
    return ConfigValue(static_cast<int>(integer));
  }

  end = nullptr;
  const double real = std::strtod(value.c_str(), &end);
  if (end != nullptr && *end == '\0') {
    return ConfigValue(real);
  }
  return ConfigValue(value);
}

int ConfigParser::Find(std::string_view name) const {
  for (std::size_t i = 0; i < entries_.size(); ++i) {
    if (entries_[i].name == name) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

void ConfigParser::Validate(const Entry& entry) {
  if (entry.validator) {
    MDECPP_VERIFY(entry.validator(entry.value),
                  "Configuration parameter is invalid");
  }
}

}  // namespace mdecpp
