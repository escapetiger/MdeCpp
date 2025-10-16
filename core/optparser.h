// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: core/optparser.h
// Author: Yi Cai
// ============================================================================

#ifndef CORE_OPTPARSER_H_
#define CORE_OPTPARSER_H_

#include <algorithm>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#include <utility>
#include <cstring>

#include "core/globals.h"
#include "core/casts.h"
#include "core/error.h"

namespace mde {

enum OptionType { kOptional = 0, kRequired = 1 };

class Option {
 public:
  Option(const char* short_name, const std::string& long_name,
         const std::string& description);

  virtual ~Option() = default;

  const std::string& LongName() const { return long_name_; }

  const char* ShortName() const { return short_name_; }

  const std::string& Description() const { return description_; }

  int Attribute() { return attribute_; }

  void SetAttribute(int attribute) { attribute_ = attribute; }

  bool IsSet() const { return is_set_; }

  virtual void Parse(const std::string& value) = 0;

  virtual bool GetDefault(std::stringstream& s) const = 0;

  virtual std::string Value() const = 0;

 protected:
  static constexpr int kMaxShortNameLength = 5;
  char short_name_[kMaxShortNameLength];
  std::string long_name_;
  std::string description_;
  int attribute_;
  bool is_set_;
};

template <typename T>
class Variable : public Option {
 public:
  Variable(const char* short_name, const std::string& long_name,
           const std::string& description);

  Variable(const char* short_name, const std::string& long_name,
           const std::string& description, T default_value,
           T* assign_to = nullptr);

  void Parse(const std::string& value) override;

  void AssignTo(T* assign_to);

  bool HasDefault() const { return (default_ != nullptr); }

  bool GetDefault(std::stringstream& s) const;

  void SetDefault(const T& value);

  void SetValue(const T& value);

  std::string Value() const override;

 private:
  T* assign_to_;
  std::unique_ptr<T> default_;
  T value_;

  void UpdateReference();
};

class Switch : public Variable<bool> {
 public:
  Switch(const char* short_name, const std::string& long_name,
         const std::string& description, bool* assign_to = nullptr)
      : Variable<bool>(short_name, long_name, description, false, assign_to) {}

  void SetDefault(const bool&) = delete;

  void Parse(const std::string&) override;

  std::string Value() const override {
    return StaticCast<bool, std::string>(this->is_set_);
  }
};

class OptionParser {
 private:
  enum { kUsage = 0, kHelp = 1 };

 public:
  explicit OptionParser(const std::string& description = "")
      : description_(description) {}

  template <typename T, int A, typename... Ts>
  std::shared_ptr<T> Add(Ts&&... params);

  template <typename T, typename... Ts>
  std::shared_ptr<T> Add(Ts&&... params);

  void Parse(int argc, const char* argv[]);

  void Parse(const std::string& filename);

  template <typename T>
  std::shared_ptr<T> GetOption(const char* short_name) const;

  template <typename T>
  std::shared_ptr<T> GetOption(const std::string& long_name) const;

  void PrintHelp(std::ostream& os = mde::mout) const { os << Message(kHelp); }

  void PrintUsage(std::ostream& os = mde::mout) const { os << Message(kUsage); }

 private:
  std::vector<std::shared_ptr<Option>> options_;
  std::string description_;

  std::shared_ptr<Option> FindOption(const char* short_name) const;

  std::shared_ptr<Option> FindOption(const std::string& long_name) const;

  void SetOption(const char* short_name, const std::string& value);

  void SetOption(const std::string& long_name, const std::string& value);

  void CheckRequiredOptions() const;

  std::string Trim(const std::string& str) const;

  std::string Message(int level) const;

  std::string OptionToHelp(std::shared_ptr<Option> option) const;

  std::string OptionToUsage(std::shared_ptr<Option> option) const;
};

template <typename T>
Variable<T>::Variable(const char* short_name, const std::string& long_name,
                      const std::string& description)
    : Option(short_name, long_name, description),
      assign_to_(nullptr),
      default_(nullptr) {}

template <typename T>
Variable<T>::Variable(const char* short_name, const std::string& long_name,
                      const std::string& description, T default_value,
                      T* assign_to)
    : Option(short_name, long_name, description), assign_to_(assign_to) {
  MDE_ASSERT(this->attribute_ != kRequired,
             "default value should not be set for a required option");
  SetDefault(default_value);
}

template <typename T>
inline void Variable<T>::Parse(const std::string& value) {
  this->is_set_ = true;
  SetValue(StaticCast<std::string, T>(value));
}

template <typename T>
inline void Variable<T>::AssignTo(T* assign_to) {
  assign_to_ = assign_to;
  UpdateReference();
}

template <typename T>
inline bool Variable<T>::GetDefault(std::stringstream& s) const {
  if (!HasDefault()) return false;
  s << *default_;
  return true;
}

template <typename T>
inline void Variable<T>::SetDefault(const T& value) {
  default_.reset(new T);
  *default_ = value;
  value_ = value;
  UpdateReference();
}

template <typename T>
inline void Variable<T>::SetValue(const T& value) {
  value_ = value;
  UpdateReference();
}

template <typename T>
inline std::string Variable<T>::Value() const {
  std::stringstream s;
  s << value_;
  return s.str();
}

template <typename T>
inline void Variable<T>::UpdateReference() {
  if (assign_to_) {
    if (!IsSet() && HasDefault()) {
      *assign_to_ = *default_;
    } else if (IsSet()) {
      *assign_to_ = value_;
    }
  }
}

inline void Switch::Parse(const std::string&) {
  this->is_set_ = true;
  SetValue(true);
}

template <typename T, int A, typename... Ts>
std::shared_ptr<T> OptionParser::Add(Ts&&... params) {
  auto option = std::make_shared<T>(std::forward<Ts>(params)...);
  option->SetAttribute(A);

  for (const auto& existing_option : options_) {
    bool short_name_conflict =
        std::strcmp(existing_option->ShortName(), option->ShortName()) == 0;
    bool long_name_conflict = existing_option->LongName() == option->LongName();
    MDE_ASSERT(!(short_name_conflict || long_name_conflict),
               "option with the same short or long name already exists.");
  }

  options_.push_back(option);
  return option;
}

template <typename T, typename... Ts>
std::shared_ptr<T> OptionParser::Add(Ts&&... params) {
  auto option = std::make_shared<T>(std::forward<Ts>(params)...);

  for (const auto& existing_option : options_) {
    bool short_name_conflict =
        std::strcmp(existing_option->ShortName(), option->ShortName()) == 0;
    bool long_name_conflict = existing_option->LongName() == option->LongName();
    MDE_ASSERT(!(short_name_conflict || long_name_conflict),
               "option with the same short or long name already exists.");
  }

  options_.push_back(option);
  return option;
}

template <typename T>
std::shared_ptr<T> OptionParser::GetOption(const char* short_name) const {
  std::shared_ptr<Option> option = FindOption(short_name);
  MDE_ASSERT(option, "option not found: " << short_name);
  auto result = DynamicCast<Option, T>(option);
  MDE_ASSERT(result, "fail to cast option to " << typeid(T).name() << ": "
                                               << short_name);
  return result;
}

template <typename T>
std::shared_ptr<T> OptionParser::GetOption(const std::string& long_name) const {
  std::shared_ptr<Option> option = FindOption(long_name);
  MDE_ASSERT(option, "option not found: " << long_name);
  auto result = DynamicCast<Option, T>(option);
  MDE_ASSERT(result, "fail to cast option to " << typeid(T).name() << ": "
                                               << long_name);
  return result;
}

}  // namespace mde

#endif  // CORE_OPTPARSER_H_
