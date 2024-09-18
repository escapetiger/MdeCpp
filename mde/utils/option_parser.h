/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-08-28
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-08-28
 */

#ifndef MDE_UTILS_OPTION_PARSER_H_
#define MDE_UTILS_OPTION_PARSER_H_

#include <algorithm>
#include <cassert>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mde {

namespace internal {

template <typename _T>
concept valid_variable =
    std::integral<_T> || std::floating_point<_T> ||
    std::same_as<_T, std::string> || std::same_as<_T, bool>;

template <typename _T> _T from_string(const std::string& s);

template <> inline int from_string<int>(const std::string& s) {
  return std::stoi(s);
}

template <> inline float from_string<float>(const std::string& s) {
  return std::stof(s);
}

template <> inline double from_string<double>(const std::string& s) {
  return std::stod(s);
}

template <> inline std::string from_string<std::string>(const std::string& s) {
  return s;
}

template <> inline bool from_string<bool>(const std::string& s) {
  return !s.empty();
}

}  // namespace internal

enum class AttributeType { kOptional = 0, kRequired = 1 };

class Option {
 public:
  Option(char short_name, const std::string& long_name,
         const std::string& description)
      : short_name_(short_name),
        long_name_(long_name),
        description_(description),
        attribute_(AttributeType::kOptional),
        is_set_(false) {}

  virtual ~Option() = default;

  const std::string& LongName() const { return long_name_; }

  char ShortName() const { return short_name_; }

  const std::string& Description() const { return description_; }

  AttributeType Attribute() { return attribute_; }

  void SetAttribute(AttributeType attribute) { attribute_ = attribute; }

  bool IsSet() const { return is_set_; }

  virtual void Parse(const std::string& value) = 0;

  virtual bool GetDefault(std::stringstream& s) const = 0;

  virtual std::string Value() const = 0;

 protected:
  char short_name_;
  std::string long_name_;
  std::string description_;
  AttributeType attribute_;
  bool is_set_;
};

template <internal::valid_variable _T> class Variable : public Option {
 public:
  Variable(char short_name, const std::string& long_name,
           const std::string& description)
      : Option(short_name, long_name, description),
        assign_to_(nullptr),
        default_(nullptr) {}

  Variable(char short_name, const std::string& long_name,
           const std::string& description, _T default_value,
           _T* assign_to = nullptr)
      : Option(short_name, long_name, description), assign_to_(assign_to) {
    assert((this->attribute_ != AttributeType::kRequired) &&
           "default value should not be set for a required option");
    SetDefault(default_value);
  }

  void Parse(const std::string& value) override {
    SetValue(internal::from_string<_T>(value));
    this->is_set_ = true;
  }

  void AssignTo(_T* assign_to) {
    assign_to_ = assign_to;
    UpdateReference();
  }

  bool HasDefault() const { return (default_ != nullptr); }

  bool GetDefault(std::stringstream& s) const {
    if (!HasDefault()) return false;
    s << *default_;
    return true;
  }

  void SetDefault(const _T& value) {
    default_.reset(new _T);
    *default_ = value;
    UpdateReference();
  }

  void SetValue(const _T& value) {
    value_ = value;
    UpdateReference();
  }

  std::string Value() const override {
    std::stringstream s;
    s << value_;
    return s.str();
  }

 private:
  _T* assign_to_;
  std::unique_ptr<_T> default_;
  _T value_;

  void UpdateReference() {
    if (assign_to_) {
      if (!IsSet() && HasDefault()) {
        *assign_to_ = *default_;
      } else if (IsSet()) {
        *assign_to_ = value_;
      }
    }
  }
};

class Switch : public Variable<bool> {
 public:
  Switch(char short_name, const std::string& long_name,
         const std::string& description, bool* assign_to = nullptr)
      : Variable<bool>(short_name, long_name, description, false, assign_to) {}

  void SetDefault(const bool&) = delete;

  void Parse(const std::string&) override {
    SetValue(true);
    this->is_set_ = true;
  }

  std::string Value() const override {
    return std::to_string(static_cast<int>(this->is_set_));
  }
};

class OptionParser {
 private:
  enum class MessageLevel { kUsage, kHelp };

  struct OptionHash {
    std::size_t operator()(const std::shared_ptr<Option>& option) const {
      return std::hash<std::string>()(option->LongName()) ^
             std::hash<char>()(option->ShortName());
    }
  };

  struct OptionEqual {
    bool operator()(const std::shared_ptr<Option>& lhs,
                    const std::shared_ptr<Option>& rhs) const {
      return lhs->ShortName() == rhs->ShortName() ||
             lhs->LongName() == rhs->LongName();
    }
  };

 public:
  explicit OptionParser(const std::string& description = "")
      : description_(description) {}

  template <typename _T, AttributeType _A, typename... _Ts>
  std::shared_ptr<_T> Add(_Ts&&... params) {
    auto option = std::make_shared<_T>(std::forward<_Ts>(params)...);
    option->SetAttribute(_A);
    if (!options_.insert(option).second) {
      throw std::runtime_error(
          "Option with the same short or long name already exists.");
    }
    return option;
  }

  template <typename _T, typename... _Ts>
  std::shared_ptr<_T> Add(_Ts&&... params) {
    auto option = std::make_shared<_T>(std::forward<_Ts>(params)...);
    if (!options_.insert(option).second) {
      throw std::runtime_error(
          "Option with the same short or long name already exists.");
    }
    return option;
  }

  void Parse(int argc, const char* argv[]) {
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg.starts_with("--")) {
        std::string key = arg.substr(2);
        std::string value =
            (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "";
        SetOption(key, value);
      } else if (arg.starts_with("-")) {
        char key = arg[1];
        std::string value =
            (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "";
        SetOption(key, value);
      }
    }
    CheckRequiredOptions();
  }

  void Parse(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
      throw std::runtime_error("Unable to open INI file: " + filename);
    }

    std::string line;
    while (std::getline(file, line)) {
      line = Trim(line);
      if (line.empty() || line.starts_with(';')) {
        continue;
      }
      auto pos = line.find('=');
      if (pos != std::string::npos) {
        std::string key = Trim(line.substr(0, pos));
        std::string value = Trim(line.substr(pos + 1));
        SetOption(key, value);
      }
    }
    CheckRequiredOptions();
  }

  template <typename _T> std::shared_ptr<_T> GetOption(char short_name) const {
    std::shared_ptr<Option> option = FindOption(short_name);
    if (!option)
      throw std::invalid_argument("option not found: " +
                                  std::string(1, short_name));
    auto result = std::dynamic_pointer_cast<_T>(option);
    if (!result)
      throw std::invalid_argument("cannot cast option to " +
                                  std::string(typeid(_T).name()) + ": " +
                                  std::string(1, short_name));
    return result;
  }

  template <typename _T>
  std::shared_ptr<_T> GetOption(const std::string& long_name) const {
    std::shared_ptr<Option> option = FindOption(long_name);
    if (!option) throw std::invalid_argument("option not found: " + long_name);
    auto result = std::dynamic_pointer_cast<_T>(option);
    if (!result)
      throw std::invalid_argument("cannot cast option to " +
                                  std::string(typeid(_T).name()) + ": " +
                                  long_name);
    return result;
  }

  void PrintHelp(std::ostream& os = std::cout) const {
    os << Message(MessageLevel::kHelp);
  }

  void PrintUsage(std::ostream& os = std::cout) const {
    os << Message(MessageLevel::kUsage);
  }

 private:
  std::unordered_set<std::shared_ptr<Option>, OptionHash, OptionEqual> options_;
  std::string description_;

  std::shared_ptr<Option> FindOption(char short_name) const {
    for (const auto& option : options_) {
      if (option->ShortName() == short_name) {
        return option;
      }
    }
    return nullptr;
  }

  std::shared_ptr<Option> FindOption(const std::string& long_name) const {
    for (const auto& option : options_) {
      if (option->LongName() == long_name) {
        return option;
      }
    }
    return nullptr;
  }

  void SetOption(char short_name, const std::string& value) {
    auto option = FindOption(short_name);
    if (!option) throw std::runtime_error("Option not found: " + short_name);
    option->Parse(value);
  }

  void SetOption(const std::string& long_name, const std::string& value) {
    auto option = FindOption(long_name);
    if (!option) throw std::runtime_error("Option not found: " + long_name);
    option->Parse(value);
  }

  void CheckRequiredOptions() const {
    for (const auto& option : options_) {
      if (option->Attribute() == AttributeType::kRequired && !option->IsSet()) {
        throw std::runtime_error("Required option not provided: " +
                                 option->LongName());
      }
    }
  }

  std::string Trim(const std::string& str) const {
    const char* whitespace = " \t\n\r\f\v";
    size_t start = str.find_first_not_of(whitespace);
    size_t end = str.find_last_not_of(whitespace);
    return (start == std::string::npos || end == std::string::npos)
               ? ""
               : str.substr(start, end - start + 1);
  }

  std::string Message(MessageLevel level) const {
    std::stringstream s;
    s << '\n';
    if (!description_.empty()) s << description_ << ":\n";

    size_t option_right_margin(40);
    const size_t max_decsription_left_margin(80);

    if (level == MessageLevel::kHelp) {
      for (const auto& option : options_) {
        option_right_margin =
            std::max(option_right_margin, OptionToHelp(option).size() + 2);
      }
    } else if (level == MessageLevel::kUsage) {
      for (const auto& option : options_) {
        option_right_margin =
            std::max(option_right_margin, OptionToUsage(option).size() + 2);
      }
    }
    option_right_margin =
        std::min(max_decsription_left_margin - 2, option_right_margin);

    for (const auto& option : options_) {
      std::string option_str;
      if (level == MessageLevel::kHelp) {
        option_str = OptionToHelp(option);
      } else if (level == MessageLevel::kUsage) {
        option_str = OptionToUsage(option);
      }
      if (option_str.size() < option_right_margin) {
        option_str.resize(option_right_margin, ' ');
      } else {
        option_str += "\n" + std::string(option_right_margin, ' ');
      }
      s << option_str;

      std::string line;
      std::vector<std::string> lines;
      std::stringstream description(option->Description());
      while (std::getline(description, line, '\n')) lines.push_back(line);

      std::string empty(option_right_margin, ' ');
      for (size_t n = 0; n < lines.size(); ++n) {
        if (n > 0) s << "\n" << empty;
        s << lines[n];
      }
      s << "\n";
    }

    return s.str();
  }

  std::string OptionToHelp(std::shared_ptr<Option> option) const {
    std::stringstream line;
    if (option->ShortName() != 0) {
      line << "  -" << option->ShortName();
      if (!option->LongName().empty()) line << ", ";
    } else {
      line << "  ";
    }
    if (!option->LongName().empty()) line << "--" << option->LongName();

    if (option->Attribute() == AttributeType::kRequired) {
      line << " (required)";
    } else if (option->Attribute() == AttributeType::kOptional) {
      line << " (optional";
      std::stringstream default_s;
      if (option->GetDefault(default_s)) {
        line << ", default=" << default_s.str();
      }
      line << ")";
    }

    return line.str();
  }

  std::string OptionToUsage(std::shared_ptr<Option> option) const {
    std::stringstream line;

    line << "  " << option->LongName() << " ";

    if (dynamic_cast<Variable<int>*>(option.get())) {
      line << "(int)";
    } else if (dynamic_cast<Variable<float>*>(option.get())) {
      line << "(float)";
    } else if (dynamic_cast<Variable<double>*>(option.get())) {
      line << "(double)";
    } else if (dynamic_cast<Variable<std::string>*>(option.get())) {
      line << "(string)";
    } else if (dynamic_cast<Variable<bool>*>(option.get())) {
      line << "(bool)";
    }

    std::stringstream value;
    if (option->IsSet()) {
      value << option->Value();
    } else {
      if (!option->GetDefault(value)) value << "n/a";
    }

    line << " = " << value.str();
    return line.str();
  }
};

}  // namespace mde

#endif  // MDE_UTILS_OPTION_PARSER_H_
