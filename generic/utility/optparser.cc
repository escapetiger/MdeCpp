// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/optparser.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "generic/utility/optparser.h"

namespace mdecpp {

Option::Option(const char* short_name, const std::string& long_name,
               const std::string& description)
    : long_name_(long_name),
      description_(description),
      attribute_(kOptional),
      is_set_(false) {
  std::strncpy(short_name_, short_name, kMaxShortNameLength - 1);
  short_name_[kMaxShortNameLength - 1] = '\0';
}

void OptionParser::Parse(int argc, const char* argv[]) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg.rfind("--", 0) == 0) {
      std::string key = arg.substr(2);
      std::string value =
          (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "";
      SetOption(key, value);
    } else if (arg.rfind("-", 0) == 0) {
      std::string key = arg.substr(1);
      std::string value =
          (i + 1 < argc && argv[i + 1][0] != '-') ? argv[++i] : "";
      SetOption(key.c_str(), value);
    }
  }
  CheckRequiredOptions();
}

void OptionParser::Parse(const std::string& filename) {
  std::ifstream file(filename);
  MDECPP_ASSERT(file.is_open(), "Unable to open INI file: " << filename);
  std::string line;
  while (std::getline(file, line)) {
    line = Trim(line);
    if (line.empty() || (line.rfind(';', 0) == 0) ||
        (line.rfind('#', 0) == 0)) {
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

std::shared_ptr<Option> OptionParser::FindOption(const char* short_name) const {
  for (const auto& option : options_) {
    if (std::strcmp(option->GetShortName(), short_name) == 0) {
      return option;
    }
  }
  return nullptr;
}

std::shared_ptr<Option> OptionParser::FindOption(
    const std::string& long_name) const {
  for (const auto& option : options_) {
    if (option->GetLongName() == long_name) {
      return option;
    }
  }
  return nullptr;
}

void OptionParser::SetOption(const char* short_name, const std::string& value) {
  auto option = FindOption(short_name);
  MDECPP_ASSERT(option, "option not found: " << std::string(short_name));
  if (option) option->Parse(value);
}

void OptionParser::SetOption(const std::string& long_name,
                             const std::string& value) {
  auto option = FindOption(long_name);
  MDECPP_ASSERT(option, "option not found: " << long_name);
  if (option) option->Parse(value);
}

void OptionParser::CheckRequiredOptions() const {
  for (const auto& option : options_) {
    MDECPP_ASSERT(option->GetAttribute() != kRequired || option->IsSet(),
                  "required option not provided: " << option->GetLongName());
  }
}

std::string OptionParser::Trim(const std::string& str) const {
  const char* whitespace = " \t\n\r\f\v";
  size_t start = str.find_first_not_of(whitespace);
  size_t end = str.find_last_not_of(whitespace);
  return (start == std::string::npos || end == std::string::npos)
             ? ""
             : str.substr(start, end - start + 1);
}

std::string OptionParser::Message(int level) const {
  std::stringstream s;
  if (!description_.empty()) s << description_ << ":\n";

  size_t option_right_margin(40);
  const size_t max_decsription_left_margin(80);

  if (level == kHelp) {
    for (const auto& option : options_) {
      option_right_margin =
          std::max(option_right_margin, OptionToHelp(option).size() + 2);
    }
  } else if (level == kUsage) {
    for (const auto& option : options_) {
      option_right_margin =
          std::max(option_right_margin, OptionToUsage(option).size() + 2);
    }
  }
  option_right_margin =
      std::min(max_decsription_left_margin - 2, option_right_margin);

  for (const auto& option : options_) {
    std::string option_str;
    if (level == kHelp) {
      option_str = OptionToHelp(option);
    } else if (level == kUsage) {
      option_str = OptionToUsage(option);
    }
    if (option_str.size() < option_right_margin) {
      option_str.resize(option_right_margin, ' ');
    } else {
      option_str += "\n" + std::string(option_right_margin, ' ');
    }
    s << option_str;

#define MAX_NUM_LINES 500
    std::string line;
    std::string lines[MAX_NUM_LINES];
    int offset = 0;
    std::stringstream description(option->GetDescription());
    while (std::getline(description, line, '\n')) lines[offset++] = line;

    std::string empty(option_right_margin, ' ');
    for (int n = 0; n < offset; ++n) {
      if (n > 0) s << "\n" << empty;
      s << lines[n];
    }
    s << "\n";
#undef MAX_NUM_LINES
  }
  return s.str();
}

std::string OptionParser::OptionToHelp(std::shared_ptr<Option> option) const {
  std::stringstream line;
  if (std::strlen(option->GetShortName()) > 0) {
    line << "  -" << option->GetShortName();
    if (!option->GetLongName().empty()) line << ", ";
  } else {
    line << "  ";
  }
  if (!option->GetLongName().empty()) line << "--" << option->GetLongName();

  if (option->GetAttribute() == kRequired) {
    line << " (required)";
  } else if (option->GetAttribute() == kOptional) {
    line << " (optional";
    std::stringstream default_s;
    if (option->GetDefault(default_s)) {
      line << ", default=" << default_s.str();
    }
    line << ")";
  }

  return line.str();
}

std::string OptionParser::OptionToUsage(std::shared_ptr<Option> option) const {
  std::stringstream line;

  line << "  " << option->GetLongName() << " ";

  if (DynamicCast<Option, Variable<int>>(option.get())) {
    line << "(int)";
  } else if (DynamicCast<Option, Variable<float>>(option.get())) {
    line << "(float)";
  } else if (DynamicCast<Option, Variable<double>>(option.get())) {
    line << "(double)";
  } else if (DynamicCast<Option, Variable<std::string>>(option.get())) {
    line << "(string)";
  } else if (DynamicCast<Option, Variable<bool>>(option.get())) {
    line << "(bool)";
  }

  std::stringstream value;
  if (option->IsSet()) {
    value << option->GetValue();
  } else {
    if (!option->GetDefault(value)) value << "n/a";
  }

  line << " = " << value.str();
  return line.str();
}

}  // namespace mdecpp
