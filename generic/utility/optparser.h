// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: generic/optparser.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_OPTPARSER_H_
#define MDECPP_OPTPARSER_H_

/// @file optparser.h
/// @brief Command-line option parsing framework
///
/// This module provides a flexible option parsing system for command-line
/// arguments and configuration files. Features include:
/// - Short (-x) and long (--option) option names
/// - Required and optional parameters
/// - Default values for optional parameters
/// - Type-safe option values (int, float, double, string, bool)
/// - Boolean switches (flags)
/// - Automatic help and usage messages
/// - Configuration file parsing
/// - Reference binding for automatic variable updates
///
/// @par Example - Basic usage:
/// @code
/// mdecpp::OptionParser parser("My program description");
///
/// // Add required option
/// auto nx = parser.Add<mdecpp::Variable<int>, mdecpp::kRequired>(
///   "-nx", "grid-size", "Number of grid points");
///
/// // Add optional option with default
/// auto dt = parser.Add<mdecpp::Variable<double>>(
///   "-dt", "timestep", "Time step size", 0.01);
///
/// // Add boolean switch
/// auto verbose = parser.Add<mdecpp::Switch>(
///   "-v", "verbose", "Enable verbose output");
///
/// parser.Parse(argc, argv);
///
/// int n = nx->Value();
/// double timestep = dt->Value();
/// bool is_verbose = verbose->IsSet();
/// @endcode
///
/// @par Example - Reference binding:
/// @code
/// int nx;
/// double dt = 0.01;  // Default value
/// bool verbose = false;
///
/// mdecpp::OptionParser parser;
/// parser.Add<mdecpp::Variable<int>, mdecpp::kRequired>(
///   "-nx", "grid-size", "Grid points", &nx);
/// parser.Add<mdecpp::Variable<double>>(
///   "-dt", "timestep", "Time step", 0.01, &dt);
/// parser.Add<mdecpp::Switch>(
///   "-v", "verbose", "Verbose mode", &verbose);
///
/// parser.Parse(argc, argv);
/// // Now nx, dt, verbose are automatically set
/// @endcode
///
/// @par Example - Configuration file:
/// @code
/// // config.txt contains:
/// // -nx 100
/// // -dt 0.001
/// // -v
/// parser.Parse("config.txt");
/// @endcode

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

#include "generic/core/globals.h"
#include "generic/core/casts.h"
#include "generic/core/error.h"
#include "generic/core/concepts.h"

namespace mdecpp {

/// @brief Option requirement type
///
/// Specifies whether an option must be provided by the user.
/// - kOptional: Option can be omitted (may have default value)
/// - kRequired: Option must be provided or parsing will fail
enum OptionType { kOptional = 0, kRequired = 1 };

/// @brief Base class for command-line options
///
/// Option is an abstract base class representing a single command-line option.
/// Concrete implementations include Variable<T> for typed options and Switch
/// for boolean flags.
///
/// Each option has:
/// - Short name (e.g., "-x")
/// - Long name (e.g., "--input-file")
/// - Description for help messages
/// - Required/optional attribute
/// - Set/unset state
class Option {
 public:
  Option(const char* short_name, const std::string& long_name,
         const std::string& description);

  virtual ~Option() = default;

  const std::string& GetLongName() const { return long_name_; }

  const char* GetShortName() const { return short_name_; }

  const std::string& GetDescription() const { return description_; }

  int GetAttribute() { return attribute_; }

  void SetAttribute(int attribute) { attribute_ = attribute; }

  bool IsSet() const { return is_set_; }

  virtual void Parse(const std::string& value) = 0;

  virtual bool GetDefault(std::stringstream& s) const = 0;

  /// @brief Get the option value as a string
  ///
  /// Returns the current value of the option formatted as a string.
  /// Used for displaying option values in help/debug messages.
  ///
  /// @return String representation of the option value
  virtual std::string GetValue() const = 0;

 protected:
  static constexpr int kMaxShortNameLength = 5;
  char short_name_[kMaxShortNameLength];  ///< Short option name (e.g., "-x")
  std::string long_name_;                 ///< Long option name (e.g., "input")
  std::string description_;               ///< Human-readable description
  int attribute_;                         ///< kOptional or kRequired
  bool is_set_;                           ///< Whether user provided this option
};

/// @brief Typed command-line variable option
///
/// Variable<T> represents a command-line option that accepts a value of type T.
/// Supported types include int, float, double, std::string, and bool.
///
/// @tparam T Value type (int, float, double, std::string, or bool)
///
/// @par Example - Required integer option:
/// @code
/// auto nx = parser.Add<mdecpp::Variable<int>, mdecpp::kRequired>(
///   "-nx", "grid-points", "Number of grid points");
/// parser.Parse(argc, argv);
/// int n = FromString<int>(nx->Value());
/// @endcode
///
/// @par Example - Optional with default:
/// @code
/// auto dt = parser.Add<mdecpp::Variable<double>>(
///   "-dt", "timestep", "Time step size", 0.01);
/// // If -dt not provided, value is 0.01
/// @endcode
///
/// @par Example - Reference binding:
/// @code
/// double timestep;
/// auto dt = parser.Add<mdecpp::Variable<double>>(
///   "-dt", "timestep", "Time step", 0.01, &timestep);
/// parser.Parse(argc, argv);
/// // timestep automatically updated to parsed value or default
/// @endcode
template <ArithmeticOrString T>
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

  std::string GetValue() const override;

 private:
  T* assign_to_;
  std::unique_ptr<T> default_;
  T value_;

  void UpdateReference();
};

/// @brief Boolean switch option (flag)
///
/// Switch is a specialized Variable<bool> representing a boolean flag.
/// Unlike regular Variable options, switches don't take a value - their
/// presence on the command line sets them to true.
///
/// @par Example - Verbose flag:
/// @code
/// bool verbose = false;
/// auto v = parser.Add<mdecpp::Switch>("-v", "verbose", "Verbose mode",
/// &verbose); parser.Parse(argc, argv); if (verbose) {
///   // User passed -v or --verbose
/// }
/// @endcode
///
/// @par Example - Without reference binding:
/// @code
/// auto debug = parser.Add<mdecpp::Switch>("-d", "debug", "Debug mode");
/// parser.Parse(argc, argv);
/// if (debug->IsSet()) {
///   // Debug mode enabled
/// }
/// @endcode
class Switch : public Variable<bool> {
 public:
  /// @brief Construct a boolean switch option
  ///
  /// Creates a switch that is false by default and becomes true when
  /// the option appears on the command line.
  ///
  /// @param short_name Short option name (e.g., "-v")
  /// @param long_name Long option name (e.g., "verbose")
  /// @param description Human-readable description
  /// @param assign_to Optional pointer to bool variable to update
  Switch(const char* short_name, const std::string& long_name,
         const std::string& description, bool* assign_to = nullptr)
      : Variable<bool>(short_name, long_name, description, false, assign_to) {}

  /// @brief Deleted - switches cannot have default values
  void SetDefault(const bool&) = delete;

  /// @brief Parse the switch (sets value to true)
  ///
  /// Switches don't consume a value from the command line.
  /// Their presence alone sets them to true.
  ///
  /// @param Unused (switches take no argument)
  void Parse(const std::string&) override;

  /// @brief Get switch state as string
  ///
  /// Returns "true" if the switch was set, "false" otherwise.
  ///
  /// @return "true" or "false"
  std::string GetValue() const override {
    return ToString<bool>(this->is_set_);
  }
};

/// @brief Command-line option parser
///
/// OptionParser manages a collection of options and parses them from
/// command-line arguments or configuration files. It supports:
/// - Type-safe option values
/// - Required and optional parameters
/// - Default values
/// - Automatic help/usage generation
/// - Configuration file parsing (one option per line)
///
/// @par Example - Complete program:
/// @code
/// int main(int argc, const char* argv[]) {
///   int nx;
///   double dt = 0.01;
///   bool verbose = false;
///
///   mdecpp::OptionParser parser("Simulation program");
///
///   parser.Add<mdecpp::Variable<int>, mdecpp::kRequired>(
///     "-nx", "grid-size", "Grid points", &nx);
///   parser.Add<mdecpp::Variable<double>>(
///     "-dt", "timestep", "Time step", 0.01, &dt);
///   parser.Add<mdecpp::Switch>(
///     "-v", "verbose", "Verbose output", &verbose);
///
///   parser.Parse(argc, argv);
///
///   // nx, dt, verbose are now set
///   run_simulation(nx, dt, verbose);
/// }
/// @endcode
class OptionParser {
 private:
  enum { kUsage = 0, kHelp = 1 };

 public:
  /// @brief Construct an option parser
  ///
  /// Creates a new OptionParser with an optional program description.
  /// The description appears in help/usage messages.
  ///
  /// @param description Program description for help text
  explicit OptionParser(const std::string& description = "")
      : description_(description) {}

  /// @brief Add an option with explicit attribute
  ///
  /// Adds a new option to the parser with the specified requirement level.
  /// The option type and attribute are specified as template parameters.
  ///
  /// @tparam T Option class (Variable<int>, Switch, etc.)
  /// @tparam A Option attribute (kRequired or kOptional)
  /// @tparam Ts Parameter types forwarded to option constructor
  /// @param params Arguments forwarded to the option constructor
  /// @return Shared pointer to the created option
  ///
  /// @par Example:
  /// @code
  /// auto nx = parser.Add<mdecpp::Variable<int>, mdecpp::kRequired>(
  ///   "-nx", "grid-size", "Number of grid points");
  /// @endcode
  template <typename T, int A, typename... Ts>
  std::shared_ptr<T> AddOption(Ts&&... params);

  /// @brief Add an optional option (default attribute)
  ///
  /// Adds a new optional option to the parser. Use this overload when
  /// you don't need to explicitly specify kOptional or kRequired.
  ///
  /// @tparam T Option class (Variable<int>, Switch, etc.)
  /// @tparam Ts Parameter types forwarded to option constructor
  /// @param params Arguments forwarded to the option constructor
  /// @return Shared pointer to the created option
  ///
  /// @par Example:
  /// @code
  /// auto dt = parser.Add<mdecpp::Variable<double>>(
  ///   "-dt", "timestep", "Time step", 0.01);
  /// @endcode
  template <typename T, typename... Ts>
  std::shared_ptr<T> AddOption(Ts&&... params);

  /// @brief Parse command-line arguments
  ///
  /// Parses options from argv and sets their values. Validates that all
  /// required options are present and throws an error if not.
  ///
  /// @param argc Argument count
  /// @param argv Argument vector (typically from main)
  ///
  /// @par Example:
  /// @code
  /// int main(int argc, const char* argv[]) {
  ///   mdecpp::OptionParser parser;
  ///   // ... add options ...
  ///   parser.Parse(argc, argv);
  /// }
  /// @endcode
  void Parse(int argc, const char* argv[]);

  /// @brief Parse options from configuration file
  ///
  /// Reads options from a text file with one option per line.
  /// Format: "-option value" or "--long-option value"
  /// Blank lines and lines starting with '#' are ignored.
  ///
  /// @param filename Path to configuration file
  ///
  /// @par Example:
  /// @code
  /// parser.Parse("config.txt");
  /// @endcode
  ///
  /// @par Configuration file format:
  /// @code
  /// # Simulation parameters
  /// -nx 100
  /// -dt 0.001
  /// --verbose
  /// @endcode
  void Parse(const std::string& filename);

  /// @brief Get option by short name
  ///
  /// Retrieves a previously added option by its short name and casts
  /// it to the specified type. Asserts if the option is not found or
  /// the type cast fails.
  ///
  /// @tparam T Option type to cast to
  /// @param short_name Short option name (e.g., "-nx")
  /// @return Shared pointer to the option
  ///
  /// @par Example:
  /// @code
  /// auto nx = parser.GetOption<mdecpp::Variable<int>>("-nx");
  /// int n = FromString<int>(nx->Value());
  /// @endcode
  template <typename T>
  std::shared_ptr<T> GetOption(const char* short_name) const;

  /// @brief Get option by long name
  ///
  /// Retrieves a previously added option by its long name and casts
  /// it to the specified type. Asserts if the option is not found or
  /// the type cast fails.
  ///
  /// @tparam T Option type to cast to
  /// @param long_name Long option name (e.g., "grid-size")
  /// @return Shared pointer to the option
  ///
  /// @par Example:
  /// @code
  /// auto nx = parser.GetOption<mdecpp::Variable<int>>("grid-size");
  /// @endcode
  template <typename T>
  std::shared_ptr<T> GetOption(const std::string& long_name) const;

  /// @brief Print detailed help message
  ///
  /// Outputs a help message showing all options with their descriptions,
  /// default values, and whether they are required.
  ///
  /// @param os Output stream (default: mdecpp::mout)
  ///
  /// @par Example output:
  /// @code
  /// Options:
  ///   -nx, --grid-size <int>      Number of grid points [REQUIRED]
  ///   -dt, --timestep <double>    Time step size [default: 0.01]
  ///   -v, --verbose               Enable verbose output
  /// @endcode
  void PrintHelp(std::ostream& os = mdecpp::mout) const {
    os << Message(kHelp);
  }

  /// @brief Print concise usage message
  ///
  /// Outputs a brief usage summary showing option syntax.
  ///
  /// @param os Output stream (default: mdecpp::mout)
  ///
  /// @par Example output:
  /// @code
  /// Usage: program -nx <int> [-dt <double>] [-v]
  /// @endcode
  void PrintUsage(std::ostream& os = mdecpp::mout) const {
    os << Message(kUsage);
  }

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

template <ArithmeticOrString T>
Variable<T>::Variable(const char* short_name, const std::string& long_name,
                      const std::string& description)
    : Option(short_name, long_name, description),
      assign_to_(nullptr),
      default_(nullptr) {}

template <ArithmeticOrString T>
Variable<T>::Variable(const char* short_name, const std::string& long_name,
                      const std::string& description, T default_value,
                      T* assign_to)
    : Option(short_name, long_name, description), assign_to_(assign_to) {
  MDECPP_ASSERT(this->attribute_ != kRequired,
                "default value should not be set for a required option");
  SetDefault(default_value);
}

template <ArithmeticOrString T>
inline void Variable<T>::Parse(const std::string& value) {
  this->is_set_ = true;
  SetValue(FromString<T>(value));
}

template <ArithmeticOrString T>
inline void Variable<T>::AssignTo(T* assign_to) {
  assign_to_ = assign_to;
  UpdateReference();
}

template <ArithmeticOrString T>
inline bool Variable<T>::GetDefault(std::stringstream& s) const {
  if (!HasDefault()) return false;
  s << *default_;
  return true;
}

template <ArithmeticOrString T>
inline void Variable<T>::SetDefault(const T& value) {
  default_.reset(new T);
  *default_ = value;
  value_ = value;
  UpdateReference();
}

template <ArithmeticOrString T>
inline void Variable<T>::SetValue(const T& value) {
  value_ = value;
  UpdateReference();
}

template <ArithmeticOrString T>
inline std::string Variable<T>::GetValue() const {
  std::stringstream s;
  s << value_;
  return s.str();
}

template <ArithmeticOrString T>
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
std::shared_ptr<T> OptionParser::AddOption(Ts&&... params) {
  auto option = std::make_shared<T>(std::forward<Ts>(params)...);
  option->SetAttribute(A);

  for (const auto& existing_option : options_) {
    bool short_name_conflict = std::strcmp(existing_option->GetShortName(),
                                           option->GetShortName()) == 0;
    bool long_name_conflict =
        existing_option->GetLongName() == option->GetLongName();
    MDECPP_ASSERT(!(short_name_conflict || long_name_conflict),
                  "option with the same short or long name already exists.");
  }

  options_.push_back(option);
  return option;
}

template <typename T, typename... Ts>
std::shared_ptr<T> OptionParser::AddOption(Ts&&... params) {
  auto option = std::make_shared<T>(std::forward<Ts>(params)...);

  for (const auto& existing_option : options_) {
    bool short_name_conflict = std::strcmp(existing_option->GetShortName(),
                                           option->GetShortName()) == 0;
    bool long_name_conflict =
        existing_option->GetLongName() == option->GetLongName();
    MDECPP_ASSERT(!(short_name_conflict || long_name_conflict),
                  "option with the same short or long name already exists.");
  }

  options_.push_back(option);
  return option;
}

template <typename T>
std::shared_ptr<T> OptionParser::GetOption(const char* short_name) const {
  std::shared_ptr<Option> option = FindOption(short_name);
  MDECPP_ASSERT(option, "option not found: " << short_name);
  auto result = DynamicCast<Option, T>(option);
  MDECPP_ASSERT(result, "fail to cast option to " << typeid(T).name() << ": "
                                                  << short_name);
  return result;
}

template <typename T>
std::shared_ptr<T> OptionParser::GetOption(const std::string& long_name) const {
  std::shared_ptr<Option> option = FindOption(long_name);
  MDECPP_ASSERT(option, "option not found: " << long_name);
  auto result = DynamicCast<Option, T>(option);
  MDECPP_ASSERT(result, "fail to cast option to " << typeid(T).name() << ": "
                                                  << long_name);
  return result;
}

}  // namespace mdecpp

#endif  // MDECPP_OPTPARSER_H_
