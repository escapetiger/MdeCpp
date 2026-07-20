// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: simulate/scheme.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SIMULATE_SCHEME_H_
#define MDECPP_SIMULATE_SCHEME_H_

#include <string_view>

#include "generic/core/error.h"
#include "simulate/config.h"

namespace mdecpp {

enum class OdeIntegratorKind {
  kBE,
  kBDF2,
  kBDF3,
  kImplicit,
  kSDIRK2,
  kSDIRK3,
  kFE,
  kHeun,
  kSSPRK2,
  kSSPRK3,
};

enum class SplitIntegratorKind {
  kNone,
  kLieTrotter,
  kStrang,
};

inline bool EqualsSchemeName(std::string_view lhs, std::string_view rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    const char l = lhs[i] >= 'A' && lhs[i] <= 'Z'
                       ? static_cast<char>(lhs[i] - 'A' + 'a')
                       : lhs[i];
    const char r = rhs[i] >= 'A' && rhs[i] <= 'Z'
                       ? static_cast<char>(rhs[i] - 'A' + 'a')
                       : rhs[i];
    if (l != r) return false;
  }
  return true;
}

inline OdeIntegratorKind OdeIntegratorKindFromName(std::string_view name) {
  if (EqualsSchemeName(name, "be")) return OdeIntegratorKind::kBE;
  if (EqualsSchemeName(name, "bdf2")) return OdeIntegratorKind::kBDF2;
  if (EqualsSchemeName(name, "bdf3")) return OdeIntegratorKind::kBDF3;
  if (EqualsSchemeName(name, "imp")) return OdeIntegratorKind::kImplicit;
  if (EqualsSchemeName(name, "sdirk2")) return OdeIntegratorKind::kSDIRK2;
  if (EqualsSchemeName(name, "sdirk3")) return OdeIntegratorKind::kSDIRK3;
  if (EqualsSchemeName(name, "fe")) return OdeIntegratorKind::kFE;
  if (EqualsSchemeName(name, "heun")) return OdeIntegratorKind::kHeun;
  if (EqualsSchemeName(name, "ssprk2")) return OdeIntegratorKind::kSSPRK2;
  if (EqualsSchemeName(name, "ssprk3")) return OdeIntegratorKind::kSSPRK3;
  MDECPP_VERIFY(false, "Unknown ODE integrator name");
  return OdeIntegratorKind::kFE;
}

inline SplitIntegratorKind SplitIntegratorKindFromName(std::string_view name) {
  if (name.empty()) return SplitIntegratorKind::kNone;
  if (EqualsSchemeName(name, "lie_trotter")) {
    return SplitIntegratorKind::kLieTrotter;
  }
  if (EqualsSchemeName(name, "strang")) return SplitIntegratorKind::kStrang;
  MDECPP_VERIFY(false, "Unknown splitting integrator name");
  return SplitIntegratorKind::kNone;
}

inline bool IsFullyImplicit(OdeIntegratorKind kind) {
  return kind == OdeIntegratorKind::kBE || kind == OdeIntegratorKind::kBDF2 ||
         kind == OdeIntegratorKind::kBDF3 ||
         kind == OdeIntegratorKind::kImplicit ||
         kind == OdeIntegratorKind::kSDIRK2 ||
         kind == OdeIntegratorKind::kSDIRK3;
}

inline bool IsBdf(OdeIntegratorKind kind) {
  return kind == OdeIntegratorKind::kBE || kind == OdeIntegratorKind::kBDF2 ||
         kind == OdeIntegratorKind::kBDF3;
}

inline bool IsDirk(OdeIntegratorKind kind) {
  return kind == OdeIntegratorKind::kBE ||
         kind == OdeIntegratorKind::kSDIRK2 ||
         kind == OdeIntegratorKind::kSDIRK3;
}

template <typename StateT>
class Scheme {
 public:
  using StateType = StateT;

  Scheme() { Setup(); }
  virtual ~Scheme() = default;

  ConfigParser& GetConfig() { return config_; }
  const ConfigParser& GetConfig() const { return config_; }

  virtual void Load(const std::string& filename) {
    config_.LoadFromFile(filename);
    Configure();
  }

  virtual void Initialize(StateT& state) { (void)state; }
  virtual void PreStep(StateT& state) { (void)state; }
  virtual void Step(StateT& state) { (void)state; }
  virtual void PostStep(StateT& state) { (void)state; }
  virtual void Finalize(StateT& state) { (void)state; }

 protected:
  ConfigParser config_;

  virtual void Setup() {
    config_.AddConfig("verbose", ConfigValue(0), [](const ConfigValue& value) {
      return value.IsNumeric() && value.AsDouble() >= 0.0;
    });
  }

  virtual void Configure() {}
};

template <typename StateT>
class SteadyScheme : public Scheme<StateT> {
 public:
  using Base = Scheme<StateT>;

  void Run(StateT& state) {
    this->Initialize(state);
    this->Step(state);
    this->Finalize(state);
  }
};

template <typename StateT>
class OdeScheme : public Scheme<StateT> {
 public:
  using Base = Scheme<StateT>;

  OdeScheme() { this->Setup(); }

  OdeIntegratorKind GetTimeIntegratorKind() const {
    return OdeIntegratorKindFromName(
        this->config_.GetConfig("tOdeIntName").AsString());
  }

  SplitIntegratorKind GetSplitIntegratorKind() const {
    if (!this->config_.HasConfig("tSplitName")) {
      return SplitIntegratorKind::kNone;
    }
    return SplitIntegratorKindFromName(
        this->config_.GetConfig("tSplitName").AsString());
  }

  bool IsFullyImplicit() const {
    return mdecpp::IsFullyImplicit(GetTimeIntegratorKind());
  }
  bool IsBdf() const { return mdecpp::IsBdf(GetTimeIntegratorKind()); }
  bool IsDirk() const { return mdecpp::IsDirk(GetTimeIntegratorKind()); }

 protected:
  void Setup() override {
    Base::Setup();
    this->config_.AddConfig("tOdeIntName", ConfigValue("be"),
                            [](const ConfigValue& value) {
                              if (!value.IsString()) return false;
                              (void)OdeIntegratorKindFromName(value.AsString());
                              return true;
                            });
    this->config_.AddConfig("tFinal", ConfigValue(0.0),
                            [](const ConfigValue& value) {
                              return value.IsNumeric() &&
                                     value.AsDouble() >= 0.0;
                            });
    this->config_.AddConfig("tSplitName", ConfigValue(""));
  }
};

template <typename StateT>
class MolScheme : public OdeScheme<StateT> {
 public:
  using Base = OdeScheme<StateT>;

  MolScheme() { this->Setup(); }

  void Run(StateT& state, int n_steps) {
    MDECPP_VERIFY(n_steps >= 0, "MoL step count must be nonnegative");
    this->Initialize(state);
    for (int step = 0; step < n_steps; ++step) {
      this->PreStep(state);
      this->Step(state);
      this->PostStep(state);
    }
    this->Finalize(state);
  }

 protected:
  void Setup() override {
    Base::Setup();
    this->config_.AddConfig("dt", ConfigValue(),
                            [](const ConfigValue& value) {
                              return value.IsEmpty() ||
                                     (value.IsNumeric() &&
                                      value.AsDouble() > 0.0);
                            });
    this->config_.AddConfig("cfl", ConfigValue(),
                            [](const ConfigValue& value) {
                              return value.IsEmpty() ||
                                     (value.IsNumeric() &&
                                      value.AsDouble() > 0.0);
                            });
  }
};

}  // namespace mdecpp

#endif  // MDECPP_SIMULATE_SCHEME_H_
