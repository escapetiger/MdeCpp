// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: simulate/domain.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SIMULATE_DOMAIN_H_
#define MDECPP_SIMULATE_DOMAIN_H_

#include <string_view>

#include "generic/array/marray.h"
#include "simulate/scheme.h"

namespace mdecpp {

enum class BoundaryConditionType {
  kPeriodic,
  kDirichlet,
};

inline std::string_view BoundaryConditionTypeName(BoundaryConditionType type) {
  switch (type) {
    case BoundaryConditionType::kPeriodic:
      return "periodic";
    case BoundaryConditionType::kDirichlet:
      return "dirichlet";
  }
  MDECPP_VERIFY(false, "Unknown boundary condition type");
  return "periodic";
}

inline BoundaryConditionType BoundaryConditionTypeFromConfig(
    const ConfigValue& value) {
  if (value.IsEmpty()) return BoundaryConditionType::kPeriodic;
  if (value.IsString() && value.AsString().empty()) {
    return BoundaryConditionType::kPeriodic;
  }
  return BoundaryConditionType::kDirichlet;
}

namespace simulate_detail {

inline bool IsPositiveNumeric(const ConfigValue& value) {
  return value.IsNumeric() && value.AsDouble() > 0.0;
}

inline bool IsNonnegativeNumeric(const ConfigValue& value) {
  return value.IsNumeric() && value.AsDouble() >= 0.0;
}

inline void AddCommonPhysicsConfigs(ConfigParser& config,
                                    std::string_view equation_id) {
  config.AddConfig("bc", ConfigValue(""));
  config.AddConfig("bcType", ConfigValue("periodic"));
  config.AddConfig("eId", ConfigValue(std::string(equation_id)));
  config.AddConfig("errorTypes", ConfigValue("L1,L2,max"));
  config.AddConfig("exact", ConfigValue(""));
  config.AddConfig("components", ConfigValue(""));
}

inline void ConfigureBoundaryType(ConfigParser& config) {
  const BoundaryConditionType type =
      BoundaryConditionTypeFromConfig(config.GetConfig("bc"));
  config.SetConfig("bcType", ConfigValue(std::string(BoundaryConditionTypeName(type))));
}

}  // namespace simulate_detail

template <typename StateT>
class PoissonSchemeBase : public SteadyScheme<StateT> {
 public:
  using Base = SteadyScheme<StateT>;

  PoissonSchemeBase() {
    simulate_detail::AddCommonPhysicsConfigs(this->config_, "Poisson");
    this->config_.AddConfig("force", ConfigValue("0"));
    Configure();
  }

 protected:
  void Configure() override {
    Base::Configure();
    simulate_detail::ConfigureBoundaryType(this->config_);
  }
};

template <typename StateT>
class AdvectionSchemeBase : public MolScheme<StateT> {
 public:
  using Base = MolScheme<StateT>;

  AdvectionSchemeBase() {
    simulate_detail::AddCommonPhysicsConfigs(this->config_, "Advection");
    this->config_.AddConfig("advection", ConfigValue(DVector<real_t>()));
    this->config_.AddConfig("ic", ConfigValue(""));
    this->config_.SetConfig("cfl", ConfigValue(0.5));
    Configure();
  }

 protected:
  void Configure() override {
    Base::Configure();
    simulate_detail::ConfigureBoundaryType(this->config_);
  }
};

template <typename StateT>
class DiffusionSchemeBase : public MolScheme<StateT> {
 public:
  using Base = MolScheme<StateT>;

  DiffusionSchemeBase() {
    simulate_detail::AddCommonPhysicsConfigs(this->config_, "Diffusion");
    this->config_.AddConfig("diffusion", ConfigValue(DMatrix<real_t>()));
    this->config_.AddConfig("ic", ConfigValue(""));
    this->config_.SetConfig("cfl", ConfigValue(0.5));
    Configure();
  }

 protected:
  void Configure() override {
    Base::Configure();
    simulate_detail::ConfigureBoundaryType(this->config_);
  }
};

template <typename StateT>
class RadiationSchemeBase : public MolScheme<StateT> {
 public:
  using Base = MolScheme<StateT>;

  RadiationSchemeBase() {
    simulate_detail::AddCommonPhysicsConfigs(this->config_, "Radiation");
    this->config_.AddConfig("ic", ConfigValue(""));
    this->config_.AddConfig("epsilon", ConfigValue(1.0),
                            simulate_detail::IsPositiveNumeric);
    this->config_.AddConfig("scattering", ConfigValue(""));
    this->config_.AddConfig("absorption", ConfigValue(""));
    this->config_.AddConfig("source", ConfigValue(""));
    this->config_.AddConfig("vDimReduction", ConfigValue("symmetry"));
    this->config_.SetConfig("cfl", ConfigValue(0.5));
    Configure();
  }

 protected:
  void Configure() override {
    Base::Configure();
    simulate_detail::ConfigureBoundaryType(this->config_);
  }
};

template <typename StateT>
class VlasovSchemeBase : public MolScheme<StateT> {
 public:
  using Base = MolScheme<StateT>;

  VlasovSchemeBase() {
    simulate_detail::AddCommonPhysicsConfigs(this->config_, "Vlasov");
    this->config_.AddConfig("ic", ConfigValue(""));
    this->config_.AddConfig("T0", ConfigValue(1.0),
                            simulate_detail::IsPositiveNumeric);
    this->config_.AddConfig("rhoi", ConfigValue(""));
    this->config_.SetConfig("cfl", ConfigValue(0.5));
    Configure();
  }

 protected:
  void Configure() override {
    Base::Configure();
    simulate_detail::ConfigureBoundaryType(this->config_);
  }
};

}  // namespace mdecpp

#endif  // MDECPP_SIMULATE_DOMAIN_H_
