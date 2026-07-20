// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: odeint/splitting.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ODEINT_SPLITTING_H_
#define MDECPP_ODEINT_SPLITTING_H_

#include <tuple>
#include <type_traits>
#include <utility>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "odeint/explicit.h"

namespace mdecpp {

namespace odeint_detail {

template <FloatingPoint T, typename Factor>
DVector<T> ApplySplitFactor(const Factor& factor, const DVector<T>& state,
                            T time, T dt) {
  if constexpr (std::is_invocable_v<Factor, const DVector<T>&, T, T,
                                    DVector<T>&>) {
    DVector<T> result(state.GetSize());
    result = T(0);
    factor(state, time, dt, result);
    MDECPP_VERIFY(result.GetSize() == state.GetSize(),
                  "Splitting factor dimension mismatch");
    return result;
  } else if constexpr (std::is_invocable_v<Factor, const DVector<T>&, T, T>) {
    DVector<T> result = factor(state, time, dt);
    MDECPP_VERIFY(result.GetSize() == state.GetSize(),
                  "Splitting factor dimension mismatch");
    return result;
  } else {
    MDECPP_VERIFY(false,
                  "Splitting factor must accept (state, time, dt, output) "
                  "or return a DVector from (state, time, dt)");
  }
}

template <FloatingPoint T, typename Tuple, std::size_t... Indices>
DVector<T> ApplyLieTrotterFactors(const Tuple& factors, DVector<T> state,
                                  T time, T dt,
                                  std::index_sequence<Indices...>) {
  ((state = ApplySplitFactor<T>(std::get<Indices>(factors), state, time, dt)),
   ...);
  return state;
}

template <std::size_t I, FloatingPoint T, typename Tuple>
void ApplyStrangReverse(const Tuple& factors, DVector<T>& state, T time,
                        T half_dt) {
  if constexpr (I > 0) {
    constexpr std::size_t index = I - 1;
    state = ApplySplitFactor<T>(std::get<index>(factors), state, time, half_dt);
    ApplyStrangReverse<index>(factors, state, time, half_dt);
  }
}

template <FloatingPoint T, typename Tuple, std::size_t... Indices>
DVector<T> ApplyStrangForward(const Tuple& factors, DVector<T> state, T time,
                              T half_dt, std::index_sequence<Indices...>) {
  ((state =
        ApplySplitFactor<T>(std::get<Indices>(factors), state, time, half_dt)),
   ...);
  return state;
}

}  // namespace odeint_detail

template <FloatingPoint T>
class LieTrotterIntegrator : public OdeIntegrator<T> {
 public:
  static constexpr int Order = 1;

  explicit LieTrotterIntegrator(T final) : OdeIntegrator<T>(1, 1, Order, final) {}

  template <typename... Factors>
  DVector<T> Step(const Factors&... factors) {
    static_assert(sizeof...(Factors) > 0,
                  "Lie-Trotter splitting needs at least one factor");
    this->ValidateReadyToStep();
    const auto factor_tuple = std::tie(factors...);
    DVector<T> next = odeint_detail::ApplyLieTrotterFactors<T>(
        factor_tuple, this->state_, this->timeline_.GetNow(),
        this->timeline_.GetStepSize(),
        std::make_index_sequence<sizeof...(Factors)>());
    return this->CommitState(next);
  }

  template <typename... Factors>
  DVector<T> StepWithTimeStep(T dt, const Factors&... factors) {
    this->SetTimeStep(dt);
    return Step(factors...);
  }
};

template <FloatingPoint T>
class StrangIntegrator : public OdeIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit StrangIntegrator(T final) : OdeIntegrator<T>(1, 1, Order, final) {}

  template <typename... Factors>
  DVector<T> Step(const Factors&... factors) {
    static_assert(sizeof...(Factors) > 0,
                  "Strang splitting needs at least one factor");
    this->ValidateReadyToStep();
    const auto factor_tuple = std::tie(factors...);
    const T time = this->timeline_.GetNow();
    const T dt = this->timeline_.GetStepSize();
    DVector<T> next = ComputeStep(factor_tuple, time, dt,
                                  std::make_index_sequence<sizeof...(Factors)>());
    return this->CommitState(next);
  }

  template <typename... Factors>
  DVector<T> StepWithTimeStep(T dt, const Factors&... factors) {
    this->SetTimeStep(dt);
    return Step(factors...);
  }

 private:
  template <typename Tuple, std::size_t... Indices>
  DVector<T> ComputeStep(const Tuple& factors, T time, T dt,
                         std::index_sequence<Indices...>) const {
    constexpr std::size_t n_factors = sizeof...(Indices);
    if constexpr (n_factors == 1) {
      return odeint_detail::ApplySplitFactor<T>(std::get<0>(factors),
                                                this->state_, time, dt);
    } else {
      DVector<T> state = odeint_detail::ApplyStrangForward<T>(
          factors, this->state_, time, dt / T(2),
          std::make_index_sequence<n_factors - 1>());
      state = odeint_detail::ApplySplitFactor<T>(
          std::get<n_factors - 1>(factors), state, time, dt);
      odeint_detail::ApplyStrangReverse<n_factors - 1>(factors, state, time,
                                                       dt / T(2));
      return state;
    }
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ODEINT_SPLITTING_H_
