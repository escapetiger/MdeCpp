// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: odeint/imex.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ODEINT_IMEX_H_
#define MDECPP_ODEINT_IMEX_H_

#include <type_traits>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "odeint/implicit.h"

namespace mdecpp {

template <FloatingPoint T>
class ImexrkIntegrator : public OdeIntegrator<T> {
 public:
  using Base = OdeIntegrator<T>;

  ImexrkIntegrator(int n_stages, int order, T final)
      : Base(1, n_stages, order, final),
        ai_(n_stages - 1, n_stages - 1),
        ae_(n_stages, n_stages),
        bi_(n_stages - 1),
        be_(n_stages),
        c_(n_stages) {
    MDECPP_VERIFY(n_stages >= 2, "IMEX RK methods need at least two stages");
    ai_ = T(0);
    ae_ = T(0);
    bi_ = T(0);
    be_ = T(0);
    c_ = T(0);
  }

  const DMatrix<T>& GetAI() const { return ai_; }
  const DMatrix<T>& GetAE() const { return ae_; }
  const DVector<T>& GetBI() const { return bi_; }
  const DVector<T>& GetBE() const { return be_; }
  const DVector<T>& GetC() const { return c_; }

  template <typename ExplicitRhs>
  DVector<T> Step(const DMatrix<T>& implicit_linear,
                  const ExplicitRhs& explicit_rhs) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeStep(implicit_linear, explicit_rhs,
                                  this->timeline_.GetNow(),
                                  this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename ExplicitRhs>
  DVector<T> Step(const DMatrix<T>& implicit_linear,
                  const ExplicitRhs& explicit_rhs, T dt) {
    this->SetTimeStep(dt);
    return Step(implicit_linear, explicit_rhs);
  }

  template <typename ImplicitSource, typename ExplicitRhs>
  DVector<T> StepWithImplicitSource(const DMatrix<T>& implicit_linear,
                                    const ImplicitSource& implicit_source,
                                    const ExplicitRhs& explicit_rhs) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeStepWithImplicitSource(
        implicit_linear, implicit_source, explicit_rhs,
        this->timeline_.GetNow(), this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename ImplicitSource, typename ExplicitRhs>
  DVector<T> StepWithImplicitSource(const DMatrix<T>& implicit_linear,
                                    const ImplicitSource& implicit_source,
                                    const ExplicitRhs& explicit_rhs, T dt) {
    this->SetTimeStep(dt);
    return StepWithImplicitSource(implicit_linear, implicit_source,
                                  explicit_rhs);
  }

  template <typename ExplicitRhs>
  DVector<T> Solve(const DMatrix<T>& implicit_linear,
                   const ExplicitRhs& explicit_rhs,
                   const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) Step(implicit_linear, explicit_rhs, dt);
    return this->state_;
  }

  template <typename ImplicitSource, typename ExplicitRhs>
  DVector<T> SolveWithImplicitSource(
      const DMatrix<T>& implicit_linear,
      const ImplicitSource& implicit_source, const ExplicitRhs& explicit_rhs,
      const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) {
      StepWithImplicitSource(implicit_linear, implicit_source, explicit_rhs,
                             dt);
    }
    return this->state_;
  }

 protected:
  DMatrix<T> ai_;
  DMatrix<T> ae_;
  DVector<T> bi_;
  DVector<T> be_;
  DVector<T> c_;

  void SetAI(int row, int col, T value) {
    ValidateImplicitStageIndex(row);
    ValidateImplicitStageIndex(col);
    ai_.HostReadWrite()[ai_.GetMap()(row, col)] = value;
  }

  void SetAE(int row, int col, T value) {
    ValidateStageIndex(row);
    ValidateStageIndex(col);
    ae_.HostReadWrite()[ae_.GetMap()(row, col)] = value;
  }

  void SetBI(int stage, T value) {
    ValidateImplicitStageIndex(stage);
    bi_.HostReadWrite()[stage] = value;
  }

  void SetBE(int stage, T value) {
    ValidateStageIndex(stage);
    be_.HostReadWrite()[stage] = value;
  }

  void SetC(int stage, T value) {
    ValidateStageIndex(stage);
    c_.HostReadWrite()[stage] = value;
  }

 private:
  template <typename ExplicitRhs>
  DVector<T> ComputeStep(const DMatrix<T>& implicit_linear,
                         const ExplicitRhs& explicit_rhs, T t0, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    const int r = this->GetNStages();
    const int s = r - 1;
    ValidateSquareMatrix(implicit_linear,
                         "IMEX implicit linear operator must be square");
    MDECPP_VERIFY(implicit_linear.GetExtent(0) == n,
                  "IMEX implicit linear operator dimension mismatch");

    DMatrix<T> implicit_derivatives(n, s);
    DMatrix<T> explicit_derivatives(n, r);
    implicit_derivatives = T(0);
    explicit_derivatives = T(0);

    DVector<T> explicit0(n);
    EvalExplicitRhs(explicit_rhs, this->state_, t0 + c_.HostRead()[0] * dt,
                    explicit0);
    WriteColumn(explicit0, explicit_derivatives, 0);

    for (int stage = 0; stage < s; ++stage) {
      DVector<T> rhs = Base::CopyVector(this->state_);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledColumn(
            rhs, implicit_derivatives, previous,
            dt * ai_.HostRead()[ai_.GetMap()(stage, previous)]);
      }
      for (int previous = 0; previous <= stage; ++previous) {
        AddScaledColumn(
            rhs, explicit_derivatives, previous,
            dt * ae_.HostRead()[ae_.GetMap()(stage + 1, previous)]);
      }

      DMatrix<T> lhs = BuildLinearSystemMatrix(
          implicit_linear, static_cast<const DMatrix<T>*>(nullptr),
          dt * ai_.HostRead()[ai_.GetMap()(stage, stage)]);
      DVector<T> stage_state = LinearSolve(lhs, rhs);

      DVector<T> implicit_derivative = MatVec(implicit_linear, stage_state);
      WriteColumn(implicit_derivative, implicit_derivatives, stage);

      DVector<T> explicit_derivative(n);
      EvalExplicitRhs(explicit_rhs, stage_state,
                      t0 + c_.HostRead()[stage + 1] * dt,
                      explicit_derivative);
      WriteColumn(explicit_derivative, explicit_derivatives, stage + 1);
    }

    DVector<T> next = Base::CopyVector(this->state_);
    for (int stage = 0; stage < r; ++stage) {
      AddScaledColumn(next, explicit_derivatives, stage,
                      dt * be_.HostRead()[stage]);
    }
    for (int stage = 0; stage < s; ++stage) {
      AddScaledColumn(next, implicit_derivatives, stage,
                      dt * bi_.HostRead()[stage]);
    }
    return next;
  }

  template <typename ImplicitSource, typename ExplicitRhs>
  DVector<T> ComputeStepWithImplicitSource(
      const DMatrix<T>& implicit_linear,
      const ImplicitSource& implicit_source, const ExplicitRhs& explicit_rhs,
      T t0, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    const int r = this->GetNStages();
    const int s = r - 1;
    ValidateSquareMatrix(implicit_linear,
                         "IMEX implicit linear operator must be square");
    MDECPP_VERIFY(implicit_linear.GetExtent(0) == n,
                  "IMEX implicit linear operator dimension mismatch");

    DMatrix<T> implicit_derivatives(n, s);
    DMatrix<T> explicit_derivatives(n, r);
    implicit_derivatives = T(0);
    explicit_derivatives = T(0);

    DVector<T> explicit0(n);
    EvalExplicitRhs(explicit_rhs, this->state_, t0 + c_.HostRead()[0] * dt,
                    explicit0);
    WriteColumn(explicit0, explicit_derivatives, 0);

    for (int stage = 0; stage < s; ++stage) {
      DVector<T> rhs = Base::CopyVector(this->state_);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledColumn(
            rhs, implicit_derivatives, previous,
            dt * ai_.HostRead()[ai_.GetMap()(stage, previous)]);
      }
      for (int previous = 0; previous <= stage; ++previous) {
        AddScaledColumn(
            rhs, explicit_derivatives, previous,
            dt * ae_.HostRead()[ae_.GetMap()(stage + 1, previous)]);
      }

      DVector<T> stage_source = Base::EvalSource(
          implicit_source, t0 + c_.HostRead()[stage + 1] * dt, n);
      AddScaled(rhs, stage_source,
                dt * ai_.HostRead()[ai_.GetMap()(stage, stage)]);

      DMatrix<T> lhs = BuildLinearSystemMatrix(
          implicit_linear, static_cast<const DMatrix<T>*>(nullptr),
          dt * ai_.HostRead()[ai_.GetMap()(stage, stage)]);
      DVector<T> stage_state = LinearSolve(lhs, rhs);

      DVector<T> implicit_derivative = MatVec(implicit_linear, stage_state);
      AddScaled(implicit_derivative, stage_source, T(1));
      WriteColumn(implicit_derivative, implicit_derivatives, stage);

      DVector<T> explicit_derivative(n);
      EvalExplicitRhs(explicit_rhs, stage_state,
                      t0 + c_.HostRead()[stage + 1] * dt,
                      explicit_derivative);
      WriteColumn(explicit_derivative, explicit_derivatives, stage + 1);
    }

    DVector<T> next = Base::CopyVector(this->state_);
    for (int stage = 0; stage < r; ++stage) {
      AddScaledColumn(next, explicit_derivatives, stage,
                      dt * be_.HostRead()[stage]);
    }
    for (int stage = 0; stage < s; ++stage) {
      AddScaledColumn(next, implicit_derivatives, stage,
                      dt * bi_.HostRead()[stage]);
    }
    return next;
  }

  template <typename ExplicitRhs>
  void EvalExplicitRhs(const ExplicitRhs& rhs, const DVector<T>& state, T time,
                       DVector<T>& derivative) const {
    derivative = T(0);
    if constexpr (std::is_invocable_v<ExplicitRhs, const DVector<T>&, T,
                                      DVector<T>&>) {
      rhs(state, time, derivative);
    } else if constexpr (std::is_invocable_v<ExplicitRhs, const DVector<T>&,
                                             T>) {
      DVector<T> result = rhs(state, time);
      MDECPP_VERIFY(result.GetSize() == state.GetSize(),
                    "IMEX explicit RHS dimension mismatch");
      derivative = result;
    } else {
      MDECPP_VERIFY(false,
                    "IMEX explicit RHS must accept (state, time, output) "
                    "or return a DVector from (state, time)");
    }
    MDECPP_VERIFY(derivative.GetSize() == state.GetSize(),
                  "IMEX explicit RHS dimension mismatch");
  }

  void ValidateStageIndex(int stage) const {
    MDECPP_VERIFY(stage >= 0 && stage < this->GetNStages(),
                  "IMEX stage index out of bounds");
  }

  void ValidateImplicitStageIndex(int stage) const {
    MDECPP_VERIFY(stage >= 0 && stage < this->GetNStages() - 1,
                  "IMEX implicit stage index out of bounds");
  }
};

template <FloatingPoint T>
class Ars111Integrator : public ImexrkIntegrator<T> {
 public:
  static constexpr int Order = 1;

  explicit Ars111Integrator(T final) : ImexrkIntegrator<T>(2, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1));
    this->SetAE(1, 0, T(1));
    this->SetBE(0, T(1));
    this->SetAI(0, 0, T(1));
    this->SetBI(0, T(1));
  }
};

template <FloatingPoint T>
class Ars222Integrator : public ImexrkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit Ars222Integrator(T final) : ImexrkIntegrator<T>(3, Order, final) {
    const T gamma = T(1) - Sqrt(T(2)) / T(2);
    const T delta = T(1) - T(1) / (T(2) * gamma);

    this->SetC(0, T(0));
    this->SetC(1, gamma);
    this->SetC(2, T(1));

    this->SetAE(1, 0, gamma);
    this->SetAE(2, 0, delta);
    this->SetAE(2, 1, T(1) - delta);
    this->SetBE(0, delta);
    this->SetBE(1, T(1) - delta);

    this->SetAI(0, 0, gamma);
    this->SetAI(1, 0, T(1) - gamma);
    this->SetAI(1, 1, gamma);
    this->SetBI(0, T(1) - gamma);
    this->SetBI(1, gamma);
  }
};

template <FloatingPoint T>
class Ars443Integrator : public ImexrkIntegrator<T> {
 public:
  static constexpr int Order = 3;

  explicit Ars443Integrator(T final) : ImexrkIntegrator<T>(5, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1) / T(2));
    this->SetC(2, T(2) / T(3));
    this->SetC(3, T(1) / T(2));
    this->SetC(4, T(1));

    this->SetAE(1, 0, T(1) / T(2));
    this->SetAE(2, 0, T(11) / T(18));
    this->SetAE(2, 1, T(1) / T(18));
    this->SetAE(3, 0, T(5) / T(6));
    this->SetAE(3, 1, -T(5) / T(6));
    this->SetAE(3, 2, T(1) / T(2));
    this->SetAE(4, 0, T(1) / T(4));
    this->SetAE(4, 1, T(7) / T(4));
    this->SetAE(4, 2, T(3) / T(4));
    this->SetAE(4, 3, -T(7) / T(4));
    this->SetBE(0, T(1) / T(4));
    this->SetBE(1, T(7) / T(4));
    this->SetBE(2, T(3) / T(4));
    this->SetBE(3, -T(7) / T(4));

    this->SetAI(0, 0, T(1) / T(2));
    this->SetAI(1, 0, T(1) / T(6));
    this->SetAI(1, 1, T(1) / T(2));
    this->SetAI(2, 0, -T(1) / T(2));
    this->SetAI(2, 1, T(1) / T(2));
    this->SetAI(2, 2, T(1) / T(2));
    this->SetAI(3, 0, T(3) / T(2));
    this->SetAI(3, 1, -T(3) / T(2));
    this->SetAI(3, 2, T(1) / T(2));
    this->SetAI(3, 3, T(1) / T(2));
    this->SetBI(0, T(3) / T(2));
    this->SetBI(1, -T(3) / T(2));
    this->SetBI(2, T(1) / T(2));
    this->SetBI(3, T(1) / T(2));
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ODEINT_IMEX_H_
