// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: odeint/explicit.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ODEINT_EXPLICIT_H_
#define MDECPP_ODEINT_EXPLICIT_H_

#include <algorithm>
#include <type_traits>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "mesh/timeline.h"

namespace mdecpp {

namespace exrk_detail {

template <FloatingPoint T>
DVector<T> MatVec(const DMatrix<T>& matrix, const DVector<T>& vector) {
  MDECPP_VERIFY(matrix.GetExtent(1) == vector.GetSize(),
                "Matrix-vector dimension mismatch");
  DVector<T> result(matrix.GetExtent(0));
  result = T(0);
  const T* a = matrix.HostRead();
  const T* x = vector.HostRead();
  T* y = result.HostWrite();
  const auto& map = matrix.GetMap();
  for (int row = 0; row < matrix.GetExtent(0); ++row) {
    T value = T(0);
    for (int col = 0; col < matrix.GetExtent(1); ++col) {
      value += a[map(row, col)] * x[col];
    }
    y[row] = value;
  }
  return result;
}

template <FloatingPoint T>
void AddScaled(DVector<T>& target, const DVector<T>& values, T scale) {
  if (scale == T(0)) return;
  MDECPP_VERIFY(target.GetSize() == values.GetSize(),
                "Vector dimension mismatch");
  T* out = target.HostReadWrite();
  const T* src = values.HostRead();
  for (int i = 0; i < target.GetSize(); ++i) out[i] += scale * src[i];
}

template <FloatingPoint T>
void WriteColumn(const DVector<T>& vector, DMatrix<T>& matrix, int column) {
  MDECPP_VERIFY(column >= 0 && column < matrix.GetExtent(1),
                "Matrix column index out of bounds");
  MDECPP_VERIFY(vector.GetSize() == matrix.GetExtent(0),
                "Vector dimension mismatch");
  const T* src = vector.HostRead();
  T* dst = matrix.HostReadWrite();
  const auto& map = matrix.GetMap();
  for (int row = 0; row < vector.GetSize(); ++row) {
    dst[map(row, column)] = src[row];
  }
}

}  // namespace exrk_detail

template <FloatingPoint T>
class OdeIntegrator {
 public:
  using ValueType = T;

  OdeIntegrator(int n_steps, int n_stages, int order, T final)
      : n_steps_(n_steps),
        n_stages_(n_stages),
        order_(order),
        timeline_(final, n_steps) {
    MDECPP_VERIFY(n_steps > 0, "ODE integrator step count must be positive");
    MDECPP_VERIFY(n_stages > 0, "ODE integrator stage count must be positive");
    MDECPP_VERIFY(order > 0, "ODE integrator order must be positive");
  }

  int GetNSteps() const { return n_steps_; }
  int GetNStages() const { return n_stages_; }
  int GetOrder() const { return order_; }
  T GetTime() const { return timeline_.GetNow(); }
  T GetFinal() const { return timeline_.GetFinal(); }
  int GetCount() const { return timeline_.GetCount(); }
  bool HasState() const { return has_state_; }
  bool IsExhausted() const { return timeline_.IsExhausted(); }

  const DynamicTimeline<T>& GetTimeline() const { return timeline_; }
  DynamicTimeline<T>& GetTimeline() { return timeline_; }
  const DVector<T>& GetState() const { return state_; }
  const DMatrix<T>& GetStateHistory() const { return state_history_; }
  int GetNStoredStates() const {
    return has_state_ ? std::min(timeline_.GetCount(), n_steps_) : 0;
  }

  void Reset() {
    timeline_.Reset();
    has_state_ = false;
  }

  void SetInitialState(const DVector<T>& state) {
    MDECPP_VERIFY(state.GetSize() > 0, "Initial state must be nonempty");
    state_.SetShape(state.GetShape());
    state_ = state;
    state_history_.SetShape(DShape<2>(state.GetSize(), n_steps_));
    state_history_ = T(0);
    WriteHistoryState(0, state);
    has_state_ = true;
    timeline_.Reset();
  }

  void SetTimeStep(T dt) { timeline_.SetTimeStep(dt); }

  void SetTimeStep(T h, T c, T p = T(1)) {
    timeline_.SetTimeStep(h, c, p);
  }

  template <typename Stepper>
  DVector<T> StepCustom(const Stepper& stepper) {
    ValidateReadyToStep();
    DVector<T> next = InvokeCustomStepper(stepper);
    return CommitState(next);
  }

  template <typename Stepper>
  DVector<T> StepCustom(const Stepper& stepper, T dt) {
    SetTimeStep(dt);
    return StepCustom(stepper);
  }

  template <typename Stepper>
  DVector<T> SolveCustom(const Stepper& stepper,
                         const DVector<T>& initial_state, T dt) {
    SetInitialState(initial_state);
    while (!IsExhausted()) StepCustom(stepper, dt);
    return state_;
  }

 protected:
  int n_steps_;
  int n_stages_;
  int order_;
  DynamicTimeline<T> timeline_;
  DVector<T> state_;
  DMatrix<T> state_history_;
  bool has_state_ = false;

  void ValidateReadyToStep() const {
    MDECPP_VERIFY(has_state_, "ODE integrator initial state has not been set");
    MDECPP_VERIFY(!timeline_.IsExhausted(),
                  "ODE integrator has reached the final time");
    MDECPP_VERIFY(timeline_.GetStepSize() > T(0),
                  "ODE integrator time step has not been set");
  }

  DVector<T> CommitState(const DVector<T>& next) {
    MDECPP_VERIFY(has_state_, "ODE integrator initial state has not been set");
    MDECPP_VERIFY(next.GetSize() == state_.GetSize(),
                  "ODE state dimension mismatch");
    PushHistoryState(next);
    state_.SetShape(next.GetShape());
    state_ = next;
    timeline_.Advance();
    return state_;
  }

  DVector<T> GetHistoryState(int lag) const {
    MDECPP_VERIFY(has_state_, "ODE integrator initial state has not been set");
    MDECPP_VERIFY(lag >= 0 && lag < GetNStoredStates(),
                  "ODE state history index out of bounds");
    DVector<T> result(state_.GetSize());
    const T* history = state_history_.HostRead();
    const auto& map = state_history_.GetMap();
    T* out = result.HostWrite();
    for (int i = 0; i < state_.GetSize(); ++i) {
      out[i] = history[map(i, lag)];
    }
    return result;
  }

  static DVector<T> CopyVector(const DVector<T>& values) {
    DVector<T> result(values.GetSize());
    result = values;
    return result;
  }

  static DVector<T> ZeroVector(int n) {
    DVector<T> result(n);
    result = T(0);
    return result;
  }

  template <typename Source>
  static DVector<T> EvalSource(const Source& source, T time, int n) {
    DVector<T> values(n);
    if constexpr (std::is_invocable_v<Source, T, DVector<T>&>) {
      source(time, values);
    } else if constexpr (std::is_invocable_v<Source, T>) {
      values = source(time);
    } else {
      MDECPP_VERIFY(false,
                    "ODE source function must accept time and return a "
                    "DVector or write one through an output argument");
    }
    MDECPP_VERIFY(values.GetSize() == n,
                  "ODE source function dimension mismatch");
    return values;
  }

 private:
  template <typename Stepper>
  DVector<T> InvokeCustomStepper(const Stepper& stepper) const {
    const T now = timeline_.GetNow();
    const T dt = timeline_.GetStepSize();
    DVector<T> next(state_.GetSize());
    if constexpr (std::is_invocable_v<Stepper, const DVector<T>&, T, T,
                                      DVector<T>&>) {
      stepper(state_, now, dt, next);
    } else if constexpr (std::is_invocable_v<Stepper, const DVector<T>&, T,
                                             T>) {
      next = stepper(state_, now, dt);
    } else if constexpr (std::is_invocable_v<Stepper,
                                             const OdeIntegrator<T>&,
                                             DVector<T>&>) {
      stepper(*this, next);
    } else if constexpr (std::is_invocable_v<Stepper,
                                             const OdeIntegrator<T>&>) {
      next = stepper(*this);
    } else {
      MDECPP_VERIFY(false,
                    "Custom ODE stepper must accept (state, time, dt), "
                    "(state, time, dt, output), the integrator, or the "
                    "integrator plus output");
    }
    MDECPP_VERIFY(next.GetSize() == state_.GetSize(),
                  "Custom ODE stepper dimension mismatch");
    return next;
  }

  void WriteHistoryState(int column, const DVector<T>& state) {
    MDECPP_VERIFY(column >= 0 && column < n_steps_,
                  "ODE state history column out of bounds");
    MDECPP_VERIFY(state.GetSize() == state_history_.GetExtent(0),
                  "ODE state history dimension mismatch");
    T* history = state_history_.HostReadWrite();
    const auto& map = state_history_.GetMap();
    const T* src = state.HostRead();
    for (int i = 0; i < state.GetSize(); ++i) {
      history[map(i, column)] = src[i];
    }
  }

  void PushHistoryState(const DVector<T>& state) {
    MDECPP_VERIFY(state.GetSize() == state_history_.GetExtent(0),
                  "ODE state history dimension mismatch");
    T* history = state_history_.HostReadWrite();
    const auto& map = state_history_.GetMap();
    for (int col = n_steps_ - 1; col > 0; --col) {
      for (int row = 0; row < state.GetSize(); ++row) {
        history[map(row, col)] = history[map(row, col - 1)];
      }
    }
    const T* src = state.HostRead();
    for (int row = 0; row < state.GetSize(); ++row) {
      history[map(row, 0)] = src[row];
    }
  }
};

template <FloatingPoint T>
class ExrkIntegrator : public OdeIntegrator<T> {
 public:
  using Base = OdeIntegrator<T>;
  using ValueType = typename Base::ValueType;

  ExrkIntegrator(int n_stages, int order, T final)
      : Base(1, n_stages, order, final),
        a_(n_stages, n_stages),
        b_(n_stages),
        c_(n_stages) {
    a_ = T(0);
    b_ = T(0);
    c_ = T(0);
  }

  const DMatrix<T>& GetA() const { return a_; }
  const DVector<T>& GetB() const { return b_; }
  const DVector<T>& GetC() const { return c_; }

  template <typename Rhs>
  DVector<T> Step(const Rhs& rhs) {
    this->ValidateReadyToStep();
    DVector<T> next =
        ComputeStep(rhs, this->state_, this->timeline_.GetNow(),
                    this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename Rhs>
  DVector<T> Step(const Rhs& rhs, T dt) {
    this->SetTimeStep(dt);
    return Step(rhs);
  }

  template <typename Rhs>
  DVector<T> Solve(const Rhs& rhs, const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) Step(rhs, dt);
    return this->state_;
  }

  DVector<T> StepLinear(const DMatrix<T>& linear) {
    this->ValidateReadyToStep();
    return StepLinear(linear, Base::ZeroVector(this->state_.GetSize()));
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, T dt) {
    this->SetTimeStep(dt);
    return StepLinear(linear);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear,
                        const DVector<T>& source) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeLinearStep(linear, nullptr, source,
                                        this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DVector<T>& source,
                        T dt) {
    this->SetTimeStep(dt);
    return StepLinear(linear, source);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DMatrix<T>& mass,
                        const DVector<T>& source) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeLinearStep(linear, &mass, source,
                                        this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DMatrix<T>& mass,
                        const DVector<T>& source, T dt) {
    this->SetTimeStep(dt);
    return StepLinear(linear, mass, source);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const Source& source) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeLinearStepWithSource(
        linear, nullptr, source, this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const Source& source, T dt) {
    this->SetTimeStep(dt);
    return StepLinearWithSource(linear, source);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const DMatrix<T>& mass,
                                  const Source& source) {
    this->ValidateReadyToStep();
    DVector<T> next = ComputeLinearStepWithSource(
        linear, &mass, source, this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const DMatrix<T>& mass,
                                  const Source& source, T dt) {
    this->SetTimeStep(dt);
    return StepLinearWithSource(linear, mass, source);
  }

  DVector<T> SolveLinear(const DMatrix<T>& linear,
                         const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) StepLinear(linear, dt);
    return this->state_;
  }

  DVector<T> SolveLinear(const DMatrix<T>& linear, const DVector<T>& source,
                         const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) StepLinear(linear, source, dt);
    return this->state_;
  }

  DVector<T> SolveLinear(const DMatrix<T>& linear, const DMatrix<T>& mass,
                         const DVector<T>& source,
                         const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) StepLinear(linear, mass, source, dt);
    return this->state_;
  }

  template <typename Source>
  DVector<T> SolveLinearWithSource(const DMatrix<T>& linear,
                                   const Source& source,
                                   const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) StepLinearWithSource(linear, source, dt);
    return this->state_;
  }

  template <typename Source>
  DVector<T> SolveLinearWithSource(const DMatrix<T>& linear,
                                   const DMatrix<T>& mass,
                                   const Source& source,
                                   const DVector<T>& initial_state, T dt) {
    this->SetInitialState(initial_state);
    while (!this->IsExhausted()) {
      StepLinearWithSource(linear, mass, source, dt);
    }
    return this->state_;
  }

 protected:
  DMatrix<T> a_;
  DVector<T> b_;
  DVector<T> c_;

  void SetA(int row, int col, T value) {
    ValidateStageIndex(row);
    ValidateStageIndex(col);
    a_.HostReadWrite()[a_.GetMap()(row, col)] = value;
  }

  void SetB(int stage, T value) {
    ValidateStageIndex(stage);
    b_.HostReadWrite()[stage] = value;
  }

  void SetC(int stage, T value) {
    ValidateStageIndex(stage);
    c_.HostReadWrite()[stage] = value;
  }

 private:
  template <typename Rhs>
  DVector<T> ComputeStep(const Rhs& rhs, const DVector<T>& initial_state, T t0,
                         T dt) const {
    const int n = initial_state.GetSize();
    DMatrix<T> stages(n, this->GetNStages());
    stages = T(0);

    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      DVector<T> stage_state = CopyVector(initial_state);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledStage(stage_state, stages, previous,
                       dt * a_.HostRead()[a_.GetMap()(stage, previous)]);
      }

      DVector<T> derivative(n);
      EvalRhs(rhs, stage_state, t0 + c_.HostRead()[stage] * dt, derivative);
      WriteStage(derivative, stages, stage);
    }

    DVector<T> next = CopyVector(initial_state);
    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      AddScaledStage(next, stages, stage, dt * b_.HostRead()[stage]);
    }
    return next;
  }

  DVector<T> ComputeLinearStep(const DMatrix<T>& linear,
                               const DMatrix<T>* mass,
                               const DVector<T>& source, T dt) const {
    using namespace exrk_detail;

    const int n = this->state_.GetSize();
    MDECPP_VERIFY(linear.GetExtent(0) == n && linear.GetExtent(1) == n,
                  "Linear ODE operator dimension mismatch");
    MDECPP_VERIFY(source.GetSize() == n,
                  "Linear ODE source dimension mismatch");
    if (mass != nullptr) {
      MDECPP_VERIFY(mass->GetExtent(0) == n && mass->GetExtent(1) == n,
                    "Linear ODE mass matrix dimension mismatch");
    }

    DMatrix<T> stages(n, this->GetNStages());
    stages = T(0);

    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      DVector<T> stage_state = CopyVector(this->state_);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledStage(stage_state, stages, previous,
                       dt * a_.HostRead()[a_.GetMap()(stage, previous)]);
      }

      DVector<T> rhs = MatVec(linear, stage_state);
      AddScaled(rhs, source, T(1));
      DVector<T> derivative = mass == nullptr ? rhs : LinearSolve(*mass, rhs);
      WriteColumn(derivative, stages, stage);
    }

    DVector<T> next = CopyVector(this->state_);
    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      AddScaledStage(next, stages, stage, dt * b_.HostRead()[stage]);
    }
    return next;
  }

  template <typename Source>
  DVector<T> ComputeLinearStepWithSource(const DMatrix<T>& linear,
                                         const DMatrix<T>* mass,
                                         const Source& source, T dt) const {
    using namespace exrk_detail;

    const int n = this->state_.GetSize();
    MDECPP_VERIFY(linear.GetExtent(0) == n && linear.GetExtent(1) == n,
                  "Linear ODE operator dimension mismatch");
    if (mass != nullptr) {
      MDECPP_VERIFY(mass->GetExtent(0) == n && mass->GetExtent(1) == n,
                    "Linear ODE mass matrix dimension mismatch");
    }

    DMatrix<T> stages(n, this->GetNStages());
    stages = T(0);
    const T t0 = this->timeline_.GetNow();

    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      DVector<T> stage_state = CopyVector(this->state_);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledStage(stage_state, stages, previous,
                       dt * a_.HostRead()[a_.GetMap()(stage, previous)]);
      }

      DVector<T> rhs = MatVec(linear, stage_state);
      DVector<T> stage_source = Base::EvalSource(
          source, t0 + c_.HostRead()[stage] * dt, n);
      AddScaled(rhs, stage_source, T(1));
      DVector<T> derivative = mass == nullptr ? rhs : LinearSolve(*mass, rhs);
      WriteColumn(derivative, stages, stage);
    }

    DVector<T> next = CopyVector(this->state_);
    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      AddScaledStage(next, stages, stage, dt * b_.HostRead()[stage]);
    }
    return next;
  }

  template <typename Rhs>
  void EvalRhs(const Rhs& rhs, const DVector<T>& state, T time,
               DVector<T>& derivative) const {
    derivative = T(0);
    if constexpr (std::is_invocable_v<Rhs, const DVector<T>&, T,
                                      DVector<T>&>) {
      rhs(state, time, derivative);
    } else if constexpr (std::is_invocable_v<Rhs, const DVector<T>&, T>) {
      DVector<T> result = rhs(state, time);
      MDECPP_VERIFY(result.GetSize() == state.GetSize(),
                    "ODE right-hand side dimension mismatch");
      derivative = result;
    } else {
      MDECPP_VERIFY(false,
                    "ODE right-hand side must accept (state, time, output) "
                    "or return a DVector from (state, time)");
    }
    MDECPP_VERIFY(derivative.GetSize() == state.GetSize(),
                  "ODE right-hand side dimension mismatch");
  }

  void AddScaledStage(DVector<T>& state, const DMatrix<T>& stages, int stage,
                      T scale) const {
    if (scale == T(0)) return;
    T* out = state.HostReadWrite();
    const T* k = stages.HostRead();
    const auto& k_map = stages.GetMap();
    for (int i = 0; i < state.GetSize(); ++i) {
      out[i] += scale * k[k_map(i, stage)];
    }
  }

  void WriteStage(const DVector<T>& derivative, DMatrix<T>& stages,
                  int stage) const {
    MDECPP_VERIFY(derivative.GetSize() == stages.GetExtent(0),
                  "ODE stage derivative dimension mismatch");
    T* out = stages.HostReadWrite();
    const auto& out_map = stages.GetMap();
    const T* src = derivative.HostRead();
    for (int i = 0; i < derivative.GetSize(); ++i) {
      out[out_map(i, stage)] = src[i];
    }
  }

  static DVector<T> CopyVector(const DVector<T>& values) {
    DVector<T> result(values.GetSize());
    result = values;
    return result;
  }

  void ValidateStageIndex(int stage) const {
    MDECPP_VERIFY(stage >= 0 && stage < this->GetNStages(),
                  "ODE stage index out of bounds");
  }
};

template <FloatingPoint T>
class FeIntegrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 1;

  explicit FeIntegrator(T final) : ExrkIntegrator<T>(1, Order, final) {
    this->SetB(0, T(1));
  }
};

template <FloatingPoint T>
class ForwardEulerIntegrator : public FeIntegrator<T> {
 public:
  using FeIntegrator<T>::FeIntegrator;
};

template <FloatingPoint T>
class EmpIntegrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit EmpIntegrator(T final) : ExrkIntegrator<T>(2, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1) / T(2));
    this->SetA(1, 0, T(1) / T(2));
    this->SetB(1, T(1));
  }
};

template <FloatingPoint T>
class ExplicitMidpointIntegrator : public EmpIntegrator<T> {
 public:
  using EmpIntegrator<T>::EmpIntegrator;
};

template <FloatingPoint T>
class HeunIntegrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit HeunIntegrator(T final) : ExrkIntegrator<T>(2, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(2) / T(3));
    this->SetA(1, 0, T(2) / T(3));
    this->SetB(0, T(1) / T(4));
    this->SetB(1, T(3) / T(4));
  }
};

template <FloatingPoint T>
class Ssprk2Integrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit Ssprk2Integrator(T final) : ExrkIntegrator<T>(2, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1));
    this->SetA(1, 0, T(1));
    this->SetB(0, T(1) / T(2));
    this->SetB(1, T(1) / T(2));
  }
};

template <FloatingPoint T>
class Ssprk3Integrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 3;

  explicit Ssprk3Integrator(T final) : ExrkIntegrator<T>(3, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1));
    this->SetC(2, T(1) / T(2));
    this->SetA(1, 0, T(1));
    this->SetA(2, 0, T(1) / T(4));
    this->SetA(2, 1, T(1) / T(4));
    this->SetB(0, T(1) / T(6));
    this->SetB(1, T(1) / T(6));
    this->SetB(2, T(2) / T(3));
  }
};

template <FloatingPoint T>
class Exrk4Integrator : public ExrkIntegrator<T> {
 public:
  static constexpr int Order = 4;

  explicit Exrk4Integrator(T final) : ExrkIntegrator<T>(4, Order, final) {
    this->SetC(0, T(0));
    this->SetC(1, T(1) / T(2));
    this->SetC(2, T(1) / T(2));
    this->SetC(3, T(1));
    this->SetA(1, 0, T(1) / T(2));
    this->SetA(2, 1, T(1) / T(2));
    this->SetA(3, 2, T(1));
    this->SetB(0, T(1) / T(6));
    this->SetB(1, T(1) / T(3));
    this->SetB(2, T(1) / T(3));
    this->SetB(3, T(1) / T(6));
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ODEINT_EXPLICIT_H_
