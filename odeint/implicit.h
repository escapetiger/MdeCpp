// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: odeint/implicit.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_ODEINT_IMPLICIT_H_
#define MDECPP_ODEINT_IMPLICIT_H_

#include <utility>

#include "algebra/lapack.h"
#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "odeint/explicit.h"

namespace mdecpp {

namespace odeint_detail {

template <FloatingPoint T>
void ValidateSquareMatrix(const DMatrix<T>& matrix, const char* name) {
  MDECPP_VERIFY(matrix.GetExtent(0) == matrix.GetExtent(1), name);
}

template <FloatingPoint T>
void ValidateVectorSize(const DVector<T>& vector, int expected,
                        const char* name) {
  MDECPP_VERIFY(vector.GetSize() == expected, name);
}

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
DVector<T> ApplyMass(const DMatrix<T>* mass, const DVector<T>& vector) {
  if (mass == nullptr) {
    DVector<T> result(vector.GetSize());
    result = vector;
    return result;
  }
  return MatVec(*mass, vector);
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
void AddScaledColumn(DVector<T>& target, const DMatrix<T>& matrix, int column,
                     T scale) {
  if (scale == T(0)) return;
  MDECPP_VERIFY(column >= 0 && column < matrix.GetExtent(1),
                "Matrix column index out of bounds");
  MDECPP_VERIFY(target.GetSize() == matrix.GetExtent(0),
                "Vector dimension mismatch");
  T* out = target.HostReadWrite();
  const T* src = matrix.HostRead();
  const auto& map = matrix.GetMap();
  for (int row = 0; row < target.GetSize(); ++row) {
    out[row] += scale * src[map(row, column)];
  }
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

template <FloatingPoint T>
DMatrix<T> BuildLinearSystemMatrix(const DMatrix<T>& linear,
                                   const DMatrix<T>* mass, T linear_scale) {
  ValidateSquareMatrix(linear, "Linear ODE operator must be square");
  const int n = linear.GetExtent(0);
  if (mass != nullptr) {
    ValidateSquareMatrix(*mass, "Linear ODE mass matrix must be square");
    MDECPP_VERIFY(mass->GetExtent(0) == n,
                  "Linear ODE mass matrix dimension mismatch");
  }

  DMatrix<T> result(n, n);
  T* out = result.HostWrite();
  const auto& out_map = result.GetMap();
  if (mass == nullptr) {
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        out[out_map(row, col)] = (row == col) ? T(1) : T(0);
      }
    }
  } else {
    const T* m = mass->HostRead();
    const auto& m_map = mass->GetMap();
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        out[out_map(row, col)] = m[m_map(row, col)];
      }
    }
  }

  if (linear_scale != T(0)) {
    const T* l = linear.HostRead();
    const auto& l_map = linear.GetMap();
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        out[out_map(row, col)] -= linear_scale * l[l_map(row, col)];
      }
    }
  }
  return result;
}

template <FloatingPoint T>
DVector<T> EvalLinearDerivative(const DMatrix<T>& linear,
                                const DVector<T>& state,
                                const DVector<T>& source) {
  DVector<T> result = MatVec(linear, state);
  AddScaled(result, source, T(1));
  return result;
}

}  // namespace odeint_detail

template <FloatingPoint T>
class DirkIntegrator : public OdeIntegrator<T> {
 public:
  using Base = OdeIntegrator<T>;

  DirkIntegrator(int n_stages, int order, T final)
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

  DVector<T> StepLinear(const DMatrix<T>& linear) {
    this->ValidateReadyToStep();
    return StepLinear(linear, Base::ZeroVector(this->state_.GetSize()));
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, T dt) {
    this->SetTimeStep(dt);
    return StepLinear(linear);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DVector<T>& source) {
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
  DVector<T> ComputeLinearStep(const DMatrix<T>& linear, const DMatrix<T>* mass,
                               const DVector<T>& source, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    ValidateSquareMatrix(linear, "Linear ODE operator must be square");
    MDECPP_VERIFY(linear.GetExtent(0) == n,
                  "Linear ODE operator dimension mismatch");
    ValidateVectorSize(source, n, "Linear ODE source dimension mismatch");

    DMatrix<T> derivatives(n, this->GetNStages());
    derivatives = T(0);
    DVector<T> mass_state = ApplyMass(mass, this->state_);

    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      DVector<T> rhs = Base::CopyVector(mass_state);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledColumn(rhs, derivatives, previous,
                        dt * a_.HostRead()[a_.GetMap()(stage, previous)]);
      }
      AddScaled(rhs, source,
                dt * a_.HostRead()[a_.GetMap()(stage, stage)]);

      DMatrix<T> lhs = BuildLinearSystemMatrix(
          linear, mass, dt * a_.HostRead()[a_.GetMap()(stage, stage)]);
      DVector<T> stage_state = LinearSolve(lhs, rhs);
      DVector<T> derivative =
          EvalLinearDerivative(linear, stage_state, source);
      WriteColumn(derivative, derivatives, stage);
    }

    DVector<T> rhs = Base::CopyVector(mass_state);
    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      AddScaledColumn(rhs, derivatives, stage, dt * b_.HostRead()[stage]);
    }

    if (mass == nullptr) return rhs;
    return LinearSolve(*mass, rhs);
  }

  template <typename Source>
  DVector<T> ComputeLinearStepWithSource(const DMatrix<T>& linear,
                                         const DMatrix<T>* mass,
                                         const Source& source, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    ValidateSquareMatrix(linear, "Linear ODE operator must be square");
    MDECPP_VERIFY(linear.GetExtent(0) == n,
                  "Linear ODE operator dimension mismatch");

    DMatrix<T> derivatives(n, this->GetNStages());
    derivatives = T(0);
    DVector<T> mass_state = ApplyMass(mass, this->state_);
    const T t0 = this->timeline_.GetNow();

    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      DVector<T> rhs = Base::CopyVector(mass_state);
      for (int previous = 0; previous < stage; ++previous) {
        AddScaledColumn(rhs, derivatives, previous,
                        dt * a_.HostRead()[a_.GetMap()(stage, previous)]);
      }
      DVector<T> stage_source = Base::EvalSource(
          source, t0 + c_.HostRead()[stage] * dt, n);
      AddScaled(rhs, stage_source,
                dt * a_.HostRead()[a_.GetMap()(stage, stage)]);

      DMatrix<T> lhs = BuildLinearSystemMatrix(
          linear, mass, dt * a_.HostRead()[a_.GetMap()(stage, stage)]);
      DVector<T> stage_state = LinearSolve(lhs, rhs);
      DVector<T> derivative =
          EvalLinearDerivative(linear, stage_state, stage_source);
      WriteColumn(derivative, derivatives, stage);
    }

    DVector<T> rhs = Base::CopyVector(mass_state);
    for (int stage = 0; stage < this->GetNStages(); ++stage) {
      AddScaledColumn(rhs, derivatives, stage, dt * b_.HostRead()[stage]);
    }

    if (mass == nullptr) return rhs;
    return LinearSolve(*mass, rhs);
  }

  void ValidateStageIndex(int stage) const {
    MDECPP_VERIFY(stage >= 0 && stage < this->GetNStages(),
                  "ODE stage index out of bounds");
  }
};

template <FloatingPoint T>
class ImpIntegrator : public DirkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit ImpIntegrator(T final) : DirkIntegrator<T>(1, Order, final) {
    this->SetC(0, T(1) / T(2));
    this->SetA(0, 0, T(1) / T(2));
    this->SetB(0, T(1));
  }
};

template <FloatingPoint T>
class ImplicitMidpointIntegrator : public ImpIntegrator<T> {
 public:
  using ImpIntegrator<T>::ImpIntegrator;
};

template <FloatingPoint T>
class Sdirk2Integrator : public DirkIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit Sdirk2Integrator(T final) : DirkIntegrator<T>(2, Order, final) {
    const T gamma = T(1) - Sqrt(T(2)) / T(2);
    this->SetC(0, gamma);
    this->SetC(1, T(1));
    this->SetA(0, 0, gamma);
    this->SetA(1, 0, T(1) - gamma);
    this->SetA(1, 1, gamma);
    this->SetB(0, T(1) - gamma);
    this->SetB(1, gamma);
  }
};

template <FloatingPoint T>
class Sdirk3Integrator : public DirkIntegrator<T> {
 public:
  static constexpr int Order = 3;

  explicit Sdirk3Integrator(T final) : DirkIntegrator<T>(3, Order, final) {
    const T gamma = T(0.435866521508459);
    const T beta1 = -T(3) * gamma * gamma / T(2) + T(4) * gamma - T(1) / T(4);
    const T beta2 = T(3) * gamma * gamma / T(2) - T(5) * gamma + T(5) / T(4);
    this->SetC(0, gamma);
    this->SetC(1, (T(1) + gamma) / T(2));
    this->SetC(2, T(1));
    this->SetA(0, 0, gamma);
    this->SetA(1, 0, (T(1) - gamma) / T(2));
    this->SetA(1, 1, gamma);
    this->SetA(2, 0, beta1);
    this->SetA(2, 1, beta2);
    this->SetA(2, 2, gamma);
    this->SetB(0, beta1);
    this->SetB(1, beta2);
    this->SetB(2, gamma);
  }
};

template <FloatingPoint T>
class Sdirk4Integrator : public DirkIntegrator<T> {
 public:
  static constexpr int Order = 4;

  explicit Sdirk4Integrator(T final) : DirkIntegrator<T>(5, Order, final) {
    this->SetC(0, T(1) / T(4));
    this->SetC(1, T(3) / T(4));
    this->SetC(2, T(11) / T(20));
    this->SetC(3, T(1) / T(2));
    this->SetC(4, T(1));

    this->SetA(0, 0, T(1) / T(4));
    this->SetA(1, 0, T(1) / T(2));
    this->SetA(1, 1, T(1) / T(4));
    this->SetA(2, 0, T(17) / T(50));
    this->SetA(2, 1, -T(1) / T(25));
    this->SetA(2, 2, T(1) / T(4));
    this->SetA(3, 0, T(371) / T(1360));
    this->SetA(3, 1, -T(137) / T(2720));
    this->SetA(3, 2, T(15) / T(544));
    this->SetA(3, 3, T(1) / T(4));
    this->SetA(4, 0, T(25) / T(24));
    this->SetA(4, 1, -T(49) / T(48));
    this->SetA(4, 2, T(125) / T(16));
    this->SetA(4, 3, -T(85) / T(12));
    this->SetA(4, 4, T(1) / T(4));

    this->SetB(0, T(25) / T(24));
    this->SetB(1, -T(49) / T(48));
    this->SetB(2, T(125) / T(16));
    this->SetB(3, -T(85) / T(12));
    this->SetB(4, T(1) / T(4));
  }
};

template <FloatingPoint T>
class Esdirk3Integrator : public DirkIntegrator<T> {
 public:
  static constexpr int Order = 3;

  explicit Esdirk3Integrator(T final) : DirkIntegrator<T>(3, Order, final) {
    const T c3 = T(1);
    const T gamma = (T(3) + Sqrt(T(3))) / T(6);
    const T a32 = c3 * (c3 - T(2) * gamma) / (T(4) * gamma);
    const T b2 = (-T(2) + T(3) * c3) /
                 (T(12) * (c3 - T(2) * gamma) * gamma);
    const T b3 = (T(1) - T(3) * gamma) /
                 (T(3) * c3 * (c3 - T(2) * gamma));

    this->SetC(0, T(0));
    this->SetC(1, T(2) * gamma);
    this->SetC(2, T(1));
    this->SetA(1, 0, gamma);
    this->SetA(1, 1, gamma);
    this->SetA(2, 0, T(1) - gamma - a32);
    this->SetA(2, 1, a32);
    this->SetA(2, 2, gamma);
    this->SetB(0, T(1) - b2 - b3);
    this->SetB(1, b2);
    this->SetB(2, b3);
  }
};

template <FloatingPoint T>
class BdfIntegrator : public OdeIntegrator<T> {
 public:
  using Base = OdeIntegrator<T>;

  BdfIntegrator(int n_steps, int order, T final)
      : Base(n_steps, 1, order, final), alpha_(n_steps) {
    alpha_ = T(0);
  }

  const DVector<T>& GetAlpha() const { return alpha_; }
  T GetBeta() const { return beta_; }

  void SetTimeStep(T dt) {
    Base::SetTimeStep(dt);
    SetCoefficients();
  }

  void SetTimeStep(T h, T c, T p = T(1)) {
    Base::SetTimeStep(h, c, p);
    SetCoefficients();
  }

  DVector<T> StepLinear(const DMatrix<T>& linear) {
    this->ValidateReadyToStep();
    return StepLinear(linear, Base::ZeroVector(this->state_.GetSize()));
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, T dt) {
    SetTimeStep(dt);
    return StepLinear(linear);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DVector<T>& source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    DVector<T> next = ComputeLinearStep(linear, nullptr, source,
                                        this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DVector<T>& source,
                        T dt) {
    SetTimeStep(dt);
    return StepLinear(linear, source);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DMatrix<T>& mass,
                        const DVector<T>& source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    DVector<T> next = ComputeLinearStep(linear, &mass, source,
                                        this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  DVector<T> StepLinear(const DMatrix<T>& linear, const DMatrix<T>& mass,
                        const DVector<T>& source, T dt) {
    SetTimeStep(dt);
    return StepLinear(linear, mass, source);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const Source& source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    DVector<T> step_source = Base::EvalSource(
        source, this->timeline_.GetNow() + this->timeline_.GetStepSize(),
        this->state_.GetSize());
    DVector<T> next = ComputeLinearStep(
        linear, nullptr, step_source, this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const Source& source, T dt) {
    SetTimeStep(dt);
    return StepLinearWithSource(linear, source);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const DMatrix<T>& mass,
                                  const Source& source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    DVector<T> step_source = Base::EvalSource(
        source, this->timeline_.GetNow() + this->timeline_.GetStepSize(),
        this->state_.GetSize());
    DVector<T> next = ComputeLinearStep(
        linear, &mass, step_source, this->timeline_.GetStepSize());
    return this->CommitState(next);
  }

  template <typename Source>
  DVector<T> StepLinearWithSource(const DMatrix<T>& linear,
                                  const DMatrix<T>& mass,
                                  const Source& source, T dt) {
    SetTimeStep(dt);
    return StepLinearWithSource(linear, mass, source);
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source) {
    return StepLinearAugmented(
        linear, Base::ZeroVector(this->state_.GetSize()), coupling,
        constraint, constraint_coupling, constraint_source);
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, T dt) {
    SetTimeStep(dt);
    return StepLinearAugmented(linear, coupling, constraint,
                               constraint_coupling, constraint_source);
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DVector<T>& source,
      const DMatrix<T>& coupling, const DMatrix<T>& constraint,
      const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    auto result = ComputeAugmentedLinearStep(
        linear, nullptr, source, coupling, constraint, constraint_coupling,
        constraint_source, this->timeline_.GetStepSize());
    this->CommitState(result.first);
    return result;
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DVector<T>& source,
      const DMatrix<T>& coupling, const DMatrix<T>& constraint,
      const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, T dt) {
    SetTimeStep(dt);
    return StepLinearAugmented(linear, source, coupling, constraint,
                               constraint_coupling, constraint_source);
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& mass,
      const DVector<T>& source, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source) {
    this->ValidateReadyToStep();
    SetCoefficients();
    auto result = ComputeAugmentedLinearStep(
        linear, &mass, source, coupling, constraint, constraint_coupling,
        constraint_source, this->timeline_.GetStepSize());
    this->CommitState(result.first);
    return result;
  }

  std::pair<DVector<T>, DVector<T>> StepLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& mass,
      const DVector<T>& source, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, T dt) {
    SetTimeStep(dt);
    return StepLinearAugmented(linear, mass, source, coupling, constraint,
                               constraint_coupling, constraint_source);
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

  std::pair<DVector<T>, DVector<T>> SolveLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, const DVector<T>& initial_state,
      T dt) {
    this->SetInitialState(initial_state);
    std::pair<DVector<T>, DVector<T>> result;
    while (!this->IsExhausted()) {
      result = StepLinearAugmented(linear, coupling, constraint,
                                   constraint_coupling, constraint_source, dt);
    }
    return result;
  }

  std::pair<DVector<T>, DVector<T>> SolveLinearAugmented(
      const DMatrix<T>& linear, const DVector<T>& source,
      const DMatrix<T>& coupling, const DMatrix<T>& constraint,
      const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, const DVector<T>& initial_state,
      T dt) {
    this->SetInitialState(initial_state);
    std::pair<DVector<T>, DVector<T>> result;
    while (!this->IsExhausted()) {
      result = StepLinearAugmented(linear, source, coupling, constraint,
                                   constraint_coupling, constraint_source, dt);
    }
    return result;
  }

  std::pair<DVector<T>, DVector<T>> SolveLinearAugmented(
      const DMatrix<T>& linear, const DMatrix<T>& mass,
      const DVector<T>& source, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint, const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, const DVector<T>& initial_state,
      T dt) {
    this->SetInitialState(initial_state);
    std::pair<DVector<T>, DVector<T>> result;
    while (!this->IsExhausted()) {
      result = StepLinearAugmented(linear, mass, source, coupling, constraint,
                                   constraint_coupling, constraint_source, dt);
    }
    return result;
  }

 protected:
  DVector<T> alpha_;
  T beta_ = T(0);

  virtual void SetCoefficients() = 0;

  void SetAlpha(int index, T value) {
    MDECPP_VERIFY(index >= 0 && index < alpha_.GetSize(),
                  "BDF coefficient index out of bounds");
    alpha_.HostReadWrite()[index] = value;
  }

  void ClearAlpha() { alpha_ = T(0); }

  void SetBeta(T value) { beta_ = value; }

 private:
  DVector<T> ComputeLinearStep(const DMatrix<T>& linear, const DMatrix<T>* mass,
                               const DVector<T>& source, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    ValidateSquareMatrix(linear, "Linear ODE operator must be square");
    MDECPP_VERIFY(linear.GetExtent(0) == n,
                  "Linear ODE operator dimension mismatch");
    ValidateVectorSize(source, n, "Linear ODE source dimension mismatch");

    const int n_history = this->GetNStoredStates();
    DVector<T> rhs = Base::ZeroVector(n);
    for (int lag = 0; lag < n_history; ++lag) {
      DVector<T> state = this->GetHistoryState(lag);
      DVector<T> mass_state = ApplyMass(mass, state);
      AddScaled(rhs, mass_state, -alpha_.HostRead()[lag]);
    }
    AddScaled(rhs, source, dt * beta_);

    DMatrix<T> lhs = BuildLinearSystemMatrix(linear, mass, dt * beta_);
    return LinearSolve(lhs, rhs);
  }

  std::pair<DVector<T>, DVector<T>> ComputeAugmentedLinearStep(
      const DMatrix<T>& linear, const DMatrix<T>* mass,
      const DVector<T>& source, const DMatrix<T>& coupling,
      const DMatrix<T>& constraint,
      const DMatrix<T>& constraint_coupling,
      const DVector<T>& constraint_source, T dt) const {
    using namespace odeint_detail;

    const int n = this->state_.GetSize();
    ValidateSquareMatrix(linear, "Linear ODE operator must be square");
    MDECPP_VERIFY(linear.GetExtent(0) == n,
                  "Linear ODE operator dimension mismatch");
    ValidateVectorSize(source, n, "Linear ODE source dimension mismatch");
    MDECPP_VERIFY(coupling.GetExtent(0) == n,
                  "BDF coupling operator row dimension mismatch");
    const int m = coupling.GetExtent(1);
    MDECPP_VERIFY(m > 0, "BDF augmented constraint count must be positive");
    MDECPP_VERIFY(constraint.GetExtent(0) == m &&
                      constraint.GetExtent(1) == n,
                  "BDF constraint matrix dimension mismatch");
    MDECPP_VERIFY(constraint_coupling.GetExtent(0) == m &&
                      constraint_coupling.GetExtent(1) == m,
                  "BDF constraint-coupling matrix dimension mismatch");
    ValidateVectorSize(constraint_source, m,
                       "BDF constraint source dimension mismatch");

    const int n_history = this->GetNStoredStates();
    DVector<T> rhs_state = Base::ZeroVector(n);
    for (int lag = 0; lag < n_history; ++lag) {
      DVector<T> state = this->GetHistoryState(lag);
      DVector<T> mass_state = ApplyMass(mass, state);
      AddScaled(rhs_state, mass_state, -alpha_.HostRead()[lag]);
    }
    AddScaled(rhs_state, source, dt * beta_);

    DMatrix<T> state_lhs =
        BuildLinearSystemMatrix(linear, mass, dt * beta_);
    DMatrix<T> lhs(n + m, n + m);
    lhs = T(0);
    T* lhs_data = lhs.HostWrite();
    const auto& lhs_map = lhs.GetMap();
    const T* state_lhs_data = state_lhs.HostRead();
    const auto& state_lhs_map = state_lhs.GetMap();
    const T* coupling_data = coupling.HostRead();
    const auto& coupling_map = coupling.GetMap();
    const T* constraint_data = constraint.HostRead();
    const auto& constraint_map = constraint.GetMap();
    const T* constraint_coupling_data = constraint_coupling.HostRead();
    const auto& constraint_coupling_map = constraint_coupling.GetMap();
    for (int row = 0; row < n; ++row) {
      for (int col = 0; col < n; ++col) {
        lhs_data[lhs_map(row, col)] =
            state_lhs_data[state_lhs_map(row, col)];
      }
      for (int col = 0; col < m; ++col) {
        lhs_data[lhs_map(row, n + col)] =
            -dt * beta_ * coupling_data[coupling_map(row, col)];
      }
    }
    for (int row = 0; row < m; ++row) {
      for (int col = 0; col < n; ++col) {
        lhs_data[lhs_map(n + row, col)] =
            constraint_data[constraint_map(row, col)];
      }
      for (int col = 0; col < m; ++col) {
        lhs_data[lhs_map(n + row, n + col)] =
            constraint_coupling_data[constraint_coupling_map(row, col)];
      }
    }

    DVector<T> rhs(n + m);
    T* rhs_data = rhs.HostWrite();
    const T* rhs_state_data = rhs_state.HostRead();
    const T* constraint_rhs = constraint_source.HostRead();
    for (int i = 0; i < n; ++i) rhs_data[i] = rhs_state_data[i];
    for (int i = 0; i < m; ++i) rhs_data[n + i] = constraint_rhs[i];

    DVector<T> solution = LinearSolve(lhs, rhs);
    const T* solution_data = solution.HostRead();
    DVector<T> state(n);
    DVector<T> auxiliary(m);
    T* state_data = state.HostWrite();
    T* auxiliary_data = auxiliary.HostWrite();
    for (int i = 0; i < n; ++i) state_data[i] = solution_data[i];
    for (int i = 0; i < m; ++i) auxiliary_data[i] = solution_data[n + i];
    return {state, auxiliary};
  }
};

template <FloatingPoint T>
class BeIntegrator : public BdfIntegrator<T> {
 public:
  static constexpr int Order = 1;

  explicit BeIntegrator(T final) : BdfIntegrator<T>(1, Order, final) {
    SetCoefficients();
  }

 protected:
  void SetCoefficients() override {
    this->ClearAlpha();
    this->SetAlpha(0, -T(1));
    this->SetBeta(T(1));
  }
};

template <FloatingPoint T>
class BackwardEulerIntegrator : public BeIntegrator<T> {
 public:
  using BeIntegrator<T>::BeIntegrator;
};

template <FloatingPoint T>
class Bdf2Integrator : public BdfIntegrator<T> {
 public:
  static constexpr int Order = 2;

  explicit Bdf2Integrator(T final) : BdfIntegrator<T>(2, Order, final) {
    this->SetAlpha(0, -T(4) / T(3));
    this->SetAlpha(1, T(1) / T(3));
    this->SetBeta(T(2) / T(3));
  }

 protected:
  void SetCoefficients() override {
    this->ClearAlpha();
    if (this->GetCount() == 1) {
      this->SetAlpha(0, -T(1));
      this->SetBeta(T(1));
      return;
    }

    const T* h = this->GetTimeline().GetStepSizeQueue().HostRead();
    const T h1 = h[0];
    const T h2 = h[1];
    this->SetAlpha(0, -((h1 + h2) * (h1 + h2)) /
                          (h2 * (T(2) * h1 + h2)));
    this->SetAlpha(1, (h1 * h1) / (h2 * (T(2) * h1 + h2)));
    this->SetBeta((h1 + h2) / (T(2) * h1 + h2));
  }
};

template <FloatingPoint T>
class Bdf3Integrator : public BdfIntegrator<T> {
 public:
  static constexpr int Order = 3;

  explicit Bdf3Integrator(T final) : BdfIntegrator<T>(3, Order, final) {
    this->SetAlpha(0, -T(18) / T(11));
    this->SetAlpha(1, T(9) / T(11));
    this->SetAlpha(2, -T(2) / T(11));
    this->SetBeta(T(6) / T(11));
  }

 protected:
  void SetCoefficients() override {
    this->ClearAlpha();
    if (this->GetCount() == 1) {
      this->SetAlpha(0, -T(1));
      this->SetBeta(T(1));
      return;
    }

    const T* h = this->GetTimeline().GetStepSizeQueue().HostRead();
    const T h1 = h[0];
    const T h2 = h[1];
    if (this->GetCount() == 2) {
      this->SetAlpha(0, -((h1 + h2) * (h1 + h2)) /
                            (h2 * (T(2) * h1 + h2)));
      this->SetAlpha(1, (h1 * h1) / (h2 * (T(2) * h1 + h2)));
      this->SetBeta((h1 + h2) / (T(2) * h1 + h2));
      return;
    }

    const T h3 = h[2];
    const T sum12 = h1 + h2;
    const T sum23 = h2 + h3;
    const T sum123 = h1 + h2 + h3;
    const T d0 = T(1) / h1 + T(1) / sum12 + T(1) / sum123;
    const T d1 = -sum12 * sum123 / (h1 * h2 * sum23);
    const T d2 = h1 * sum123 / (sum12 * h2 * h3);
    const T d3 = -h1 * sum12 / (sum123 * sum23 * h3);
    this->SetAlpha(0, d1 / d0);
    this->SetAlpha(1, d2 / d0);
    this->SetAlpha(2, d3 / d0);
    this->SetBeta(T(1) / (d0 * h1));
  }
};

}  // namespace mdecpp

#endif  // MDECPP_ODEINT_IMPLICIT_H_
