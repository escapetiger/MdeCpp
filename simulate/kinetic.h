// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: simulate/kinetic.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SIMULATE_KINETIC_H_
#define MDECPP_SIMULATE_KINETIC_H_

#include <cmath>
#include <string_view>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "simulate/state.h"

namespace mdecpp {

template <FloatingPoint T>
DVector<T> ExpHerm(int max_degree, T mu, T sigma) {
  MDECPP_VERIFY(max_degree >= 0, "Hermite degree must be nonnegative");
  DVector<T> result(max_degree + 1);
  T* out = result.HostWrite();
  out[0] = T(1);
  if (max_degree < 1) return result;
  out[1] = mu;
  const T variance_shift = sigma * sigma - T(1);
  for (int k = 2; k <= max_degree; ++k) {
    out[k] = (mu * out[k - 1] +
              variance_shift * std::sqrt(static_cast<T>(k - 1)) *
                  out[k - 2]) /
             std::sqrt(static_cast<T>(k));
  }
  return result;
}

template <typename XSpaceT, typename VSpaceT>
class HermiteState : public KineticState<XSpaceT, VSpaceT> {
 public:
  using Base = KineticState<XSpaceT, VSpaceT>;
  using ValueType = typename Base::ValueType;

  HermiteState() = default;

  HermiteState(const XSpaceT& x_space, const VSpaceT& v_space)
      : Base(x_space, v_space) {
    this->SetDof("D", DMatrix<ValueType>());
    this->SetDof("P", DMatrix<ValueType>());
    this->SetDof("E", DMatrix<ValueType>());
    this->SetCoefficient("T0", DMatrix<ValueType>());
    this->SetCoefficient("rhoi", DMatrix<ValueType>());
    this->SetHistory("time", DMatrix<ValueType>());
    this->SetHistory("mass", DMatrix<ValueType>());
    this->SetHistory("momentum", DMatrix<ValueType>());
    this->SetHistory("kineticEnergy", DMatrix<ValueType>());
    this->SetHistory("potentialEnergy", DMatrix<ValueType>());
    this->SetHistory("totalEnergy", DMatrix<ValueType>());
    this->SetHistory("L2Entropy", DMatrix<ValueType>());
    this->SetHistory("L2FDistance", DMatrix<ValueType>());
    this->SetHistory("L2RhoDistance", DMatrix<ValueType>());
  }

  int GetNXDofs() const { return this->GetXDisc().GetNGlobalDofs(); }
  int GetNVDofs() const { return this->GetVDisc().GetNDofs(); }

  DMatrix<ValueType> Distribution(
      const DMatrix<ValueType>& x_reference_points,
      const DMatrix<ValueType>& velocity_points) const {
    const DMatrix<ValueType>& coefficients = this->GetDof("D");
    DMatrix<ValueType> x_values =
        this->GetXDisc().Eval(x_reference_points, coefficients);
    return this->GetVDisc().Eval(velocity_points, x_values);
  }

  auto Refine(int n_levels = 1) const {
    return HermiteState<decltype(this->GetXDisc().Refine(n_levels)), VSpaceT>(
        this->GetXDisc().Refine(n_levels), this->GetVDisc());
  }
};

template <typename XSpaceT, typename VSpaceT>
class MacroMicroState : public KineticState<XSpaceT, VSpaceT> {
 public:
  using Base = KineticState<XSpaceT, VSpaceT>;
  using ValueType = typename Base::ValueType;

  static constexpr int kMacroComputed = 0b01;
  static constexpr int kMicroComputed = 0b10;
  static constexpr int kAllComputed = 0b11;

  MacroMicroState() = default;

  MacroMicroState(const XSpaceT& x_space, const VSpaceT& v_space)
      : Base(x_space, v_space) {
    this->SetDof("U", DMatrix<ValueType>());
    this->SetDof("G", DMatrix<ValueType>());
    this->SetCoefficient("CS", DMatrix<ValueType>());
    this->SetCoefficient("CA", DMatrix<ValueType>());
    this->SetCoefficient("QU", DMatrix<ValueType>());
    this->SetCoefficient("QG", DMatrix<ValueType>());
    this->SetHistory("time", DMatrix<ValueType>());
    this->SetHistory("mass", DMatrix<ValueType>());
    Reset();
    SetLevels();
    SetDecomposition("normal");
  }

  int GetStatus() const { return status_; }
  const DVector<int>& GetLevels() const { return levels_; }
  const DVector<int>& GetDecomposition() const { return decomposition_; }

  int GetNVMacroDofs() const {
    if constexpr (requires { this->GetVDisc().GetNLhsDofs(); }) {
      return this->GetVDisc().GetNLhsDofs();
    } else {
      return this->GetVDisc().GetNDofs();
    }
  }

  int GetNVMicroDofs() const {
    if constexpr (requires { this->GetVDisc().GetNRhsDofs(); }) {
      return this->GetVDisc().GetNRhsDofs();
    } else {
      return 0;
    }
  }

  int GetNVDofs() const { return GetNVMacroDofs() + GetNVMicroDofs(); }

  void Reset() { status_ = 0; }
  void MarkMacroComputed() { status_ |= kMacroComputed; }
  void MarkMicroComputed() { status_ |= kMicroComputed; }

  void SetLevels() {
    const int n_macro = GetNVMacroDofs();
    const int n_micro = GetNVMicroDofs();
    levels_.SetShape(DShape<1>(n_macro + n_micro));
    int* level = levels_.HostWrite();
    for (int i = 0; i < n_macro; ++i) level[i] = i;
    for (int i = 0; i < n_micro; ++i) level[n_macro + i] = n_macro;
  }

  void SetDecomposition(std::string_view mode) {
    decomposition_.SetShape(levels_.GetShape());
    int* dst = decomposition_.HostWrite();
    const int* level = levels_.HostRead();
    const bool diffusive = mode == "diffusive";
    for (int i = 0; i < decomposition_.GetSize(); ++i) {
      dst[i] = diffusive ? level[i] : 0;
    }
  }

  DVector<ValueType> CalcScaling(ValueType epsilon) const {
    MDECPP_VERIFY(epsilon > ValueType(0), "Scaling epsilon must be positive");
    DVector<ValueType> result(decomposition_.GetSize());
    ValueType* out = result.HostWrite();
    const int* decomp = decomposition_.HostRead();
    for (int i = 0; i < result.GetSize(); ++i) {
      out[i] = std::pow(epsilon, static_cast<ValueType>(decomp[i]));
    }
    return result;
  }

  void SetScaling(ValueType epsilon) {
    DVector<ValueType> scaling = CalcScaling(epsilon);
    const int n_macro = GetNVMacroDofs();
    const int n_micro = GetNVMicroDofs();
    if constexpr (requires {
                    this->GetVDisc().SetLhsWeights(DVector<ValueType>());
                    this->GetVDisc().SetRhsWeights(DVector<ValueType>());
                  }) {
      DVector<ValueType> macro(n_macro);
      DVector<ValueType> micro(n_micro);
      const ValueType* src = scaling.HostRead();
      ValueType* macro_data = macro.HostWrite();
      ValueType* micro_data = micro.HostWrite();
      for (int i = 0; i < n_macro; ++i) macro_data[i] = src[i];
      for (int i = 0; i < n_micro; ++i) micro_data[i] = src[n_macro + i];
      this->GetVDisc().SetLhsWeights(macro);
      this->GetVDisc().SetRhsWeights(micro);
    }
  }

  auto Refine(int n_levels = 1) const {
    return MacroMicroState<decltype(this->GetXDisc().Refine(n_levels)),
                           VSpaceT>(this->GetXDisc().Refine(n_levels),
                                    this->GetVDisc());
  }

 private:
  DVector<int> levels_;
  DVector<int> decomposition_;
  int status_ = 0;
};

}  // namespace mdecpp

#endif  // MDECPP_SIMULATE_KINETIC_H_
