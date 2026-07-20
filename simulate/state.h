// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: simulate/state.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SIMULATE_STATE_H_
#define MDECPP_SIMULATE_STATE_H_

#include <string>
#include <string_view>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"

namespace mdecpp {

template <FloatingPoint T>
class State {
 public:
  using ValueType = T;

  int GetNDofs() const { return static_cast<int>(dofs_.size()); }
  int GetNCoefficients() const { return static_cast<int>(coefficients_.size()); }
  int GetNHistory() const { return static_cast<int>(history_.size()); }

  bool HasDof(std::string_view name) const { return Find(dofs_, name) >= 0; }
  bool HasCoefficient(std::string_view name) const {
    return Find(coefficients_, name) >= 0;
  }
  bool HasHistory(std::string_view name) const {
    return Find(history_, name) >= 0;
  }

  const std::string& GetDofName(int index) const {
    return EntryName(dofs_, index, "State DOF index out of range");
  }
  const std::string& GetCoefficientName(int index) const {
    return EntryName(coefficients_, index,
                     "State coefficient index out of range");
  }
  const std::string& GetHistoryName(int index) const {
    return EntryName(history_, index, "State history index out of range");
  }

  void SetDof(std::string_view name, const DMatrix<T>& value) {
    SetEntry(dofs_, name, value);
  }
  void SetCoefficient(std::string_view name, const DMatrix<T>& value) {
    SetEntry(coefficients_, name, value);
  }
  void SetHistory(std::string_view name, const DMatrix<T>& value) {
    SetEntry(history_, name, value);
  }

  void SetDof(std::string_view name, const DVector<T>& value) {
    SetDof(name, VectorAsMatrix(value));
  }
  void SetCoefficient(std::string_view name, const DVector<T>& value) {
    SetCoefficient(name, VectorAsMatrix(value));
  }
  void SetHistory(std::string_view name, const DVector<T>& value) {
    SetHistory(name, VectorAsMatrix(value));
  }

  const DMatrix<T>& GetDof(std::string_view name) const {
    return GetEntry(dofs_, name, "State DOF not found");
  }
  const DMatrix<T>& GetCoefficient(std::string_view name) const {
    return GetEntry(coefficients_, name, "State coefficient not found");
  }
  const DMatrix<T>& GetHistory(std::string_view name) const {
    return GetEntry(history_, name, "State history not found");
  }

  DMatrix<T>& GetDof(std::string_view name) {
    return GetEntry(dofs_, name, "State DOF not found");
  }
  DMatrix<T>& GetCoefficient(std::string_view name) {
    return GetEntry(coefficients_, name, "State coefficient not found");
  }
  DMatrix<T>& GetHistory(std::string_view name) {
    return GetEntry(history_, name, "State history not found");
  }

  void ClearDofs() { dofs_.clear(); }
  void ClearCoefficients() { coefficients_.clear(); }
  void ClearHistory() { history_.clear(); }
  void Clear() {
    ClearDofs();
    ClearCoefficients();
    ClearHistory();
  }

 protected:
  struct Entry {
    std::string name;
    DMatrix<T> value;
  };

  std::vector<Entry> dofs_;
  std::vector<Entry> coefficients_;
  std::vector<Entry> history_;

 private:
  static int Find(const std::vector<Entry>& entries, std::string_view name) {
    for (std::size_t i = 0; i < entries.size(); ++i) {
      if (entries[i].name == name) return static_cast<int>(i);
    }
    return -1;
  }

  static const std::string& EntryName(const std::vector<Entry>& entries,
                                      int index, const char* message) {
    MDECPP_VERIFY(index >= 0 &&
                      index < static_cast<int>(entries.size()),
                  message);
    return entries[static_cast<std::size_t>(index)].name;
  }

  static void SetEntry(std::vector<Entry>& entries, std::string_view name,
                       const DMatrix<T>& value) {
    const int index = Find(entries, name);
    if (index >= 0) {
      Entry& entry = entries[static_cast<std::size_t>(index)];
      entry.value.SetShape(value.GetShape());
      entry.value = value;
      return;
    }
    Entry entry;
    entry.name = std::string(name);
    entry.value.SetShape(value.GetShape());
    entry.value = value;
    entries.push_back(entry);
  }

  static const DMatrix<T>& GetEntry(const std::vector<Entry>& entries,
                                    std::string_view name,
                                    const char* message) {
    const int index = Find(entries, name);
    MDECPP_VERIFY(index >= 0, message);
    return entries[static_cast<std::size_t>(index)].value;
  }

  static DMatrix<T>& GetEntry(std::vector<Entry>& entries,
                              std::string_view name, const char* message) {
    const int index = Find(entries, name);
    MDECPP_VERIFY(index >= 0, message);
    return entries[static_cast<std::size_t>(index)].value;
  }

  static DMatrix<T> VectorAsMatrix(const DVector<T>& value) {
    DMatrix<T> result(value.GetSize(), 1);
    T* out = result.HostWrite();
    const auto& out_map = result.GetMap();
    const T* in = value.HostRead();
    for (int i = 0; i < value.GetSize(); ++i) out[out_map(i, 0)] = in[i];
    return result;
  }
};

template <typename SpaceT>
class SpatialState : public State<typename SpaceT::ValueType> {
 public:
  using SpaceType = SpaceT;
  using ValueType = typename SpaceT::ValueType;
  using Base = State<ValueType>;

  SpatialState() = default;
  explicit SpatialState(const SpaceT& space) : x_disc_(space) {}

  const SpaceT& GetXDisc() const { return x_disc_; }
  SpaceT& GetXDisc() { return x_disc_; }

  int GetNXDims() const { return x_disc_.GetNDims(); }

  auto Refine(int n_levels = 1) const {
    return SpatialState<decltype(x_disc_.Refine(n_levels))>(
        x_disc_.Refine(n_levels));
  }

 private:
  SpaceT x_disc_;
};

template <typename XSpaceT, typename VSpaceT>
class KineticState : public SpatialState<XSpaceT> {
 public:
  using Base = SpatialState<XSpaceT>;
  using ValueType = typename Base::ValueType;

  KineticState() = default;
  KineticState(const XSpaceT& x_space, const VSpaceT& v_space)
      : Base(x_space), v_disc_(v_space) {}

  const VSpaceT& GetVDisc() const { return v_disc_; }
  VSpaceT& GetVDisc() { return v_disc_; }

  auto Refine(int n_levels = 1) const {
    return KineticState<decltype(this->GetXDisc().Refine(n_levels)), VSpaceT>(
        this->GetXDisc().Refine(n_levels), v_disc_);
  }

 private:
  VSpaceT v_disc_;
};

}  // namespace mdecpp

#endif  // MDECPP_SIMULATE_STATE_H_
