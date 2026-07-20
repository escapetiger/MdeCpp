// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: integrate/multi_level_integrator.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_INTEGRATE_MULTI_LEVEL_INTEGRATOR_H_
#define MDECPP_INTEGRATE_MULTI_LEVEL_INTEGRATOR_H_

#include <cmath>
#include <type_traits>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "geometry/orthotope.h"
#include "integrate/integrator.h"
#include "integrate/quadrature.h"

namespace mdecpp {

template <FloatingPoint T>
class MultiLevelIntegrator {
 public:
  explicit MultiLevelIntegrator(int n_levels = 2) : integrators_(n_levels) {
    MDECPP_VERIFY(n_levels > 0, "Number of integration levels must be positive");
  }

  MultiLevelIntegrator Copy() const { return *this; }

  int GetNLevels() const { return static_cast<int>(integrators_.size()); }

  const Integrator<T>& GetLevel(int level) const {
    ValidateLevel(level);
    return integrators_[level];
  }

  Integrator<T>& GetLevel(int level) {
    ValidateLevel(level);
    return integrators_[level];
  }

  template <typename RuleT>
  void SetPoints(const RuleT& rule, const Orthotope<T>& orthotope,
                 int n_points) {
    MDECPP_VERIFY(n_points > 0, "Number of integration points must be positive");
    DVector<int> n_points_per_dim(orthotope.GetNDims());
    int* data = n_points_per_dim.HostWrite();
    for (int d = 0; d < n_points_per_dim.GetSize(); ++d) data[d] = n_points;
    SetPoints(rule, orthotope, n_points_per_dim);
  }

  template <typename RuleT>
  void SetPoints(const RuleT& rule, const Orthotope<T>& orthotope,
                 const DVector<int>& n_points_per_dim) {
    MDECPP_VERIFY(n_points_per_dim.GetSize() == orthotope.GetNDims(),
                  "Point-count vector dimension mismatch");
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].SetPoints(
          GenerateLevel(rule, orthotope, n_points_per_dim, level));
    }
  }

  template <typename Func>
  void SetValues(Func&& func) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].SetValues(func);
    }
  }

  template <typename Func, typename... Args>
  void SetValuesWithArgs(Func&& func, const Args&... args) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].SetValuesWithArgs(func, args...);
    }
  }

  template <typename Func>
  void SetPartials(const Func& func) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].SetPartials(func);
    }
  }

  template <typename Func>
  void SetPartials(const Func& func, int order) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].SetPartials(func, order);
    }
  }

  void AddWeightFunction(const DVector<T>& omega, int level) {
    ValidateLevel(level);
    integrators_[level].AddWeightFunction(omega);
  }

  template <typename Func>
    requires (!std::is_same_v<std::decay_t<Func>, DVector<T>>)
  void AddWeightFunction(Func&& func) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].AddWeightFunction(func);
    }
  }

  template <typename Func, typename... Args>
  void AddWeightFunctionWithArgs(Func&& func, const Args&... args) {
    for (int level = 0; level < GetNLevels(); ++level) {
      integrators_[level].AddWeightFunctionWithArgs(func, args...);
    }
  }

  DVector<T> IntegrateValues(int level) const {
    ValidateLevel(level);
    return integrators_[level].IntegrateValues();
  }

  template <typename Func>
  DVector<T> Integrate(Func&& func, int level) {
    ValidateLevel(level);
    integrators_[level].SetValues(func);
    return integrators_[level].IntegrateValues();
  }

  template <typename Func, typename... Args>
  DVector<T> IntegrateWithArgs(Func&& func, int level,
                               const Args&... args) {
    ValidateLevel(level);
    integrators_[level].SetValuesWithArgs(func, args...);
    return integrators_[level].IntegrateValues();
  }

  template <typename Func>
  DVector<T> Integrate(Func&& func, bool use_extrapolation = false) {
    SetValues(func);
    return IntegrateValues(use_extrapolation);
  }

  template <typename Func, typename... Args>
  DVector<T> IntegrateWithArgs(Func&& func, bool use_extrapolation,
                               const Args&... args) {
    SetValuesWithArgs(func, args...);
    return IntegrateValues(use_extrapolation);
  }

  DVector<T> IntegrateValues(bool use_extrapolation = false) const {
    MDECPP_VERIFY(GetNLevels() > 0, "No integration levels are available");
    if (GetNLevels() == 1 || !use_extrapolation) {
      return integrators_.back().IntegrateValues();
    }
    return RichardsonExtrapolate();
  }

 private:
  std::vector<Integrator<T>> integrators_;

  void ValidateLevel(int level) const {
    MDECPP_VERIFY(level >= 0 && level < GetNLevels(),
                  "Integration level index out of bounds");
  }

  template <typename RuleT>
  static Quadrature<T> GenerateLevel(const RuleT& rule,
                                     const Orthotope<T>& orthotope,
                                     const DVector<int>& n_points_per_dim,
                                     int level) {
    if (level == 0) return rule.Generate(orthotope, n_points_per_dim);

    const int nd = orthotope.GetNDims();
    const int n_children = 1 << nd;
    std::vector<Quadrature<T>> children;
    children.reserve(n_children);
    const T* low = orthotope.GetLow().HostRead();
    const T* high = orthotope.GetHigh().HostRead();

    for (int child = 0; child < n_children; ++child) {
      DVector<T> child_low(nd);
      DVector<T> child_high(nd);
      T* child_low_data = child_low.HostWrite();
      T* child_high_data = child_high.HostWrite();
      for (int d = 0; d < nd; ++d) {
        const T mid = (low[d] + high[d]) / T(2);
        if (((child >> d) & 1) == 0) {
          child_low_data[d] = low[d];
          child_high_data[d] = mid;
        } else {
          child_low_data[d] = mid;
          child_high_data[d] = high[d];
        }
      }
      children.push_back(GenerateLevel(rule, Orthotope<T>(child_low, child_high),
                                       n_points_per_dim, level - 1));
    }
    return Concatenate(children);
  }

  static Quadrature<T> Concatenate(const std::vector<Quadrature<T>>& pieces) {
    MDECPP_VERIFY(!pieces.empty(), "Cannot concatenate empty quadrature list");
    const int nd = pieces[0].GetNDims();
    int n_points = 0;
    for (const Quadrature<T>& piece : pieces) {
      MDECPP_VERIFY(piece.GetNDims() == nd, "Quadrature dimension mismatch");
      n_points += piece.GetNPoints();
    }

    DMatrix<T> nodes(nd, n_points);
    DVector<T> weights(n_points);
    T* node_data = nodes.HostWrite();
    const auto& node_map = nodes.GetMap();
    T* weight_data = weights.HostWrite();
    int offset = 0;
    for (const Quadrature<T>& piece : pieces) {
      const T* piece_nodes = piece.nodes.HostRead();
      const auto& piece_node_map = piece.nodes.GetMap();
      const T* piece_weights = piece.weights.HostRead();
      for (int p = 0; p < piece.GetNPoints(); ++p) {
        for (int d = 0; d < nd; ++d) {
          node_data[node_map(d, offset + p)] =
              piece_nodes[piece_node_map(d, p)];
        }
        weight_data[offset + p] = piece_weights[p];
      }
      offset += piece.GetNPoints();
    }
    return Quadrature<T>(nodes, weights);
  }

  DVector<T> RichardsonExtrapolate() const {
    DVector<T> first = integrators_[0].IntegrateValues();
    const int n_codims = first.GetSize();
    DMatrix<T> table(n_codims, GetNLevels());
    T* table_data = table.HostWrite();
    const auto& table_map = table.GetMap();

    const T* first_data = first.HostRead();
    for (int c = 0; c < n_codims; ++c) {
      table_data[table_map(c, 0)] = first_data[c];
    }
    for (int level = 1; level < GetNLevels(); ++level) {
      DVector<T> value = integrators_[level].IntegrateValues();
      MDECPP_VERIFY(value.GetSize() == n_codims,
                    "Multi-level integral dimension mismatch");
      const T* value_data = value.HostRead();
      for (int c = 0; c < n_codims; ++c) {
        table_data[table_map(c, level)] = value_data[c];
      }
    }

    for (int order = 1; order < GetNLevels(); ++order) {
      const T q = std::pow(T(4), T(order));
      for (int level = GetNLevels() - 1; level >= order; --level) {
        for (int c = 0; c < n_codims; ++c) {
          const T fine = table_data[table_map(c, level)];
          const T coarse = table_data[table_map(c, level - 1)];
          table_data[table_map(c, level)] = (q * fine - coarse) / (q - T(1));
        }
      }
    }

    DVector<T> result(n_codims);
    T* out = result.HostWrite();
    for (int c = 0; c < n_codims; ++c) {
      out[c] = table_data[table_map(c, GetNLevels() - 1)];
    }
    return result;
  }
};

}  // namespace mdecpp

#endif  // MDECPP_INTEGRATE_MULTI_LEVEL_INTEGRATOR_H_
