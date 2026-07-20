// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: miniapps/physics_common.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MINIAPPS_PHYSICS_COMMON_H_
#define MDECPP_MINIAPPS_PHYSICS_COMMON_H_

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <string>

#include "mdecpp.h"

namespace mdecpp::miniapp {

inline constexpr real_t kPi =
    static_cast<real_t>(3.141592653589793238462643383279502884L);

inline int WrapIndex(int i, int n) {
  MDECPP_VERIFY(n > 0, "Periodic size must be positive");
  i %= n;
  return i < 0 ? i + n : i;
}

inline real_t WrapUnit(real_t x) {
  x -= std::floor(x);
  return x < real_t(0) ? x + real_t(1) : x;
}

inline DVector<real_t> MakeVector(int n, real_t value = real_t(0)) {
  DVector<real_t> result(n);
  result = value;
  return result;
}

inline DMatrix<real_t> MakeMatrix(int rows, int cols,
                                  real_t value = real_t(0)) {
  DMatrix<real_t> result(rows, cols);
  result = value;
  return result;
}

inline DVector<real_t> CellCenters(int n, real_t left = real_t(0),
                                   real_t right = real_t(1)) {
  MDECPP_VERIFY(n > 0, "Resolution must be positive");
  DVector<real_t> x(n);
  real_t* data = x.HostWrite();
  const real_t dx = (right - left) / static_cast<real_t>(n);
  for (int i = 0; i < n; ++i) {
    data[i] = left + (static_cast<real_t>(i) + real_t(0.5)) * dx;
  }
  return x;
}

inline real_t L2Error(const DVector<real_t>& values,
                      const DVector<real_t>& exact, real_t dx) {
  MDECPP_VERIFY(values.GetSize() == exact.GetSize(),
                "Error vector size mismatch");
  const real_t* u = values.HostRead();
  const real_t* v = exact.HostRead();
  real_t sum = real_t(0);
  for (int i = 0; i < values.GetSize(); ++i) {
    const real_t r = u[i] - v[i];
    sum += r * r;
  }
  return std::sqrt(dx * sum);
}

inline real_t LinfError(const DVector<real_t>& values,
                        const DVector<real_t>& exact) {
  MDECPP_VERIFY(values.GetSize() == exact.GetSize(),
                "Error vector size mismatch");
  const real_t* u = values.HostRead();
  const real_t* v = exact.HostRead();
  real_t result = real_t(0);
  for (int i = 0; i < values.GetSize(); ++i) {
    result = std::max(result, std::abs(u[i] - v[i]));
  }
  return result;
}

inline real_t Mass(const DVector<real_t>& values, real_t dx) {
  const real_t* u = values.HostRead();
  real_t result = real_t(0);
  for (int i = 0; i < values.GetSize(); ++i) result += u[i];
  return dx * result;
}

inline real_t MinValue(const DVector<real_t>& values) {
  MDECPP_VERIFY(values.GetSize() > 0, "Vector must not be empty");
  const real_t* u = values.HostRead();
  real_t result = u[0];
  for (int i = 1; i < values.GetSize(); ++i) result = std::min(result, u[i]);
  return result;
}

inline real_t MaxValue(const DVector<real_t>& values) {
  MDECPP_VERIFY(values.GetSize() > 0, "Vector must not be empty");
  const real_t* u = values.HostRead();
  real_t result = u[0];
  for (int i = 1; i < values.GetSize(); ++i) result = std::max(result, u[i]);
  return result;
}

inline real_t MaxAbsValue(const DVector<real_t>& values) {
  MDECPP_VERIFY(values.GetSize() > 0, "Vector must not be empty");
  const real_t* u = values.HostRead();
  real_t result = real_t(0);
  for (int i = 0; i < values.GetSize(); ++i) {
    result = std::max(result, std::abs(u[i]));
  }
  return result;
}

inline DVector<real_t> SineWave(const DVector<real_t>& x, real_t amplitude,
                                real_t wave_number = real_t(1),
                                real_t phase = real_t(0)) {
  DVector<real_t> result(x.GetSize());
  const real_t* x_data = x.HostRead();
  real_t* out = result.HostWrite();
  for (int i = 0; i < x.GetSize(); ++i) {
    out[i] = amplitude *
             std::sin(real_t(2) * kPi * wave_number * x_data[i] + phase);
  }
  return result;
}

inline void PrintReportHeader(const std::string& name) {
  mout << "========= " << name << " miniapp ========\n";
  mout << std::scientific << std::setprecision(6);
}

inline void PrintErrorReport(int n, real_t final_time, real_t l2,
                             real_t linf) {
  mout << "[R] resolution = " << n << "\n";
  mout << "[R] final_time = " << final_time << "\n";
  mout << "[R] L2 error   = " << l2 << "\n";
  mout << "[R] Linf error = " << linf << "\n";
}

inline void PrintDiagnosticReport(int n, real_t final_time, real_t mass,
                                  real_t energy_like) {
  mout << "[R] resolution = " << n << "\n";
  mout << "[R] final_time = " << final_time << "\n";
  mout << "[R] mass       = " << mass << "\n";
  mout << "[R] diagnostic = " << energy_like << "\n";
}

}  // namespace mdecpp::miniapp

#endif  // MDECPP_MINIAPPS_PHYSICS_COMMON_H_
