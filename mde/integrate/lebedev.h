/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-21 00:15:34
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-21 00:17:22
 */

#ifndef MDE_INTEGRATE_LEBEDEV_H_
#define MDE_INTEGRATE_LEBEDEV_H_

#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "../utils/error.h"
#include "./rule.h"

namespace mde {

namespace integrate {

namespace internal {

template <std::floating_point _T>
inline void SetPoint(int i, _T a, _T b, _T c, _T d, _T *x, _T *y, _T *z,
                     _T *w) {
  x[i] = a, y[i] = b, z[i] = c, w[i] = d;
}

template <std::floating_point _T, int _C, typename = void>
struct LebedevGenerator {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w);
};

template <std::floating_point _T, int _C>
int GenerateOH(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z,
               _T *w) MDE_NOEXCEPT {
  return LebedevGenerator<_T, _C>::Apply(n, a, b, v, x, y, z, w);
}

template <std::floating_point _T> void L6(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L14(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L26(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L38(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L50(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L74(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L86(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L110(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L146(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L170(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L194(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L230(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L266(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L302(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L350(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L434(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L590(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L770(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L974(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L1202(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L1454(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L1730(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L2030(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L2354(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L2702(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L3074(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L3470(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L3890(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L4334(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L4802(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T> void L5810(_T *x, _T *y, _T *z, _T *w);
template <std::floating_point _T>
using lebedev_fptr = void (*)(_T *, _T *, _T *, _T *);

template <std::floating_point _T>
static std::map<int, lebedev_fptr<_T>> lebedev_map = {
    {6, L6},       {14, L14},     {26, L26},     {38, L38},     {50, L50},
    {74, L74},     {86, L86},     {110, L110},   {146, L146},   {170, L170},
    {194, L194},   {230, L230},   {266, L266},   {302, L302},   {350, L350},
    {434, L434},   {590, L590},   {770, L770},   {974, L974},   {1202, L1202},
    {1454, L1454}, {1730, L1730}, {2030, L2030}, {2354, L2354}, {2702, L2702},
    {3074, L3074}, {3470, L3470}, {3890, L3890}, {4334, L4334}, {4802, L4802},
    {5810, L5810}};

}  // namespace internal

/** LebedevRule quadrature rule on unit sphere.
 *  Avaliable list:
 *      L0006 L0014 L0026 L0038 L0050
 *      L0074 L0086 L0110 L0146 L0170
 *      L0194 L0230 L0266 L0302 L0350
 *      L0434 L0590 L0770 L0974 L1202
 *      L1454 L1730 L2030 L2354 L2702
 *      L3074 L3470 L3890 L4334 L4802
 *      L5810
 */
template <std::floating_point _T>
class LebedevRule : public UnitSphereRule<_T, 3> {
 public:
  explicit LebedevRule(int size) : UnitSphereRule<_T, 3>(size) {
    auto const &map = mde::integrate::internal::lebedev_map<_T>;
    auto it = map.find(size);
    if (it == map.end()) {
      throw std::runtime_error("rule is not found");
    }
    std::array<std::vector<_T>, 4> transpose;
    transpose[0].resize(size);
    transpose[1].resize(size);
    transpose[2].resize(size);
    transpose[3].resize(size);
    (*(it->second))(transpose[0].data(), transpose[1].data(),
                    transpose[2].data(), transpose[3].data());
    this->SetPointFromTranspose(transpose);
  }
};

namespace internal {

/// n = n + 6
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 1>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    a = 1.00;
    SetPoint<_T>(n, a, 0., 0., v, x, y, z, w);
    SetPoint<_T>(n + 1, -a, 0., 0., v, x, y, z, w);
    SetPoint<_T>(n + 2, 0., a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 3, 0., -a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 4, 0., 0., a, v, x, y, z, w);
    SetPoint<_T>(n + 5, 0., 0., -a, v, x, y, z, w);
    n = n + 6;
    return n;
  }
};

/// n = n + 12
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 2>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    a = std::sqrt(0.50);
    SetPoint<_T>(n, 0., a, a, v, x, y, z, w);
    SetPoint<_T>(n + 1, 0., -a, a, v, x, y, z, w);
    SetPoint<_T>(n + 2, 0., a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 3, 0., -a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 4, a, 0., a, v, x, y, z, w);
    SetPoint<_T>(n + 5, -a, 0., a, v, x, y, z, w);
    SetPoint<_T>(n + 6, a, 0., -a, v, x, y, z, w);
    SetPoint<_T>(n + 7, -a, 0., -a, v, x, y, z, w);
    SetPoint<_T>(n + 8, a, a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 9, -a, a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 10, a, -a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 11, -a, -a, 0., v, x, y, z, w);
    n = n + 12;
    return n;
  }
};

/// n = n + 8
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 3>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    a = std::sqrt(1.00 / 3.00);
    SetPoint<_T>(n, a, a, a, v, x, y, z, w);
    SetPoint<_T>(n + 1, -a, a, a, v, x, y, z, w);
    SetPoint<_T>(n + 2, a, -a, a, v, x, y, z, w);
    SetPoint<_T>(n + 3, -a, -a, a, v, x, y, z, w);
    SetPoint<_T>(n + 4, a, a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 5, -a, a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 6, a, -a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 7, -a, -a, -a, v, x, y, z, w);
    n = n + 8;
    return n;
  }
};

/// n = n + 24
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 4>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    b = std::sqrt(1.00 - 2.00 * a * a);
    SetPoint<_T>(n, a, a, b, v, x, y, z, w);
    SetPoint<_T>(n + 1, -a, a, b, v, x, y, z, w);
    SetPoint<_T>(n + 2, a, -a, b, v, x, y, z, w);
    SetPoint<_T>(n + 3, -a, -a, b, v, x, y, z, w);
    SetPoint<_T>(n + 4, a, a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 5, -a, a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 6, a, -a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 7, -a, -a, -b, v, x, y, z, w);

    SetPoint<_T>(n + 8, a, b, a, v, x, y, z, w);
    SetPoint<_T>(n + 9, -a, b, a, v, x, y, z, w);
    SetPoint<_T>(n + 10, a, -b, a, v, x, y, z, w);
    SetPoint<_T>(n + 11, -a, -b, a, v, x, y, z, w);
    SetPoint<_T>(n + 12, a, b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 13, -a, b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 14, a, -b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 15, -a, -b, -a, v, x, y, z, w);

    SetPoint<_T>(n + 16, b, a, a, v, x, y, z, w);
    SetPoint<_T>(n + 17, -b, a, a, v, x, y, z, w);
    SetPoint<_T>(n + 18, b, -a, a, v, x, y, z, w);
    SetPoint<_T>(n + 19, -b, -a, a, v, x, y, z, w);
    SetPoint<_T>(n + 20, b, a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 21, -b, a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 22, b, -a, -a, v, x, y, z, w);
    SetPoint<_T>(n + 23, -b, -a, -a, v, x, y, z, w);
    n = n + 24;
    return n;
  }
};

/// n = n + 24
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 5>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    b = std::sqrt(1.00 - a * a);
    SetPoint<_T>(n, a, b, 0., v, x, y, z, w);
    SetPoint<_T>(n + 1, -a, b, 0., v, x, y, z, w);
    SetPoint<_T>(n + 2, a, -b, 0., v, x, y, z, w);
    SetPoint<_T>(n + 3, -a, -b, 0., v, x, y, z, w);

    SetPoint<_T>(n + 4, b, a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 5, -b, a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 6, b, -a, 0., v, x, y, z, w);
    SetPoint<_T>(n + 7, -b, -a, 0., v, x, y, z, w);

    SetPoint<_T>(n + 8, a, 0., b, v, x, y, z, w);
    SetPoint<_T>(n + 9, -a, 0., b, v, x, y, z, w);
    SetPoint<_T>(n + 10, a, 0., -b, v, x, y, z, w);
    SetPoint<_T>(n + 11, -a, 0., -b, v, x, y, z, w);

    SetPoint<_T>(n + 12, b, 0., a, v, x, y, z, w);
    SetPoint<_T>(n + 13, -b, 0., a, v, x, y, z, w);
    SetPoint<_T>(n + 14, b, 0., -a, v, x, y, z, w);
    SetPoint<_T>(n + 15, -b, 0., -a, v, x, y, z, w);

    SetPoint<_T>(n + 16, 0., a, b, v, x, y, z, w);
    SetPoint<_T>(n + 17, 0., -a, b, v, x, y, z, w);
    SetPoint<_T>(n + 18, 0., a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 19, 0., -a, -b, v, x, y, z, w);

    SetPoint<_T>(n + 20, 0., b, a, v, x, y, z, w);
    SetPoint<_T>(n + 21, 0., -b, a, v, x, y, z, w);
    SetPoint<_T>(n + 22, 0., b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 23, 0., -b, -a, v, x, y, z, w);

    n = n + 24;
    return n;
  }
};

/// n = n + 48
template <std::floating_point _T, int _C>
struct LebedevGenerator<_T, _C, typename std::enable_if<_C == 6>::type> {
  static int Apply(int n, _T a, _T b, _T v, _T *x, _T *y, _T *z, _T *w) {
    _T c = std::sqrt(1.00 - a * a - b * b);
    SetPoint<_T>(n, a, b, c, v, x, y, z, w);
    SetPoint<_T>(n + 1, -a, b, c, v, x, y, z, w);
    SetPoint<_T>(n + 2, a, -b, c, v, x, y, z, w);
    SetPoint<_T>(n + 3, -a, -b, c, v, x, y, z, w);
    SetPoint<_T>(n + 4, a, b, -c, v, x, y, z, w);
    SetPoint<_T>(n + 5, -a, b, -c, v, x, y, z, w);
    SetPoint<_T>(n + 6, a, -b, -c, v, x, y, z, w);
    SetPoint<_T>(n + 7, -a, -b, -c, v, x, y, z, w);

    SetPoint<_T>(n + 8, a, c, b, v, x, y, z, w);
    SetPoint<_T>(n + 9, -a, c, b, v, x, y, z, w);
    SetPoint<_T>(n + 10, a, -c, b, v, x, y, z, w);
    SetPoint<_T>(n + 11, -a, -c, b, v, x, y, z, w);
    SetPoint<_T>(n + 12, a, c, -b, v, x, y, z, w);
    SetPoint<_T>(n + 13, -a, c, -b, v, x, y, z, w);
    SetPoint<_T>(n + 14, a, -c, -b, v, x, y, z, w);
    SetPoint<_T>(n + 15, -a, -c, -b, v, x, y, z, w);

    SetPoint<_T>(n + 16, b, a, c, v, x, y, z, w);
    SetPoint<_T>(n + 17, -b, a, c, v, x, y, z, w);
    SetPoint<_T>(n + 18, b, -a, c, v, x, y, z, w);
    SetPoint<_T>(n + 19, -b, -a, c, v, x, y, z, w);
    SetPoint<_T>(n + 20, b, a, -c, v, x, y, z, w);
    SetPoint<_T>(n + 21, -b, a, -c, v, x, y, z, w);
    SetPoint<_T>(n + 22, b, -a, -c, v, x, y, z, w);
    SetPoint<_T>(n + 23, -b, -a, -c, v, x, y, z, w);

    SetPoint<_T>(n + 24, b, c, a, v, x, y, z, w);
    SetPoint<_T>(n + 25, -b, c, a, v, x, y, z, w);
    SetPoint<_T>(n + 26, b, -c, a, v, x, y, z, w);
    SetPoint<_T>(n + 27, -b, -c, a, v, x, y, z, w);
    SetPoint<_T>(n + 28, b, c, -a, v, x, y, z, w);
    SetPoint<_T>(n + 29, -b, c, -a, v, x, y, z, w);
    SetPoint<_T>(n + 30, b, -c, -a, v, x, y, z, w);
    SetPoint<_T>(n + 31, -b, -c, -a, v, x, y, z, w);

    SetPoint<_T>(n + 32, c, a, b, v, x, y, z, w);
    SetPoint<_T>(n + 33, -c, a, b, v, x, y, z, w);
    SetPoint<_T>(n + 34, c, -a, b, v, x, y, z, w);
    SetPoint<_T>(n + 35, -c, -a, b, v, x, y, z, w);
    SetPoint<_T>(n + 36, c, a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 37, -c, a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 38, c, -a, -b, v, x, y, z, w);
    SetPoint<_T>(n + 39, -c, -a, -b, v, x, y, z, w);

    SetPoint<_T>(n + 40, c, b, a, v, x, y, z, w);
    SetPoint<_T>(n + 41, -c, b, a, v, x, y, z, w);
    SetPoint<_T>(n + 42, c, -b, a, v, x, y, z, w);
    SetPoint<_T>(n + 43, -c, -b, a, v, x, y, z, w);
    SetPoint<_T>(n + 44, c, b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 45, -c, b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 46, c, -b, -a, v, x, y, z, w);
    SetPoint<_T>(n + 47, -c, -b, -a, v, x, y, z, w);
    n = n + 48;
    return n;
  }
};

template <std::floating_point _T> void L6(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.1666666666666667, vx, vy, vz, w);
}

template <std::floating_point _T> void L14(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0666666666666667, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0750000000000000, vx, vy, vz, w);
}

template <std::floating_point _T> void L26(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0476190476190476, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0380952380952381, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0321428571428571, vx, vy, vz, w);
}

template <std::floating_point _T> void L38(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0095238095238095, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0321428571428571, vx, vy, vz, w);
  GenerateOH<_T, 5>(14, 0.4597008433809831, 0.0000000000000000,
                    0.0285714285714286, vx, vy, vz, w);
}

template <std::floating_point _T> void L50(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0126984126984127, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0225749559082892, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0210937500000000, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.3015113445777636, 0.0000000000000000,
                    0.0201733355379189, vx, vy, vz, w);
}

template <std::floating_point _T> void L74(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0005130671797338, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0166040695657420, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    -0.0295860389610390, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.4803844614152614, 0.0000000000000000,
                    0.0265762070821595, vx, vy, vz, w);
  GenerateOH<_T, 5>(50, 0.3207726489807764, 0.0000000000000000,
                    0.0165221709937157, vx, vy, vz, w);
}

template <std::floating_point _T> void L86(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0115440115440115, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0119439090858563, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.3696028464541502, 0.0000000000000000,
                    0.0111105557106034, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.6943540066026664, 0.0000000000000000,
                    0.0118765012945371, vx, vy, vz, w);
  GenerateOH<_T, 5>(62, 0.3742430390903412, 0.0000000000000000,
                    0.0118123037469045, vx, vy, vz, w);
}

template <std::floating_point _T> void L110(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0038282704949372, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0097937375124875, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.1851156353447362, 0.0000000000000000,
                    0.0082117372831911, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.6904210483822922, 0.0000000000000000,
                    0.0099428148911781, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.3956894730559419, 0.0000000000000000,
                    0.0095954713360710, vx, vy, vz, w);
  GenerateOH<_T, 5>(86, 0.4783690288121502, 0.0000000000000000,
                    0.0096949963616630, vx, vy, vz, w);
}

template <std::floating_point _T> void L146(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0005996313688621, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0073729997186208, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0072105153601445, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.6764410400114264, 0.0000000000000000,
                    0.0071163554931176, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.4174961227965453, 0.0000000000000000,
                    0.0067538294863145, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.1574676672039082, 0.0000000000000000,
                    0.0075743941590540, vx, vy, vz, w);
  GenerateOH<_T, 6>(98, 0.1403553811713183, 0.4493328323269557,
                    0.0069910873533033, vx, vy, vz, w);
}

template <std::floating_point _T> void L170(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0055448429020374, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0060713327706708, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0063836747735151, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.2551252621114134, 0.0000000000000000,
                    0.0051833875877478, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.6743601460362766, 0.0000000000000000,
                    0.0063179290098137, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.4318910696719410, 0.0000000000000000,
                    0.0062016700065891, vx, vy, vz, w);
  GenerateOH<_T, 5>(98, 0.2613931360335988, 0.0000000000000000,
                    0.0054771433851373, vx, vy, vz, w);
  GenerateOH<_T, 6>(122, 0.4990453161796037, 0.1446630744325115,
                    0.0059683839876812, vx, vy, vz, w);
}

template <std::floating_point _T> void L194(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0017823404472446, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0057169059499771, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0055733831788487, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.6712973442695226, 0.0000000000000000,
                    0.0056087040825880, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.2892465627575439, 0.0000000000000000,
                    0.0051582377118054, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.4446933178717437, 0.0000000000000000,
                    0.0055187714672736, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.1299335447650067, 0.0000000000000000,
                    0.0041067770281694, vx, vy, vz, w);
  GenerateOH<_T, 5>(122, 0.3457702197611283, 0.0000000000000000,
                    0.0050518460646148, vx, vy, vz, w);
  GenerateOH<_T, 6>(146, 0.1590417105383530, 0.8360360154824589,
                    0.0055302489162331, vx, vy, vz, w);
}

template <std::floating_point _T> void L230(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    -0.0552263991972732, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0044502746074452, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.4492044687397611, 0.0000000000000000,
                    0.0044968410679214, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.2520419490210201, 0.0000000000000000,
                    0.0050491534504787, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.6981906658447242, 0.0000000000000000,
                    0.0039764080180519, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.6587405243460960, 0.0000000000000000,
                    0.0044014006503810, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.0403854405009766, 0.0000000000000000,
                    0.0172454435054440, vx, vy, vz, w);
  GenerateOH<_T, 5>(134, 0.5823842309715584, 0.0000000000000000,
                    0.0042310830953573, vx, vy, vz, w);
  GenerateOH<_T, 5>(158, 0.3545877390518688, 0.0000000000000000,
                    0.0051980698640644, vx, vy, vz, w);
  GenerateOH<_T, 6>(182, 0.2272181808998187, 0.4864661535886647,
                    0.0046957209725689, vx, vy, vz, w);
}

template <std::floating_point _T> void L266(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    -0.0013137691273270, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    -0.0025227287048593, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0041868538817006, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.7039373391585475, 0.0000000000000000,
                    0.0053151679778109, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.1012526248572414, 0.0000000000000000,
                    0.0040471423770862, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.4647448726420539, 0.0000000000000000,
                    0.0041124823944070, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.3277420654971629, 0.0000000000000000,
                    0.0035955848997588, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.6620338663699974, 0.0000000000000000,
                    0.0042561313514282, vx, vy, vz, w);
  GenerateOH<_T, 5>(146, 0.8506508083520399, 0.0000000000000000,
                    0.0042295827006472, vx, vy, vz, w);
  GenerateOH<_T, 6>(170, 0.3233484542692899, 0.1153112011009701,
                    0.0040809142257805, vx, vy, vz, w);
  GenerateOH<_T, 6>(218, 0.2314790158712601, 0.5244939240922365,
                    0.0040714675938310, vx, vy, vz, w);
}

template <std::floating_point _T> void L302(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0008545911725128, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0035991192850256, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.3515640345570105, 0.0000000000000000,
                    0.0034497884243059, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.6566329410219612, 0.0000000000000000,
                    0.0036048226014199, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.4729054132581005, 0.0000000000000000,
                    0.0035767296617434, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.0961830852261478, 0.0000000000000000,
                    0.0023521014136892, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.2219645236294178, 0.0000000000000000,
                    0.0031089531224137, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.7011766416089545, 0.0000000000000000,
                    0.0036500458076773, vx, vy, vz, w);
  GenerateOH<_T, 5>(158, 0.2644152887060663, 0.0000000000000000,
                    0.0029823449631718, vx, vy, vz, w);
  GenerateOH<_T, 5>(182, 0.5718955891878961, 0.0000000000000000,
                    0.0036008209322165, vx, vy, vz, w);
  GenerateOH<_T, 6>(206, 0.2510034751770465, 0.8000727494073951,
                    0.0035715405542734, vx, vy, vz, w);
  GenerateOH<_T, 6>(254, 0.1233548532583327, 0.4127724083168531,
                    0.0033923122050062, vx, vy, vz, w);
}

template <std::floating_point _T> void L350(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0030067967494539, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0030506277456508, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.7068965463912316, 0.0000000000000000,
                    0.0016211046002890, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.4794682625712025, 0.0000000000000000,
                    0.0030057014849018, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.1927533154878019, 0.0000000000000000,
                    0.0029909925296538, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.6930357961327123, 0.0000000000000000,
                    0.0029821706441076, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.3608302115520091, 0.0000000000000000,
                    0.0027215642373110, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.6498486161496169, 0.0000000000000000,
                    0.0030335137958111, vx, vy, vz, w);
  GenerateOH<_T, 5>(158, 0.1932945013230339, 0.0000000000000000,
                    0.0030079495552185, vx, vy, vz, w);
  GenerateOH<_T, 5>(182, 0.3800494919899303, 0.0000000000000000,
                    0.0028819646030553, vx, vy, vz, w);
  GenerateOH<_T, 6>(206, 0.2899558825499574, 0.7934537856582315,
                    0.0029583576265357, vx, vy, vz, w);
  GenerateOH<_T, 6>(254, 0.0968412145510396, 0.8280801506686862,
                    0.0030360200264071, vx, vy, vz, w);
  GenerateOH<_T, 6>(302, 0.1833434647041659, 0.9074658265305127,
                    0.0028321874039263, vx, vy, vz, w);
}

template <std::floating_point _T> void L434(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0005265897968224, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0025482199720026, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0025123174189273, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.6909346307509111, 0.0000000000000000,
                    0.0025304038011864, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.1774836054609158, 0.0000000000000000,
                    0.0020142790209185, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.4914342637784746, 0.0000000000000000,
                    0.0025017251684029, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.6456664707424256, 0.0000000000000000,
                    0.0025132671745976, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.2861289010307638, 0.0000000000000000,
                    0.0023026947822274, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.0756808436717802, 0.0000000000000000,
                    0.0014624956215946, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.3927259763368002, 0.0000000000000000,
                    0.0024453734373130, vx, vy, vz, w);
  GenerateOH<_T, 5>(194, 0.8818132877794288, 0.0000000000000000,
                    0.0024174423756390, vx, vy, vz, w);
  GenerateOH<_T, 5>(218, 0.9776428111182649, 0.0000000000000000,
                    0.0019109512821795, vx, vy, vz, w);
  GenerateOH<_T, 6>(242, 0.2054823696403044, 0.8689460322872412,
                    0.0024169300443248, vx, vy, vz, w);
  GenerateOH<_T, 6>(290, 0.5905157048925271, 0.7999278543857286,
                    0.0025122368545635, vx, vy, vz, w);
  GenerateOH<_T, 6>(338, 0.5550152361076807, 0.7717462626915901,
                    0.0024966440545531, vx, vy, vz, w);
  GenerateOH<_T, 6>(386, 0.9371809858553722, 0.3344363145343455,
                    0.0022366077604378, vx, vy, vz, w);
}

template <std::floating_point _T> void L590(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0003095121295306, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0018523796985975, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.7040954938227469, 0.0000000000000000,
                    0.0018717906392777, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.6807744066455244, 0.0000000000000000,
                    0.0018588125854383, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.6372546939258752, 0.0000000000000000,
                    0.0018520288282962, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.5044419707800358, 0.0000000000000000,
                    0.0018467159561512, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.4215761784010967, 0.0000000000000000,
                    0.0018184717781628, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.3317920736472123, 0.0000000000000000,
                    0.0017495646572812, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.2384736701421887, 0.0000000000000000,
                    0.0016172106472544, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.1459036449157763, 0.0000000000000000,
                    0.0013847372348517, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.0609503411550720, 0.0000000000000000,
                    0.0009764331165051, vx, vy, vz, w);
  GenerateOH<_T, 5>(230, 0.6116843442009876, 0.0000000000000000,
                    0.0018571611967741, vx, vy, vz, w);
  GenerateOH<_T, 5>(254, 0.3964755348199858, 0.0000000000000000,
                    0.0017051539963959, vx, vy, vz, w);
  GenerateOH<_T, 5>(278, 0.1724782009907724, 0.0000000000000000,
                    0.0013003216858860, vx, vy, vz, w);
  GenerateOH<_T, 6>(302, 0.5610263808622060, 0.3518280927733519,
                    0.0018428664729053, vx, vy, vz, w);
  GenerateOH<_T, 6>(350, 0.4742392842551980, 0.2634716655937950,
                    0.0018026589343775, vx, vy, vz, w);
  GenerateOH<_T, 6>(398, 0.5984126497885380, 0.1816640840360209,
                    0.0018498305604437, vx, vy, vz, w);
  GenerateOH<_T, 6>(446, 0.3791035407695563, 0.1720795225656878,
                    0.0017139045071067, vx, vy, vz, w);
  GenerateOH<_T, 6>(494, 0.2778673190586244, 0.0821302158193251,
                    0.0015552136033968, vx, vy, vz, w);
  GenerateOH<_T, 6>(542, 0.5033564271075117, 0.0899920584207488,
                    0.0018022391280085, vx, vy, vz, w);
}

template <std::floating_point _T> void L770(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0002192942088181, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0014364336173191, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0014219403443359, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0508720441050236, 0.0000000000000000,
                    0.0006798123511051, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.1228198790178831, 0.0000000000000000,
                    0.0009913184235295, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.2026890814408786, 0.0000000000000000,
                    0.0011802078332389, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.2847745156464294, 0.0000000000000000,
                    0.0012965996020809, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.3656719078978026, 0.0000000000000000,
                    0.0013658714274283, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.4428264886713469, 0.0000000000000000,
                    0.0014029886047753, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.5140619627249735, 0.0000000000000000,
                    0.0014186455635956, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.6306401219166803, 0.0000000000000000,
                    0.0014213767418517, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.6716883332022612, 0.0000000000000000,
                    0.0014239964754910, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.6979792685336881, 0.0000000000000000,
                    0.0014315540421786, vx, vy, vz, w);
  GenerateOH<_T, 5>(266, 0.1446865674195309, 0.0000000000000000,
                    0.0009254401499865, vx, vy, vz, w);
  GenerateOH<_T, 5>(290, 0.3390263475411216, 0.0000000000000000,
                    0.0012502399950535, vx, vy, vz, w);
  GenerateOH<_T, 5>(314, 0.5335804651263506, 0.0000000000000000,
                    0.0013943658433292, vx, vy, vz, w);
  GenerateOH<_T, 6>(338, 0.0694402439334941, 0.2355187894242326,
                    0.0011270890946717, vx, vy, vz, w);
  GenerateOH<_T, 6>(386, 0.2269004109529460, 0.4102182474045730,
                    0.0013457537609107, vx, vy, vz, w);
  GenerateOH<_T, 6>(434, 0.0802557460777534, 0.6214302417481605,
                    0.0014249572833168, vx, vy, vz, w);
  GenerateOH<_T, 6>(482, 0.1467999527896572, 0.3245284345717394,
                    0.0012615233412377, vx, vy, vz, w);
  GenerateOH<_T, 6>(530, 0.1571507769824727, 0.5224482189696630,
                    0.0013925471060527, vx, vy, vz, w);
  GenerateOH<_T, 6>(578, 0.2365702993157246, 0.6017546634089558,
                    0.0014187616778777, vx, vy, vz, w);
  GenerateOH<_T, 6>(626, 0.0771481586676573, 0.4346575516141163,
                    0.0013383666844796, vx, vy, vz, w);
  GenerateOH<_T, 6>(674, 0.3062936666210730, 0.4908826589037616,
                    0.0013937008626761, vx, vy, vz, w);
  GenerateOH<_T, 6>(722, 0.3822477379524787, 0.5648768149099500,
                    0.0014159147574669, vx, vy, vz, w);
}

template <std::floating_point _T> void L974(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0001438294190527, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0011257722882870, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0429296354534135, 0.0000000000000000,
                    0.0004948029341949, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.1051426854086404, 0.0000000000000000,
                    0.0007357990109125, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.1750024867623087, 0.0000000000000000,
                    0.0008889132771304, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.2477653379650257, 0.0000000000000000,
                    0.0009888347838921, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.3206567123955957, 0.0000000000000000,
                    0.0010532996817095, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.3916520749849983, 0.0000000000000000,
                    0.0010927788070146, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.4590825874187624, 0.0000000000000000,
                    0.0011143893940632, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.5214563888415861, 0.0000000000000000,
                    0.0011237247880516, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.6253170244654199, 0.0000000000000000,
                    0.0011252393252438, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.6637926744523170, 0.0000000000000000,
                    0.0011261532718159, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.6910410398498301, 0.0000000000000000,
                    0.0011302869311238, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.7052907007457760, 0.0000000000000000,
                    0.0011349865343640, vx, vy, vz, w);
  GenerateOH<_T, 5>(302, 0.1236686762657990, 0.0000000000000000,
                    0.0006823367927110, vx, vy, vz, w);
  GenerateOH<_T, 5>(326, 0.2940777114468387, 0.0000000000000000,
                    0.0009454158160447, vx, vy, vz, w);
  GenerateOH<_T, 5>(350, 0.4697753849207649, 0.0000000000000000,
                    0.0010744299753857, vx, vy, vz, w);
  GenerateOH<_T, 5>(374, 0.6334563241139567, 0.0000000000000000,
                    0.0011293000865691, vx, vy, vz, w);
  GenerateOH<_T, 6>(398, 0.0597404861418134, 0.2029128752777523,
                    0.0008436884500902, vx, vy, vz, w);
  GenerateOH<_T, 6>(446, 0.1375760408473636, 0.4602621942484054,
                    0.0010752557204489, vx, vy, vz, w);
  GenerateOH<_T, 6>(494, 0.3391016526336286, 0.5030673999662036,
                    0.0011085772368645, vx, vy, vz, w);
  GenerateOH<_T, 6>(542, 0.1271675191439820, 0.2817606422442134,
                    0.0009566475323783, vx, vy, vz, w);
  GenerateOH<_T, 6>(590, 0.2693120740413512, 0.4331561291720157,
                    0.0010806632507174, vx, vy, vz, w);
  GenerateOH<_T, 6>(638, 0.1419786452601918, 0.6256167358580814,
                    0.0011267971311963, vx, vy, vz, w);
  GenerateOH<_T, 6>(686, 0.0670928460073826, 0.3798395216859157,
                    0.0010225687153581, vx, vy, vz, w);
  GenerateOH<_T, 6>(734, 0.0705773818325617, 0.5517505421423520,
                    0.0011089602677131, vx, vy, vz, w);
  GenerateOH<_T, 6>(782, 0.2783888477882155, 0.6029619156159187,
                    0.0011227906534358, vx, vy, vz, w);
  GenerateOH<_T, 6>(830, 0.1979578938917407, 0.3589606329589096,
                    0.0010324018471175, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.2087307061103274, 0.5348666438135476,
                    0.0011072493822839, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.4055122137872836, 0.5674997546074373,
                    0.0011217800485200, vx, vy, vz, w);
}

template <std::floating_point _T> void L1202(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0001105189233268, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0009205232738091, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0009133159786444, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0371263644965709, 0.0000000000000000,
                    0.0003690421898018, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0914006041226222, 0.0000000000000000,
                    0.0005603990928681, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.1531077852469906, 0.0000000000000000,
                    0.0006865297629283, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.2180928891660612, 0.0000000000000000,
                    0.0007720338551146, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.2839874532200175, 0.0000000000000000,
                    0.0008301545958895, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.3491177600963764, 0.0000000000000000,
                    0.0008686692550180, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.4121431461444309, 0.0000000000000000,
                    0.0008927076285847, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.4718993627149127, 0.0000000000000000,
                    0.0009060820238568, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.5273145452842337, 0.0000000000000000,
                    0.0009119777254941, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.6209475332444019, 0.0000000000000000,
                    0.0009128720138604, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.6569722711857291, 0.0000000000000000,
                    0.0009130714935692, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.6841788309070143, 0.0000000000000000,
                    0.0009152873784554, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.7012604330123631, 0.0000000000000000,
                    0.0009187436274322, vx, vy, vz, w);
  GenerateOH<_T, 5>(338, 0.1072382215478166, 0.0000000000000000,
                    0.0005176977312966, vx, vy, vz, w);
  GenerateOH<_T, 5>(362, 0.2582068959496968, 0.0000000000000000,
                    0.0007331143682101, vx, vy, vz, w);
  GenerateOH<_T, 5>(386, 0.4172752955306717, 0.0000000000000000,
                    0.0008463232836380, vx, vy, vz, w);
  GenerateOH<_T, 5>(410, 0.5700366911792503, 0.0000000000000000,
                    0.0009031122694254, vx, vy, vz, w);
  GenerateOH<_T, 6>(434, 0.9827986018263947, 0.1771774022615325,
                    0.0006485778453163, vx, vy, vz, w);
  GenerateOH<_T, 6>(482, 0.9624249230326228, 0.2475716463426288,
                    0.0007435030910982, vx, vy, vz, w);
  GenerateOH<_T, 6>(530, 0.9402007994128811, 0.3354616289066489,
                    0.0007998527891839, vx, vy, vz, w);
  GenerateOH<_T, 6>(578, 0.9320822040143202, 0.3173615246611977,
                    0.0008101731497468, vx, vy, vz, w);
  GenerateOH<_T, 6>(626, 0.9043674199393299, 0.4090268427085357,
                    0.0008483389574594, vx, vy, vz, w);
  GenerateOH<_T, 6>(674, 0.8912407560074747, 0.3854291150669224,
                    0.0008556299257312, vx, vy, vz, w);
  GenerateOH<_T, 6>(722, 0.8676435628462708, 0.4932221184851285,
                    0.0008803208679738, vx, vy, vz, w);
  GenerateOH<_T, 6>(770, 0.8581979986041619, 0.4785320675922435,
                    0.0008811048182426, vx, vy, vz, w);
  GenerateOH<_T, 6>(818, 0.8396753624049856, 0.4507422593157064,
                    0.0008850282341265, vx, vy, vz, w);
  GenerateOH<_T, 6>(866, 0.8165288564022188, 0.5632123020762100,
                    0.0009021342299041, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.8015469370783529, 0.5434303569693900,
                    0.0009010091677105, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.7773563069070351, 0.5123518486419871,
                    0.0009022692938427, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.7661621213900394, 0.6394279634749102,
                    0.0009158016174693, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.7553584143533510, 0.6269805509024392,
                    0.0009131578003189, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.7344305757559503, 0.6031161693096310,
                    0.0009107813579483, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.7043837184021765, 0.5693702498468441,
                    0.0009105760258970, vx, vy, vz, w);
}

template <std::floating_point _T> void L1454(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000777716074326, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0007557646413005, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0322929066341385, 0.0000000000000000,
                    0.0002841633806091, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.0803673327146222, 0.0000000000000000,
                    0.0004374419127054, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.1354289960531653, 0.0000000000000000,
                    0.0005417174740872, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.1938963861114426, 0.0000000000000000,
                    0.0006148000891359, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.2537343715011275, 0.0000000000000000,
                    0.0006664394485801, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.3135251434752570, 0.0000000000000000,
                    0.0007025039356923, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.3721558339375338, 0.0000000000000000,
                    0.0007268511789250, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.4286809575195696, 0.0000000000000000,
                    0.0007422637534209, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.4822510128282994, 0.0000000000000000,
                    0.0007509545035841, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.5320679333566263, 0.0000000000000000,
                    0.0007548535057718, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.6172998195394274, 0.0000000000000000,
                    0.0007554088969774, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.6510679849127481, 0.0000000000000000,
                    0.0007553147174443, vx, vy, vz, w);
  GenerateOH<_T, 4>(302, 0.6777315251687360, 0.0000000000000000,
                    0.0007564767653292, vx, vy, vz, w);
  GenerateOH<_T, 4>(326, 0.6963109410648741, 0.0000000000000000,
                    0.0007587991808519, vx, vy, vz, w);
  GenerateOH<_T, 4>(350, 0.7058935009831749, 0.0000000000000000,
                    0.0007608261832033, vx, vy, vz, w);
  GenerateOH<_T, 5>(374, 0.9955546194091857, 0.0000000000000000,
                    0.0004021680447875, vx, vy, vz, w);
  GenerateOH<_T, 5>(398, 0.9734115901794209, 0.0000000000000000,
                    0.0005804871793946, vx, vy, vz, w);
  GenerateOH<_T, 5>(422, 0.9275693732388626, 0.0000000000000000,
                    0.0006792151955945, vx, vy, vz, w);
  GenerateOH<_T, 5>(446, 0.8568022422795103, 0.0000000000000000,
                    0.0007336741211286, vx, vy, vz, w);
  GenerateOH<_T, 5>(470, 0.7623495553719372, 0.0000000000000000,
                    0.0007581866300990, vx, vy, vz, w);
  GenerateOH<_T, 6>(494, 0.5707522908892223, 0.4387028039889501,
                    0.0007538257859801, vx, vy, vz, w);
  GenerateOH<_T, 6>(542, 0.5196463388403083, 0.3858908414762617,
                    0.0007483517247053, vx, vy, vz, w);
  GenerateOH<_T, 6>(590, 0.4646337531215351, 0.3301937372343854,
                    0.0007371763661112, vx, vy, vz, w);
  GenerateOH<_T, 6>(638, 0.4063901697557691, 0.2725423573563777,
                    0.0007183448895757, vx, vy, vz, w);
  GenerateOH<_T, 6>(686, 0.3456329466643087, 0.2139510237495250,
                    0.0006895815529822, vx, vy, vz, w);
  GenerateOH<_T, 6>(734, 0.2831395121050332, 0.1555922309786647,
                    0.0006480105801793, vx, vy, vz, w);
  GenerateOH<_T, 6>(782, 0.2197682022925330, 0.0989287897968610,
                    0.0005897558896595, vx, vy, vz, w);
  GenerateOH<_T, 6>(830, 0.1564696098650355, 0.0459864291067551,
                    0.0005095708849247, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.6027356673721295, 0.3376625140173426,
                    0.0007536906428910, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.5496032320255096, 0.2822301309727988,
                    0.0007472505965575, vx, vy, vz, w);
  GenerateOH<_T, 6>(974, 0.4921707755234567, 0.2248632342592540,
                    0.0007343017132280, vx, vy, vz, w);
  GenerateOH<_T, 6>(1022, 0.4309422998598483, 0.1666224723456479,
                    0.0007130871582177, vx, vy, vz, w);
  GenerateOH<_T, 6>(1070, 0.3664108182313672, 0.1086964901822169,
                    0.0006817022032113, vx, vy, vz, w);
  GenerateOH<_T, 6>(1118, 0.2990189057758436, 0.0525198978412008,
                    0.0006380941145604, vx, vy, vz, w);
  GenerateOH<_T, 6>(1166, 0.6268724013144998, 0.2297523657550023,
                    0.0007550381377920, vx, vy, vz, w);
  GenerateOH<_T, 6>(1214, 0.5707324144834607, 0.1723080607093800,
                    0.0007478646640145, vx, vy, vz, w);
  GenerateOH<_T, 6>(1262, 0.5096360901960365, 0.1140238465390513,
                    0.0007335918720601, vx, vy, vz, w);
  GenerateOH<_T, 6>(1310, 0.4438729938312456, 0.0561152209588254,
                    0.0007110120527658, vx, vy, vz, w);
  GenerateOH<_T, 6>(1358, 0.6419978471082389, 0.1164174423140873,
                    0.0007571363978690, vx, vy, vz, w);
  GenerateOH<_T, 6>(1406, 0.5817218061802611, 0.0579758953144522,
                    0.0007489908329079, vx, vy, vz, w);
}

template <std::floating_point _T> void L1730(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000630904943742, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0006398287705572, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0006357185073531, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0286092312619466, 0.0000000000000000,
                    0.0002221207162188, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0714255676771152, 0.0000000000000000,
                    0.0003475784022287, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.1209199540995559, 0.0000000000000000,
                    0.0004350742443590, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.1738673106594379, 0.0000000000000000,
                    0.0004978569136522, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.2284645438467734, 0.0000000000000000,
                    0.0005435036221998, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.2834807671701512, 0.0000000000000000,
                    0.0005765913388220, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.3379680145467339, 0.0000000000000000,
                    0.0006001200359226, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.3911355454819537, 0.0000000000000000,
                    0.0006162178172718, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.4422860353001403, 0.0000000000000000,
                    0.0006265218152438, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.4907781568726057, 0.0000000000000000,
                    0.0006323987160974, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.5360006153211468, 0.0000000000000000,
                    0.0006350767851541, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.6142105973596603, 0.0000000000000000,
                    0.0006354362775297, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.6459300387977503, 0.0000000000000000,
                    0.0006352302462706, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.6718056125089225, 0.0000000000000000,
                    0.0006358117881418, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.6910888533186254, 0.0000000000000000,
                    0.0006373101590310, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.7030467416823252, 0.0000000000000000,
                    0.0006390428961369, vx, vy, vz, w);
  GenerateOH<_T, 5>(410, 0.0835495116635465, 0.0000000000000000,
                    0.0003186913449947, vx, vy, vz, w);
  GenerateOH<_T, 5>(434, 0.2050143009099486, 0.0000000000000000,
                    0.0004678028558592, vx, vy, vz, w);
  GenerateOH<_T, 5>(458, 0.3370208290706637, 0.0000000000000000,
                    0.0005538829697599, vx, vy, vz, w);
  GenerateOH<_T, 5>(482, 0.4689051484233963, 0.0000000000000000,
                    0.0006044475907190, vx, vy, vz, w);
  GenerateOH<_T, 5>(506, 0.5939400424557334, 0.0000000000000000,
                    0.0006313575103509, vx, vy, vz, w);
  GenerateOH<_T, 6>(530, 0.1394983311832261, 0.0409758116205034,
                    0.0004078626431856, vx, vy, vz, w);
  GenerateOH<_T, 6>(578, 0.1967999180485014, 0.0885198739129335,
                    0.0004759933057813, vx, vy, vz, w);
  GenerateOH<_T, 6>(626, 0.2546183732548967, 0.1397680182969819,
                    0.0005268151186413, vx, vy, vz, w);
  GenerateOH<_T, 6>(674, 0.3121281074713875, 0.1929452542226526,
                    0.0005643048560507, vx, vy, vz, w);
  GenerateOH<_T, 6>(722, 0.3685981078502492, 0.2467898337061562,
                    0.0005914501076613, vx, vy, vz, w);
  GenerateOH<_T, 6>(770, 0.4233760321547856, 0.3003104124785409,
                    0.0006104561257874, vx, vy, vz, w);
  GenerateOH<_T, 6>(818, 0.4758671236059246, 0.3526684328175033,
                    0.0006230252860708, vx, vy, vz, w);
  GenerateOH<_T, 6>(866, 0.5255178579796463, 0.4031134861145713,
                    0.0006305618761761, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.5718025633734589, 0.4509426448342351,
                    0.0006343092767598, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.2686927772723415, 0.0471132250242325,
                    0.0005176268945738, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.3306006819904809, 0.0978448730394269,
                    0.0005564840313314, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.3904906850594983, 0.1505395810025273,
                    0.0005856426671039, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.4479957951904390, 0.2039728156296050,
                    0.0006066386925777, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.5027076848919780, 0.2571529941121107,
                    0.0006208824962234, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.5542087392260217, 0.3092191375815670,
                    0.0006296314297823, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.6020850887375186, 0.3593807506130276,
                    0.0006340423756792, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.4019851409179594, 0.0506338993437867,
                    0.0005829627677107, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.4635614567449800, 0.1032422269160612,
                    0.0006048693376081, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.5215860931591575, 0.1566322094006254,
                    0.0006202362317732, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.5758202499099271, 0.2098082827491099,
                    0.0006299005328404, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.6259893683876795, 0.2618824114553391,
                    0.0006347722390609, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.5313795124811891, 0.0526324501933856,
                    0.0006203778981239, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.5893317955931995, 0.1061059730982005,
                    0.0006308414671240, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.6426246321215801, 0.1594171564034221,
                    0.0006362706466959, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.6511904367376113, 0.0535478953656554,
                    0.0006375414170333, vx, vy, vz, w);
}

template <std::floating_point _T> void L2030(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000465603189920, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0005421549195296, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0254083533681435, 0.0000000000000000,
                    0.0001778522133347, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.0639932280050492, 0.0000000000000000,
                    0.0002811325405683, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.1088269469804125, 0.0000000000000000,
                    0.0003548896312631, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.1570670798818287, 0.0000000000000000,
                    0.0004090310897173, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.2071163932282514, 0.0000000000000000,
                    0.0004493286134170, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.2578914044450844, 0.0000000000000000,
                    0.0004793728447963, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.3085687558169623, 0.0000000000000000,
                    0.0005015415319164, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.3584719706267024, 0.0000000000000000,
                    0.0005175127372678, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.4070135594428709, 0.0000000000000000,
                    0.0005285522262081, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.4536618626222638, 0.0000000000000000,
                    0.0005356832703714, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.4979195686463577, 0.0000000000000000,
                    0.0005397914736175, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.5393075111126999, 0.0000000000000000,
                    0.0005416899441600, vx, vy, vz, w);
  GenerateOH<_T, 4>(302, 0.6115617676843916, 0.0000000000000000,
                    0.0005419308476890, vx, vy, vz, w);
  GenerateOH<_T, 4>(326, 0.6414308435160159, 0.0000000000000000,
                    0.0005416936902031, vx, vy, vz, w);
  GenerateOH<_T, 4>(350, 0.6664099412721607, 0.0000000000000000,
                    0.0005419544338703, vx, vy, vz, w);
  GenerateOH<_T, 4>(374, 0.6859161771214913, 0.0000000000000000,
                    0.0005428983656631, vx, vy, vz, w);
  GenerateOH<_T, 4>(398, 0.6993625593503890, 0.0000000000000000,
                    0.0005442286500098, vx, vy, vz, w);
  GenerateOH<_T, 4>(422, 0.7062393387719380, 0.0000000000000000,
                    0.0005452250345057, vx, vy, vz, w);
  GenerateOH<_T, 5>(446, 0.0747902816834976, 0.0000000000000000,
                    0.0002568002497729, vx, vy, vz, w);
  GenerateOH<_T, 5>(470, 0.1848951153969366, 0.0000000000000000,
                    0.0003827211700292, vx, vy, vz, w);
  GenerateOH<_T, 5>(494, 0.3059529066581305, 0.0000000000000000,
                    0.0004579491561918, vx, vy, vz, w);
  GenerateOH<_T, 5>(518, 0.4285556101021362, 0.0000000000000000,
                    0.0005042003969084, vx, vy, vz, w);
  GenerateOH<_T, 5>(542, 0.5468758653496526, 0.0000000000000000,
                    0.0005312708889976, vx, vy, vz, w);
  GenerateOH<_T, 5>(566, 0.6565821978343439, 0.0000000000000000,
                    0.0005438401790747, vx, vy, vz, w);
  GenerateOH<_T, 6>(590, 0.1253901572367117, 0.0368191722643964,
                    0.0003316041873197, vx, vy, vz, w);
  GenerateOH<_T, 6>(638, 0.1775721510383941, 0.0798248760721330,
                    0.0003899113567154, vx, vy, vz, w);
  GenerateOH<_T, 6>(686, 0.2305693358216114, 0.1264640966592335,
                    0.0004343343327201, vx, vy, vz, w);
  GenerateOH<_T, 6>(734, 0.2836502845992063, 0.1751585683418957,
                    0.0004679415262319, vx, vy, vz, w);
  GenerateOH<_T, 6>(782, 0.3361794746232590, 0.2247995907632670,
                    0.0004930847981631, vx, vy, vz, w);
  GenerateOH<_T, 6>(830, 0.3875979172264824, 0.2745299257422246,
                    0.0005115031867540, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.4374019316999074, 0.3236373482441118,
                    0.0005245217148457, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.4851275843340022, 0.3714967859436741,
                    0.0005332041499895, vx, vy, vz, w);
  GenerateOH<_T, 6>(974, 0.5303391803806868, 0.4175353646321745,
                    0.0005384583126022, vx, vy, vz, w);
  GenerateOH<_T, 6>(1022, 0.5726197380596287, 0.4612084406355461,
                    0.0005411067210799, vx, vy, vz, w);
  GenerateOH<_T, 6>(1070, 0.2431520732564863, 0.0425804013304395,
                    0.0004259797391469, vx, vy, vz, w);
  GenerateOH<_T, 6>(1118, 0.3002096800895869, 0.0886942430672272,
                    0.0004604931368460, vx, vy, vz, w);
  GenerateOH<_T, 6>(1166, 0.3558554457457432, 0.1368811706510655,
                    0.0004871814878255, vx, vy, vz, w);
  GenerateOH<_T, 6>(1214, 0.4097782537048887, 0.1860739985015033,
                    0.0005072242910075, vx, vy, vz, w);
  GenerateOH<_T, 6>(1262, 0.4616337666067458, 0.2354235077395853,
                    0.0005217069845235, vx, vy, vz, w);
  GenerateOH<_T, 6>(1310, 0.5110707008417874, 0.2842074921347011,
                    0.0005315785966280, vx, vy, vz, w);
  GenerateOH<_T, 6>(1358, 0.5577415286163795, 0.3317784414984102,
                    0.0005376833708759, vx, vy, vz, w);
  GenerateOH<_T, 6>(1406, 0.6013060431366950, 0.3775299002040700,
                    0.0005408032092070, vx, vy, vz, w);
  GenerateOH<_T, 6>(1454, 0.3661596767261781, 0.0459936788716459,
                    0.0004842744917905, vx, vy, vz, w);
  GenerateOH<_T, 6>(1502, 0.4237633153506581, 0.0940489377365442,
                    0.0005048926076188, vx, vy, vz, w);
  GenerateOH<_T, 6>(1550, 0.4786328454658452, 0.1431377109091971,
                    0.0005202607980478, vx, vy, vz, w);
  GenerateOH<_T, 6>(1598, 0.5305702076789774, 0.1924186388843570,
                    0.0005309932388326, vx, vy, vz, w);
  GenerateOH<_T, 6>(1646, 0.5793436224231788, 0.2411590944775190,
                    0.0005377419770895, vx, vy, vz, w);
  GenerateOH<_T, 6>(1694, 0.6247069017094747, 0.2886871491583605,
                    0.0005411696331678, vx, vy, vz, w);
  GenerateOH<_T, 6>(1742, 0.4874315552535204, 0.0480497877495321,
                    0.0005197996293282, vx, vy, vz, w);
  GenerateOH<_T, 6>(1790, 0.5427337322059053, 0.0971685719936666,
                    0.0005311120836623, vx, vy, vz, w);
  GenerateOH<_T, 6>(1838, 0.5943493747246700, 0.1465205839795055,
                    0.0005384309319957, vx, vy, vz, w);
  GenerateOH<_T, 6>(1886, 0.6421314033564943, 0.1953579449803574,
                    0.0005421859504052, vx, vy, vz, w);
  GenerateOH<_T, 6>(1934, 0.6020628374713980, 0.0491637501573811,
                    0.0005390948355046, vx, vy, vz, w);
  GenerateOH<_T, 6>(1982, 0.6529222529856881, 0.0986162154012701,
                    0.0005433312705028, vx, vy, vz, w);
}

template <std::floating_point _T> void L2354(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000392261627067, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0004703831750854, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0004678202801282, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0229002464653059, 0.0000000000000000,
                    0.0001437832228980, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0577908665227128, 0.0000000000000000,
                    0.0002303572493578, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.0986310357637598, 0.0000000000000000,
                    0.0002933110752447, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.1428155792982185, 0.0000000000000000,
                    0.0003402905998360, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.1888978116601463, 0.0000000000000000,
                    0.0003759138466870, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.2359091682970210, 0.0000000000000000,
                    0.0004030638447900, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.2831228833706171, 0.0000000000000000,
                    0.0004236591432242, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.3299495857966693, 0.0000000000000000,
                    0.0004390522656947, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.3758840802660796, 0.0000000000000000,
                    0.0004502523466626, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.4204751831009480, 0.0000000000000000,
                    0.0004580577727784, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.4633068518751051, 0.0000000000000000,
                    0.0004631391616616, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.5039849474507313, 0.0000000000000000,
                    0.0004660928953699, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.5421265793440747, 0.0000000000000000,
                    0.0004674751807937, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.6092660230557310, 0.0000000000000000,
                    0.0004676414903933, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.6374654204984869, 0.0000000000000000,
                    0.0004674086492348, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.6615136472609892, 0.0000000000000000,
                    0.0004674928539483, vx, vy, vz, w);
  GenerateOH<_T, 4>(410, 0.6809487285958127, 0.0000000000000000,
                    0.0004680748979686, vx, vy, vz, w);
  GenerateOH<_T, 4>(434, 0.6952980021665196, 0.0000000000000000,
                    0.0004690449806389, vx, vy, vz, w);
  GenerateOH<_T, 4>(458, 0.7041245497695400, 0.0000000000000000,
                    0.0004699877075861, vx, vy, vz, w);
  GenerateOH<_T, 5>(482, 0.0674403308830606, 0.0000000000000000,
                    0.0002099942281069, vx, vy, vz, w);
  GenerateOH<_T, 5>(506, 0.1678684485334166, 0.0000000000000000,
                    0.0003172269150713, vx, vy, vz, w);
  GenerateOH<_T, 5>(530, 0.2793559049539613, 0.0000000000000000,
                    0.0003832051358547, vx, vy, vz, w);
  GenerateOH<_T, 5>(554, 0.3935264218057639, 0.0000000000000000,
                    0.0004252193818147, vx, vy, vz, w);
  GenerateOH<_T, 5>(578, 0.5052629268232558, 0.0000000000000000,
                    0.0004513807963755, vx, vy, vz, w);
  GenerateOH<_T, 5>(602, 0.6107905315437531, 0.0000000000000000,
                    0.0004657797469114, vx, vy, vz, w);
  GenerateOH<_T, 6>(626, 0.1135081039843524, 0.0333195488466259,
                    0.0002733362800523, vx, vy, vz, w);
  GenerateOH<_T, 6>(674, 0.1612866626099378, 0.0724716746543654,
                    0.0003235485368464, vx, vy, vz, w);
  GenerateOH<_T, 6>(722, 0.2100786550168205, 0.1151539110849745,
                    0.0003624908726013, vx, vy, vz, w);
  GenerateOH<_T, 6>(770, 0.2592282009459942, 0.1599491097143677,
                    0.0003925540070713, vx, vy, vz, w);
  GenerateOH<_T, 6>(818, 0.3081740561320203, 0.2058699956028027,
                    0.0004156129781116, vx, vy, vz, w);
  GenerateOH<_T, 6>(866, 0.3564289781578164, 0.2521624953502911,
                    0.0004330644984623, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.4035587288240703, 0.2982090785797674,
                    0.0004459677725921, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.4491671196373903, 0.3434762087235733,
                    0.0004551593004457, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.4928854782917489, 0.3874831357203437,
                    0.0004613341462750, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.5343646791958988, 0.4297814821746926,
                    0.0004651019618270, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.5732683216530990, 0.4699402260943537,
                    0.0004670249536101, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.2214131583218986, 0.0387360204064389,
                    0.0003549555576442, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.2741796504750071, 0.0808949625690201,
                    0.0003856108245249, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.3259797439149485, 0.1251732177620872,
                    0.0004098622845757, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.3765441148826891, 0.1706260286403185,
                    0.0004286328604269, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.4255773574530558, 0.2165115147300408,
                    0.0004427802198994, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.4727795117058430, 0.2622089812225259,
                    0.0004530473511489, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.5178546895819012, 0.3071721431296201,
                    0.0004600805475703, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.5605141192097460, 0.3508998998801138,
                    0.0004644599059958, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.6004763319352512, 0.3929160876166931,
                    0.0004667274455713, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.3352842634946949, 0.0420256345728802,
                    0.0004069360518020, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.3891971629814670, 0.0861430975887085,
                    0.0004260442819919, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.4409875565542281, 0.1314500879380001,
                    0.0004408678508029, vx, vy, vz, w);
  GenerateOH<_T, 6>(1730, 0.4904893058592484, 0.1772189657383859,
                    0.0004518748115549, vx, vy, vz, w);
  GenerateOH<_T, 6>(1778, 0.5375056138769549, 0.2228277110050294,
                    0.0004595564875375, vx, vy, vz, w);
  GenerateOH<_T, 6>(1826, 0.5818255708669969, 0.2677179935014386,
                    0.0004643988774316, vx, vy, vz, w);
  GenerateOH<_T, 6>(1874, 0.6232334858144959, 0.3113675035544165,
                    0.0004668827491647, vx, vy, vz, w);
  GenerateOH<_T, 6>(1922, 0.4489485354492058, 0.0440916237836817,
                    0.0004400541823742, vx, vy, vz, w);
  GenerateOH<_T, 6>(1970, 0.5015136875933150, 0.0893900991774849,
                    0.0004514512890194, vx, vy, vz, w);
  GenerateOH<_T, 6>(2018, 0.5511300550512623, 0.1351806029383365,
                    0.0004596198627348, vx, vy, vz, w);
  GenerateOH<_T, 6>(2066, 0.5976720409858000, 0.1808370355053196,
                    0.0004648659016802, vx, vy, vz, w);
  GenerateOH<_T, 6>(2114, 0.6409956378989354, 0.2257852192301602,
                    0.0004675502017158, vx, vy, vz, w);
  GenerateOH<_T, 6>(2162, 0.5581222330827514, 0.0453217342163716,
                    0.0004598494476456, vx, vy, vz, w);
  GenerateOH<_T, 6>(2210, 0.6074705984161695, 0.0911748803184031,
                    0.0004654916955152, vx, vy, vz, w);
  GenerateOH<_T, 6>(2258, 0.6532272537379032, 0.1369294213140155,
                    0.0004684709779505, vx, vy, vz, w);
  GenerateOH<_T, 6>(2306, 0.6594761494500487, 0.0458990148727558,
                    0.0004691445539107, vx, vy, vz, w);
}

template <std::floating_point _T> void L2702(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000299867514989, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0004077860529495, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0206556253881870, 0.0000000000000000,
                    0.0001185349192521, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.0525091817302238, 0.0000000000000000,
                    0.0001913408643426, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.0899348008203838, 0.0000000000000000,
                    0.0002452886577210, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.1306023924436019, 0.0000000000000000,
                    0.0002862408183289, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.1732060388531418, 0.0000000000000000,
                    0.0003178032258257, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.2168727084820249, 0.0000000000000000,
                    0.0003422945667634, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.2609528309173586, 0.0000000000000000,
                    0.0003612790520236, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.3049252927938952, 0.0000000000000000,
                    0.0003758638229819, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.3483484138084404, 0.0000000000000000,
                    0.0003868711798860, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.3908321549106406, 0.0000000000000000,
                    0.0003949429933190, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.4320210071894814, 0.0000000000000000,
                    0.0004006068107541, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.4715824795890053, 0.0000000000000000,
                    0.0004043192149673, vx, vy, vz, w);
  GenerateOH<_T, 4>(302, 0.5091984794078454, 0.0000000000000000,
                    0.0004064947495808, vx, vy, vz, w);
  GenerateOH<_T, 4>(326, 0.5445580145650804, 0.0000000000000000,
                    0.0004075245619813, vx, vy, vz, w);
  GenerateOH<_T, 4>(350, 0.6072575796841768, 0.0000000000000000,
                    0.0004076423540894, vx, vy, vz, w);
  GenerateOH<_T, 4>(374, 0.6339484505755802, 0.0000000000000000,
                    0.0004074280862252, vx, vy, vz, w);
  GenerateOH<_T, 4>(398, 0.6570718257486958, 0.0000000000000000,
                    0.0004074163756012, vx, vy, vz, w);
  GenerateOH<_T, 4>(422, 0.6762557330090709, 0.0000000000000000,
                    0.0004077647795071, vx, vy, vz, w);
  GenerateOH<_T, 4>(446, 0.6911161696923790, 0.0000000000000000,
                    0.0004084517552783, vx, vy, vz, w);
  GenerateOH<_T, 4>(470, 0.7012841911659961, 0.0000000000000000,
                    0.0004092468459224, vx, vy, vz, w);
  GenerateOH<_T, 4>(494, 0.7064559272410020, 0.0000000000000000,
                    0.0004097872687241, vx, vy, vz, w);
  GenerateOH<_T, 5>(518, 0.0612355498989477, 0.0000000000000000,
                    0.0001738986811745, vx, vy, vz, w);
  GenerateOH<_T, 5>(542, 0.1533070348312393, 0.0000000000000000,
                    0.0002659616045280, vx, vy, vz, w);
  GenerateOH<_T, 5>(566, 0.2563902605244206, 0.0000000000000000,
                    0.0003240596008172, vx, vy, vz, w);
  GenerateOH<_T, 5>(590, 0.3629346991663361, 0.0000000000000000,
                    0.0003621195964433, vx, vy, vz, w);
  GenerateOH<_T, 5>(614, 0.4683949968987538, 0.0000000000000000,
                    0.0003868838330761, vx, vy, vz, w);
  GenerateOH<_T, 5>(638, 0.5694479240657953, 0.0000000000000000,
                    0.0004018911532693, vx, vy, vz, w);
  GenerateOH<_T, 5>(662, 0.6634465430993955, 0.0000000000000000,
                    0.0004089929432983, vx, vy, vz, w);
  GenerateOH<_T, 6>(686, 0.1033958573552305, 0.0303454400906358,
                    0.0002279907527706, vx, vy, vz, w);
  GenerateOH<_T, 6>(734, 0.1473521412414395, 0.0661880304424713,
                    0.0002715205490579, vx, vy, vz, w);
  GenerateOH<_T, 6>(782, 0.1924552158705967, 0.1054431128987715,
                    0.0003057917896704, vx, vy, vz, w);
  GenerateOH<_T, 6>(830, 0.2381094362890328, 0.1468263551238858,
                    0.0003326913052453, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.2838121707936760, 0.1894486108187886,
                    0.0003537334711890, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.3291323133373415, 0.2326374238761579,
                    0.0003700567500783, vx, vy, vz, w);
  GenerateOH<_T, 6>(974, 0.3736896978741460, 0.2758485808485768,
                    0.0003825245372589, vx, vy, vz, w);
  GenerateOH<_T, 6>(1022, 0.4171406040760013, 0.3186179331996921,
                    0.0003918125171518, vx, vy, vz, w);
  GenerateOH<_T, 6>(1070, 0.4591677985256915, 0.3605329796303794,
                    0.0003984720419938, vx, vy, vz, w);
  GenerateOH<_T, 6>(1118, 0.4994733831718418, 0.4012147253586509,
                    0.0004029746003338, vx, vy, vz, w);
  GenerateOH<_T, 6>(1166, 0.5377731830445096, 0.4403050025570692,
                    0.0004057428632157, vx, vy, vz, w);
  GenerateOH<_T, 6>(1214, 0.5737917830001331, 0.4774565904277483,
                    0.0004071719274115, vx, vy, vz, w);
  GenerateOH<_T, 6>(1262, 0.2027323586271389, 0.0354412250497615,
                    0.0002990236950664, vx, vy, vz, w);
  GenerateOH<_T, 6>(1310, 0.2516942375187273, 0.0741830438864633,
                    0.0003262951734213, vx, vy, vz, w);
  GenerateOH<_T, 6>(1358, 0.3000227995257181, 0.1150502745727186,
                    0.0003482634608242, vx, vy, vz, w);
  GenerateOH<_T, 6>(1406, 0.3474806691046342, 0.1571963371209364,
                    0.0003656596681701, vx, vy, vz, w);
  GenerateOH<_T, 6>(1454, 0.3938103180359209, 0.1999631877247100,
                    0.0003791740467794, vx, vy, vz, w);
  GenerateOH<_T, 6>(1502, 0.4387519590455703, 0.2428073457846535,
                    0.0003894034450157, vx, vy, vz, w);
  GenerateOH<_T, 6>(1550, 0.4820503960077787, 0.2852575132906155,
                    0.0003968600245508, vx, vy, vz, w);
  GenerateOH<_T, 6>(1598, 0.5234573778475101, 0.3268884208674639,
                    0.0004019931351420, vx, vy, vz, w);
  GenerateOH<_T, 6>(1646, 0.5627318647235282, 0.3673033321675939,
                    0.0004052108801279, vx, vy, vz, w);
  GenerateOH<_T, 6>(1694, 0.5996390607156954, 0.4061211551830290,
                    0.0004068978613941, vx, vy, vz, w);
  GenerateOH<_T, 6>(1742, 0.3084780753791947, 0.0386012552310006,
                    0.0003454275351320, vx, vy, vz, w);
  GenerateOH<_T, 6>(1790, 0.3589988275920223, 0.0792893898710487,
                    0.0003629963537008, vx, vy, vz, w);
  GenerateOH<_T, 6>(1838, 0.4078628415881973, 0.1212614643030087,
                    0.0003770187233890, vx, vy, vz, w);
  GenerateOH<_T, 6>(1886, 0.4549287258889735, 0.1638770827382693,
                    0.0003878608613694, vx, vy, vz, w);
  GenerateOH<_T, 6>(1934, 0.5000278512957279, 0.2065965798260176,
                    0.0003959065270221, vx, vy, vz, w);
  GenerateOH<_T, 6>(1982, 0.5429785044928199, 0.2489436378852235,
                    0.0004015286975464, vx, vy, vz, w);
  GenerateOH<_T, 6>(2030, 0.5835939850491711, 0.2904811368946891,
                    0.0004050866785615, vx, vy, vz, w);
  GenerateOH<_T, 6>(2078, 0.6216870353444856, 0.3307941957666609,
                    0.0004069320185052, vx, vy, vz, w);
  GenerateOH<_T, 6>(2126, 0.4151104662709091, 0.0406482914605255,
                    0.0003760120964063, vx, vy, vz, w);
  GenerateOH<_T, 6>(2174, 0.4649804275009218, 0.0825842454729476,
                    0.0003870969564418, vx, vy, vz, w);
  GenerateOH<_T, 6>(2222, 0.5124695757009662, 0.1251841962027289,
                    0.0003955287790534, vx, vy, vz, w);
  GenerateOH<_T, 6>(2270, 0.5574711100606224, 0.1679107505976331,
                    0.0004015361911303, vx, vy, vz, w);
  GenerateOH<_T, 6>(2318, 0.5998597333287227, 0.2102805057358715,
                    0.0004053836986720, vx, vy, vz, w);
  GenerateOH<_T, 6>(2366, 0.6395007148516600, 0.2518418087774107,
                    0.0004073578673299, vx, vy, vz, w);
  GenerateOH<_T, 6>(2414, 0.5188456224746252, 0.0419432167607752,
                    0.0003954628379231, vx, vy, vz, w);
  GenerateOH<_T, 6>(2462, 0.5664190707942778, 0.0845766155192150,
                    0.0004017645508848, vx, vy, vz, w);
  GenerateOH<_T, 6>(2510, 0.6110464353283153, 0.1273652932519396,
                    0.0004059030348651, vx, vy, vz, w);
  GenerateOH<_T, 6>(2558, 0.6526430302051563, 0.1698173239076354,
                    0.0004080565809485, vx, vy, vz, w);
  GenerateOH<_T, 6>(2606, 0.6167551880377548, 0.0426639885154886,
                    0.0004063018753665, vx, vy, vz, w);
  GenerateOH<_T, 6>(2654, 0.6607195418355383, 0.0855192581423835,
                    0.0004087191292800, vx, vy, vz, w);
}

template <std::floating_point _T> void L3074(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000259909595375, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0003603134089688, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0003586067974412, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0188610851872339, 0.0000000000000000,
                    0.0000983152847439, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0480021724462530, 0.0000000000000000,
                    0.0001605023107954, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.0824492205839724, 0.0000000000000000,
                    0.0002072200131464, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.1200408362484023, 0.0000000000000000,
                    0.0002431297618814, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.1595773530809965, 0.0000000000000000,
                    0.0002711819064497, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.2002635973434064, 0.0000000000000000,
                    0.0002932762038321, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.2415127590139982, 0.0000000000000000,
                    0.0003107032514197, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.2828584158458477, 0.0000000000000000,
                    0.0003243808058921, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.3239091015338138, 0.0000000000000000,
                    0.0003349899091374, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.3643225097962194, 0.0000000000000000,
                    0.0003430580688505, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.4037897083691802, 0.0000000000000000,
                    0.0003490124109290, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.4420247515194127, 0.0000000000000000,
                    0.0003532148948562, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.4787572538464938, 0.0000000000000000,
                    0.0003559862669063, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.5137265251275234, 0.0000000000000000,
                    0.0003576224317551, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.5466764056654611, 0.0000000000000000,
                    0.0003584050533086, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.6054859420813535, 0.0000000000000000,
                    0.0003584903581373, vx, vy, vz, w);
  GenerateOH<_T, 4>(410, 0.6308106701764562, 0.0000000000000000,
                    0.0003582991879041, vx, vy, vz, w);
  GenerateOH<_T, 4>(434, 0.6530369230179583, 0.0000000000000000,
                    0.0003582371187963, vx, vy, vz, w);
  GenerateOH<_T, 4>(458, 0.6718609524611158, 0.0000000000000000,
                    0.0003584353631122, vx, vy, vz, w);
  GenerateOH<_T, 4>(482, 0.6869676499894013, 0.0000000000000000,
                    0.0003589120166518, vx, vy, vz, w);
  GenerateOH<_T, 4>(506, 0.6980467077240748, 0.0000000000000000,
                    0.0003595445704532, vx, vy, vz, w);
  GenerateOH<_T, 4>(530, 0.7048241721250522, 0.0000000000000000,
                    0.0003600943557111, vx, vy, vz, w);
  GenerateOH<_T, 5>(554, 0.0559110522205823, 0.0000000000000000,
                    0.0001456447096742, vx, vy, vz, w);
  GenerateOH<_T, 5>(578, 0.1407384078513916, 0.0000000000000000,
                    0.0002252370188284, vx, vy, vz, w);
  GenerateOH<_T, 5>(602, 0.2364035438976309, 0.0000000000000000,
                    0.0002766135443475, vx, vy, vz, w);
  GenerateOH<_T, 5>(626, 0.3360602737818170, 0.0000000000000000,
                    0.0003110729491501, vx, vy, vz, w);
  GenerateOH<_T, 5>(650, 0.4356292630054665, 0.0000000000000000,
                    0.0003342506712303, vx, vy, vz, w);
  GenerateOH<_T, 5>(674, 0.5321569415256174, 0.0000000000000000,
                    0.0003491981834027, vx, vy, vz, w);
  GenerateOH<_T, 5>(698, 0.6232956305040555, 0.0000000000000000,
                    0.0003576003604349, vx, vy, vz, w);
  GenerateOH<_T, 6>(722, 0.0946987008683847, 0.0277874838730947,
                    0.0001921921305789, vx, vy, vz, w);
  GenerateOH<_T, 6>(770, 0.1353170300568141, 0.0607656987862836,
                    0.0002301458216496, vx, vy, vz, w);
  GenerateOH<_T, 6>(818, 0.1771679481726077, 0.0970307276271104,
                    0.0002604248549523, vx, vy, vz, w);
  GenerateOH<_T, 6>(866, 0.2197066664231751, 0.1354112458524762,
                    0.0002845275425871, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.2624783557374927, 0.1750996479744100,
                    0.0003036870897975, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.3050969521214442, 0.2154896907449802,
                    0.0003188414832298, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.3472252637196021, 0.2560954625740152,
                    0.0003307046414722, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.3885610219026360, 0.2965070050624096,
                    0.0003398330969031, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.4288273776062765, 0.3363641488734497,
                    0.0003466757899705, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.4677662471302948, 0.3753400029836788,
                    0.0003516095923230, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.5051333589553360, 0.4131297522144286,
                    0.0003549645184048, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.5406942145810492, 0.4494423776081795,
                    0.0003570415969441, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.5742204122576458, 0.4839938958841502,
                    0.0003581251798496, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.1865407027225188, 0.0325914485107080,
                    0.0002543491329913, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.2321186453689432, 0.0683567950529734,
                    0.0002786711051331, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.2773159142523882, 0.1062284864451989,
                    0.0002985552361084, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.3219200192237254, 0.1454404409323047,
                    0.0003145867929154, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.3657032593944029, 0.1854018282582510,
                    0.0003273290662068, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.4084376778363622, 0.2256297412014750,
                    0.0003372705511944, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.4499004945751427, 0.2657104425000896,
                    0.0003448274437852, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.4898758141326335, 0.3052755487631557,
                    0.0003503592783049, vx, vy, vz, w);
  GenerateOH<_T, 6>(1730, 0.5281547442266309, 0.3439863920645423,
                    0.0003541854792663, vx, vy, vz, w);
  GenerateOH<_T, 6>(1778, 0.5645346989813992, 0.3815229456121914,
                    0.0003565995517909, vx, vy, vz, w);
  GenerateOH<_T, 6>(1826, 0.5988181252159848, 0.4175752420966734,
                    0.0003578802078303, vx, vy, vz, w);
  GenerateOH<_T, 6>(1874, 0.2850425424471603, 0.0356214950986254,
                    0.0002958644592861, vx, vy, vz, w);
  GenerateOH<_T, 6>(1922, 0.3324619433027876, 0.0733031888687110,
                    0.0003119548129117, vx, vy, vz, w);
  GenerateOH<_T, 6>(1970, 0.3785848333076282, 0.1123226296008472,
                    0.0003250745225006, vx, vy, vz, w);
  GenerateOH<_T, 6>(2018, 0.4232891028562115, 0.1521084193337708,
                    0.0003355153415935, vx, vy, vz, w);
  GenerateOH<_T, 6>(2066, 0.4664287050829722, 0.1921844459223610,
                    0.0003435847568549, vx, vy, vz, w);
  GenerateOH<_T, 6>(2114, 0.5078458493735726, 0.2321360989678303,
                    0.0003495786831622, vx, vy, vz, w);
  GenerateOH<_T, 6>(2162, 0.5473779816204180, 0.2715886486360520,
                    0.0003537767805535, vx, vy, vz, w);
  GenerateOH<_T, 6>(2210, 0.5848617133811376, 0.3101924707571355,
                    0.0003564459815421, vx, vy, vz, w);
  GenerateOH<_T, 6>(2258, 0.6201348281584887, 0.3476121052890973,
                    0.0003578464061225, vx, vy, vz, w);
  GenerateOH<_T, 6>(2306, 0.3852191185387871, 0.0376322488003511,
                    0.0003239748762836, vx, vy, vz, w);
  GenerateOH<_T, 6>(2354, 0.4325025061073423, 0.0765958193563713,
                    0.0003345491784174, vx, vy, vz, w);
  GenerateOH<_T, 6>(2402, 0.4778486229734490, 0.1163381306083900,
                    0.0003429126177302, vx, vy, vz, w);
  GenerateOH<_T, 6>(2450, 0.5211663693009000, 0.1563890598752899,
                    0.0003492420343097, vx, vy, vz, w);
  GenerateOH<_T, 6>(2498, 0.5623469504853703, 0.1963320810149200,
                    0.0003537399050235, vx, vy, vz, w);
  GenerateOH<_T, 6>(2546, 0.6012718188659246, 0.2357847407258738,
                    0.0003566209152659, vx, vy, vz, w);
  GenerateOH<_T, 6>(2594, 0.6378179206390117, 0.2743846121244060,
                    0.0003581084321920, vx, vy, vz, w);
  GenerateOH<_T, 6>(2642, 0.4836936460214534, 0.0389590261073902,
                    0.0003426522117592, vx, vy, vz, w);
  GenerateOH<_T, 6>(2690, 0.5293792562683797, 0.0787124681931264,
                    0.0003491848770121, vx, vy, vz, w);
  GenerateOH<_T, 6>(2738, 0.5726281253100033, 0.1187963808202981,
                    0.0003539318235231, vx, vy, vz, w);
  GenerateOH<_T, 6>(2786, 0.6133658776169068, 0.1587914708061787,
                    0.0003570231438459, vx, vy, vz, w);
  GenerateOH<_T, 6>(2834, 0.6515085491865307, 0.1983058575227646,
                    0.0003586207335052, vx, vy, vz, w);
  GenerateOH<_T, 6>(2882, 0.5778692716064976, 0.0397720968979154,
                    0.0003541196205164, vx, vy, vz, w);
  GenerateOH<_T, 6>(2930, 0.6207904288086192, 0.0799015759298115,
                    0.0003574296911574, vx, vy, vz, w);
  GenerateOH<_T, 6>(2978, 0.6608688171046802, 0.1199671308754309,
                    0.0003591993279819, vx, vy, vz, w);
  GenerateOH<_T, 6>(3026, 0.6656263089489129, 0.0401595595780597,
                    0.0003595855034662, vx, vy, vz, w);
}

template <std::floating_point _T> void L3470(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000204038273083, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0003178149703890, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0172142083290623, 0.0000000000000000,
                    0.0000828811512808, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.0440887537498177, 0.0000000000000000,
                    0.0001360883192523, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.0759468081387868, 0.0000000000000000,
                    0.0001766854454543, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.1108335359204799, 0.0000000000000000,
                    0.0002083153161230, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.1476517054388567, 0.0000000000000000,
                    0.0002333279544657, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.1856731870860615, 0.0000000000000000,
                    0.0002532809539930, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.2243634099428821, 0.0000000000000000,
                    0.0002692472184211, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.2633006881662727, 0.0000000000000000,
                    0.0002819949946812, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.3021340904916283, 0.0000000000000000,
                    0.0002920953593973, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.3405594048030089, 0.0000000000000000,
                    0.0002999889782948, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.3783044434007372, 0.0000000000000000,
                    0.0003060292120497, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.4151194767407910, 0.0000000000000000,
                    0.0003105109167522, vx, vy, vz, w);
  GenerateOH<_T, 4>(302, 0.4507705766443257, 0.0000000000000000,
                    0.0003136902387550, vx, vy, vz, w);
  GenerateOH<_T, 4>(326, 0.4850346056573187, 0.0000000000000000,
                    0.0003157984652455, vx, vy, vz, w);
  GenerateOH<_T, 4>(350, 0.5176950817792469, 0.0000000000000000,
                    0.0003170516518425, vx, vy, vz, w);
  GenerateOH<_T, 4>(374, 0.5485384240820989, 0.0000000000000000,
                    0.0003176568425634, vx, vy, vz, w);
  GenerateOH<_T, 4>(398, 0.6039117238943308, 0.0000000000000000,
                    0.0003177198411207, vx, vy, vz, w);
  GenerateOH<_T, 4>(422, 0.6279956655573113, 0.0000000000000000,
                    0.0003175519492395, vx, vy, vz, w);
  GenerateOH<_T, 4>(446, 0.6493636169568952, 0.0000000000000000,
                    0.0003174654952635, vx, vy, vz, w);
  GenerateOH<_T, 4>(470, 0.6677644117704504, 0.0000000000000000,
                    0.0003175676415468, vx, vy, vz, w);
  GenerateOH<_T, 4>(494, 0.6829368572115624, 0.0000000000000000,
                    0.0003178923417835, vx, vy, vz, w);
  GenerateOH<_T, 4>(518, 0.6946195818184121, 0.0000000000000000,
                    0.0003183788287532, vx, vy, vz, w);
  GenerateOH<_T, 4>(542, 0.7025711542057026, 0.0000000000000000,
                    0.0003188755151919, vx, vy, vz, w);
  GenerateOH<_T, 4>(566, 0.7066004767140119, 0.0000000000000000,
                    0.0003191916889314, vx, vy, vz, w);
  GenerateOH<_T, 5>(590, 0.0513253768994606, 0.0000000000000000,
                    0.0001231779611745, vx, vy, vz, w);
  GenerateOH<_T, 5>(614, 0.1297994661331225, 0.0000000000000000,
                    0.0001924661373840, vx, vy, vz, w);
  GenerateOH<_T, 5>(638, 0.2188852049401307, 0.0000000000000000,
                    0.0002380881867403, vx, vy, vz, w);
  GenerateOH<_T, 5>(662, 0.3123174824903457, 0.0000000000000000,
                    0.0002693100663038, vx, vy, vz, w);
  GenerateOH<_T, 5>(686, 0.4064037620738195, 0.0000000000000000,
                    0.0002908673382834, vx, vy, vz, w);
  GenerateOH<_T, 5>(710, 0.4984958396944782, 0.0000000000000000,
                    0.0003053914619382, vx, vy, vz, w);
  GenerateOH<_T, 5>(734, 0.5864975046021365, 0.0000000000000000,
                    0.0003143916684148, vx, vy, vz, w);
  GenerateOH<_T, 5>(758, 0.6686711634580175, 0.0000000000000000,
                    0.0003187042244055, vx, vy, vz, w);
  GenerateOH<_T, 6>(782, 0.0871573878083595, 0.0255717523336758,
                    0.0001635219535870, vx, vy, vz, w);
  GenerateOH<_T, 6>(830, 0.1248383123134007, 0.0560482338337668,
                    0.0001968109917696, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.1638062693383378, 0.0896856860190076,
                    0.0002236754342250, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.2035586203373176, 0.1254086651976279,
                    0.0002453186687017, vx, vy, vz, w);
  GenerateOH<_T, 6>(974, 0.2436798975293774, 0.1624780150162012,
                    0.0002627551791581, vx, vy, vz, w);
  GenerateOH<_T, 6>(1022, 0.2838207507773806, 0.2003422342683208,
                    0.0002767654860152, vx, vy, vz, w);
  GenerateOH<_T, 6>(1070, 0.3236787502217692, 0.2385628026255263,
                    0.0002879467027766, vx, vy, vz, w);
  GenerateOH<_T, 6>(1118, 0.3629849554840691, 0.2767731148783578,
                    0.0002967639918919, vx, vy, vz, w);
  GenerateOH<_T, 6>(1166, 0.4014948081992087, 0.3146542308245309,
                    0.0003035900684660, vx, vy, vz, w);
  GenerateOH<_T, 6>(1214, 0.4389818379260225, 0.3519196415895088,
                    0.0003087338237298, vx, vy, vz, w);
  GenerateOH<_T, 6>(1262, 0.4752331143674377, 0.3883050984023654,
                    0.0003124608838860, vx, vy, vz, w);
  GenerateOH<_T, 6>(1310, 0.5100457318374018, 0.4235613423908649,
                    0.0003150084294227, vx, vy, vz, w);
  GenerateOH<_T, 6>(1358, 0.5432238388954868, 0.4574484717196220,
                    0.0003165958398598, vx, vy, vz, w);
  GenerateOH<_T, 6>(1406, 0.5745758685072442, 0.4897311639255524,
                    0.0003174320440957, vx, vy, vz, w);
  GenerateOH<_T, 6>(1454, 0.1723981437592809, 0.0301063059788110,
                    0.0002182188909813, vx, vy, vz, w);
  GenerateOH<_T, 6>(1502, 0.2149553257844597, 0.0632603155420469,
                    0.0002399727933921, vx, vy, vz, w);
  GenerateOH<_T, 6>(1550, 0.2573256081247422, 0.0984856698025863,
                    0.0002579796133515, vx, vy, vz, w);
  GenerateOH<_T, 6>(1598, 0.2993163751238106, 0.1350835952384266,
                    0.0002727114052624, vx, vy, vz, w);
  GenerateOH<_T, 6>(1646, 0.3407238005148000, 0.1725184055442181,
                    0.0002846327656281, vx, vy, vz, w);
  GenerateOH<_T, 6>(1694, 0.3813454978483264, 0.2103559279730725,
                    0.0002941491102051, vx, vy, vz, w);
  GenerateOH<_T, 6>(1742, 0.4209848104423343, 0.2482278774554860,
                    0.0003016049492136, vx, vy, vz, w);
  GenerateOH<_T, 6>(1790, 0.4594519699996300, 0.2858099509982883,
                    0.0003072949726176, vx, vy, vz, w);
  GenerateOH<_T, 6>(1838, 0.4965640166185930, 0.3228075659915428,
                    0.0003114768142886, vx, vy, vz, w);
  GenerateOH<_T, 6>(1886, 0.5321441655571562, 0.3589459907204151,
                    0.0003143823673666, vx, vy, vz, w);
  GenerateOH<_T, 6>(1934, 0.5660208438582166, 0.3939630088864310,
                    0.0003162269764662, vx, vy, vz, w);
  GenerateOH<_T, 6>(1982, 0.5980264315964364, 0.4276029922949089,
                    0.0003172164663760, vx, vy, vz, w);
  GenerateOH<_T, 6>(2030, 0.2644215852350733, 0.0330093942907255,
                    0.0002554575398967, vx, vy, vz, w);
  GenerateOH<_T, 6>(2078, 0.3090113743443063, 0.0680388765007850,
                    0.0002701704069136, vx, vy, vz, w);
  GenerateOH<_T, 6>(2126, 0.3525871079197808, 0.1044326136206709,
                    0.0002823693413469, vx, vy, vz, w);
  GenerateOH<_T, 6>(2174, 0.3950418005354029, 0.1416751597517679,
                    0.0002922898463214, vx, vy, vz, w);
  GenerateOH<_T, 6>(2222, 0.4362475663430163, 0.1793408610504821,
                    0.0003001829062162, vx, vy, vz, w);
  GenerateOH<_T, 6>(2270, 0.4760661812145854, 0.2170630750175722,
                    0.0003062890864543, vx, vy, vz, w);
  GenerateOH<_T, 6>(2318, 0.5143551042512103, 0.2545145157815807,
                    0.0003108328279265, vx, vy, vz, w);
  GenerateOH<_T, 6>(2366, 0.5509709026935597, 0.2913940101706601,
                    0.0003140243146201, vx, vy, vz, w);
  GenerateOH<_T, 6>(2414, 0.5857711030329428, 0.3274169910910705,
                    0.0003160638030977, vx, vy, vz, w);
  GenerateOH<_T, 6>(2462, 0.6186149917404392, 0.3623081329317265,
                    0.0003171462882206, vx, vy, vz, w);
  GenerateOH<_T, 6>(2510, 0.3586894569557064, 0.0349735438645004,
                    0.0002812388416032, vx, vy, vz, w);
  GenerateOH<_T, 6>(2558, 0.4035266610019441, 0.0712973673975709,
                    0.0002912137500288, vx, vy, vz, w);
  GenerateOH<_T, 6>(2606, 0.4467775312332510, 0.1084758620193165,
                    0.0002993241256502, vx, vy, vz, w);
  GenerateOH<_T, 6>(2654, 0.4883638346608543, 0.1460915689241772,
                    0.0003057101738984, vx, vy, vz, w);
  GenerateOH<_T, 6>(2702, 0.5281908348434601, 0.1837790832369980,
                    0.0003105319326251, vx, vy, vz, w);
  GenerateOH<_T, 6>(2750, 0.5661542687149311, 0.2212075390874021,
                    0.0003139565514428, vx, vy, vz, w);
  GenerateOH<_T, 6>(2798, 0.6021450102031451, 0.2580682841160985,
                    0.0003161543006806, vx, vy, vz, w);
  GenerateOH<_T, 6>(2846, 0.6360520783610050, 0.2940656362094121,
                    0.0003172985960613, vx, vy, vz, w);
  GenerateOH<_T, 6>(2894, 0.4521611065087196, 0.0363105536586700,
                    0.0002989400336901, vx, vy, vz, w);
  GenerateOH<_T, 6>(2942, 0.4959365651560963, 0.0734831846848435,
                    0.0003054555883948, vx, vy, vz, w);
  GenerateOH<_T, 6>(2990, 0.5376815804038283, 0.1111087643812648,
                    0.0003104764960808, vx, vy, vz, w);
  GenerateOH<_T, 6>(3038, 0.5773314480243767, 0.1488226085145408,
                    0.0003141015825978, vx, vy, vz, w);
  GenerateOH<_T, 6>(3086, 0.6148113245575056, 0.1862892274135151,
                    0.0003164520621160, vx, vy, vz, w);
  GenerateOH<_T, 6>(3134, 0.6500407462842380, 0.2231909701714456,
                    0.0003176652305912, vx, vy, vz, w);
  GenerateOH<_T, 6>(3182, 0.5425151448707213, 0.0371820130611894,
                    0.0003105097161024, vx, vy, vz, w);
  GenerateOH<_T, 6>(3230, 0.5841860556907931, 0.0748361633506735,
                    0.0003143014117891, vx, vy, vz, w);
  GenerateOH<_T, 6>(3278, 0.6234632186851500, 0.1125990834266120,
                    0.0003168172866287, vx, vy, vz, w);
  GenerateOH<_T, 6>(3326, 0.6602934551848842, 0.1501303813157619,
                    0.0003181401865571, vx, vy, vz, w);
  GenerateOH<_T, 6>(3374, 0.6278573968375105, 0.0376755993024572,
                    0.0003170663659156, vx, vy, vz, w);
  GenerateOH<_T, 6>(3422, 0.6665611711264577, 0.0754844330136016,
                    0.0003185447944626, vx, vy, vz, w);
}

template <std::floating_point _T> void L3890(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000180739525220, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0002848008782239, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0002836065837531, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0158787641985835, 0.0000000000000000,
                    0.0000701314926667, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0406919359375121, 0.0000000000000000,
                    0.0001162798021957, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.0702588811525800, 0.0000000000000000,
                    0.0001518728583972, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.1027495450028704, 0.0000000000000000,
                    0.0001798796108217, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.1371457730893426, 0.0000000000000000,
                    0.0002022593385973, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.1727758532671953, 0.0000000000000000,
                    0.0002203093105575, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.2091492038929037, 0.0000000000000000,
                    0.0002349294234300, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.2458813281751915, 0.0000000000000000,
                    0.0002467682058747, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.2826545859450066, 0.0000000000000000,
                    0.0002563092683572, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.3191957291799622, 0.0000000000000000,
                    0.0002639253896763, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.3552621469299578, 0.0000000000000000,
                    0.0002699137479265, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.3906329503406230, 0.0000000000000000,
                    0.0002745196420167, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.4251028614093031, 0.0000000000000000,
                    0.0002779529197398, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.4584777520111870, 0.0000000000000000,
                    0.0002803996086684, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.4905711358710193, 0.0000000000000000,
                    0.0002820302356716, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.5212011669847385, 0.0000000000000000,
                    0.0002830056747491, vx, vy, vz, w);
  GenerateOH<_T, 4>(410, 0.5501878488737995, 0.0000000000000000,
                    0.0002834808950777, vx, vy, vz, w);
  GenerateOH<_T, 4>(434, 0.6025037877479342, 0.0000000000000000,
                    0.0002835282339079, vx, vy, vz, w);
  GenerateOH<_T, 4>(458, 0.6254572689549016, 0.0000000000000000,
                    0.0002833819267066, vx, vy, vz, w);
  GenerateOH<_T, 4>(482, 0.6460107179528248, 0.0000000000000000,
                    0.0002832858336907, vx, vy, vz, w);
  GenerateOH<_T, 4>(506, 0.6639541138154251, 0.0000000000000000,
                    0.0002833268235451, vx, vy, vz, w);
  GenerateOH<_T, 4>(530, 0.6790688515667495, 0.0000000000000000,
                    0.0002835432677029, vx, vy, vz, w);
  GenerateOH<_T, 4>(554, 0.6911338580371512, 0.0000000000000000,
                    0.0002839091722743, vx, vy, vz, w);
  GenerateOH<_T, 4>(578, 0.6999385956126490, 0.0000000000000000,
                    0.0002843308178876, vx, vy, vz, w);
  GenerateOH<_T, 4>(602, 0.7053037748656896, 0.0000000000000000,
                    0.0002846703550534, vx, vy, vz, w);
  GenerateOH<_T, 5>(626, 0.0473222438718012, 0.0000000000000000,
                    0.0001051193406972, vx, vy, vz, w);
  GenerateOH<_T, 5>(650, 0.1202100529326803, 0.0000000000000000,
                    0.0001657871838797, vx, vy, vz, w);
  GenerateOH<_T, 5>(674, 0.2034304820664855, 0.0000000000000000,
                    0.0002064648113714, vx, vy, vz, w);
  GenerateOH<_T, 5>(698, 0.2912285643573002, 0.0000000000000000,
                    0.0002347942745820, vx, vy, vz, w);
  GenerateOH<_T, 5>(722, 0.3802361792726768, 0.0000000000000000,
                    0.0002547775326598, vx, vy, vz, w);
  GenerateOH<_T, 5>(746, 0.4680598511056146, 0.0000000000000000,
                    0.0002686876684847, vx, vy, vz, w);
  GenerateOH<_T, 5>(770, 0.5528151052155599, 0.0000000000000000,
                    0.0002778665755516, vx, vy, vz, w);
  GenerateOH<_T, 5>(794, 0.6329386307803041, 0.0000000000000000,
                    0.0002830996616783, vx, vy, vz, w);
  GenerateOH<_T, 6>(818, 0.0805651665136907, 0.0236345468400312,
                    0.0001403063340168, vx, vy, vz, w);
  GenerateOH<_T, 6>(866, 0.1156476077139389, 0.0519129163254594,
                    0.0001696504125939, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.1520473382760421, 0.0832271573699452,
                    0.0001935787242745, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.1892986699745931, 0.1165855667993712,
                    0.0002130614510522, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.2270194446777792, 0.1513077167409504,
                    0.0002289381265931, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.2648908185093273, 0.1868882025807859,
                    0.0002418630292816, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.3026389259574136, 0.2229277629776224,
                    0.0002523400495631, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.3400220296151384, 0.2590951840746235,
                    0.0002607623973450, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.3768217953335510, 0.2951047291750847,
                    0.0002674441032689, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.4128372900921884, 0.3307019714169930,
                    0.0002726432360343, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.4478807131815630, 0.3656544101087634,
                    0.0002765787685925, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.4817742034089257, 0.3997448951939695,
                    0.0002794428690642, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.5143472814653344, 0.4327667110812024,
                    0.0002814099002063, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.5454346213905650, 0.4645196123532293,
                    0.0002826429531579, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.5748739313170252, 0.4948063555703345,
                    0.0002832983542551, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.1599598738286342, 0.0279235759004898,
                    0.0001886695565285, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.1998097412500951, 0.0587714103813907,
                    0.0002081867882748, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.2396228952566202, 0.0916457391469138,
                    0.0002245148680601, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.2792228341097746, 0.1259049641962687,
                    0.0002380370491512, vx, vy, vz, w);
  GenerateOH<_T, 6>(1730, 0.3184251107546741, 0.1610594823400863,
                    0.0002491398041852, vx, vy, vz, w);
  GenerateOH<_T, 6>(1778, 0.3570481164426244, 0.1967151653460898,
                    0.0002581632405881, vx, vy, vz, w);
  GenerateOH<_T, 6>(1826, 0.3949164710492144, 0.2325404606175168,
                    0.0002653965506227, vx, vy, vz, w);
  GenerateOH<_T, 6>(1874, 0.4318617293970503, 0.2682461141151439,
                    0.0002710857216747, vx, vy, vz, w);
  GenerateOH<_T, 6>(1922, 0.4677221009931678, 0.3035720116011973,
                    0.0002754434093904, vx, vy, vz, w);
  GenerateOH<_T, 6>(1970, 0.5023417939270955, 0.3382781859197439,
                    0.0002786579932519, vx, vy, vz, w);
  GenerateOH<_T, 6>(2018, 0.5355701836636128, 0.3721383065625942,
                    0.0002809011080679, vx, vy, vz, w);
  GenerateOH<_T, 6>(2066, 0.5672608451328771, 0.4049346360466055,
                    0.0002823336184561, vx, vy, vz, w);
  GenerateOH<_T, 6>(2114, 0.5972704202540162, 0.4364538098633802,
                    0.0002831101175806, vx, vy, vz, w);
  GenerateOH<_T, 6>(2162, 0.2461687022333596, 0.0307042316683337,
                    0.0002221679970355, vx, vy, vz, w);
  GenerateOH<_T, 6>(2210, 0.2881774566286831, 0.0633803466928188,
                    0.0002356185734271, vx, vy, vz, w);
  GenerateOH<_T, 6>(2258, 0.3293963604116978, 0.0974286248706794,
                    0.0002469228344806, vx, vy, vz, w);
  GenerateOH<_T, 6>(2306, 0.3697303822241377, 0.1323799532282290,
                    0.0002562726348642, vx, vy, vz, w);
  GenerateOH<_T, 6>(2354, 0.4090663023135127, 0.1678497018129336,
                    0.0002638756726753, vx, vy, vz, w);
  GenerateOH<_T, 6>(2402, 0.4472819355411712, 0.2035095105326114,
                    0.0002699311157391, vx, vy, vz, w);
  GenerateOH<_T, 6>(2450, 0.4842513377231437, 0.2390692566672091,
                    0.0002746233268404, vx, vy, vz, w);
  GenerateOH<_T, 6>(2498, 0.5198477629962928, 0.2742649818076149,
                    0.0002781225674455, vx, vy, vz, w);
  GenerateOH<_T, 6>(2546, 0.5539453011883145, 0.3088503806580094,
                    0.0002805881254046, vx, vy, vz, w);
  GenerateOH<_T, 6>(2594, 0.5864196762401251, 0.3425904245906614,
                    0.0002821719877005, vx, vy, vz, w);
  GenerateOH<_T, 6>(2642, 0.6171484466668390, 0.3752562294789468,
                    0.0002830222502333, vx, vy, vz, w);
  GenerateOH<_T, 6>(2690, 0.3350337830565727, 0.0326158993463475,
                    0.0002457995956745, vx, vy, vz, w);
  GenerateOH<_T, 6>(2738, 0.3775773224758284, 0.0665843892808157,
                    0.0002551474407504, vx, vy, vz, w);
  GenerateOH<_T, 6>(2786, 0.4188155229848973, 0.1014565797157954,
                    0.0002629065335195, vx, vy, vz, w);
  GenerateOH<_T, 6>(2834, 0.4586805892009344, 0.1368573320843822,
                    0.0002691900449925, vx, vy, vz, w);
  GenerateOH<_T, 6>(2882, 0.4970895714224235, 0.1724614851951608,
                    0.0002741275485754, vx, vy, vz, w);
  GenerateOH<_T, 6>(2930, 0.5339505133960747, 0.2079779381416412,
                    0.0002778530970123, vx, vy, vz, w);
  GenerateOH<_T, 6>(2978, 0.5691665792531440, 0.2431385788322288,
                    0.0002805010567647, vx, vy, vz, w);
  GenerateOH<_T, 6>(3026, 0.6026387682680377, 0.2776901883049853,
                    0.0002822055834031, vx, vy, vz, w);
  GenerateOH<_T, 6>(3074, 0.6342676150163307, 0.3113881356386632,
                    0.0002831016901243, vx, vy, vz, w);
  GenerateOH<_T, 6>(3122, 0.4237951119537067, 0.0339487784866435,
                    0.0002624474901132, vx, vy, vz, w);
  GenerateOH<_T, 6>(3170, 0.4656918683234929, 0.0688021955629145,
                    0.0002688034163039, vx, vy, vz, w);
  GenerateOH<_T, 6>(3218, 0.5058857069185980, 0.1041946859721635,
                    0.0002738932751288, vx, vy, vz, w);
  GenerateOH<_T, 6>(3266, 0.5443204666713995, 0.1398039738736393,
                    0.0002777944791243, vx, vy, vz, w);
  GenerateOH<_T, 6>(3314, 0.5809298813759742, 0.1753373381196155,
                    0.0002806011661661, vx, vy, vz, w);
  GenerateOH<_T, 6>(3362, 0.6156416039447128, 0.2105215793514010,
                    0.0002824181456597, vx, vy, vz, w);
  GenerateOH<_T, 6>(3410, 0.6483801351066604, 0.2450953312157051,
                    0.0002833585216578, vx, vy, vz, w);
  GenerateOH<_T, 6>(3458, 0.5103616577251688, 0.0348556064380072,
                    0.0002738165236963, vx, vy, vz, w);
  GenerateOH<_T, 6>(3506, 0.5506738792580681, 0.0702630863151203,
                    0.0002778365208203, vx, vy, vz, w);
  GenerateOH<_T, 6>(3554, 0.5889573040995292, 0.1059035061296403,
                    0.0002807852940419, vx, vy, vz, w);
  GenerateOH<_T, 6>(3602, 0.6251641589516930, 0.1414823925236026,
                    0.0002827245949675, vx, vy, vz, w);
  GenerateOH<_T, 6>(3650, 0.6592414921570178, 0.1767207908214530,
                    0.0002837342344830, vx, vy, vz, w);
  GenerateOH<_T, 6>(3698, 0.5930314017533383, 0.0354218933956167,
                    0.0002809233907611, vx, vy, vz, w);
  GenerateOH<_T, 6>(3746, 0.6309812253390175, 0.0710957404036955,
                    0.0002829930809743, vx, vy, vz, w);
  GenerateOH<_T, 6>(3794, 0.6666296011353230, 0.1067259792282730,
                    0.0002841097874111, vx, vy, vz, w);
  GenerateOH<_T, 6>(3842, 0.6703715271049921, 0.0356945526882081,
                    0.0002843455206009, vx, vy, vz, w);
}

template <std::floating_point _T> void L4334(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000144906302254, vx, vy, vz, w);
  GenerateOH<_T, 3>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0002546377329828, vx, vy, vz, w);
  GenerateOH<_T, 4>(14, 0.0146289615183101, 0.0000000000000000,
                    0.0000601843296109, vx, vy, vz, w);
  GenerateOH<_T, 4>(38, 0.0376984081249314, 0.0000000000000000,
                    0.0001002286583264, vx, vy, vz, w);
  GenerateOH<_T, 4>(62, 0.0652470190409689, 0.0000000000000000,
                    0.0001315222931028, vx, vy, vz, w);
  GenerateOH<_T, 4>(86, 0.0956054341613465, 0.0000000000000000,
                    0.0001564213746877, vx, vy, vz, w);
  GenerateOH<_T, 4>(110, 0.1278335898929198, 0.0000000000000000,
                    0.0001765118841508, vx, vy, vz, w);
  GenerateOH<_T, 4>(134, 0.1613096104466031, 0.0000000000000000,
                    0.0001928737099311, vx, vy, vz, w);
  GenerateOH<_T, 4>(158, 0.1955806225745371, 0.0000000000000000,
                    0.0002062658534263, vx, vy, vz, w);
  GenerateOH<_T, 4>(182, 0.2302935218498028, 0.0000000000000000,
                    0.0002172395445954, vx, vy, vz, w);
  GenerateOH<_T, 4>(206, 0.2651584344113027, 0.0000000000000000,
                    0.0002262076188876, vx, vy, vz, w);
  GenerateOH<_T, 4>(230, 0.2999276825183209, 0.0000000000000000,
                    0.0002334885699462, vx, vy, vz, w);
  GenerateOH<_T, 4>(254, 0.3343828669718798, 0.0000000000000000,
                    0.0002393355273179, vx, vy, vz, w);
  GenerateOH<_T, 4>(278, 0.3683265013750518, 0.0000000000000000,
                    0.0002439559200469, vx, vy, vz, w);
  GenerateOH<_T, 4>(302, 0.4015763206518108, 0.0000000000000000,
                    0.0002475251866060, vx, vy, vz, w);
  GenerateOH<_T, 4>(326, 0.4339612026399770, 0.0000000000000000,
                    0.0002501965558159, vx, vy, vz, w);
  GenerateOH<_T, 4>(350, 0.4653180651114582, 0.0000000000000000,
                    0.0002521081407926, vx, vy, vz, w);
  GenerateOH<_T, 4>(374, 0.4954893331080803, 0.0000000000000000,
                    0.0002533881002388, vx, vy, vz, w);
  GenerateOH<_T, 4>(398, 0.5243207068924930, 0.0000000000000000,
                    0.0002541582900848, vx, vy, vz, w);
  GenerateOH<_T, 4>(422, 0.5516590479041704, 0.0000000000000000,
                    0.0002545365737526, vx, vy, vz, w);
  GenerateOH<_T, 4>(446, 0.6012371927804177, 0.0000000000000000,
                    0.0002545726993067, vx, vy, vz, w);
  GenerateOH<_T, 4>(470, 0.6231574466449818, 0.0000000000000000,
                    0.0002544456197466, vx, vy, vz, w);
  GenerateOH<_T, 4>(494, 0.6429416514181271, 0.0000000000000000,
                    0.0002543481596881, vx, vy, vz, w);
  GenerateOH<_T, 4>(518, 0.6604124272943594, 0.0000000000000000,
                    0.0002543506451429, vx, vy, vz, w);
  GenerateOH<_T, 4>(542, 0.6753851470408250, 0.0000000000000000,
                    0.0002544905675494, vx, vy, vz, w);
  GenerateOH<_T, 4>(566, 0.6876717970626161, 0.0000000000000000,
                    0.0002547611407344, vx, vy, vz, w);
  GenerateOH<_T, 4>(590, 0.6970895061319234, 0.0000000000000000,
                    0.0002551060375449, vx, vy, vz, w);
  GenerateOH<_T, 4>(614, 0.7034746912553310, 0.0000000000000000,
                    0.0002554291933816, vx, vy, vz, w);
  GenerateOH<_T, 4>(638, 0.7067017217542295, 0.0000000000000000,
                    0.0002556255710686, vx, vy, vz, w);
  GenerateOH<_T, 5>(662, 0.0438222350113112, 0.0000000000000000,
                    0.0000904133969512, vx, vy, vz, w);
  GenerateOH<_T, 5>(686, 0.1117474077400006, 0.0000000000000000,
                    0.0001438426330079, vx, vy, vz, w);
  GenerateOH<_T, 5>(710, 0.1897153252911440, 0.0000000000000000,
                    0.0001802523089821, vx, vy, vz, w);
  GenerateOH<_T, 5>(734, 0.2724023009910331, 0.0000000000000000,
                    0.0002060052290565, vx, vy, vz, w);
  GenerateOH<_T, 5>(758, 0.3567163308709902, 0.0000000000000000,
                    0.0002245002248967, vx, vy, vz, w);
  GenerateOH<_T, 5>(782, 0.4404784483028087, 0.0000000000000000,
                    0.0002377059847731, vx, vy, vz, w);
  GenerateOH<_T, 5>(806, 0.5219833154161411, 0.0000000000000000,
                    0.0002468118955883, vx, vy, vz, w);
  GenerateOH<_T, 5>(830, 0.5998179868977553, 0.0000000000000000,
                    0.0002525410872967, vx, vy, vz, w);
  GenerateOH<_T, 5>(854, 0.6727803154548222, 0.0000000000000000,
                    0.0002553101409933, vx, vy, vz, w);
  GenerateOH<_T, 6>(878, 0.0747656394316609, 0.0219316850946118,
                    0.0001212879733669, vx, vy, vz, w);
  GenerateOH<_T, 6>(926, 0.1075341482001416, 0.0482641928153389,
                    0.0001472872881271, vx, vy, vz, w);
  GenerateOH<_T, 6>(974, 0.1416344885203259, 0.0775119188357574,
                    0.0001686846601011, vx, vy, vz, w);
  GenerateOH<_T, 6>(1022, 0.1766325315388586, 0.1087558139247680,
                    0.0001862698414660, vx, vy, vz, w);
  GenerateOH<_T, 6>(1070, 0.2121744174481514, 0.1413661374253096,
                    0.0002007430956992, vx, vy, vz, w);
  GenerateOH<_T, 6>(1118, 0.2479669443408145, 0.1748768214258880,
                    0.0002126568125395, vx, vy, vz, w);
  GenerateOH<_T, 6>(1166, 0.2837600452294113, 0.2089216406612073,
                    0.0002224394603372, vx, vy, vz, w);
  GenerateOH<_T, 6>(1214, 0.3193344933193984, 0.2431987685545972,
                    0.0002304264522673, vx, vy, vz, w);
  GenerateOH<_T, 6>(1262, 0.3544935442438745, 0.2774497054377770,
                    0.0002368854288424, vx, vy, vz, w);
  GenerateOH<_T, 6>(1310, 0.3890571932288154, 0.3114460356156915,
                    0.0002420352089462, vx, vy, vz, w);
  GenerateOH<_T, 6>(1358, 0.4228581214259090, 0.3449806851913012,
                    0.0002460597113081, vx, vy, vz, w);
  GenerateOH<_T, 6>(1406, 0.4557387211304052, 0.3778618641248256,
                    0.0002491181912258, vx, vy, vz, w);
  GenerateOH<_T, 6>(1454, 0.4875487950541643, 0.4099086391698978,
                    0.0002513528194206, vx, vy, vz, w);
  GenerateOH<_T, 6>(1502, 0.5181436529962997, 0.4409474925853973,
                    0.0002528943096693, vx, vy, vz, w);
  GenerateOH<_T, 6>(1550, 0.5473824095600661, 0.4708094517711291,
                    0.0002538660368488, vx, vy, vz, w);
  GenerateOH<_T, 6>(1598, 0.5751263398976174, 0.4993275140354637,
                    0.0002543868648299, vx, vy, vz, w);
  GenerateOH<_T, 6>(1646, 0.1489515746840028, 0.0259938199326702,
                    0.0001642595537825, vx, vy, vz, w);
  GenerateOH<_T, 6>(1694, 0.1863656444351767, 0.0547928653246219,
                    0.0001818246659849, vx, vy, vz, w);
  GenerateOH<_T, 6>(1742, 0.2238602880356348, 0.0855676325142525,
                    0.0001966565649492, vx, vy, vz, w);
  GenerateOH<_T, 6>(1790, 0.2612723375728160, 0.1177257802267011,
                    0.0002090677905658, vx, vy, vz, w);
  GenerateOH<_T, 6>(1838, 0.2984332990206190, 0.1508168456192700,
                    0.0002193820409511, vx, vy, vz, w);
  GenerateOH<_T, 6>(1886, 0.3351786584663333, 0.1844801892177727,
                    0.0002278870827662, vx, vy, vz, w);
  GenerateOH<_T, 6>(1934, 0.3713505522209120, 0.2184145236087598,
                    0.0002348283192282, vx, vy, vz, w);
  GenerateOH<_T, 6>(1982, 0.4067981098954663, 0.2523590641486229,
                    0.0002404139755581, vx, vy, vz, w);
  GenerateOH<_T, 6>(2030, 0.4413769993687534, 0.2860812976901373,
                    0.0002448227407761, vx, vy, vz, w);
  GenerateOH<_T, 6>(2078, 0.4749487182516394, 0.3193686757808996,
                    0.0002482110455593, vx, vy, vz, w);
  GenerateOH<_T, 6>(2126, 0.5073798105075426, 0.3520226949547602,
                    0.0002507192397774, vx, vy, vz, w);
  GenerateOH<_T, 6>(2174, 0.5385410448878654, 0.3838544395667890,
                    0.0002524765968535, vx, vy, vz, w);
  GenerateOH<_T, 6>(2222, 0.5683065353670530, 0.4146810037640963,
                    0.0002536052388539, vx, vy, vz, w);
  GenerateOH<_T, 6>(2270, 0.5965527620663510, 0.4443224094681121,
                    0.0002542230588033, vx, vy, vz, w);
  GenerateOH<_T, 6>(2318, 0.2299227700856157, 0.0286575766405758,
                    0.0001944817013048, vx, vy, vz, w);
  GenerateOH<_T, 6>(2366, 0.2695752998553267, 0.0592342168448599,
                    0.0002067862362747, vx, vy, vz, w);
  GenerateOH<_T, 6>(2414, 0.3086178716611389, 0.0911781777605772,
                    0.0002172440734649, vx, vy, vz, w);
  GenerateOH<_T, 6>(2462, 0.3469649871659077, 0.1240593814082605,
                    0.0002260125991723, vx, vy, vz, w);
  GenerateOH<_T, 6>(2510, 0.3845153566319655, 0.1575272058259175,
                    0.0002332655008690, vx, vy, vz, w);
  GenerateOH<_T, 6>(2558, 0.4211600033403215, 0.1912845163525413,
                    0.0002391699681532, vx, vy, vz, w);
  GenerateOH<_T, 6>(2606, 0.4567867834329882, 0.2250710177858171,
                    0.0002438801528274, vx, vy, vz, w);
  GenerateOH<_T, 6>(2654, 0.4912829319232061, 0.2586521303440910,
                    0.0002475370504261, vx, vy, vz, w);
  GenerateOH<_T, 6>(2702, 0.5245364793303812, 0.2918112242865407,
                    0.0002502707235641, vx, vy, vz, w);
  GenerateOH<_T, 6>(2750, 0.5564369788915756, 0.3243439239067890,
                    0.0002522031701054, vx, vy, vz, w);
  GenerateOH<_T, 6>(2798, 0.5868757697775288, 0.3560536787835351,
                    0.0002534511269979, vx, vy, vz, w);
  GenerateOH<_T, 6>(2846, 0.6157458853519617, 0.3867480821242581,
                    0.0002541284914955, vx, vy, vz, w);
  GenerateOH<_T, 6>(2894, 0.3138461110672113, 0.0305137463750728,
                    0.0002161509250688, vx, vy, vz, w);
  GenerateOH<_T, 6>(2942, 0.3542495872050569, 0.0623711123373075,
                    0.0002248778513438, vx, vy, vz, w);
  GenerateOH<_T, 6>(2990, 0.3935751553120181, 0.0951622395240191,
                    0.0002322388803405, vx, vy, vz, w);
  GenerateOH<_T, 6>(3038, 0.4317634668111147, 0.1285467341508517,
                    0.0002383265471001, vx, vy, vz, w);
  GenerateOH<_T, 6>(3086, 0.4687413842250821, 0.1622318931656033,
                    0.0002432476675020, vx, vy, vz, w);
  GenerateOH<_T, 6>(3134, 0.5044274237060283, 0.1959581153836453,
                    0.0002471122223751, vx, vy, vz, w);
  GenerateOH<_T, 6>(3182, 0.5387354077925727, 0.2294888081183837,
                    0.0002500291752487, vx, vy, vz, w);
  GenerateOH<_T, 6>(3230, 0.5715768898356105, 0.2626031152713945,
                    0.0002521055942765, vx, vy, vz, w);
  GenerateOH<_T, 6>(3278, 0.6028627200136111, 0.2950904075286713,
                    0.0002534472785576, vx, vy, vz, w);
  GenerateOH<_T, 6>(3326, 0.6325039812653463, 0.3267458451113286,
                    0.0002541599713080, vx, vy, vz, w);
  GenerateOH<_T, 6>(3374, 0.3981986708423407, 0.0318329145874982,
                    0.0002317380975863, vx, vy, vz, w);
  GenerateOH<_T, 6>(3422, 0.4382791182133300, 0.0645954819388091,
                    0.0002378550733720, vx, vy, vz, w);
  GenerateOH<_T, 6>(3470, 0.4769233057218166, 0.0979575703708795,
                    0.0002428884456739, vx, vy, vz, w);
  GenerateOH<_T, 6>(3518, 0.5140823911194238, 0.1316307235126655,
                    0.0002469002655757, vx, vy, vz, w);
  GenerateOH<_T, 6>(3566, 0.5496977833862983, 0.1653556486358704,
                    0.0002499657574266, vx, vy, vz, w);
  GenerateOH<_T, 6>(3614, 0.5837047306512727, 0.1988931724126510,
                    0.0002521676168486, vx, vy, vz, w);
  GenerateOH<_T, 6>(3662, 0.6160349566926879, 0.2320174581438950,
                    0.0002535935662645, vx, vy, vz, w);
  GenerateOH<_T, 6>(3710, 0.6466185353209440, 0.2645106562168662,
                    0.0002543356743363, vx, vy, vz, w);
  GenerateOH<_T, 6>(3758, 0.4810835158795404, 0.0327591780774399,
                    0.0002427353285202, vx, vy, vz, w);
  GenerateOH<_T, 6>(3806, 0.5199925041324341, 0.0661254618396718,
                    0.0002468258039744, vx, vy, vz, w);
  GenerateOH<_T, 6>(3854, 0.5571717692207494, 0.0998149833147414,
                    0.0002500060956440, vx, vy, vz, w);
  GenerateOH<_T, 6>(3902, 0.5925789250836379, 0.1335687001410374,
                    0.0002523238365421, vx, vy, vz, w);
  GenerateOH<_T, 6>(3950, 0.6261658523859670, 0.1671444402896463,
                    0.0002538399260253, vx, vy, vz, w);
  GenerateOH<_T, 6>(3998, 0.6578811126669331, 0.2003106382156076,
                    0.0002546255927268, vx, vy, vz, w);
  GenerateOH<_T, 6>(4046, 0.5609624612998100, 0.0333750094023134,
                    0.0002500583360048, vx, vy, vz, w);
  GenerateOH<_T, 6>(4094, 0.5979959659984670, 0.0670875033590180,
                    0.0002524777638260, vx, vy, vz, w);
  GenerateOH<_T, 6>(4142, 0.6330523711054002, 0.1008792126424850,
                    0.0002540951193861, vx, vy, vz, w);
  GenerateOH<_T, 6>(4190, 0.6660960998103972, 0.1345050343171794,
                    0.0002549524085027, vx, vy, vz, w);
  GenerateOH<_T, 6>(4238, 0.6365384364585819, 0.0337279946073705,
                    0.0002542569507009, vx, vy, vz, w);
  GenerateOH<_T, 6>(4286, 0.6710994302899275, 0.0675524930967803,
                    0.0002552114127580, vx, vy, vz, w);
}

template <std::floating_point _T> void L4802(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000968752187942, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0002307897895368, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0002297310852499, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0233572860888706, 0.0000000000000000,
                    0.0000738626594400, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0435298783655065, 0.0000000000000000,
                    0.0000825797769854, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.0643920052108880, 0.0000000000000000,
                    0.0000970604476206, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.0900394363199318, 0.0000000000000000,
                    0.0001302393847117, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.1196706615548473, 0.0000000000000000,
                    0.0001541957004601, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.1511715412838134, 0.0000000000000000,
                    0.0001704459770092, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.1835982828503801, 0.0000000000000000,
                    0.0001827374890943, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.2165081259155405, 0.0000000000000000,
                    0.0001926360817436, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.2496208720417563, 0.0000000000000000,
                    0.0002008010239495, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.2827200673567900, 0.0000000000000000,
                    0.0002075635983209, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.3156190823994346, 0.0000000000000000,
                    0.0002131306638691, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.3481476793749115, 0.0000000000000000,
                    0.0002176562329937, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.3801466086947226, 0.0000000000000000,
                    0.0002212682262991, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.4114652119634011, 0.0000000000000000,
                    0.0002240799515669, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.4419598786519751, 0.0000000000000000,
                    0.0002261959816188, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.4714925949329543, 0.0000000000000000,
                    0.0002277156368809, vx, vy, vz, w);
  GenerateOH<_T, 4>(410, 0.4999293972879466, 0.0000000000000000,
                    0.0002287351772128, vx, vy, vz, w);
  GenerateOH<_T, 4>(434, 0.5271387221431248, 0.0000000000000000,
                    0.0002293490814084, vx, vy, vz, w);
  GenerateOH<_T, 4>(458, 0.5529896780837761, 0.0000000000000000,
                    0.0002296505312376, vx, vy, vz, w);
  GenerateOH<_T, 4>(482, 0.6000856099481712, 0.0000000000000000,
                    0.0002296793832319, vx, vy, vz, w);
  GenerateOH<_T, 4>(506, 0.6210562192785175, 0.0000000000000000,
                    0.0002295785443843, vx, vy, vz, w);
  GenerateOH<_T, 4>(530, 0.6401165879934240, 0.0000000000000000,
                    0.0002295017931529, vx, vy, vz, w);
  GenerateOH<_T, 4>(554, 0.6571144029244333, 0.0000000000000000,
                    0.0002295059638185, vx, vy, vz, w);
  GenerateOH<_T, 4>(578, 0.6718910821718863, 0.0000000000000000,
                    0.0002296232343237, vx, vy, vz, w);
  GenerateOH<_T, 4>(602, 0.6842845591099010, 0.0000000000000000,
                    0.0002298530178741, vx, vy, vz, w);
  GenerateOH<_T, 4>(626, 0.6941353476269816, 0.0000000000000000,
                    0.0002301579790281, vx, vy, vz, w);
  GenerateOH<_T, 4>(650, 0.7012965242212991, 0.0000000000000000,
                    0.0002304690404997, vx, vy, vz, w);
  GenerateOH<_T, 4>(674, 0.7056471428242644, 0.0000000000000000,
                    0.0002307027995907, vx, vy, vz, w);
  GenerateOH<_T, 5>(698, 0.0459555764358590, 0.0000000000000000,
                    0.0000931227469667, vx, vy, vz, w);
  GenerateOH<_T, 5>(722, 0.1049316742435023, 0.0000000000000000,
                    0.0001199919385877, vx, vy, vz, w);
  GenerateOH<_T, 5>(746, 0.1773548879549274, 0.0000000000000000,
                    0.0001598039138878, vx, vy, vz, w);
  GenerateOH<_T, 5>(770, 0.2559071411236127, 0.0000000000000000,
                    0.0001822253763575, vx, vy, vz, w);
  GenerateOH<_T, 5>(794, 0.3358156837985898, 0.0000000000000000,
                    0.0001988579593655, vx, vy, vz, w);
  GenerateOH<_T, 5>(818, 0.4155835743763893, 0.0000000000000000,
                    0.0002112620102533, vx, vy, vz, w);
  GenerateOH<_T, 5>(842, 0.4937894296167472, 0.0000000000000000,
                    0.0002201594887699, vx, vy, vz, w);
  GenerateOH<_T, 5>(866, 0.5691569694793316, 0.0000000000000000,
                    0.0002261622590895, vx, vy, vz, w);
  GenerateOH<_T, 5>(890, 0.6405840854894251, 0.0000000000000000,
                    0.0002296458453436, vx, vy, vz, w);
  GenerateOH<_T, 6>(914, 0.0734513389414335, 0.0217784408148607,
                    0.0001006006990267, vx, vy, vz, w);
  GenerateOH<_T, 6>(962, 0.1009859834044931, 0.0459036218577519,
                    0.0001227676689636, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.1324289619748758, 0.0725506309569088,
                    0.0001467864280270, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.1654272109607127, 0.1017825451960684,
                    0.0001644178912101, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.1990767186776461, 0.1325652320980364,
                    0.0001777664890719, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.2330125945523278, 0.1642765374496765,
                    0.0001884825664517, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.2670080611108287, 0.1965360374337889,
                    0.0001973269246454, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.3008753376294316, 0.2290726770542238,
                    0.0002046767775855, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.3344475596167860, 0.2616645495370823,
                    0.0002107600125918, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.3675709724070786, 0.2941150728843141,
                    0.0002157416362267, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.4001000887587812, 0.3262440400919066,
                    0.0002197557816921, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.4318956350436028, 0.3578835350611916,
                    0.0002229192611835, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.4628239056795531, 0.3888751854043678,
                    0.0002253385110213, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.4927563229773636, 0.4190678003222840,
                    0.0002271137107549, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.5215687136707969, 0.4483151836883852,
                    0.0002283414092918, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.5491402346984905, 0.4764740676087880,
                    0.0002291161673130, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.5753520160126075, 0.5034021310998277,
                    0.0002295313908577, vx, vy, vz, w);
  GenerateOH<_T, 6>(1730, 0.1388326356417754, 0.0243543651037281,
                    0.0001438204721359, vx, vy, vz, w);
  GenerateOH<_T, 6>(1778, 0.1743686900537244, 0.0511889705734265,
                    0.0001607738025495, vx, vy, vz, w);
  GenerateOH<_T, 6>(1826, 0.2099737037950268, 0.0801469504853963,
                    0.0001741483853528, vx, vy, vz, w);
  GenerateOH<_T, 6>(1874, 0.2454492590908548, 0.1105117874155699,
                    0.0001851918467519, vx, vy, vz, w);
  GenerateOH<_T, 6>(1922, 0.2807219257864278, 0.1417950531570966,
                    0.0001944628638071, vx, vy, vz, w);
  GenerateOH<_T, 6>(1970, 0.3156842271975842, 0.1736604945719597,
                    0.0002022495446275, vx, vy, vz, w);
  GenerateOH<_T, 6>(2018, 0.3502090945177752, 0.2058466324693981,
                    0.0002087462382439, vx, vy, vz, w);
  GenerateOH<_T, 6>(2066, 0.3841684849519686, 0.2381284261195919,
                    0.0002141074754818, vx, vy, vz, w);
  GenerateOH<_T, 6>(2114, 0.4174372367906016, 0.2703031270422569,
                    0.0002184640913748, vx, vy, vz, w);
  GenerateOH<_T, 6>(2162, 0.4498926465011892, 0.3021845683091309,
                    0.0002219309165220, vx, vy, vz, w);
  GenerateOH<_T, 6>(2210, 0.4814146229807701, 0.3335993355165720,
                    0.0002246123118341, vx, vy, vz, w);
  GenerateOH<_T, 6>(2258, 0.5118863625734701, 0.3643833735518232,
                    0.0002266062766915, vx, vy, vz, w);
  GenerateOH<_T, 6>(2306, 0.5411947455119144, 0.3943789541958179,
                    0.0002280072952231, vx, vy, vz, w);
  GenerateOH<_T, 6>(2354, 0.5692301500357246, 0.4234320144403542,
                    0.0002289082025203, vx, vy, vz, w);
  GenerateOH<_T, 6>(2402, 0.5958857204139576, 0.4513897947419260,
                    0.0002294012695120, vx, vy, vz, w);
  GenerateOH<_T, 6>(2450, 0.2156270284785766, 0.0268122575544449,
                    0.0001722434488737, vx, vy, vz, w);
  GenerateOH<_T, 6>(2498, 0.2532385054909710, 0.0555749574780561,
                    0.0001830237421455, vx, vy, vz, w);
  GenerateOH<_T, 6>(2546, 0.2902564617771537, 0.0856936806295025,
                    0.0001923855349998, vx, vy, vz, w);
  GenerateOH<_T, 6>(2594, 0.3266979823143256, 0.1167367450324135,
                    0.0002004067861936, vx, vy, vz, w);
  GenerateOH<_T, 6>(2642, 0.3625039627493614, 0.1483861994003304,
                    0.0002071817297354, vx, vy, vz, w);
  GenerateOH<_T, 6>(2690, 0.3975838937548699, 0.1803821503011405,
                    0.0002128250834102, vx, vy, vz, w);
  GenerateOH<_T, 6>(2738, 0.4318396099009774, 0.2124962965666424,
                    0.0002174513719440, vx, vy, vz, w);
  GenerateOH<_T, 6>(2786, 0.4651706555732742, 0.2445221837805913,
                    0.0002211661839150, vx, vy, vz, w);
  GenerateOH<_T, 6>(2834, 0.4974752649620969, 0.2762701224322987,
                    0.0002240665257813, vx, vy, vz, w);
  GenerateOH<_T, 6>(2882, 0.5286517579627517, 0.3075627775211328,
                    0.0002262439516633, vx, vy, vz, w);
  GenerateOH<_T, 6>(2930, 0.5586001195731894, 0.3382311089826877,
                    0.0002277874557232, vx, vy, vz, w);
  GenerateOH<_T, 6>(2978, 0.5872229902021319, 0.3681108834741399,
                    0.0002287854314455, vx, vy, vz, w);
  GenerateOH<_T, 6>(3026, 0.6144258616235123, 0.3970397446872839,
                    0.0002293268499616, vx, vy, vz, w);
  GenerateOH<_T, 6>(3074, 0.2951676508064861, 0.0286749953875044,
                    0.0001912628201530, vx, vy, vz, w);
  GenerateOH<_T, 6>(3122, 0.3335085485472725, 0.0586787934190351,
                    0.0001992499672239, vx, vy, vz, w);
  GenerateOH<_T, 6>(3170, 0.3709561760636381, 0.0896109920502228,
                    0.0002061275533454, vx, vy, vz, w);
  GenerateOH<_T, 6>(3218, 0.4074722861667498, 0.1211627927626297,
                    0.0002119318215969, vx, vy, vz, w);
  GenerateOH<_T, 6>(3266, 0.4429923648839117, 0.1530748903554898,
                    0.0002167416581883, vx, vy, vz, w);
  GenerateOH<_T, 6>(3314, 0.4774428052721736, 0.1851176436721877,
                    0.0002206430730517, vx, vy, vz, w);
  GenerateOH<_T, 6>(3362, 0.5107446539535904, 0.2170829107658179,
                    0.0002237186938700, vx, vy, vz, w);
  GenerateOH<_T, 6>(3410, 0.5428151370542935, 0.2487786689026271,
                    0.0002260480075033, vx, vy, vz, w);
  GenerateOH<_T, 6>(3458, 0.5735699292556964, 0.2800239952795016,
                    0.0002277098884559, vx, vy, vz, w);
  GenerateOH<_T, 6>(3506, 0.6029253794562865, 0.3106445702878119,
                    0.0002287845715110, vx, vy, vz, w);
  GenerateOH<_T, 6>(3554, 0.6307998987073145, 0.3404689500841194,
                    0.0002293547268236, vx, vy, vz, w);
  GenerateOH<_T, 6>(3602, 0.3752652273692719, 0.0299714509818448,
                    0.0002056073839853, vx, vy, vz, w);
  GenerateOH<_T, 6>(3650, 0.4135383879344028, 0.0608672589867801,
                    0.0002114235865832, vx, vy, vz, w);
  GenerateOH<_T, 6>(3698, 0.4506113885153907, 0.0923884954843564,
                    0.0002163175629771, vx, vy, vz, w);
  GenerateOH<_T, 6>(3746, 0.4864401554606072, 0.1242786603851851,
                    0.0002203392158112, vx, vy, vz, w);
  GenerateOH<_T, 6>(3794, 0.5209708076611709, 0.1563086731483386,
                    0.0002235473176848, vx, vy, vz, w);
  GenerateOH<_T, 6>(3842, 0.5541422135830122, 0.1882696509388506,
                    0.0002260024141501, vx, vy, vz, w);
  GenerateOH<_T, 6>(3890, 0.5858880915113817, 0.2199672979126059,
                    0.0002277675929329, vx, vy, vz, w);
  GenerateOH<_T, 6>(3938, 0.6161399390603444, 0.2512165482924867,
                    0.0002289102112285, vx, vy, vz, w);
  GenerateOH<_T, 6>(3986, 0.6448296482255090, 0.2818368701871888,
                    0.0002295027954625, vx, vy, vz, w);
  GenerateOH<_T, 6>(4034, 0.4544796274917948, 0.0308897040506031,
                    0.0002161281589880, vx, vy, vz, w);
  GenerateOH<_T, 6>(4082, 0.4919389072146628, 0.0624094767763684,
                    0.0002201980477395, vx, vy, vz, w);
  GenerateOH<_T, 6>(4130, 0.5279313026985183, 0.0943070614428031,
                    0.0002234952066593, vx, vy, vz, w);
  GenerateOH<_T, 6>(4178, 0.5624169925571135, 0.1263547818770374,
                    0.0002260540098521, vx, vy, vz, w);
  GenerateOH<_T, 6>(4226, 0.5953484627093287, 0.1583430788822594,
                    0.0002279157981900, vx, vy, vz, w);
  GenerateOH<_T, 6>(4274, 0.6266730715339185, 0.1900748462555988,
                    0.0002291296918566, vx, vy, vz, w);
  GenerateOH<_T, 6>(4322, 0.6563363204278871, 0.2213599519592567,
                    0.0002297533752537, vx, vy, vz, w);
  GenerateOH<_T, 6>(4370, 0.5314574716585696, 0.0315250881151537,
                    0.0002234927356466, vx, vy, vz, w);
  GenerateOH<_T, 6>(4418, 0.5674614932298185, 0.0634386529146556,
                    0.0002261288012985, vx, vy, vz, w);
  GenerateOH<_T, 6>(4466, 0.6017706004970264, 0.0955150350422395,
                    0.0002280818160924, vx, vy, vz, w);
  GenerateOH<_T, 6>(4514, 0.6343471270264178, 0.1275440099801196,
                    0.0002293773295180, vx, vy, vz, w);
  GenerateOH<_T, 6>(4562, 0.6651494599127802, 0.1593252037671960,
                    0.0002300528767339, vx, vy, vz, w);
  GenerateOH<_T, 6>(4610, 0.6050184986005704, 0.0319253833849611,
                    0.0002281893855066, vx, vy, vz, w);
  GenerateOH<_T, 6>(4658, 0.6390163550880400, 0.0640282435396231,
                    0.0002295720444841, vx, vy, vz, w);
  GenerateOH<_T, 6>(4706, 0.6711199107088448, 0.0960980507700291,
                    0.0002303227649027, vx, vy, vz, w);
  GenerateOH<_T, 6>(4754, 0.6741354429572275, 0.0321185319627323,
                    0.0002304831913227, vx, vy, vz, w);
}

template <std::floating_point _T> void L5810(_T *vx, _T *vy, _T *vz, _T *w) {
  GenerateOH<_T, 1>(0, 0.0000000000000000, 0.0000000000000000,
                    0.0000097353479462, vx, vy, vz, w);
  GenerateOH<_T, 2>(6, 0.0000000000000000, 0.0000000000000000,
                    0.0001907581241803, vx, vy, vz, w);
  GenerateOH<_T, 3>(18, 0.0000000000000000, 0.0000000000000000,
                    0.0001901059546738, vx, vy, vz, w);
  GenerateOH<_T, 4>(26, 0.0118236166240028, 0.0000000000000000,
                    0.0000392642453892, vx, vy, vz, w);
  GenerateOH<_T, 4>(50, 0.0306214500913896, 0.0000000000000000,
                    0.0000666790546729, vx, vy, vz, w);
  GenerateOH<_T, 4>(74, 0.0532979403683424, 0.0000000000000000,
                    0.0000886889131502, vx, vy, vz, w);
  GenerateOH<_T, 4>(98, 0.0784816553286222, 0.0000000000000000,
                    0.0001066306000959, vx, vy, vz, w);
  GenerateOH<_T, 4>(122, 0.1054038157636201, 0.0000000000000000,
                    0.0001214506743336, vx, vy, vz, w);
  GenerateOH<_T, 4>(146, 0.1335577797766211, 0.0000000000000000,
                    0.0001338054681641, vx, vy, vz, w);
  GenerateOH<_T, 4>(170, 0.1625769955502252, 0.0000000000000000,
                    0.0001441677023629, vx, vy, vz, w);
  GenerateOH<_T, 4>(194, 0.1921787193412792, 0.0000000000000000,
                    0.0001528880200827, vx, vy, vz, w);
  GenerateOH<_T, 4>(218, 0.2221340534690548, 0.0000000000000000,
                    0.0001602330623774, vx, vy, vz, w);
  GenerateOH<_T, 4>(242, 0.2522504912791132, 0.0000000000000000,
                    0.0001664102653445, vx, vy, vz, w);
  GenerateOH<_T, 4>(266, 0.2823610860679697, 0.0000000000000000,
                    0.0001715845854011, vx, vy, vz, w);
  GenerateOH<_T, 4>(290, 0.3123173966267560, 0.0000000000000000,
                    0.0001758901000133, vx, vy, vz, w);
  GenerateOH<_T, 4>(314, 0.3419847036953789, 0.0000000000000000,
                    0.0001794382485257, vx, vy, vz, w);
  GenerateOH<_T, 4>(338, 0.3712386456999758, 0.0000000000000000,
                    0.0001823238106757, vx, vy, vz, w);
  GenerateOH<_T, 4>(362, 0.3999627649876828, 0.0000000000000000,
                    0.0001846293252960, vx, vy, vz, w);
  GenerateOH<_T, 4>(386, 0.4280466458648093, 0.0000000000000000,
                    0.0001864284079323, vx, vy, vz, w);
  GenerateOH<_T, 4>(410, 0.4553844360185711, 0.0000000000000000,
                    0.0001877882694627, vx, vy, vz, w);
  GenerateOH<_T, 4>(434, 0.4818736094437834, 0.0000000000000000,
                    0.0001887716321852, vx, vy, vz, w);
  GenerateOH<_T, 4>(458, 0.5074138709260629, 0.0000000000000000,
                    0.0001894381638176, vx, vy, vz, w);
  GenerateOH<_T, 4>(482, 0.5319061304570707, 0.0000000000000000,
                    0.0001898454899534, vx, vy, vz, w);
  GenerateOH<_T, 4>(506, 0.5552514978677286, 0.0000000000000000,
                    0.0001900497929578, vx, vy, vz, w);
  GenerateOH<_T, 4>(530, 0.5981009025246183, 0.0000000000000000,
                    0.0001900671501924, vx, vy, vz, w);
  GenerateOH<_T, 4>(554, 0.6173990192228116, 0.0000000000000000,
                    0.0001899837555534, vx, vy, vz, w);
  GenerateOH<_T, 4>(578, 0.6351365239411131, 0.0000000000000000,
                    0.0001899014113156, vx, vy, vz, w);
  GenerateOH<_T, 4>(602, 0.6512010228227200, 0.0000000000000000,
                    0.0001898581257705, vx, vy, vz, w);
  GenerateOH<_T, 4>(626, 0.6654758363948120, 0.0000000000000000,
                    0.0001898804756096, vx, vy, vz, w);
  GenerateOH<_T, 4>(650, 0.6778410414853370, 0.0000000000000000,
                    0.0001899793610426, vx, vy, vz, w);
  GenerateOH<_T, 4>(674, 0.6881760887484110, 0.0000000000000000,
                    0.0001901464554844, vx, vy, vz, w);
  GenerateOH<_T, 4>(698, 0.6963645267094598, 0.0000000000000000,
                    0.0001903533246260, vx, vy, vz, w);
  GenerateOH<_T, 4>(722, 0.7023010617153579, 0.0000000000000000,
                    0.0001905556158463, vx, vy, vz, w);
  GenerateOH<_T, 4>(746, 0.7059004636628753, 0.0000000000000000,
                    0.0001907037155664, vx, vy, vz, w);
  GenerateOH<_T, 5>(770, 0.0355247031247257, 0.0000000000000000,
                    0.0000599299784425, vx, vy, vz, w);
  GenerateOH<_T, 5>(794, 0.0915117662084128, 0.0000000000000000,
                    0.0000974905938246, vx, vy, vz, w);
  GenerateOH<_T, 5>(818, 0.1566197930068980, 0.0000000000000000,
                    0.0001241680804599, vx, vy, vz, w);
  GenerateOH<_T, 5>(842, 0.2265467599271907, 0.0000000000000000,
                    0.0001437626154299, vx, vy, vz, w);
  GenerateOH<_T, 5>(866, 0.2988242318581361, 0.0000000000000000,
                    0.0001584200054794, vx, vy, vz, w);
  GenerateOH<_T, 5>(890, 0.3717482419703886, 0.0000000000000000,
                    0.0001694436550983, vx, vy, vz, w);
  GenerateOH<_T, 5>(914, 0.4440094491758889, 0.0000000000000000,
                    0.0001776617014018, vx, vy, vz, w);
  GenerateOH<_T, 5>(938, 0.5145337096756643, 0.0000000000000000,
                    0.0001836132434440, vx, vy, vz, w);
  GenerateOH<_T, 5>(962, 0.5824053672860230, 0.0000000000000000,
                    0.0001876494727076, vx, vy, vz, w);
  GenerateOH<_T, 5>(986, 0.6468283961043370, 0.0000000000000000,
                    0.0001899906535336, vx, vy, vz, w);
  GenerateOH<_T, 6>(1010, 0.0609596425910437, 0.0178782827534293,
                    0.0000814325282077, vx, vy, vz, w);
  GenerateOH<_T, 6>(1058, 0.0881196227095939, 0.0395388874079210,
                    0.0000999885989089, vx, vy, vz, w);
  GenerateOH<_T, 6>(1106, 0.1165936722428831, 0.0637812179772299,
                    0.0001156199403068, vx, vy, vz, w);
  GenerateOH<_T, 6>(1154, 0.1460232857031785, 0.0898589081374504,
                    0.0001287632092636, vx, vy, vz, w);
  GenerateOH<_T, 6>(1202, 0.1761197110181755, 0.1172606510576162,
                    0.0001398378643365, vx, vy, vz, w);
  GenerateOH<_T, 6>(1250, 0.2066471190463718, 0.1456102876970995,
                    0.0001491876468417, vx, vy, vz, w);
  GenerateOH<_T, 6>(1298, 0.2374076026328152, 0.1746153823011775,
                    0.0001570855679175, vx, vy, vz, w);
  GenerateOH<_T, 6>(1346, 0.2682305474337051, 0.2040383070295584,
                    0.0001637483948104, vx, vy, vz, w);
  GenerateOH<_T, 6>(1394, 0.2989653312142369, 0.2336788634003698,
                    0.0001693500566633, vx, vy, vz, w);
  GenerateOH<_T, 6>(1442, 0.3294762752772209, 0.2633632752654219,
                    0.0001740322769394, vx, vy, vz, w);
  GenerateOH<_T, 6>(1490, 0.3596390887276086, 0.2929369098051601,
                    0.0001779126637278, vx, vy, vz, w);
  GenerateOH<_T, 6>(1538, 0.3893383046398812, 0.3222592785275512,
                    0.0001810908108835, vx, vy, vz, w);
  GenerateOH<_T, 6>(1586, 0.4184653789358347, 0.3512004791195743,
                    0.0001836529132600, vx, vy, vz, w);
  GenerateOH<_T, 6>(1634, 0.4469172319076166, 0.3796385677684537,
                    0.0001856752841777, vx, vy, vz, w);
  GenerateOH<_T, 6>(1682, 0.4745950813276976, 0.4074575378263879,
                    0.0001872270566607, vx, vy, vz, w);
  GenerateOH<_T, 6>(1730, 0.5014034601410262, 0.4345456906027828,
                    0.0001883722645591, vx, vy, vz, w);
  GenerateOH<_T, 6>(1778, 0.5272493404551239, 0.4607942515205134,
                    0.0001891714324525, vx, vy, vz, w);
  GenerateOH<_T, 6>(1826, 0.5520413051846366, 0.4860961284181720,
                    0.0001896827480450, vx, vy, vz, w);
  GenerateOH<_T, 6>(1874, 0.5756887237503077, 0.5103447395342789,
                    0.0001899628417060, vx, vy, vz, w);
  GenerateOH<_T, 6>(1922, 0.1225039430588352, 0.0213645592265579,
                    0.0001123301829002, vx, vy, vz, w);
  GenerateOH<_T, 6>(1970, 0.1539113217321372, 0.0452092616613719,
                    0.0001253698826711, vx, vy, vz, w);
  GenerateOH<_T, 6>(2018, 0.1856213098637712, 0.0708646817786482,
                    0.0001366266117679, vx, vy, vz, w);
  GenerateOH<_T, 6>(2066, 0.2174998728035131, 0.0978523948877292,
                    0.0001462736856107, vx, vy, vz, w);
  GenerateOH<_T, 6>(2114, 0.2494128336938330, 0.1258106396267210,
                    0.0001545076466685, vx, vy, vz, w);
  GenerateOH<_T, 6>(2162, 0.2812321562143480, 0.1544529125047001,
                    0.0001615096280814, vx, vy, vz, w);
  GenerateOH<_T, 6>(2210, 0.3128372276456111, 0.1835433512202753,
                    0.0001674366639742, vx, vy, vz, w);
  GenerateOH<_T, 6>(2258, 0.3441145160177973, 0.2128813258619585,
                    0.0001724225002438, vx, vy, vz, w);
  GenerateOH<_T, 6>(2306, 0.3749567714853510, 0.2422913734880829,
                    0.0001765810822987, vx, vy, vz, w);
  GenerateOH<_T, 6>(2354, 0.4052621732015610, 0.2716163748391453,
                    0.0001800104126011, vx, vy, vz, w);
  GenerateOH<_T, 6>(2402, 0.4349335453522385, 0.3007127671240280,
                    0.0001827960437331, vx, vy, vz, w);
  GenerateOH<_T, 6>(2450, 0.4638776641524965, 0.3294470677216479,
                    0.0001850140300716, vx, vy, vz, w);
  GenerateOH<_T, 6>(2498, 0.4920046410462687, 0.3576932543699155,
                    0.0001867333507395, vx, vy, vz, w);
  GenerateOH<_T, 6>(2546, 0.5192273554861704, 0.3853307059757764,
                    0.0001880178688638, vx, vy, vz, w);
  GenerateOH<_T, 6>(2594, 0.5454609081136522, 0.4122425044452694,
                    0.0001889278925655, vx, vy, vz, w);
  GenerateOH<_T, 6>(2642, 0.5706220661424140, 0.4383139587781027,
                    0.0001895213832507, vx, vy, vz, w);
  GenerateOH<_T, 6>(2690, 0.5946286755181518, 0.4634312536300553,
                    0.0001898548277397, vx, vy, vz, w);
  GenerateOH<_T, 6>(2738, 0.1905370790924295, 0.0237131153778198,
                    0.0001349105935937, vx, vy, vz, w);
  GenerateOH<_T, 6>(2786, 0.2242518717748009, 0.0491787805925481,
                    0.0001444060068369, vx, vy, vz, w);
  GenerateOH<_T, 6>(2834, 0.2577190808025936, 0.0759549896049514,
                    0.0001526797390930, vx, vy, vz, w);
  GenerateOH<_T, 6>(2882, 0.2908724534927187, 0.1036991083191100,
                    0.0001598208771406, vx, vy, vz, w);
  GenerateOH<_T, 6>(2930, 0.3236354020056219, 0.1321348584450234,
                    0.0001659354368615, vx, vy, vz, w);
  GenerateOH<_T, 6>(2978, 0.3559267359304543, 0.1610316571314789,
                    0.0001711279910946, vx, vy, vz, w);
  GenerateOH<_T, 6>(3026, 0.3876637123676956, 0.1901912080395707,
                    0.0001754952725601, vx, vy, vz, w);
  GenerateOH<_T, 6>(3074, 0.4187636705218842, 0.2194384950137950,
                    0.0001791247850803, vx, vy, vz, w);
  GenerateOH<_T, 6>(3122, 0.4491449019883107, 0.2486155334763858,
                    0.0001820954300878, vx, vy, vz, w);
  GenerateOH<_T, 6>(3170, 0.4787270932425445, 0.2775768931812335,
                    0.0001844788524548, vx, vy, vz, w);
  GenerateOH<_T, 6>(3218, 0.5074315153055574, 0.3061863786591120,
                    0.0001863409481706, vx, vy, vz, w);
  GenerateOH<_T, 6>(3266, 0.5351810507738336, 0.3343144718152556,
                    0.0001877433008795, vx, vy, vz, w);
  GenerateOH<_T, 6>(3314, 0.5619001025975381, 0.3618362729028427,
                    0.0001887444543705, vx, vy, vz, w);
  GenerateOH<_T, 6>(3362, 0.5875144035268046, 0.3886297583620408,
                    0.0001894009829375, vx, vy, vz, w);
  GenerateOH<_T, 6>(3410, 0.6119507308734495, 0.4145742277792031,
                    0.0001897683345035, vx, vy, vz, w);
  GenerateOH<_T, 6>(3458, 0.2619733870119463, 0.0254004718638935,
                    0.0001517327037468, vx, vy, vz, w);
  GenerateOH<_T, 6>(3506, 0.2968149743237949, 0.0520810701854399,
                    0.0001587740557484, vx, vy, vz, w);
  GenerateOH<_T, 6>(3554, 0.3310451504860488, 0.0797182847088560,
                    0.0001649093382274, vx, vy, vz, w);
  GenerateOH<_T, 6>(3602, 0.3646215567376676, 0.1080465999177927,
                    0.0001701915216193, vx, vy, vz, w);
  GenerateOH<_T, 6>(3650, 0.3974916785279360, 0.1368413849366629,
                    0.0001746847753144, vx, vy, vz, w);
  GenerateOH<_T, 6>(3698, 0.4295967403772029, 0.1659073184763559,
                    0.0001784555512008, vx, vy, vz, w);
  GenerateOH<_T, 6>(3746, 0.4608742854473447, 0.1950703730454614,
                    0.0001815687562112, vx, vy, vz, w);
  GenerateOH<_T, 6>(3794, 0.4912598858949903, 0.2241721144376724,
                    0.0001840864370663, vx, vy, vz, w);
  GenerateOH<_T, 6>(3842, 0.5206882758945558, 0.2530655255406489,
                    0.0001860676785390, vx, vy, vz, w);
  GenerateOH<_T, 6>(3890, 0.5490940914019820, 0.2816118409731066,
                    0.0001875690583744, vx, vy, vz, w);
  GenerateOH<_T, 6>(3938, 0.5764123302025542, 0.3096780504593238,
                    0.0001886453236347, vx, vy, vz, w);
  GenerateOH<_T, 6>(3986, 0.6025786004213506, 0.3371348366394987,
                    0.0001893501123330, vx, vy, vz, w);
  GenerateOH<_T, 6>(4034, 0.6275291964794956, 0.3638547827694396,
                    0.0001897366184520, vx, vy, vz, w);
  GenerateOH<_T, 6>(4082, 0.3348189479861771, 0.0266484193553744,
                    0.0001643908815153, vx, vy, vz, w);
  GenerateOH<_T, 6>(4130, 0.3699515545855295, 0.0542400006684349,
                    0.0001696300350908, vx, vy, vz, w);
  GenerateOH<_T, 6>(4178, 0.4042003071474669, 0.0825199271543085,
                    0.0001741553103844, vx, vy, vz, w);
  GenerateOH<_T, 6>(4226, 0.4375320100182624, 0.1112695182483710,
                    0.0001780015282386, vx, vy, vz, w);
  GenerateOH<_T, 6>(4274, 0.4699054490335947, 0.1402964116467816,
                    0.0001812116787077, vx, vy, vz, w);
  GenerateOH<_T, 6>(4322, 0.5012739879431952, 0.1694275117584291,
                    0.0001838323158085, vx, vy, vz, w);
  GenerateOH<_T, 6>(4370, 0.5315874883754966, 0.1985038235312689,
                    0.0001859113119838, vx, vy, vz, w);
  GenerateOH<_T, 6>(4418, 0.5607937109622116, 0.2273765660020893,
                    0.0001874969220222, vx, vy, vz, w);
  GenerateOH<_T, 6>(4466, 0.5888393223495521, 0.2559041492849764,
                    0.0001886375612681, vx, vy, vz, w);
  GenerateOH<_T, 6>(4514, 0.6156705979160163, 0.2839497251976899,
                    0.0001893819575809, vx, vy, vz, w);
  GenerateOH<_T, 6>(4562, 0.6412338809078123, 0.3113791060500690,
                    0.0001897794748257, vx, vy, vz, w);
  GenerateOH<_T, 6>(4610, 0.4076051259257167, 0.0275779229085846,
                    0.0001738963926585, vx, vy, vz, w);
  GenerateOH<_T, 6>(4658, 0.4423788125791520, 0.0558413683498429,
                    0.0001777442359873, vx, vy, vz, w);
  GenerateOH<_T, 6>(4706, 0.4760480917328258, 0.0845777208772714,
                    0.0001810010815069, vx, vy, vz, w);
  GenerateOH<_T, 6>(4754, 0.5085838725946297, 0.1135975846359248,
                    0.0001836920318248, vx, vy, vz, w);
  GenerateOH<_T, 6>(4802, 0.5399513637391218, 0.1427286904765053,
                    0.0001858489473214, vx, vy, vz, w);
  GenerateOH<_T, 6>(4850, 0.5701118433636380, 0.1718112740057635,
                    0.0001875079342497, vx, vy, vz, w);
  GenerateOH<_T, 6>(4898, 0.5990240530606021, 0.2006944855985351,
                    0.0001887080239102, vx, vy, vz, w);
  GenerateOH<_T, 6>(4946, 0.6266452685139695, 0.2292335090598907,
                    0.0001894905752177, vx, vy, vz, w);
  GenerateOH<_T, 6>(4994, 0.6529320971415942, 0.2572871512353714,
                    0.0001898991061201, vx, vy, vz, w);
  GenerateOH<_T, 6>(5042, 0.4791583834610126, 0.0282609419773593,
                    0.0001809065016459, vx, vy, vz, w);
  GenerateOH<_T, 6>(5090, 0.5130373952796941, 0.0569987135968365,
                    0.0001836297121597, vx, vy, vz, w);
  GenerateOH<_T, 6>(5138, 0.5456252429628476, 0.0860271252855439,
                    0.0001858426916242, vx, vy, vz, w);
  GenerateOH<_T, 6>(5186, 0.5768956329682385, 0.1151748137221281,
                    0.0001875654101135, vx, vy, vz, w);
  GenerateOH<_T, 6>(5234, 0.6068186944699046, 0.1442811654136362,
                    0.0001888240751834, vx, vy, vz, w);
  GenerateOH<_T, 6>(5282, 0.6353622248024907, 0.1731930321657680,
                    0.0001896497383867, vx, vy, vz, w);
  GenerateOH<_T, 6>(5330, 0.6624927035731797, 0.2017619958756061,
                    0.0001900775530219, vx, vy, vz, w);
  GenerateOH<_T, 6>(5378, 0.5484933508028488, 0.0287421975590739,
                    0.0001858525041479, vx, vy, vz, w);
  GenerateOH<_T, 6>(5426, 0.5810207682142106, 0.0577831212371369,
                    0.0001876248690078, vx, vy, vz, w);
  GenerateOH<_T, 6>(5474, 0.6120955197181353, 0.0869526237143953,
                    0.0001889404439065, vx, vy, vz, w);
  GenerateOH<_T, 6>(5522, 0.6416944284294319, 0.1160893767057166,
                    0.0001898168539265, vx, vy, vz, w);
  GenerateOH<_T, 6>(5570, 0.6697926391731260, 0.1450378826743251,
                    0.0001902779940662, vx, vy, vz, w);
  GenerateOH<_T, 6>(5618, 0.6147594390585488, 0.0290495762234146,
                    0.0001890125641732, vx, vy, vz, w);
  GenerateOH<_T, 6>(5666, 0.6455390026356783, 0.0582380915261720,
                    0.0001899434637796, vx, vy, vz, w);
  GenerateOH<_T, 6>(5714, 0.6747258588365477, 0.0874038489988472,
                    0.0001904520856832, vx, vy, vz, w);
  GenerateOH<_T, 6>(5762, 0.6772135750395347, 0.0291994613580811,
                    0.0001905534498735, vx, vy, vz, w);
}  // NOLINT [readability/fn_size]

}  // namespace internal

}  // namespace integrate

}  // namespace mde

#endif  // MDE_INTEGRATE_LEBEDEV_H_
