// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/element/sphere_element.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_ELEMENT_SPHERE_ELEMENT_H_
#define MDECPP_FEM_ELEMENT_SPHERE_ELEMENT_H_

#include <algorithm>
#include <cmath>
#include <limits>

#include "fem/element/element.h"
#include "fem/linear/approximator.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "geometry/sphere.h"
#include "integrate/lebedev_rule.h"
#include "integrate/orthotope_rule.h"
#include "integrate/sphere_rule.h"

namespace mdecpp {

template <FloatingPoint T>
using ModalL2ZeroSphereElement =
    L2Element<Sphere<T>, ModalApproximator<T, LegendreBasis<T>>>;

template <FloatingPoint T>
using NodalL2ZeroSphereElement =
    L2Element<Sphere<T>, NodalApproximator<T, RadialBasis<T>>>;

template <FloatingPoint T>
using ModalL2SphereSymmetryElement =
    L2Element<Orthotope<T>, ModalApproximator<T, LegendreBasis<T>>>;

template <FloatingPoint T>
using NodalL2SphereSymmetryElement =
    L2Element<Orthotope<T>, NodalApproximator<T, RadialBasis<T>>>;

template <FloatingPoint T>
using ModalL2CircleElement =
    L2Element<Sphere<T>, ModalApproximator<T, FourierBasis<T>>>;

template <FloatingPoint T>
using NodalL2CircleElement =
    L2Element<Sphere<T>, NodalApproximator<T, RadialBasis<T>>>;

template <FloatingPoint T>
using ModalL2SphericalSurfaceElement =
    L2Element<Sphere<T>, ModalApproximator<T, SphericalHarmonicBasis<T>>>;

template <FloatingPoint T>
using ModalL2SphereElement = ModalL2SphericalSurfaceElement<T>;

template <FloatingPoint T>
using NodalL2SphericalSurfaceElement =
    L2Element<Sphere<T>, NodalApproximator<T, RadialBasis<T>>>;

template <FloatingPoint T>
using NodalL2SphereElement = NodalL2SphericalSurfaceElement<T>;

namespace fem_element_detail {

template <FloatingPoint T>
T ElementPi() {
  return std::acos(T(-1));
}

template <FloatingPoint T>
Sphere<T> MakeCenteredSphere(int n_dims, T radius) {
  MDECPP_VERIFY(n_dims > 0, "Sphere dimension must be positive");
  MDECPP_VERIFY(radius > T(0), "Sphere radius must be positive");
  DVector<T> center(n_dims);
  center = T(0);
  return Sphere<T>(center, radius);
}

inline int ResolveCirclePointCount(int max_frequency, int n_points) {
  MDECPP_VERIFY(max_frequency >= 0,
                "Maximum Fourier frequency must be nonnegative");
  const int resolved =
      n_points < 0 ? std::max(16, 2 * max_frequency + 1) : n_points;
  MDECPP_VERIFY(resolved > 0, "Quadrature point count must be positive");
  return resolved;
}

template <FloatingPoint T>
int ResolveLebedevPointCount(int max_degree, int n_points) {
  MDECPP_VERIFY(max_degree >= 0,
                "Maximum spherical-harmonic degree must be nonnegative");
  if (n_points < 0) {
    return LebedevRule<T>::SelectPointCountForPrecision(2 * max_degree);
  }
  MDECPP_VERIFY(LebedevRule<T>::IsAvailable(n_points),
                "Unsupported Lebedev point count: " << n_points);
  return n_points;
}

template <FloatingPoint T>
T MinPairDistance(const DMatrix<T>& nodes) {
  MDECPP_VERIFY(nodes.GetExtent(1) >= 2,
                "At least two nodes are required to estimate spacing");
  const T* data = nodes.HostRead();
  const auto& map = nodes.GetMap();
  T min_distance = std::numeric_limits<T>::infinity();
  for (int i = 0; i < nodes.GetExtent(1); ++i) {
    for (int j = i + 1; j < nodes.GetExtent(1); ++j) {
      T distance_sq = T(0);
      for (int d = 0; d < nodes.GetExtent(0); ++d) {
        const T diff = data[map(d, i)] - data[map(d, j)];
        distance_sq += diff * diff;
      }
      min_distance = std::min(min_distance, std::sqrt(distance_sq));
    }
  }
  return min_distance;
}

template <FloatingPoint T>
T ResolveRbfEpsilon(const DMatrix<T>& nodes, T epsilon) {
  if (epsilon > T(0)) return epsilon;
  const T h = MinPairDistance(nodes);
  MDECPP_VERIFY(h > T(0), "RBF nodes must be distinct");
  return T(1e5) / h;
}

template <FloatingPoint T>
Orthotope<T> MakeSymmetryInterval(T radius) {
  MDECPP_VERIFY(radius > T(0), "Sphere radius must be positive");
  DVector<T> low(1);
  DVector<T> high(1);
  low.HostWrite()[0] = -radius;
  high.HostWrite()[0] = radius;
  return Orthotope<T>(low, high);
}

}  // namespace fem_element_detail

template <FloatingPoint T>
Quadrature<T> MakeZeroSphereQuadrature(T radius = T(1)) {
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(1, radius);
  GaussTrapezoidalRule<T> rule(1, SphereCoordinateSystem::kCartesian);
  return rule.Generate(geometry, 2);
}

template <FloatingPoint T>
Quadrature<T> MakeSphereSymmetryIntervalQuadrature(T radius = T(1),
                                                   int n_points = 2) {
  MDECPP_VERIFY(n_points > 0, "Quadrature point count must be positive");
  Orthotope<T> geometry =
      fem_element_detail::MakeSymmetryInterval<T>(radius);
  GaussLegendreRule<T> rule(1);
  return rule.Generate(geometry, n_points);
}

template <FloatingPoint T>
Quadrature<T> MakeCircleAngularQuadrature(T radius, int n_points) {
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(2, radius);
  GaussTrapezoidalRule<T> rule(
      2, SphereCoordinateSystem::kStandardSpherical);
  return rule.Generate(geometry, n_points);
}

template <FloatingPoint T>
Quadrature<T> MakeSphericalSurfaceAngularQuadrature(T radius, int n_points) {
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(3, radius);
  LebedevRule<T> rule(SphereCoordinateSystem::kStandardSpherical);
  return rule.Generate(geometry, n_points);
}

template <FloatingPoint T>
ModalL2ZeroSphereElement<T> MakeModalL2ZeroSphereElement(
    int max_degree, T radius = T(1)) {
  MDECPP_VERIFY(max_degree >= 0,
                "Maximum zero-sphere degree must be nonnegative");
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(1, radius);
  Quadrature<T> volume = MakeZeroSphereQuadrature<T>(radius);
  LegendreBasis<T> basis(std::min(1, max_degree), -radius, radius);
  ModalApproximator<T, LegendreBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalL2ZeroSphereElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalL2ZeroSphereElement<T> MakeNodalL2ZeroSphereElement(
    T radius = T(1), T epsilon = T(-1),
    typename RadialBasis<T>::Kernel kernel =
        RadialBasis<T>::Kernel::kGaussian) {
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(1, radius);
  Quadrature<T> volume = MakeZeroSphereQuadrature<T>(radius);
  const T resolved_epsilon =
      fem_element_detail::ResolveRbfEpsilon(volume.nodes, epsilon);
  RadialBasis<T> basis(volume.nodes, resolved_epsilon, kernel);
  NodalApproximator<T, RadialBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalL2ZeroSphereElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalL2SphereSymmetryElement<T> MakeModalL2SphereSymmetryElement(
    int max_degree, T radius = T(1), int n_points = -1) {
  MDECPP_VERIFY(max_degree >= 0,
                "Maximum symmetric-sphere degree must be nonnegative");
  const int nq = n_points < 0 ? std::max(2, max_degree + 1) : n_points;
  MDECPP_VERIFY(nq > 0, "Quadrature point count must be positive");
  Orthotope<T> geometry =
      fem_element_detail::MakeSymmetryInterval<T>(radius);
  Quadrature<T> volume =
      MakeSphereSymmetryIntervalQuadrature<T>(radius, nq);
  LegendreBasis<T> basis(max_degree, -radius, radius);
  ModalApproximator<T, LegendreBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalL2SphereSymmetryElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalL2SphereSymmetryElement<T> MakeNodalL2SphereSymmetryElement(
    int n_points, T radius = T(1), T epsilon = T(-1),
    typename RadialBasis<T>::Kernel kernel =
        RadialBasis<T>::Kernel::kGaussian) {
  MDECPP_VERIFY(n_points > 0, "Point count must be positive");
  Orthotope<T> geometry =
      fem_element_detail::MakeSymmetryInterval<T>(radius);
  Quadrature<T> volume =
      MakeSphereSymmetryIntervalQuadrature<T>(radius, n_points);
  const T resolved_epsilon =
      fem_element_detail::ResolveRbfEpsilon(volume.nodes, epsilon);
  RadialBasis<T> basis(volume.nodes, resolved_epsilon, kernel);
  NodalApproximator<T, RadialBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalL2SphereSymmetryElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalL2CircleElement<T> MakeModalL2CircleElement(int max_frequency,
                                                 T radius = T(1),
                                                 int n_points = -1) {
  const int nq =
      fem_element_detail::ResolveCirclePointCount(max_frequency, n_points);
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(2, radius);
  Quadrature<T> volume = MakeCircleAngularQuadrature<T>(radius, nq);
  FourierBasis<T> basis(max_frequency, T(0),
                        T(2) * fem_element_detail::ElementPi<T>());
  ModalApproximator<T, FourierBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalL2CircleElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalL2CircleElement<T> MakeNodalL2CircleElement(
    int n_points, T radius = T(1), T epsilon = T(-1),
    typename RadialBasis<T>::Kernel kernel =
        RadialBasis<T>::Kernel::kGaussian) {
  MDECPP_VERIFY(n_points > 0, "Point count must be positive");
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(2, radius);
  Quadrature<T> volume = MakeCircleAngularQuadrature<T>(radius, n_points);
  const T resolved_epsilon =
      fem_element_detail::ResolveRbfEpsilon(volume.nodes, epsilon);
  RadialBasis<T> basis(volume.nodes, resolved_epsilon, kernel);
  NodalApproximator<T, RadialBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalL2CircleElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalL2SphericalSurfaceElement<T> MakeModalL2SphericalSurfaceElement(
    int max_degree, T radius = T(1), int n_points = -1) {
  const int nq =
      fem_element_detail::ResolveLebedevPointCount<T>(max_degree, n_points);
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(3, radius);
  Quadrature<T> volume = MakeSphericalSurfaceAngularQuadrature<T>(radius, nq);
  SphericalHarmonicBasis<T> basis(max_degree, true);
  ModalApproximator<T, SphericalHarmonicBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalL2SphericalSurfaceElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalL2SphericalSurfaceElement<T> MakeNodalL2SphericalSurfaceElement(
    int n_points, T radius = T(1), T epsilon = T(-1),
    typename RadialBasis<T>::Kernel kernel =
        RadialBasis<T>::Kernel::kGaussian) {
  MDECPP_VERIFY(LebedevRule<T>::IsAvailable(n_points),
                "Unsupported Lebedev point count: " << n_points);
  Sphere<T> geometry = fem_element_detail::MakeCenteredSphere<T>(3, radius);
  Quadrature<T> volume =
      MakeSphericalSurfaceAngularQuadrature<T>(radius, n_points);
  const T resolved_epsilon =
      fem_element_detail::ResolveRbfEpsilon(volume.nodes, epsilon);
  RadialBasis<T> basis(volume.nodes, resolved_epsilon, kernel);
  NodalApproximator<T, RadialBasis<T>> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalL2SphericalSurfaceElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalL2SphereElement<T> MakeModalL2SphereElement(int max_degree,
                                                 T radius = T(1),
                                                 int n_points = -1) {
  return MakeModalL2SphericalSurfaceElement<T>(max_degree, radius, n_points);
}

template <FloatingPoint T>
NodalL2SphereElement<T> MakeNodalL2SphereElement(
    int n_points, T radius = T(1), T epsilon = T(-1),
    typename RadialBasis<T>::Kernel kernel =
        RadialBasis<T>::Kernel::kGaussian) {
  return MakeNodalL2SphericalSurfaceElement<T>(n_points, radius, epsilon,
                                               kernel);
}

}  // namespace mdecpp

#endif  // MDECPP_FEM_ELEMENT_SPHERE_ELEMENT_H_
