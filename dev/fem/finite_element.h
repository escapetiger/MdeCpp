// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: fem/finite_element.h
// Author: Yi Cai
// Date: 2025-11-11
// ============================================================================

#ifndef FEM_FINITE_ELEMENT_H_
#define FEM_FINITE_ELEMENT_H_

#include <algorithm>
#include <memory>
#include <utility>

#include "utilities/globals.h"
#include "utilities/numeric.h"
#include "utilities/static_array.h"
#include "linalg/index_iterator.h"
#include "integrate/quadrature.h"
#include "fem/basis.h"

namespace mde {

template <typename Real, int Dimension, int Degree, int BasisType,
          int QuadratureType, char PolynomialType, char StorageOrder>
class DiscontinuousFiniteElement {
 public:
  using BasisFunction =
      Basis<Real, Dimension, Degree, BasisType, PolynomialType, StorageOrder>;
  static constexpr int kDimensionMinusOne = Dimension - 1;
  static constexpr int kDegreePlusOne = Degree + 1;
  static constexpr int kNumLimits = 2;
  static constexpr int kNumFluxes = 2 * Dimension;
  static constexpr int kNumDoFs = BasisFunction::NumDoFs();

  struct Volume {
    using Geometry = Orthotope<Real, Dimension>;
    using IntegrationRule =
        QuadratureRule<Real, Dimension, kDegreePlusOne, QuadratureType>;
    static constexpr int kNumIntegrationPoints = IntegrationRule::Size();

    // geometry
    Geometry geometry;

    // volume integration rule
    std::unique_ptr<IntegrationRule> ir;

    // basis values at centre: v(xc)
    StaticArray<Real, kNumDoFs> v_xc;

    // basis values at integration points: v(xi)
    StaticArray<Real, kNumDoFs, kNumIntegrationPoints> v_xi;

    // basis gradient values at integration points: dv(xi)
    StaticArray<Real, Dimension, kNumDoFs, kNumIntegrationPoints> dv_xi;

    // mass matrix: \int(v(x)*u(x))
    StaticArray<Real, kNumDoFs, kNumDoFs> mass;

    // gradient matrix: \int(dv(x)*u(x))
    StaticArray<Real, Dimension, kNumDoFs, kNumDoFs> gradient;
  };

  struct Flux {
    using Geometry = Orthotope<Real, kDimensionMinusOne>;
    using IntegrationRule = QuadratureRule<Real, kDimensionMinusOne,
                                           kDegreePlusOne, QuadratureType>;
    static constexpr int kNumIntegrationPoints = IntegrationRule::Size();

    // geometry
    Geometry geometry;

    // flux integration rule
    std::unique_ptr<IntegrationRule> ir;

    // basis values at interior(0)/outer(1) limit of integration points: v(xi)
    StaticArray<Real, kNumLimits, kNumDoFs, kNumIntegrationPoints> v_xi;

    // gradient matrix: \int(v(xi)*\hat{u}(xi))
    StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> gradient;
  };

  DiscontinuousFiniteElement() {
    SetVolumeGeometry();
    SetVolumeCenterPointValues();
    SetVolumeIntegrationRule();
    SetVolumeIntegrationPointValues();
    SetVolumeIntegrationPointGradientValues(
        std::make_integer_sequence<int, Dimension>{});
    SetVolumeMassMatrix();
    SetVolumeGradientMatrix();

    SetFluxGeometry();
    SetFluxIntegrationRule();
    SetFluxIntegrationPointValues();
    SetFluxGradientMatrix();
  }

  Real Evaluate(const Real *dofs, const Real *x) {
    Real result = 0.;
    for (int j = 0; j < kNumDoFs; ++j) {
      result += dofs[j] * BasisFunction::Evaluate(j, x);
    }
    return result;
  }

  template <int Axis>
  Real Gradient(const Real *dofs, const Real *x) {
    Real result = 0.;
    for (int j = 0; j < kNumDoFs; ++j) {
      result += dofs[j] * BasisFunction::Gradient<Axis>(j, x);
    }
    return result;
  }

  Volume &GetVolume() noexcept { return volume_; }

  const Volume &GetVolume() const noexcept { return volume_; }

  Flux *GetFluxes() noexcept { return fluxes_; }

  const Flux *GetFluxes() const noexcept { return fluxes_; }

  StaticArray<Real, kNumDoFs> &GetCenterPointValues() noexcept {
    return volume_.v_xc;
  }

  const StaticArray<Real, kNumDoFs> &GetCenterPointValues() const noexcept {
    return volume_.v_xc;
  }

  StaticArray<Real, kNumDoFs, kNumDoFs> &GetMassMatrix() noexcept {
    return volume_.mass;
  }

  const StaticArray<Real, kNumDoFs, kNumDoFs> &GetMassMatrix() const noexcept {
    return volume_.mass;
  }

  StaticArray<Real, Dimension, kNumDoFs, kNumDoFs> &
  GetVolumeGradient() noexcept {
    return volume_.gradient;
  }

  const StaticArray<Real, Dimension, kNumDoFs, kNumDoFs> &GetVolumeGradient()
      const noexcept {
    return volume_.gradient;
  }

  StaticArray<Real, kNumLimits, kNumDoFs, Flux::kNumIntegrationPoints> &
  GetFluxIntegrationPointValues(int i) noexcept {
    return fluxes_[i].v_xi;
  }

  const StaticArray<Real, kNumLimits, kNumDoFs, Flux::kNumIntegrationPoints> &
  GetFluxIntegrationPointValues(int i) const noexcept {
    return fluxes_[i].v_xi;
  }

  StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> &GetFluxGradient(
      int i) noexcept {
    return fluxes_[i].gradient;
  }

  const StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> &GetFluxGradient(
      int i) const noexcept {
    return fluxes_[i].gradient;
  }

  void Print(std::ostream &os = std::cout) {
    os << "[volume]\n";
    os << "v_xc =\n" << volume_.v_xc << '\n';
    os << "v_xi =\n" << volume_.v_xi << '\n';
    os << "dv_xi =\n" << volume_.dv_xi << '\n';
    os << "mass =\n" << volume_.mass << '\n';
    os << "gradient =\n" << volume_.gradient << '\n';
    os << "[flux]\n";
    for (int i = 0; i < kNumFluxes; ++i) {
      os << "v_xi_" << std::to_string(i) << " =\n" << fluxes_[i].v_xi << '\n';
    }
    for (int i = 0; i < kNumFluxes; ++i) {
      os << "gradient_" << std::to_string(i) << " =\n"
         << fluxes_[i].gradient << '\n';
    }
  }

 protected:
  Volume volume_;
  Flux fluxes_[kNumFluxes];

  void SetVolumeGeometry() {
    volume_.geometry = typename Volume::Geometry(-.5, .5);
  }

  void SetVolumeCenterPointValues() {
    for (int j = 0; j < kNumDoFs; ++j) {
      volume_.v_xc(j) = BasisFunction::Evaluate(j, volume_.geometry.Center());
    }
  }

  void SetVolumeIntegrationRule() {
    volume_.ir =
        std::make_unique<typename Volume::IntegrationRule>(volume_.geometry);
  }

  void SetVolumeIntegrationPointValues() {
    IntegrationPoint<Real, Dimension> *ip = volume_.ir->Data();
    for (int j = 0; j < kNumDoFs; ++j) {
      for (int k = 0; k < Volume::kNumIntegrationPoints; ++k) {
        volume_.v_xi(j, k) = BasisFunction::Evaluate(j, ip[k].data);
      }
    }
  }

  template <int... Axis>
  void SetVolumeIntegrationPointGradientValues(
      std::integer_sequence<int, Axis...>) {
    IntegrationPoint<Real, Dimension> *ip = volume_.ir->Data();
    for (int j = 0; j < kNumDoFs; ++j) {
      for (int k = 0; k < Volume::kNumIntegrationPoints; ++k) {
        ((volume_.dv_xi(Axis, j, k) =
              BasisFunction::template Gradient<Axis>(j, ip[k].data)),
         ...);
      }
    }
  }

  void SetVolumeMassMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip = volume_.ir->Data();
    for (int j = 0; j < kNumDoFs; ++j) {
      for (int k = 0; k < kNumDoFs; ++k) {
        volume_.mass(j, k) = 0.;
        for (int l = 0; l < Volume::kNumIntegrationPoints; ++l) {
          x = ip[l].data[Dimension];
          x *= volume_.v_xi(j, l);
          x *= volume_.v_xi(k, l);
          volume_.mass(j, k) += x;
        }
      }
    }
  }

  void SetVolumeGradientMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip = volume_.ir->Data();
    for (int d = 0; d < Dimension; ++d) {
      for (int j = 0; j < kNumDoFs; ++j) {
        for (int k = 0; k < kNumDoFs; ++k) {
          volume_.gradient(d, j, k) = 0.;
          for (int l = 0; l < Volume::kNumIntegrationPoints; ++l) {
            x = ip[l].data[Dimension];
            x *= volume_.dv_xi(d, j, l);
            x *= volume_.v_xi(k, l);
            volume_.gradient(d, j, k) += x;
          }
        }
      }
    }
  }

  void SetFluxGeometry() {
    for (int i = 0; i < kNumFluxes; ++i) {
      fluxes_[i].geometry = typename Flux::Geometry(-.5, .5);
    }
  }

  void SetFluxIntegrationRule() {
    for (int i = 0; i < kNumFluxes; ++i) {
      fluxes_[i].ir =
          std::make_unique<typename Flux::IntegrationRule>(fluxes_[i].geometry);
    }
  }

  void SetFluxIntegrationPointValues() {
    Real bbox[2][Dimension];
    volume_.geometry.BoundingBox(bbox);

    Real p[Dimension];
    IntegrationPoint<Real, kDimensionMinusOne> *ip;
    int bound[2] = {Dimension, 2};
    StaticIndexIterator<int, 2> it(bound);
    for (it.Reset(); !it.Exhausted(); it.Increment()) {
      int i = it.Count();
      int d = it.Index()[0];
      int s = it.Index()[1];
      for (int j = 0; j < kNumDoFs; ++j) {
        for (int k = 0; k < Flux::kNumIntegrationPoints; ++k) {
          ip = fluxes_[i].ir->Data();
          for (int d1 = 0, d2 = 0; d1 < Dimension; ++d1) {
            if (d1 != d) {
              p[d1] = ip[k].data[d2++];
            }
          }
          p[d] = bbox[s][d];
          fluxes_[i].v_xi(0, j, k) = BasisFunction::Evaluate(j, p);
          p[d] = bbox[1 - s][d];
          fluxes_[i].v_xi(1, j, k) = BasisFunction::Evaluate(j, p);
        }
      }
    }
  }

  void SetFluxGradientMatrix() {
    Real x;
    for (int i = 0; i < kNumFluxes; ++i) {
      IntegrationPoint<Real, kDimensionMinusOne> *ip = fluxes_[i].ir->Data();
      for (int j = 0; j < kNumDoFs; ++j) {
        for (int k = 0; k < kNumDoFs; ++k) {
          for (int l = 0; l < Flux::kNumIntegrationPoints; ++l) {
            x = ip[l].data[kDimensionMinusOne];
            x *= fluxes_[i].v_xi(0, j, l);
            x *= fluxes_[i].v_xi(0, k, l);
            fluxes_[i].gradient(0, j, k) = x;

            x = ip[l].data[kDimensionMinusOne];
            x *= fluxes_[i].v_xi(1, j, l);
            x *= fluxes_[i].v_xi(0, k, l);
            fluxes_[i].gradient(1, j, k) = x;
          }
        }
      }
    }
  }
};

template <typename Real, int Dimension, int Degree, int BasisType,
          int QuadratureType, char PolynomialType, char StorageOrder>
class SemiLagrangianDiscontinuousFiniteElement {
 public:
  using BaseElement =
      DiscontinuousFiniteElement<Real, Dimension, Degree, BasisType,
                                 QuadratureType, PolynomialType, StorageOrder>;
  using BasisFunction =
      Basis<Real, Dimension, Degree, BasisType, PolynomialType, StorageOrder>;
  static constexpr int kDimensionMinusOne = Dimension - 1;
  static constexpr int kDegreePlusOne = Degree + 1;
  static constexpr int kNumLimits = 2;
  static constexpr int kNumFluxes = 2 * Dimension;
  static constexpr int kNumDoFs = BasisFunction::NumDoFs();
  static constexpr int kMaxNumPiecesPerVolume = Pow(2, Dimension);
  static constexpr int kMaxNumPiecesPerFlux = Pow(2, Dimension - 1);

  struct VolumePiece {
    using Geometry = Orthotope<Real, Dimension>;
    using IntegrationRule =
        QuadratureRule<Real, Dimension, kDegreePlusOne, QuadratureType>;
    static constexpr int kNumIntegrationPoints = IntegrationRule::Size();

    // center point
    Real center[Dimension];

    // piece size
    Real size[Dimension];

    // volume integration rule within eulerian piece
    std::unique_ptr<IntegrationRule> ir_e;

    // volume integration rule within upstream piece
    std::unique_ptr<IntegrationRule> ir_u;

    // basis values at volume integration points within eulerian piece
    StaticArray<Real, kNumDoFs, kNumIntegrationPoints> v_xi_e;

    // basis values at volume integration points within upstream piece
    StaticArray<Real, kNumDoFs, kNumIntegrationPoints> v_xi_u;

    // basis gradients at volume integration points within eulerian piece
    StaticArray<Real, Dimension, kNumDoFs, kNumIntegrationPoints> dv_xi_e;

    // mass matrix: \int(v(xe)*u(xu))
    StaticArray<Real, kNumDoFs, kNumDoFs> mass;

    // boundary mass matrix: \int(v(xe)*u(xb))
    StaticArray<Real, kNumDoFs> mass_b;

    // volume gradient matrix: \int(dv(xe)*u(xu))
    StaticArray<Real, Dimension, kNumDoFs, kNumDoFs> gradient;

    // boundary volume gradient matrix: \int(v(xe)*u(xb))
    StaticArray<Real, Dimension, kNumDoFs> gradient_b;
  };

  struct FluxPiece {
    using Geometry = Orthotope<Real, kDimensionMinusOne>;
    using IntegrationRule = QuadratureRule<Real, kDimensionMinusOne,
                                           kDegreePlusOne, QuadratureType>;
    static constexpr int kNumIntegrationPoints = IntegrationRule::Size();

    // center point
    Real center[Dimension];

    // piece size
    Real size[Dimension];

    // flux integration rule within eulerian element
    std::unique_ptr<IntegrationRule> ir_e;

    // flux integration rule within upstream element
    std::unique_ptr<IntegrationRule> ir_u;

    // basis values at interior(0)/outer(1) limit of flux integration points
    // within eulerian element
    StaticArray<Real, kNumLimits, kNumDoFs, kNumIntegrationPoints> v_xi_e;

    // basis values at interior(0)/outer(1) limit of flux integration points
    // within upstream element
    StaticArray<Real, kNumLimits, kNumDoFs, kNumIntegrationPoints> v_xi_u;

    // flux gradient matrix: \int(v(xe)*\hat{u}(xu))
    StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> gradient;

    // boundary flux gradient matrix: \int(v(xe)*u(xb))
    StaticArray<Real, kNumDoFs> gradient_b;
  };

  explicit SemiLagrangianDiscontinuousFiniteElement(
      const BaseElement &base_element)
      : base_element_(&base_element) {}

  Real *PointOfIntersection() noexcept { return poi_; }

  const Real *PointOfIntersection() const noexcept { return poi_; }

  int NumVolumePieces() const noexcept { return num_volume_pieces_; }

  int NumFluxPieces(int i) const noexcept { return num_flux_pieces_; }

  StaticArray<Real, kNumDoFs, kNumDoFs> &VolumePieceMassMatrix(int i) noexcept {
    return volume_pieces_[i].mass;
  }

  const StaticArray<Real, kNumDoFs, kNumDoFs> &VolumePieceMassMatrix(
      int i) const noexcept {
    return volume_pieces_[i].mass;
  }

  StaticArray<Real, kNumDoFs> &VolumePieceBoundaryMassMatrix(int i) noexcept {
    return volume_pieces_[i].mass_b;
  }

  const StaticArray<Real, kNumDoFs> &VolumePieceBoundaryMassMatrix(
      int i) const noexcept {
    return volume_pieces_[i].mass_b;
  }

  StaticArray<Real, Dimension, kNumDoFs, kNumDoFs> VolumePieceGradientMatrix(
      int i) noexcept {
    return volume_pieces_[i].gradient;
  }

  const StaticArray<Real, Dimension, kNumDoFs, kNumDoFs>
  VolumePieceGradientMatrix(int i) const noexcept {
    return volume_pieces_[i].gradient;
  }

  StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> &FluxPieceGradientMatrix(
      int i, int j) noexcept {
    return flux_pieces_[i][j].gradient;
  }

  const StaticArray<Real, kNumLimits, kNumDoFs, kNumDoFs> &
  FluxPieceGradientMatrix(int i, int j) const noexcept {
    return flux_pieces_[i][j].gradient;
  }

  StaticArray<Real, kNumDoFs> &FluxPieceBoundaryGradientMatrix(int i,
                                                               int j) noexcept {
    return flux_pieces_[i][j].gradient_b;
  }

  const StaticArray<Real, kNumDoFs> &FluxPieceBoundaryGradientMatrix(
      int i, int j) const noexcept {
    return flux_pieces_[i][j].gradient_b;
  }

  void Clip(const Real *distance, const Real *step) {
    SetPointOfIntersection(distance, step);

    SetVolumePieceGeometry();
    SetVolumePieceIntegrationRule();
    SetVolumePieceIntegrationPointValues();
    SetVolumePieceIntegrationPointGradientValues(
        std::make_integer_sequence<int, Dimension>{});
    SetVolumePieceMassMatrix();
    SetVolumePieceGradientMatrix();
    SetVolumePieceBoundaryMassMatrix();
    SetVolumePieceBoundaryGradientMatrix();

    SetFluxPieceGeometry();
    SetFluxPieceIntegrationRule();
    SetFluxPieceIntegrationPointValues();
    SetFluxPieceGradientMatrix();
    SetFluxPieceBoundaryGradientMatrix();
  }

  void Print(std::ostream &os = std::cout) {
    os << "[point of intersection]\n";
    os << "poi = [";
    for (int d = 0; d < Dimension; ++d) {
      os << poi_[d] << ((d == kDimensionMinusOne) ? ']' : ',');
    }
    os << '\n';

    os << "[volume_pieces]\n";
    os << "num_volume_pieces = " << num_volume_pieces_ << '\n';
    for (int i = 0; i < num_volume_pieces_; ++i) {
      os << "[piece " << std::to_string(i) << "]\n";
      os << "center = [";
      for (int d = 0; d < Dimension; ++d) {
        os << volume_pieces_[i].center[d]
           << ((d == kDimensionMinusOne) ? ']' : ',');
      }
      os << '\n';
      os << "size = [";
      for (int d = 0; d < Dimension; ++d) {
        os << volume_pieces_[i].size[d]
           << ((d == kDimensionMinusOne) ? ']' : ',');
      }
      os << "\n";
      os << "ir_e =\n";
      for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
        os << '[';
        for (int d = 0; d < Dimension + 1; ++d) {
          os << volume_pieces_[i].ir_e->Data()[k].data[d]
             << ((d == Dimension) ? ']' : ',');
        }
        os << '\n';
      }
      os << "ir_u =\n";
      for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
        os << '[';
        for (int d = 0; d < Dimension + 1; ++d) {
          os << volume_pieces_[i].ir_u->Data()[k].data[d]
             << ((d == Dimension) ? ']' : ',');
        }
        os << '\n';
      }
      os << "v_xi_e =\n" << volume_pieces_[i].v_xi_e << '\n';
      os << "v_xi_u =\n" << volume_pieces_[i].v_xi_u << '\n';
      os << "mass =\n" << volume_pieces_[i].mass << '\n';
      os << "mass_b =\n" << volume_pieces_[i].mass_b << '\n';
      os << "gradient =\n" << volume_pieces_[i].gradient << '\n';
      os << "gradient_b =\n" << volume_pieces_[i].gradient_b << '\n';
    }

    os << "[flux_pieces]\n";
    os << "num_flux_pieces = [";
    for (int i = 0; i < kNumFluxes; ++i) {
      os << num_flux_pieces_[i] << ((i == kNumFluxes - 1) ? ']' : ',');
    }
    os << '\n';
    for (int i = 0; i < kNumFluxes; ++i) {
      os << "[flux " << std::to_string(i) << "]\n";
      for (int j = 0; j < num_flux_pieces_[i]; ++j) {
        os << "[piece " << std::to_string(j) << "]\n";
        os << "center = [";
        for (int d = 0; d < Dimension; ++d) {
          os << flux_pieces_[i][j].center[d]
             << ((d == kDimensionMinusOne) ? ']' : ',');
        }
        os << '\n';
        os << "size = [";
        for (int d = 0; d < Dimension; ++d) {
          os << flux_pieces_[i][j].size[d]
             << ((d == kDimensionMinusOne) ? ']' : ',');
        }
        os << '\n';
        if (Dimension > 1) {
          os << "ir_e = \n";
          for (int k = 0; k < FluxPiece::kNumIntegrationPoints; ++k) {
            os << "[";
            for (int d = 0; d < Dimension + 1; ++d) {
              os << flux_pieces_[i][j].ir_e->Data()[k].data[d]
                 << ((d == Dimension) ? ']' : ',');
            }
            os << "]\n";
          }
          os << "ir_u = \n";
          for (int k = 0; k < FluxPiece::kNumIntegrationPoints; ++k) {
            os << "[";
            for (int d = 0; d < Dimension + 1; ++d) {
              os << flux_pieces_[i][j].ir_u->Data()[k].data[d]
                 << ((d == Dimension) ? ']' : ',');
            }
            os << "]\n";
          }
        }
        os << "v_xi_e =\n" << flux_pieces_[i][j].v_xi_e << '\n';
        os << "v_xi_u =\n" << flux_pieces_[i][j].v_xi_u << '\n';
        os << "gradient =\n" << flux_pieces_[i][j].gradient << '\n';
        os << "gradient_b =\n" << flux_pieces_[i][j].gradient_b << '\n';
      }
    }
  }

 private:
  // eulerian finite element
  const BaseElement *base_element_;

  // point of intersection
  Real poi_[Dimension];

  // real number of pieces per volume
  int num_volume_pieces_;

  // real number of pieces per flux
  int num_flux_pieces_[kNumFluxes];

  // volume pieces
  VolumePiece volume_pieces_[kMaxNumPiecesPerVolume];

  // flux pieces
  FluxPiece flux_pieces_[kNumFluxes][kMaxNumPiecesPerFlux];

  void SetPointOfIntersection(const Real *distance, const Real *step) {
    for (int d = 0; d < Dimension; ++d) {
      Real r = distance[d] / step[d];
      poi_[d] = r - floor(r) - .5;
    }
  }

  void SetVolumePieceGeometry() {
    Real bbox[2][Dimension];
    base_element_->GetVolume().geometry.BoundingBox(bbox);
    num_volume_pieces_ = 0;
    StaticIndexIterator<int, Dimension> it(2);
    for (it.Reset(); !it.Exhausted(); it.Increment()) {
      bool nonempty = true;
      Real size[Dimension];
      for (int d = 0; d < Dimension; ++d) {
        size[d] = std::abs(poi_[d] - bbox[it.Index()[d]][d]);
        if (FuzzyZero(size[d])) {
          nonempty = false;
          break;
        }
      }
      if (nonempty) {
        for (int d = 0; d < Dimension; ++d) {
          volume_pieces_[num_volume_pieces_].center[d] =
              (poi_[d] + bbox[it.Index()[d]][d]) / 2.;
          volume_pieces_[num_volume_pieces_].size[d] = size[d];
        }
        ++num_volume_pieces_;
      }
    }
  }

  void SetVolumePieceIntegrationRule() {
    for (int i = 0; i < num_volume_pieces_; ++i) {
      Real min_e[Dimension], max_e[Dimension];
      Real min_u[Dimension], max_u[Dimension];
      for (int d = 0; d < Dimension; ++d) {
        min_e[d] = volume_pieces_[i].center[d] - volume_pieces_[i].size[d] / 2.;
        max_e[d] = volume_pieces_[i].center[d] + volume_pieces_[i].size[d] / 2.;
        min_u[d] = -max_e[d];
        max_u[d] = -min_e[d];
      }
      volume_pieces_[i].ir_e.reset(
          new typename VolumePiece::IntegrationRule(min_e, max_e));
      volume_pieces_[i].ir_u.reset(
          new typename VolumePiece::IntegrationRule(min_u, max_u));
    }
  }

  void SetVolumePieceIntegrationPointValues() {
    for (int i = 0; i < num_volume_pieces_; ++i) {
      for (int j = 0; j < kNumDoFs; ++j) {
        IntegrationPoint<Real, Dimension> *p;
        p = volume_pieces_[i].ir_e->Data();
        for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
          volume_pieces_[i].v_xi_e(j, k) =
              BasisFunction::Evaluate(j, p[k].data);
        }
        p = volume_pieces_[i].ir_u->Data();
        for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
          volume_pieces_[i].v_xi_u(j, k) =
              BasisFunction::Evaluate(j, p[k].data);
        }
      }
    }
  }

  template <int... Axis>
  void SetVolumePieceIntegrationPointGradientValues(
      std::integer_sequence<int, Axis...>) {
    for (int i = 0; i < num_volume_pieces_; ++i) {
      for (int j = 0; j < kNumDoFs; ++j) {
        IntegrationPoint<Real, Dimension> *p = volume_pieces_[i].ir_e->Data();
        for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
          ((volume_pieces_[i].dv_xi_e(Axis, j, k) =
                BasisFunction::template Gradient<Axis>(j, p[k].data)),
           ...);
        }
      }
    }
  }

  void SetVolumePieceMassMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip;
    for (int i = 0; i < num_volume_pieces_; ++i) {
      ip = volume_pieces_[i].ir_e->Data();
      for (int j = 0; j < kNumDoFs; ++j) {
        for (int k = 0; k < kNumDoFs; ++k) {
          volume_pieces_[i].mass(j, k) = 0.;
          for (int l = 0; l < VolumePiece::kNumIntegrationPoints; ++l) {
            x = ip[l].data[Dimension];
            x *= volume_pieces_[i].v_xi_e(j, l);
            x *= volume_pieces_[i].v_xi_u(k, l);
            volume_pieces_[i].mass(j, k) += x;
          }
        }
      }
    }
  }

  void SetVolumePieceBoundaryMassMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip;
    for (int i = 0; i < num_volume_pieces_; ++i) {
      ip = volume_pieces_[i].ir_e->Data();
      for (int j = 0; j < kNumDoFs; ++j) {
        volume_pieces_[i].mass_b(j) = 0.;
        for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
          x = ip[k].data[Dimension];
          x *= volume_pieces_[i].v_xi_e(j, k);
          volume_pieces_[i].mass_b(j) += x;
        }
      }
    }
  }

  void SetVolumePieceGradientMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip;
    for (int i = 0; i < num_volume_pieces_; ++i) {
      ip = volume_pieces_[i].ir_e->Data();
      for (int d = 0; d < Dimension; ++d) {
        for (int j = 0; j < kNumDoFs; ++j) {
          for (int k = 0; k < kNumDoFs; ++k) {
            volume_pieces_[i].gradient(d, j, k) = 0.;
            for (int l = 0; l < VolumePiece::kNumIntegrationPoints; ++l) {
              x = ip[l].data[Dimension];
              x *= volume_pieces_[i].dv_xi_e(d, j, l);
              x *= volume_pieces_[i].v_xi_u(k, l);
              volume_pieces_[i].gradient(d, j, k) += x;
            }
          }
        }
      }
    }
  }

  void SetVolumePieceBoundaryGradientMatrix() {
    Real x;
    IntegrationPoint<Real, Dimension> *ip;
    for (int i = 0; i < num_volume_pieces_; ++i) {
      ip = volume_pieces_[i].ir_e->Data();
      for (int d = 0; d < Dimension; ++d) {
        for (int j = 0; j < kNumDoFs; ++j) {
          volume_pieces_[i].gradient_b(d, j) = 0.;
          for (int k = 0; k < VolumePiece::kNumIntegrationPoints; ++k) {
            x = ip[k].data[Dimension];
            x *= volume_pieces_[i].dv_xi_e(d, j, k);
            volume_pieces_[i].gradient_b(d, j) += x;
          }
        }
      }
    }
  }

  void SetFluxPieceGeometry() {
    Real bbox[2][Dimension];
    base_element_->GetVolume().geometry.BoundingBox(bbox);

    int n1[2] = {Dimension, 2};
    StaticIndexIterator<int, 2> it_flx(n1);
    for (it_flx.Reset(); !it_flx.Exhausted(); it_flx.Increment()) {
      int d = it_flx.Index()[0];
      int s = it_flx.Index()[1];
      int i = it_flx.Count();

      int n2[Dimension];
      std::fill(n2, n2 + Dimension, 2);
      n2[d] = 1;
      StaticIndexIterator<int, Dimension> it_pie(n2);
      num_flux_pieces_[i] = 0;
      for (it_pie.Reset(); !it_pie.Exhausted(); it_pie.Increment()) {
        bool nonempty = true;
        Real size[Dimension];
        for (int dd = 0; dd < Dimension; ++dd) {
          if (dd != d) {
            size[dd] = std::abs(poi_[dd] - bbox[it_pie.Index()[dd]][dd]);
            if (FuzzyZero(size[dd])) {
              nonempty = false;
              break;
            }
          } else {
            size[dd] = 0.;
          }
        }
        if (nonempty) {
          for (int dd = 0; dd < Dimension; ++dd) {
            if (dd != d) {
              flux_pieces_[i][num_flux_pieces_[i]].center[dd] =
                  (poi_[dd] + bbox[it_pie.Index()[dd]][dd]) / 2.;
            } else {
              flux_pieces_[i][num_flux_pieces_[i]].center[dd] = bbox[s][dd];
            }
            flux_pieces_[i][num_flux_pieces_[i]].size[dd] = size[dd];
          }
          ++num_flux_pieces_[i];
        }
      }
    }
  }

  void SetFluxPieceIntegrationRule() {
    int n[2] = {Dimension, 2};
    StaticIndexIterator<int, 2> it_flx(n);
    for (it_flx.Reset(); !it_flx.Exhausted(); it_flx.Increment()) {
      int d = it_flx.Index()[0];
      int i = it_flx.Count();
      for (int j = 0; j < num_flux_pieces_[i]; ++j) {
        if constexpr (Dimension > 1) {
          Real min_e[Dimension - 1], max_e[Dimension - 1];
          Real min_u[Dimension - 1], max_u[Dimension - 1];
          for (int d1 = 0, d2 = 0; d1 < Dimension; ++d1) {
            if (d1 != d) {
              min_e[d2] = flux_pieces_[i][j].center[d1] -
                          flux_pieces_[i][j].size[d1] / 2.;
              max_e[d2] = flux_pieces_[i][j].center[d1] +
                          flux_pieces_[i][j].size[d1] / 2.;
              min_u[d2] = -max_e[d1];
              max_u[d2] = -min_e[d1];
              ++d2;
            }
          }
          flux_pieces_[i][j].ir_e.reset(
              new typename FluxPiece::IntegrationRule(min_e, max_e));
          flux_pieces_[i][j].ir_u.reset(
              new typename FluxPiece::IntegrationRule(min_u, max_u));
        } else if (Dimension == 0) {
          flux_pieces_[i][j].ir_e.reset(nullptr);
          flux_pieces_[i][j].ir_u.reset(nullptr);
        }
      }
    }
  }

  void SetFluxPieceIntegrationPointValues() {
    Real bbox[2][Dimension];
    base_element_->GetVolume().geometry.BoundingBox(bbox);

    int n[2] = {Dimension, 2};
    StaticIndexIterator<int, 2> it_flx(n);
    for (it_flx.Reset(); !it_flx.Exhausted(); it_flx.Increment()) {
      int d = it_flx.Index()[0];
      int s = it_flx.Index()[1];
      int i = it_flx.Count();
      for (int j = 0; j < num_flux_pieces_[i]; ++j) {
        for (int k = 0; k < kNumDoFs; ++k) {
          for (int l = 0; l < FluxPiece::kNumIntegrationPoints; ++l) {
            Real p[Dimension];
            if constexpr (Dimension > 1) {
              IntegrationPoint<Real, Dimension - 1> *ip;
              ip = flux_pieces_[i][j].ir_e->Data();
              for (int d1 = 0, d2 = 0; d1 < Dimension; ++d1) {
                if (d1 != d) {
                  p[d1] = ip[l].data[d2++];
                }
              }
            }
            p[d] = bbox[s][d];
            flux_pieces_[i][j].v_xi_e(0, k, l) = BasisFunction::Evaluate(k, p);
            p[d] = bbox[1 - s][d];
            flux_pieces_[i][j].v_xi_e(1, k, l) = BasisFunction::Evaluate(k, p);
          }
        }

        for (int k = 0; k < kNumDoFs; ++k) {
          for (int l = 0; l < FluxPiece::kNumIntegrationPoints; ++l) {
            Real p[Dimension];
            if constexpr (Dimension > 1) {
              IntegrationPoint<Real, Dimension - 1> *ip;
              ip = flux_pieces_[i][j].ir_u->Data();
              for (int d1 = 0, d2 = 0; d1 < Dimension; ++d1) {
                if (d1 != d) {
                  p[d1] = ip[l].data[d2++];
                }
              }
            }
            p[d] = -poi_[d];
            flux_pieces_[i][j].v_xi_u(0, k, l) = BasisFunction::Evaluate(k, p);
            if (!FuzzyEQ(p[d], bbox[0][d]) && !FuzzyEQ(p[d], bbox[1][d])) {
              flux_pieces_[i][j].v_xi_u(1, k, l) =
                  BasisFunction::Evaluate(k, p);
            } else if (FuzzyEQ(p[d], bbox[0][d])) {
              p[d] = bbox[1][d];
              flux_pieces_[i][j].v_xi_u(1, k, l) =
                  BasisFunction::Evaluate(k, p);
            } else if (FuzzyEQ(p[d], bbox[1][d])) {
              p[d] = bbox[0][d];
              flux_pieces_[i][j].v_xi_u(1, k, l) =
                  BasisFunction::Evaluate(k, p);
            }
          }
        }
      }
    }
  }

  void SetFluxPieceGradientMatrix() {
    Real x;
    IntegrationPoint<Real, kDimensionMinusOne> *ip;
    for (int i = 0; i < kNumFluxes; ++i) {
      for (int ii = 0; ii < num_flux_pieces_[i]; ++ii) {
        if constexpr (Dimension > 1) {
          ip = flux_pieces_[i][ii].ir_e->Data();
        }
        for (int j = 0; j < kNumDoFs; ++j) {
          for (int k = 0; k < kNumDoFs; ++k) {
            flux_pieces_[i][ii].gradient(0, j, k) = 0.;
            flux_pieces_[i][ii].gradient(1, j, k) = 0.;
            for (int l = 0; l < FluxPiece::kNumIntegrationPoints; ++l) {
              x = 1.;
              if constexpr (Dimension > 1) {
                x *= ip[l].data[kDimensionMinusOne];
              }
              x *= flux_pieces_[i][ii].v_xi_e(0, j, l);
              x *= flux_pieces_[i][ii].v_xi_u(0, k, l);
              flux_pieces_[i][ii].gradient(0, j, k) += x;

              x = 1.;
              if constexpr (Dimension > 1) {
                x *= ip[l].data[kDimensionMinusOne];
              }
              x *= flux_pieces_[i][ii].v_xi_e(0, j, l);
              x *= flux_pieces_[i][ii].v_xi_u(1, k, l);
              flux_pieces_[i][ii].gradient(1, j, k) += x;
            }
          }
        }
      }
    }
  }

  void SetFluxPieceBoundaryGradientMatrix() {
    Real x;
    IntegrationPoint<Real, kDimensionMinusOne> *ip;
    for (int i = 0; i < kNumFluxes; ++i) {
      for (int ii = 0; ii < num_flux_pieces_[i]; ++ii) {
        if constexpr (Dimension > 1) {
          ip = flux_pieces_[i][ii].ir_e->Data();
        }
        for (int j = 0; j < kNumDoFs; ++j) {
          flux_pieces_[i][ii].gradient_b(j) = 0.;
          for (int k = 0; k < FluxPiece::kNumIntegrationPoints; ++k) {
            x = 1.;
            if constexpr (Dimension > 1) {
              x *= ip[k].data[kDimensionMinusOne];
            }
            x *= flux_pieces_[i][ii].v_xi_e(0, j, k);
            flux_pieces_[i][ii].gradient_b(j) += x;
          }
        }
      }
    }
  }
};

#define MDE_MAKE_FINITE_ELEMENT_ALIAS(TYPE, ALIAS, BASIS, QUADRATURE) \
  template <typename Real, int Dimension, int Degree,                 \
            char PolynomialType = 'Q', char StorageOrder = 'C'>       \
  using ALIAS = TYPE<Real, Dimension, Degree, BASIS, QUADRATURE,      \
                     PolynomialType, StorageOrder>;

MDE_MAKE_FINITE_ELEMENT_ALIAS(DiscontinuousFiniteElement, ModeLegendreElement,
                              kModeLegendre, kGaussLegendre)
MDE_MAKE_FINITE_ELEMENT_ALIAS(DiscontinuousFiniteElement,
                              NodeGaussLegendreElement, kNodeGaussLegendre,
                              kGaussLegendre)
MDE_MAKE_FINITE_ELEMENT_ALIAS(DiscontinuousFiniteElement,
                              NodeGaussLobattoElement, kNodeGaussLobatto,
                              kGaussLobatto)
MDE_MAKE_FINITE_ELEMENT_ALIAS(SemiLagrangianDiscontinuousFiniteElement,
                              SemiLagrangianModeLegendreElement, kModeLegendre,
                              kGaussLegendre)
MDE_MAKE_FINITE_ELEMENT_ALIAS(SemiLagrangianDiscontinuousFiniteElement,
                              SemiLagrangianNodeGaussLegendreElement,
                              kNodeGaussLegendre, kGaussLegendre)
MDE_MAKE_FINITE_ELEMENT_ALIAS(SemiLagrangianDiscontinuousFiniteElement,
                              SemiLagrangianNodeGaussLobattoElement,
                              kNodeGaussLobatto, kGaussLobatto)

}  // namespace mde

#endif  // FEM_FINITE_ELEMENT_H_
