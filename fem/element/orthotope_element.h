// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/element/orthotope_element.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_ELEMENT_ORTHOTOPE_ELEMENT_H_
#define MDECPP_FEM_ELEMENT_ORTHOTOPE_ELEMENT_H_

#include <cmath>
#include <limits>
#include <vector>

#include "fem/element/element.h"
#include "fem/element/tensor_product_basis.h"
#include "fem/linear/approximator.h"
#include "functional/basis.h"
#include "geometry/orthotope.h"
#include "integrate/orthotope_rule.h"

namespace mdecpp {

template <FloatingPoint T>
class ScaledHermiteBasis : public Basis<ScaledHermiteBasis<T>> {
 public:
  using Self = ScaledHermiteBasis<T>;
  using Base = Basis<Self>;
  friend class Basis<Self>;

  explicit ScaledHermiteBasis(int max_degree, T temperature = T(1),
                              bool is_normalized = true)
      : Base(1, ValidateMaxDegree(max_degree) + 1),
        basis_(ValidateMaxDegree(max_degree), is_normalized),
        temperature_(ValidateTemperature(temperature)),
        input_scale_(T(1) / std::sqrt(ValidateTemperature(temperature))) {}

  int GetMaxDegree() const { return basis_.GetMaxDegree(); }
  T GetTemperature() const { return temperature_; }
  const HermiteBasis<T>& GetUnscaledBasis() const { return basis_; }

 protected:
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    DMatrix<T> scaled = ScaleInput(X);
    basis_.Eval(scaled, Y);
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    MDECPP_VERIFY(dim == 0, "Scaled Hermite basis is one-dimensional");
    DMatrix<T> scaled = ScaleInput(X);
    basis_.Diff(scaled, dY, 0);
    T* data = dY.HostReadWrite();
    for (int i = 0; i < dY.GetSize(); ++i) data[i] *= input_scale_;
  }

 private:
  HermiteBasis<T> basis_;
  T temperature_;
  T input_scale_;

  static int ValidateMaxDegree(int max_degree) {
    MDECPP_VERIFY(max_degree >= 0,
                  "Maximum Hermite degree must be nonnegative");
    return max_degree;
  }

  static T ValidateTemperature(T temperature) {
    MDECPP_VERIFY(temperature > T(0), "Temperature must be positive");
    return temperature;
  }

  template <DenseTensorLike Input>
  DMatrix<T> ScaleInput(const Input& X) const {
    MDECPP_VERIFY(X.GetExtent(0) == 1,
                  "Scaled Hermite basis expects one-dimensional input");
    const int n_points = X.GetExtent(1);
    DMatrix<T> scaled(1, n_points);
    const T* x = X.HostRead();
    const auto& x_map = X.GetMap();
    T* out = scaled.HostWrite();
    const auto& out_map = scaled.GetMap();
    for (int p = 0; p < n_points; ++p) {
      out[out_map(0, p)] = input_scale_ * x[x_map(0, p)];
    }
    return scaled;
  }
};

template <FloatingPoint T>
class GaussLagrangeBasis : public Basis<GaussLagrangeBasis<T>> {
 public:
  using Self = GaussLagrangeBasis<T>;
  using Base = Basis<Self>;
  friend class Basis<Self>;

  explicit GaussLagrangeBasis(int max_degree)
      : Base(1, ValidateMaxDegree(max_degree) + 1),
        max_degree_(ValidateMaxDegree(max_degree)),
        nodes_(max_degree_ + 1),
        weights_(max_degree_ + 1) {
    BuildNodes();
    BuildBarycentricWeights();
  }

  int GetMaxDegree() const { return max_degree_; }
  const DVector<T>& GetNodes() const { return nodes_; }
  const DVector<T>& GetBarycentricWeights() const { return weights_; }

 protected:
  template <DenseTensorLike Input, DenseTensorLike Output>
  void EvalImpl(const Input& X, Output& Y) const {
    ValidateEvaluationShape(X, Y);
    const int n_points = X.GetExtent(1);
    const T* x = X.HostRead();
    const auto& x_map = X.GetMap();
    T* out = Y.HostWrite();
    const auto& out_map = Y.GetMap();
    const T* node = nodes_.HostRead();
    const T* weight = weights_.HostRead();

    for (int p = 0; p < n_points; ++p) {
      const T xp = x[x_map(0, p)];
      const int match = FindMatchingNode(xp);
      if (match >= 0) {
        for (int i = 0; i < this->GetNCodims(); ++i) {
          out[out_map(i, p)] = i == match ? T(1) : T(0);
        }
        continue;
      }

      T denominator = T(0);
      for (int i = 0; i < this->GetNCodims(); ++i) {
        denominator += weight[i] / (xp - node[i]);
      }
      for (int i = 0; i < this->GetNCodims(); ++i) {
        out[out_map(i, p)] = (weight[i] / (xp - node[i])) / denominator;
      }
    }
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void DiffImpl(const Input& X, Output& dY, int dim) const {
    ValidateEvaluationShape(X, dY);
    if (dim != 0) {
      dY.SetZeros();
      return;
    }

    const int n_points = X.GetExtent(1);
    const T* x = X.HostRead();
    const auto& x_map = X.GetMap();
    T* out = dY.HostWrite();
    const auto& out_map = dY.GetMap();
    const T* node = nodes_.HostRead();
    const T* weight = weights_.HostRead();

    for (int p = 0; p < n_points; ++p) {
      const T xp = x[x_map(0, p)];
      const int match = FindMatchingNode(xp);
      if (match >= 0) {
        T diagonal = T(0);
        for (int i = 0; i < this->GetNCodims(); ++i) {
          if (i == match) continue;
          const T value =
              weight[i] / (weight[match] * (node[match] - node[i]));
          out[out_map(i, p)] = value;
          diagonal -= value;
        }
        out[out_map(match, p)] = diagonal;
        continue;
      }

      T denominator = T(0);
      T second_sum = T(0);
      for (int i = 0; i < this->GetNCodims(); ++i) {
        const T inv = T(1) / (xp - node[i]);
        const T term = weight[i] * inv;
        denominator += term;
        second_sum += term * inv;
      }
      for (int i = 0; i < this->GetNCodims(); ++i) {
        const T inv = T(1) / (xp - node[i]);
        const T value = (weight[i] * inv) / denominator;
        out[out_map(i, p)] = value * (second_sum / denominator - inv);
      }
    }
  }

 private:
  int max_degree_;
  DVector<T> nodes_;
  DVector<T> weights_;

  static int ValidateMaxDegree(int max_degree) {
    MDECPP_VERIFY(max_degree >= 0,
                  "Maximum Lagrange degree must be nonnegative");
    return max_degree;
  }

  void BuildNodes() {
    GaussLegendreRule<T> rule(1);
    Quadrature1D<T> quadrature =
        rule.Generate1D(max_degree_ + 1, T(-0.5), T(0.5));
    nodes_.SetShape(quadrature.nodes.GetShape());
    nodes_ = quadrature.nodes;
  }

  void BuildBarycentricWeights() {
    const T* node = nodes_.HostRead();
    T* weight = weights_.HostWrite();
    for (int i = 0; i < weights_.GetSize(); ++i) {
      T product = T(1);
      for (int j = 0; j < weights_.GetSize(); ++j) {
        if (i == j) continue;
        product *= node[i] - node[j];
      }
      weight[i] = T(1) / product;
    }
  }

  int FindMatchingNode(T x) const {
    const T* node = nodes_.HostRead();
    const T tol = T(128) * std::numeric_limits<T>::epsilon() *
                  std::max(T(1), std::abs(x));
    for (int i = 0; i < nodes_.GetSize(); ++i) {
      if (std::abs(x - node[i]) <= tol) return i;
    }
    return -1;
  }

  template <DenseTensorLike Input, DenseTensorLike Output>
  void ValidateEvaluationShape(const Input& X, const Output& Y) const {
    MDECPP_VERIFY(X.GetExtent(0) == 1,
                  "Gauss-Lagrange basis expects one-dimensional input");
    MDECPP_VERIFY(Y.GetExtent(0) == this->GetNCodims(),
                  "Gauss-Lagrange basis output dimension mismatch");
    MDECPP_VERIFY(Y.GetExtent(1) == X.GetExtent(1),
                  "Gauss-Lagrange basis batch dimension mismatch");
  }
};

template <FloatingPoint T>
using ModalOrthotopeBasis = TensorProductBasis<T, LegendreBasis<T>>;

template <FloatingPoint T>
using NodalOrthotopeBasis = TensorProductBasis<T, GaussLagrangeBasis<T>>;

template <FloatingPoint T>
using HermiteOrthotopeBasis = TensorProductBasis<T, ScaledHermiteBasis<T>>;

template <FloatingPoint T>
using ModalOrthotopeApproximator =
    ModalApproximator<T, ModalOrthotopeBasis<T>>;

template <FloatingPoint T>
using NodalOrthotopeApproximator =
    NodalApproximator<T, NodalOrthotopeBasis<T>>;

template <FloatingPoint T>
using HermiteOrthotopeApproximator =
    ModalApproximator<T, HermiteOrthotopeBasis<T>>;

template <FloatingPoint T>
using ModalL2OrthotopeElement =
    L2Element<Orthotope<T>, ModalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using NodalL2OrthotopeElement =
    L2Element<Orthotope<T>, NodalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using HermiteL2OrthotopeElement =
    L2Element<Orthotope<T>, HermiteOrthotopeApproximator<T>>;

template <FloatingPoint T>
using ModalH1OrthotopeElement =
    H1Element<Orthotope<T>, ModalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using NodalH1OrthotopeElement =
    H1Element<Orthotope<T>, NodalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using ModalBH1OrthotopeElement =
    BH1Element<Orthotope<T>, ModalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using NodalBH1OrthotopeElement =
    BH1Element<Orthotope<T>, NodalOrthotopeApproximator<T>>;

template <FloatingPoint T, typename ApproximatorT>
class BH1SLOrthotopeElement
    : public BH1Element<Orthotope<T>, ApproximatorT> {
 public:
  using Base = BH1Element<Orthotope<T>, ApproximatorT>;
  using ValueType = T;

  struct VolumePieces {
    DMatrix<T> centers;
    DMatrix<T> widths;
    DMatrix<T> low;
    DMatrix<T> high;
    DMatrix<int> index_shifts;
    std::vector<ElementIntegrationData<T>> eulerian;
    std::vector<ElementIntegrationData<T>> upstream;

    int GetNPieces() const {
      return centers.GetSize() > 0 ? centers.GetExtent(1) : 0;
    }
  };

  struct FluxPieces {
    DMatrix<T> centers;
    DMatrix<T> widths;
    DMatrix<T> low;
    DMatrix<T> high;
    DMatrix<int> index_shifts;
    std::vector<ElementIntegrationData<T>> eulerian_inflow;
    std::vector<ElementIntegrationData<T>> eulerian_outflow;
    std::vector<ElementIntegrationData<T>> upstream_inflow;
    std::vector<ElementIntegrationData<T>> upstream_outflow;

    int GetNPieces() const {
      return centers.GetSize() > 0 ? centers.GetExtent(1) : 0;
    }
  };

  BH1SLOrthotopeElement() = default;

  BH1SLOrthotopeElement(const Orthotope<T>& geometry,
                        const ApproximatorT& approximator,
                        const Quadrature<T>& volume_quadrature,
                        const Quadrature<T>* flux_quadratures, int n_fluxes)
      : Base(geometry, approximator, volume_quadrature, flux_quadratures,
             n_fluxes) {}

  VolumePieces CalcVolumePieces(const DVector<T>& velocity, T time_step,
                                const DVector<T>& mesh_widths) const {
    const int nd = this->GetNDims();
    MDECPP_VERIFY(velocity.GetSize() == nd,
                  "Semi-Lagrangian velocity dimension mismatch");
    MDECPP_VERIFY(mesh_widths.GetSize() == nd,
                  "Semi-Lagrangian mesh width dimension mismatch");

    DVector<T> ratio(nd);
    DVector<T> poi(nd);
    T* ratio_data = ratio.HostWrite();
    T* poi_data = poi.HostWrite();
    const T* velocity_data = velocity.HostRead();
    const T* width_data = mesh_widths.HostRead();
    for (int d = 0; d < nd; ++d) {
      MDECPP_VERIFY(width_data[d] > T(0),
                    "Semi-Lagrangian mesh widths must be positive");
      ratio_data[d] = velocity_data[d] * time_step / width_data[d];
      poi_data[d] = ratio_data[d] - std::floor(ratio_data[d]) - T(0.5);
    }

    const int max_pieces = PowInt(2, nd);
    DMatrix<T> centers(nd, max_pieces);
    DMatrix<T> widths(nd, max_pieces);
    int n_pieces = 0;
    const T* low = this->geometry_.GetLow().HostRead();
    const T* high = this->geometry_.GetHigh().HostRead();
    T* center_data = centers.HostWrite();
    T* piece_width_data = widths.HostWrite();
    const auto& center_map = centers.GetMap();
    const auto& width_map = widths.GetMap();
    const T tol = T(128) * std::numeric_limits<T>::epsilon();
    for (int vertex = 0; vertex < max_pieces; ++vertex) {
      T measure = T(1);
      for (int d = 0; d < nd; ++d) {
        const T x2 = ((vertex >> d) & 1) != 0 ? high[d] : low[d];
        const T width = std::abs(x2 - poi_data[d]);
        center_data[center_map(d, n_pieces)] = (poi_data[d] + x2) / T(2);
        piece_width_data[width_map(d, n_pieces)] = width;
        measure *= width;
      }
      if (measure <= tol) continue;
      ++n_pieces;
    }

    if (n_pieces == 0) {
      n_pieces = 1;
      for (int d = 0; d < nd; ++d) {
        center_data[center_map(d, 0)] = T(0);
        piece_width_data[width_map(d, 0)] = high[d] - low[d];
      }
    }

    VolumePieces pieces;
    pieces.centers.SetShape(DShape<2>(nd, n_pieces));
    pieces.widths.SetShape(DShape<2>(nd, n_pieces));
    pieces.low.SetShape(DShape<2>(nd, n_pieces));
    pieces.high.SetShape(DShape<2>(nd, n_pieces));
    pieces.index_shifts.SetShape(DShape<2>(nd, n_pieces));
    CopyPieceColumns(centers, pieces.centers, n_pieces);
    CopyPieceColumns(widths, pieces.widths, n_pieces);

    T* piece_low = pieces.low.HostWrite();
    T* piece_high = pieces.high.HostWrite();
    int* shifts = pieces.index_shifts.HostWrite();
    const auto& piece_map = pieces.low.GetMap();
    const T* c = pieces.centers.HostRead();
    const T* w = pieces.widths.HostRead();
    const auto& c_map = pieces.centers.GetMap();
    const auto& w_map = pieces.widths.GetMap();

    DVector<int> shift_low(nd);
    DVector<int> shift_high(nd);
    int* s0 = shift_low.HostWrite();
    int* s1 = shift_high.HostWrite();
    const T* r = ratio.HostRead();
    for (int d = 0; d < nd; ++d) {
      const int m = r[d] > T(0)   ? static_cast<int>(std::ceil(r[d]))
                    : r[d] < T(0) ? static_cast<int>(std::floor(r[d]) + 1)
                                  : 0;
      s0[d] = -m;
      s1[d] = -m + 1;
    }

    pieces.eulerian.reserve(static_cast<size_t>(n_pieces));
    pieces.upstream.reserve(static_cast<size_t>(n_pieces));
    const int nq = ResolveSemiLagrangianQuadratureCount();
    for (int piece = 0; piece < n_pieces; ++piece) {
      DVector<T> a(nd);
      DVector<T> b(nd);
      DVector<T> ua(nd);
      DVector<T> ub(nd);
      T* a_data = a.HostWrite();
      T* b_data = b.HostWrite();
      T* ua_data = ua.HostWrite();
      T* ub_data = ub.HostWrite();
      for (int d = 0; d < nd; ++d) {
        const T half_width = w[w_map(d, piece)] / T(2);
        const T lo = c[c_map(d, piece)] - half_width;
        const T hi = c[c_map(d, piece)] + half_width;
        piece_low[piece_map(d, piece)] = lo;
        piece_high[piece_map(d, piece)] = hi;
        shifts[pieces.index_shifts.GetMap()(d, piece)] =
            c[c_map(d, piece)] <= T(0) ? s0[d] : s1[d];
        a_data[d] = lo;
        b_data[d] = hi;
        ua_data[d] = -hi;
        ub_data[d] = -lo;
      }

      pieces.eulerian.push_back(BuildPieceIntegrationData(a, b, nq, true));
      pieces.upstream.push_back(BuildPieceIntegrationData(ua, ub, nq));
    }
    return pieces;
  }

  FluxPieces CalcFluxPieces(int local_flux, const DVector<T>& velocity,
                            T time_step,
                            const DVector<T>& mesh_widths) const {
    const int nd = this->GetNDims();
    MDECPP_VERIFY(local_flux >= 0 && local_flux < this->GetNFluxes(),
                  "Semi-Lagrangian local flux index is out of range");
    MDECPP_VERIFY(velocity.GetSize() == nd,
                  "Semi-Lagrangian velocity dimension mismatch");
    MDECPP_VERIFY(mesh_widths.GetSize() == nd,
                  "Semi-Lagrangian mesh width dimension mismatch");

    DVector<T> ratio(nd);
    DVector<T> poi(nd);
    BuildRatioAndPoi(velocity, time_step, mesh_widths, ratio, poi);

    const int face_dim = local_flux / 2;
    const bool high_side = (local_flux % 2) == 1;
    const int max_pieces = PowInt(2, nd - 1);
    DMatrix<T> centers(nd, max_pieces);
    DMatrix<T> widths(nd, max_pieces);
    int n_pieces = 0;
    const T* box_low = this->geometry_.GetLow().HostRead();
    const T* box_high = this->geometry_.GetHigh().HostRead();
    const T* poi_data = poi.HostRead();
    T* center_data = centers.HostWrite();
    T* width_data = widths.HostWrite();
    const auto& center_map = centers.GetMap();
    const auto& width_map = widths.GetMap();
    const T tol = T(128) * std::numeric_limits<T>::epsilon();
    const T face_coordinate = high_side ? box_high[face_dim]
                                        : box_low[face_dim];

    for (int piece = 0; piece < max_pieces; ++piece) {
      T measure = T(1);
      int bit = 0;
      for (int d = 0; d < nd; ++d) {
        if (d == face_dim) {
          center_data[center_map(d, n_pieces)] = face_coordinate;
          width_data[width_map(d, n_pieces)] = T(0);
          continue;
        }
        const bool choose_high = ((piece >> bit) & 1) != 0;
        const T x2 = choose_high ? box_high[d] : box_low[d];
        const T width = std::abs(x2 - poi_data[d]);
        center_data[center_map(d, n_pieces)] = (poi_data[d] + x2) / T(2);
        width_data[width_map(d, n_pieces)] = width;
        measure *= width;
        ++bit;
      }
      if (measure <= tol) continue;
      ++n_pieces;
    }

    if (n_pieces == 0) {
      n_pieces = 1;
      for (int d = 0; d < nd; ++d) {
        center_data[center_map(d, 0)] =
            d == face_dim ? face_coordinate : T(0);
        width_data[width_map(d, 0)] =
            d == face_dim ? T(0) : box_high[d] - box_low[d];
      }
    }

    FluxPieces pieces;
    pieces.centers.SetShape(DShape<2>(nd, n_pieces));
    pieces.widths.SetShape(DShape<2>(nd, n_pieces));
    pieces.low.SetShape(DShape<2>(nd, n_pieces));
    pieces.high.SetShape(DShape<2>(nd, n_pieces));
    pieces.index_shifts.SetShape(DShape<2>(nd, n_pieces));
    CopyPieceColumns(centers, pieces.centers, n_pieces);
    CopyPieceColumns(widths, pieces.widths, n_pieces);

    DVector<int> shift_low(nd);
    DVector<int> shift_high(nd);
    BuildIndexShiftBounds(ratio, shift_low, shift_high);

    T* piece_low = pieces.low.HostWrite();
    T* piece_high = pieces.high.HostWrite();
    int* shifts = pieces.index_shifts.HostWrite();
    const auto& piece_map = pieces.low.GetMap();
    const auto& shift_map = pieces.index_shifts.GetMap();
    const T* centers_data = pieces.centers.HostRead();
    const T* widths_data = pieces.widths.HostRead();
    const auto& centers_map = pieces.centers.GetMap();
    const auto& widths_map = pieces.widths.GetMap();
    const int* s0 = shift_low.HostRead();
    const int* s1 = shift_high.HostRead();

    pieces.eulerian_inflow.reserve(static_cast<size_t>(n_pieces));
    pieces.eulerian_outflow.reserve(static_cast<size_t>(n_pieces));
    pieces.upstream_inflow.reserve(static_cast<size_t>(n_pieces));
    pieces.upstream_outflow.reserve(static_cast<size_t>(n_pieces));

    const int nq = ResolveSemiLagrangianQuadratureCount();
    for (int piece = 0; piece < n_pieces; ++piece) {
      DVector<T> a(nd);
      DVector<T> b(nd);
      DVector<T> ua(nd);
      DVector<T> ub(nd);
      T* a_data = a.HostWrite();
      T* b_data = b.HostWrite();
      T* ua_data = ua.HostWrite();
      T* ub_data = ub.HostWrite();
      for (int d = 0; d < nd; ++d) {
        const T half_width = widths_data[widths_map(d, piece)] / T(2);
        const T lo = centers_data[centers_map(d, piece)] - half_width;
        const T hi = centers_data[centers_map(d, piece)] + half_width;
        piece_low[piece_map(d, piece)] = lo;
        piece_high[piece_map(d, piece)] = hi;
        shifts[shift_map(d, piece)] =
            centers_data[centers_map(d, piece)] <= T(0) ? s0[d] : s1[d];
        a_data[d] = lo;
        b_data[d] = hi;
        ua_data[d] = -hi;
        ub_data[d] = -lo;
      }

      ElementIntegrationData<T> eulerian =
          BuildFacePieceIntegrationData(a, b, face_dim, nq);
      DMatrix<T> opposite_nodes = eulerian.GetNodes();
      SetNodeCoordinate(opposite_nodes, face_dim,
                        high_side ? box_low[face_dim]
                                  : box_high[face_dim]);
      ElementIntegrationData<T> eulerian_out = eulerian;
      eulerian_out.SetValues(this->approximator_.GetBasis(), opposite_nodes);

      ElementIntegrationData<T> upstream =
          BuildFacePieceIntegrationData(ua, ub, face_dim, nq);
      DMatrix<T> upstream_in_nodes = upstream.GetNodes();
      SetNodeCoordinate(upstream_in_nodes, face_dim, -poi_data[face_dim]);
      upstream.SetValues(this->approximator_.GetBasis(), upstream_in_nodes);

      DMatrix<T> upstream_out_nodes = upstream.GetNodes();
      const T reflected = ResolveUpstreamOutflowCoordinate(
          -poi_data[face_dim], box_low[face_dim], box_high[face_dim]);
      SetNodeCoordinate(upstream_out_nodes, face_dim, reflected);
      ElementIntegrationData<T> upstream_out = upstream;
      upstream_out.SetValues(this->approximator_.GetBasis(),
                             upstream_out_nodes);

      pieces.eulerian_inflow.push_back(eulerian);
      pieces.eulerian_outflow.push_back(eulerian_out);
      pieces.upstream_inflow.push_back(upstream);
      pieces.upstream_outflow.push_back(upstream_out);
    }

    return pieces;
  }

  std::vector<FluxPieces> CalcFluxPieces(
      const DVector<T>& velocity, T time_step,
      const DVector<T>& mesh_widths) const {
    std::vector<FluxPieces> pieces;
    pieces.reserve(static_cast<size_t>(this->GetNFluxes()));
    for (int local_flux = 0; local_flux < this->GetNFluxes(); ++local_flux) {
      pieces.push_back(CalcFluxPieces(local_flux, velocity, time_step,
                                      mesh_widths));
    }
    return pieces;
  }

  void ClipVolume(const DVector<T>& velocity, T time_step,
                  const DVector<T>& mesh_widths) {
    volume_pieces_ = CalcVolumePieces(velocity, time_step, mesh_widths);
  }

  void ClipFlux(const DVector<T>& velocity, T time_step,
                const DVector<T>& mesh_widths) {
    flux_pieces_ = CalcFluxPieces(velocity, time_step, mesh_widths);
  }

  const VolumePieces& GetVolumePieces() const { return volume_pieces_; }
  int GetNVolumePieces() const { return volume_pieces_.GetNPieces(); }

  const FluxPieces& GetFluxPieces(int local_flux) const {
    MDECPP_VERIFY(local_flux >= 0 &&
                      local_flux < static_cast<int>(flux_pieces_.size()),
                  "Semi-Lagrangian flux pieces are not clipped for this face");
    return flux_pieces_[static_cast<size_t>(local_flux)];
  }

  DVector<int> GetNFluxPieces() const {
    DVector<int> counts(static_cast<int>(flux_pieces_.size()));
    int* out = counts.HostWrite();
    for (int i = 0; i < counts.GetSize(); ++i) {
      out[i] = flux_pieces_[static_cast<size_t>(i)].GetNPieces();
    }
    return counts;
  }

 private:
  VolumePieces volume_pieces_;
  std::vector<FluxPieces> flux_pieces_;

  static int PowInt(int base, int exponent) {
    int result = 1;
    for (int i = 0; i < exponent; ++i) result *= base;
    return result;
  }

  void BuildRatioAndPoi(const DVector<T>& velocity, T time_step,
                        const DVector<T>& mesh_widths, DVector<T>& ratio,
                        DVector<T>& poi) const {
    const int nd = this->GetNDims();
    ratio.SetShape(DShape<1>(nd));
    poi.SetShape(DShape<1>(nd));
    T* ratio_data = ratio.HostWrite();
    T* poi_data = poi.HostWrite();
    const T* velocity_data = velocity.HostRead();
    const T* width_data = mesh_widths.HostRead();
    for (int d = 0; d < nd; ++d) {
      MDECPP_VERIFY(width_data[d] > T(0),
                    "Semi-Lagrangian mesh widths must be positive");
      ratio_data[d] = velocity_data[d] * time_step / width_data[d];
      poi_data[d] = ratio_data[d] - std::floor(ratio_data[d]) - T(0.5);
    }
  }

  void BuildIndexShiftBounds(const DVector<T>& ratio,
                             DVector<int>& shift_low,
                             DVector<int>& shift_high) const {
    const int nd = this->GetNDims();
    shift_low.SetShape(DShape<1>(nd));
    shift_high.SetShape(DShape<1>(nd));
    int* s0 = shift_low.HostWrite();
    int* s1 = shift_high.HostWrite();
    const T* r = ratio.HostRead();
    for (int d = 0; d < nd; ++d) {
      const int m = r[d] > T(0)   ? static_cast<int>(std::ceil(r[d]))
                    : r[d] < T(0) ? static_cast<int>(std::floor(r[d]) + 1)
                                  : 0;
      s0[d] = -m;
      s1[d] = -m + 1;
    }
  }

  int ResolveSemiLagrangianQuadratureCount() const {
    const auto& basis = this->approximator_.GetBasis();
    if constexpr (requires { basis.GetMaxDegree(); }) {
      return basis.GetMaxDegree() + 1;
    } else {
      return this->GetVolume().GetNPoints();
    }
  }

  ElementIntegrationData<T> BuildPieceIntegrationData(
      const DVector<T>& low, const DVector<T>& high,
      int n_quadrature_points, bool set_partials = false) const {
    Orthotope<T> geometry(low, high);
    GaussLegendreRule<T> rule(this->GetNDims());
    Quadrature<T> quadrature = rule.Generate(geometry, n_quadrature_points);
    ElementIntegrationData<T> data(quadrature);
    data.SetValues(this->approximator_.GetBasis());
    if (set_partials) data.SetPartials(this->approximator_.GetBasis());
    return data;
  }

  ElementIntegrationData<T> BuildFacePieceIntegrationData(
      const DVector<T>& low, const DVector<T>& high, int face_dim,
      int n_quadrature_points) const {
    Quadrature<T> quadrature =
        GenerateFacePieceQuadrature(low, high, face_dim, n_quadrature_points);
    ElementIntegrationData<T> data(quadrature);
    data.SetValues(this->approximator_.GetBasis());
    return data;
  }

  Quadrature<T> GenerateFacePieceQuadrature(
      const DVector<T>& low, const DVector<T>& high, int face_dim,
      int n_points_per_axis) const {
    const int nd = this->GetNDims();
    MDECPP_VERIFY(face_dim >= 0 && face_dim < nd,
                  "Face dimension is out of range");
    MDECPP_VERIFY(n_points_per_axis > 0,
                  "Face quadrature point count must be positive");
    const int total_points = PowInt(n_points_per_axis, nd - 1);

    DVector<int> offsets(nd);
    int* offsets_data = offsets.HostWrite();
    int cursor = 0;
    for (int d = 0; d < nd; ++d) {
      if (d == face_dim) {
        offsets_data[d] = -1;
      } else {
        offsets_data[d] = cursor;
        cursor += n_points_per_axis;
      }
    }

    DVector<T> nodes_1d(cursor);
    DVector<T> weights_1d(cursor);
    T* nodes_1d_data = cursor > 0 ? nodes_1d.HostWrite() : nullptr;
    T* weights_1d_data = cursor > 0 ? weights_1d.HostWrite() : nullptr;
    const T* low_data = low.HostRead();
    const T* high_data = high.HostRead();
    GaussLegendreRule<T> rule_1d(1);
    for (int d = 0; d < nd; ++d) {
      if (d == face_dim) continue;
      Quadrature1D<T> local = rule_1d.Generate1D(
          n_points_per_axis, low_data[d], high_data[d]);
      const T* x = local.nodes.HostRead();
      const T* w = local.weights.HostRead();
      const int offset = offsets_data[d];
      for (int i = 0; i < n_points_per_axis; ++i) {
        nodes_1d_data[offset + i] = x[i];
        weights_1d_data[offset + i] = w[i];
      }
    }

    Quadrature<T> quadrature;
    quadrature.nodes.SetShape(DShape<2>(nd, total_points));
    quadrature.weights.SetShape(DShape<1>(total_points));
    T* node_data = quadrature.nodes.HostWrite();
    T* weight_data = quadrature.weights.HostWrite();
    const auto& node_map = quadrature.nodes.GetMap();
    const T face_coordinate = low_data[face_dim];
    for (int p = 0; p < total_points; ++p) {
      int stride = 1;
      T weight = T(1);
      for (int d = 0; d < nd; ++d) {
        if (d == face_dim) {
          node_data[node_map(d, p)] = face_coordinate;
          continue;
        }
        const int local_index = (p / stride) % n_points_per_axis;
        const int offset = offsets_data[d] + local_index;
        node_data[node_map(d, p)] = nodes_1d_data[offset];
        weight *= weights_1d_data[offset];
        stride *= n_points_per_axis;
      }
      weight_data[p] = weight;
    }
    return quadrature;
  }

  static void SetNodeCoordinate(DMatrix<T>& nodes, int dim, T value) {
    T* data = nodes.HostReadWrite();
    const auto& map = nodes.GetMap();
    for (int p = 0; p < nodes.GetExtent(1); ++p) {
      data[map(dim, p)] = value;
    }
  }

  static T ResolveUpstreamOutflowCoordinate(T coordinate, T low, T high) {
    const T tol = T(128) * std::numeric_limits<T>::epsilon();
    if (std::abs(coordinate - low) <= tol) return high;
    if (std::abs(coordinate - high) <= tol) return low;
    return coordinate;
  }

  static void CopyPieceColumns(const DMatrix<T>& src, DMatrix<T>& dst,
                               int n_cols) {
    T* out = dst.HostWrite();
    const T* in = src.HostRead();
    const auto& out_map = dst.GetMap();
    const auto& in_map = src.GetMap();
    for (int j = 0; j < n_cols; ++j) {
      for (int i = 0; i < dst.GetExtent(0); ++i) {
        out[out_map(i, j)] = in[in_map(i, j)];
      }
    }
  }
};

template <FloatingPoint T>
using ModalBH1SLOrthotopeElement =
    BH1SLOrthotopeElement<T, ModalOrthotopeApproximator<T>>;

template <FloatingPoint T>
using NodalBH1SLOrthotopeElement =
    BH1SLOrthotopeElement<T, NodalOrthotopeApproximator<T>>;

namespace fem_element_detail {

inline int ResolveQuadraturePointCount(int max_degree,
                                       int n_quadrature_points) {
  MDECPP_VERIFY(max_degree >= 0, "Maximum degree must be nonnegative");
  const int resolved =
      n_quadrature_points < 0 ? max_degree + 1 : n_quadrature_points;
  MDECPP_VERIFY(resolved > 0, "Quadrature point count must be positive");
  return resolved;
}

inline int PowInt(int base, int exponent) {
  int result = 1;
  for (int i = 0; i < exponent; ++i) result *= base;
  return result;
}

template <FloatingPoint T>
Orthotope<T> MakeInfiniteOrthotope(int n_dims) {
  MDECPP_VERIFY(n_dims > 0, "Orthotope element dimension must be positive");
  DVector<T> low(n_dims);
  DVector<T> high(n_dims);
  low = -std::numeric_limits<T>::infinity();
  high = std::numeric_limits<T>::infinity();
  return Orthotope<T>(low, high);
}

template <FloatingPoint T>
Quadrature<T> GenerateOrthotopeFaceQuadrature(
    const Orthotope<T>& geometry, int local_face, int n_points_per_axis) {
  const int nd = geometry.GetNDims();
  MDECPP_VERIFY(nd > 0, "Orthotope dimension must be positive");
  MDECPP_VERIFY(local_face >= 0 && local_face < 2 * nd,
                "Local face index is out of range");
  MDECPP_VERIFY(n_points_per_axis > 0,
                "Face quadrature point count must be positive");

  const int face_dim = local_face / 2;
  const bool high_side = (local_face % 2) == 1;
  const int total_points = PowInt(n_points_per_axis, nd - 1);

  DVector<int> offsets(nd);
  int* offsets_data = offsets.HostWrite();
  int cursor = 0;
  for (int d = 0; d < nd; ++d) {
    if (d == face_dim) {
      offsets_data[d] = -1;
    } else {
      offsets_data[d] = cursor;
      cursor += n_points_per_axis;
    }
  }

  DVector<T> nodes_1d(cursor);
  DVector<T> weights_1d(cursor);
  T* nodes_1d_data = cursor > 0 ? nodes_1d.HostWrite() : nullptr;
  T* weights_1d_data = cursor > 0 ? weights_1d.HostWrite() : nullptr;
  const T* low = geometry.GetLow().HostRead();
  const T* high = geometry.GetHigh().HostRead();
  GaussLegendreRule<T> rule_1d(1);
  for (int d = 0; d < nd; ++d) {
    if (d == face_dim) continue;
    Quadrature1D<T> local =
        rule_1d.Generate1D(n_points_per_axis, low[d], high[d]);
    const T* x = local.nodes.HostRead();
    const T* w = local.weights.HostRead();
    const int offset = offsets_data[d];
    for (int i = 0; i < n_points_per_axis; ++i) {
      nodes_1d_data[offset + i] = x[i];
      weights_1d_data[offset + i] = w[i];
    }
  }

  Quadrature<T> quadrature;
  quadrature.nodes.SetShape(DShape<2>(nd, total_points));
  quadrature.weights.SetShape(DShape<1>(total_points));
  T* node_data = quadrature.nodes.HostWrite();
  T* weight_data = quadrature.weights.HostWrite();
  const auto& node_map = quadrature.nodes.GetMap();

  const T face_coordinate = high_side ? high[face_dim] : low[face_dim];
  for (int p = 0; p < total_points; ++p) {
    int stride = 1;
    T weight = T(1);
    for (int d = 0; d < nd; ++d) {
      if (d == face_dim) {
        node_data[node_map(d, p)] = face_coordinate;
        continue;
      }
      const int local_index = (p / stride) % n_points_per_axis;
      const int offset = offsets_data[d] + local_index;
      node_data[node_map(d, p)] = nodes_1d_data[offset];
      weight *= weights_1d_data[offset];
      stride *= n_points_per_axis;
    }
    weight_data[p] = weight;
  }

  return quadrature;
}

}  // namespace fem_element_detail

template <FloatingPoint T>
ModalOrthotopeBasis<T> MakeModalOrthotopeBasis(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct) {
  MDECPP_VERIFY(n_dims > 0, "Orthotope element dimension must be positive");
  LegendreBasis<T> factor(max_degree, T(-0.5), T(0.5));
  return ModalOrthotopeBasis<T>(factor, n_dims, pattern, max_degree);
}

template <FloatingPoint T>
NodalOrthotopeBasis<T> MakeNodalOrthotopeBasis(int n_dims, int max_degree) {
  MDECPP_VERIFY(n_dims > 0, "Orthotope element dimension must be positive");
  GaussLagrangeBasis<T> factor(max_degree);
  return NodalOrthotopeBasis<T>(factor, n_dims,
                                TensorBasisPattern::kTensorProduct,
                                max_degree);
}

template <FloatingPoint T>
Quadrature<T> MakeUnitOrthotopeVolumeQuadrature(
    int n_dims, int n_quadrature_points) {
  MDECPP_VERIFY(n_dims > 0, "Orthotope element dimension must be positive");
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  GaussLegendreRule<T> rule(n_dims);
  return rule.Generate(geometry, n_quadrature_points);
}

template <FloatingPoint T>
Quadrature<T> MakeHermiteOrthotopeVolumeQuadrature(
    int n_dims, int n_quadrature_points, T temperature = T(1)) {
  MDECPP_VERIFY(temperature > T(0), "Temperature must be positive");
  Orthotope<T> geometry =
      fem_element_detail::MakeInfiniteOrthotope<T>(n_dims);
  GaussHermiteRule<T> rule(n_dims);
  Quadrature<T> quadrature = rule.Generate(geometry, n_quadrature_points);
  const T scale = std::sqrt(temperature);
  T* nodes = quadrature.nodes.HostReadWrite();
  for (int i = 0; i < quadrature.nodes.GetSize(); ++i) nodes[i] *= scale;
  return quadrature;
}

template <FloatingPoint T>
Quadrature<T> MakeUnitOrthotopeFaceQuadrature(
    int n_dims, int local_face, int n_quadrature_points) {
  MDECPP_VERIFY(n_dims > 0, "Orthotope element dimension must be positive");
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  return fem_element_detail::GenerateOrthotopeFaceQuadrature(
      geometry, local_face, n_quadrature_points);
}

template <FloatingPoint T>
ModalOrthotopeApproximator<T> MakeModalOrthotopeApproximator(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  ModalOrthotopeBasis<T> basis =
      MakeModalOrthotopeBasis<T>(n_dims, max_degree, pattern);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  ModalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return approximator;
}

template <FloatingPoint T>
NodalOrthotopeApproximator<T> MakeNodalOrthotopeApproximator(
    int n_dims, int max_degree) {
  const int nq = max_degree + 1;
  NodalOrthotopeBasis<T> basis =
      MakeNodalOrthotopeBasis<T>(n_dims, max_degree);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  NodalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return approximator;
}

template <FloatingPoint T>
HermiteOrthotopeApproximator<T> MakeHermiteOrthotopeApproximator(
    int n_dims, int max_degree, T temperature = T(1),
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  ScaledHermiteBasis<T> factor(max_degree, temperature, true);
  HermiteOrthotopeBasis<T> basis(factor, n_dims, pattern, max_degree);
  Quadrature<T> volume =
      MakeHermiteOrthotopeVolumeQuadrature<T>(n_dims, nq, temperature);
  HermiteOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return approximator;
}

template <FloatingPoint T>
ModalL2OrthotopeElement<T> MakeModalL2OrthotopeElement(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  ModalOrthotopeBasis<T> basis =
      MakeModalOrthotopeBasis<T>(n_dims, max_degree, pattern);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  ModalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalL2OrthotopeElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalL2OrthotopeElement<T> MakeNodalL2OrthotopeElement(int n_dims,
                                                       int max_degree) {
  const int nq = max_degree + 1;
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  NodalOrthotopeBasis<T> basis =
      MakeNodalOrthotopeBasis<T>(n_dims, max_degree);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  NodalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalL2OrthotopeElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
HermiteL2OrthotopeElement<T> MakeHermiteL2OrthotopeElement(
    int n_dims, int max_degree, T temperature = T(1),
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  Orthotope<T> geometry =
      fem_element_detail::MakeInfiniteOrthotope<T>(n_dims);
  ScaledHermiteBasis<T> factor(max_degree, temperature, true);
  HermiteOrthotopeBasis<T> basis(factor, n_dims, pattern, max_degree);
  Quadrature<T> volume =
      MakeHermiteOrthotopeVolumeQuadrature<T>(n_dims, nq, temperature);
  HermiteOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return HermiteL2OrthotopeElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalH1OrthotopeElement<T> MakeModalH1OrthotopeElement(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  ModalOrthotopeBasis<T> basis =
      MakeModalOrthotopeBasis<T>(n_dims, max_degree, pattern);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  ModalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);
  return ModalH1OrthotopeElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
NodalH1OrthotopeElement<T> MakeNodalH1OrthotopeElement(int n_dims,
                                                       int max_degree) {
  const int nq = max_degree + 1;
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  NodalOrthotopeBasis<T> basis =
      MakeNodalOrthotopeBasis<T>(n_dims, max_degree);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  NodalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);
  return NodalH1OrthotopeElement<T>(geometry, approximator, volume);
}

template <FloatingPoint T>
ModalBH1OrthotopeElement<T> MakeModalBH1OrthotopeElement(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  ModalOrthotopeBasis<T> basis =
      MakeModalOrthotopeBasis<T>(n_dims, max_degree, pattern);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  ModalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);

  std::vector<Quadrature<T>> fluxes;
  fluxes.reserve(static_cast<size_t>(2 * n_dims));
  for (int local_face = 0; local_face < 2 * n_dims; ++local_face) {
    fluxes.push_back(fem_element_detail::GenerateOrthotopeFaceQuadrature(
        geometry, local_face, nq));
  }
  return ModalBH1OrthotopeElement<T>(
      geometry, approximator, volume, fluxes.data(),
      static_cast<int>(fluxes.size()));
}

template <FloatingPoint T>
NodalBH1OrthotopeElement<T> MakeNodalBH1OrthotopeElement(int n_dims,
                                                         int max_degree) {
  const int nq = max_degree + 1;
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  NodalOrthotopeBasis<T> basis =
      MakeNodalOrthotopeBasis<T>(n_dims, max_degree);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  NodalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);

  std::vector<Quadrature<T>> fluxes;
  fluxes.reserve(static_cast<size_t>(2 * n_dims));
  for (int local_face = 0; local_face < 2 * n_dims; ++local_face) {
    fluxes.push_back(fem_element_detail::GenerateOrthotopeFaceQuadrature(
        geometry, local_face, nq));
  }
  return NodalBH1OrthotopeElement<T>(
      geometry, approximator, volume, fluxes.data(),
      static_cast<int>(fluxes.size()));
}

template <FloatingPoint T>
ModalBH1SLOrthotopeElement<T> MakeModalBH1SLOrthotopeElement(
    int n_dims, int max_degree,
    TensorBasisPattern pattern = TensorBasisPattern::kTensorProduct,
    int n_quadrature_points = -1) {
  const int nq = fem_element_detail::ResolveQuadraturePointCount(
      max_degree, n_quadrature_points);
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  ModalOrthotopeBasis<T> basis =
      MakeModalOrthotopeBasis<T>(n_dims, max_degree, pattern);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  ModalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes, volume.weights);

  std::vector<Quadrature<T>> fluxes;
  fluxes.reserve(static_cast<size_t>(2 * n_dims));
  for (int local_face = 0; local_face < 2 * n_dims; ++local_face) {
    fluxes.push_back(fem_element_detail::GenerateOrthotopeFaceQuadrature(
        geometry, local_face, nq));
  }
  return ModalBH1SLOrthotopeElement<T>(
      geometry, approximator, volume, fluxes.data(),
      static_cast<int>(fluxes.size()));
}

template <FloatingPoint T>
NodalBH1SLOrthotopeElement<T> MakeNodalBH1SLOrthotopeElement(int n_dims,
                                                             int max_degree) {
  const int nq = max_degree + 1;
  Orthotope<T> geometry = Orthotope<T>::Unit(n_dims);
  NodalOrthotopeBasis<T> basis =
      MakeNodalOrthotopeBasis<T>(n_dims, max_degree);
  Quadrature<T> volume = MakeUnitOrthotopeVolumeQuadrature<T>(n_dims, nq);
  NodalOrthotopeApproximator<T> approximator(basis);
  approximator.SetMass(volume.nodes, volume.weights);
  approximator.SetDesign(volume.nodes);

  std::vector<Quadrature<T>> fluxes;
  fluxes.reserve(static_cast<size_t>(2 * n_dims));
  for (int local_face = 0; local_face < 2 * n_dims; ++local_face) {
    fluxes.push_back(fem_element_detail::GenerateOrthotopeFaceQuadrature(
        geometry, local_face, nq));
  }
  return NodalBH1SLOrthotopeElement<T>(
      geometry, approximator, volume, fluxes.data(),
      static_cast<int>(fluxes.size()));
}

}  // namespace mdecpp

#endif  // MDECPP_FEM_ELEMENT_ORTHOTOPE_ELEMENT_H_
