// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: fem/element/element.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_FEM_ELEMENT_ELEMENT_H_
#define MDECPP_FEM_ELEMENT_ELEMENT_H_

#include <initializer_list>
#include <vector>

#include "generic/array/marray.h"
#include "generic/core/error.h"
#include "integrate/integrator.h"
#include "integrate/quadrature.h"

namespace mdecpp {

template <FloatingPoint T>
class ElementIntegrationData {
 public:
  ElementIntegrationData() = default;
  explicit ElementIntegrationData(const Quadrature<T>& quadrature) {
    SetPoints(quadrature);
  }
  explicit ElementIntegrationData(const Integrator<T>& integrator) {
    SetPoints(integrator);
  }

  void SetPoints(const Quadrature<T>& quadrature) {
    MDECPP_VERIFY(quadrature.nodes.GetExtent(1) == quadrature.weights.GetSize(),
                  "Quadrature node and weight counts must match");
    nodes_.SetShape(quadrature.nodes.GetShape());
    nodes_ = quadrature.nodes;
    weights_.SetShape(quadrature.weights.GetShape());
    weights_ = quadrature.weights;
  }

  void SetPoints(const Integrator<T>& integrator) {
    MDECPP_VERIFY(integrator.NPoints() > 0,
                  "Integrator points must be initialized");
    nodes_.SetShape(integrator.GetNodes().GetShape());
    nodes_ = integrator.GetNodes();
    weights_.SetShape(integrator.GetWeights().GetShape());
    weights_ = integrator.GetWeights();
  }

  template <typename BasisT>
  void SetValues(const BasisT& basis) {
    ValidatePointsForBasis(basis);
    SetValues(basis, nodes_);
  }

  template <typename BasisT>
  void SetValues(const BasisT& basis, const DMatrix<T>& nodes) {
    ValidateNodesForBasis(basis, nodes);
    values_.SetShape(DShape<2>(basis.GetNCodims(), GetNPoints()));
    basis.Eval(nodes, values_);
  }

  template <typename BasisT>
  void SetPartials(const BasisT& basis) {
    ValidatePointsForBasis(basis);
    SetPartials(basis, nodes_);
  }

  template <typename BasisT>
  void SetPartials(const BasisT& basis, const DMatrix<T>& nodes) {
    ValidateNodesForBasis(basis, nodes);
    partials_.SetShape(
        DShape<3>(basis.GetNCodims(), basis.GetNDims(), GetNPoints()));
    T* partial_data = partials_.HostWrite();
    const auto& partial_map = partials_.GetMap();
    for (int dim = 0; dim < basis.GetNDims(); ++dim) {
      DMatrix<T> derivative(basis.GetNCodims(), GetNPoints());
      basis.Diff(nodes, derivative, dim);
      const T* derivative_data = derivative.HostRead();
      const auto& derivative_map = derivative.GetMap();
      for (int i = 0; i < basis.GetNCodims(); ++i) {
        for (int p = 0; p < GetNPoints(); ++p) {
          partial_data[partial_map(i, dim, p)] =
              derivative_data[derivative_map(i, p)];
        }
      }
    }
  }

  const DMatrix<T>& GetNodes() const { return nodes_; }
  const DVector<T>& GetWeights() const { return weights_; }
  const DMatrix<T>& GetValues() const { return values_; }
  const DTensor<T, 3>& GetPartials() const { return partials_; }

  int GetNDims() const { return nodes_.GetSize() > 0 ? nodes_.GetExtent(0) : 0; }
  int GetNPoints() const { return weights_.GetSize(); }
  int GetNDofs() const {
    return values_.GetSize() > 0 ? values_.GetExtent(0) : 0;
  }
  bool HasValues() const { return values_.GetSize() > 0; }
  bool HasPartials() const { return partials_.GetSize() > 0; }

 private:
  DMatrix<T> nodes_;
  DVector<T> weights_;
  DMatrix<T> values_;
  DTensor<T, 3> partials_;

  template <typename BasisT>
  void ValidatePointsForBasis(const BasisT& basis) const {
    MDECPP_VERIFY(GetNPoints() > 0, "Element integration points are not set");
    ValidateNodesForBasis(basis, nodes_);
  }

  template <typename BasisT>
  void ValidateNodesForBasis(const BasisT& basis,
                             const DMatrix<T>& nodes) const {
    MDECPP_VERIFY(nodes.GetExtent(0) == basis.GetNDims(),
                  "Basis dimension and integration point dimension mismatch");
    MDECPP_VERIFY(nodes.GetExtent(1) == GetNPoints(),
                  "Basis evaluation node count mismatch");
  }
};

template <typename GeometryT, typename ApproximatorT>
class Element {
 public:
  using ValueType = typename ApproximatorT::ValueType;

  Element() = default;
  Element(const GeometryT& geometry, const ApproximatorT& approximator)
      : geometry_(geometry), approximator_(approximator) {}

  const GeometryT& GetGeometry() const { return geometry_; }
  const ApproximatorT& GetApproximator() const { return approximator_; }
  GeometryT& GetGeometry() { return geometry_; }
  ApproximatorT& GetApproximator() { return approximator_; }

  int GetNDims() const { return approximator_.GetNDims(); }
  int GetNDofs() const { return approximator_.GetNDofs(); }

  DMatrix<ValueType> Eval(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients) const {
    return approximator_.Eval(points, coefficients);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients,
                          int dim) const {
    return approximator_.Diff(points, coefficients, dim);
  }

  DMatrix<ValueType> Diff(const DMatrix<ValueType>& points,
                          const DMatrix<ValueType>& coefficients,
                          const DVector<int>& derivative_order) const {
    return approximator_.Diff(points, coefficients, derivative_order);
  }

 protected:
  GeometryT geometry_;
  ApproximatorT approximator_;
};

template <typename GeometryT, typename ApproximatorT>
class L2Element : public Element<GeometryT, ApproximatorT> {
 public:
  using Base = Element<GeometryT, ApproximatorT>;
  using ValueType = typename Base::ValueType;

  L2Element() = default;
  L2Element(const GeometryT& geometry, const ApproximatorT& approximator,
            const Integrator<ValueType>& volume_integrator)
      : Base(geometry, approximator), volume_(volume_integrator) {
    volume_.SetValues(this->approximator_.GetBasis());
  }

  L2Element(const GeometryT& geometry, const ApproximatorT& approximator,
            const Quadrature<ValueType>& quadrature)
      : Base(geometry, approximator), volume_(quadrature) {
    volume_.SetValues(this->approximator_.GetBasis());
  }

  const ElementIntegrationData<ValueType>& GetVolume() const {
    return volume_;
  }
  ElementIntegrationData<ValueType>& GetVolume() { return volume_; }

 protected:
  ElementIntegrationData<ValueType> volume_;
};

template <typename GeometryT, typename ApproximatorT>
class H1Element : public L2Element<GeometryT, ApproximatorT> {
 public:
  using Base = L2Element<GeometryT, ApproximatorT>;
  using ValueType = typename Base::ValueType;

  H1Element() = default;
  H1Element(const GeometryT& geometry, const ApproximatorT& approximator,
            const Integrator<ValueType>& volume_integrator)
      : Base(geometry, approximator, volume_integrator) {
    this->volume_.SetPartials(this->approximator_.GetBasis());
  }

  H1Element(const GeometryT& geometry, const ApproximatorT& approximator,
            const Quadrature<ValueType>& quadrature)
      : Base(geometry, approximator, quadrature) {
    this->volume_.SetPartials(this->approximator_.GetBasis());
  }
};

template <typename GeometryT, typename ApproximatorT>
class BH1Element : public H1Element<GeometryT, ApproximatorT> {
 public:
  using Base = H1Element<GeometryT, ApproximatorT>;
  using ValueType = typename Base::ValueType;

  BH1Element() = default;

  BH1Element(const GeometryT& geometry, const ApproximatorT& approximator,
             const Integrator<ValueType>& volume_integrator,
             const Integrator<ValueType>* flux_integrators, int n_fluxes)
      : Base(geometry, approximator, volume_integrator) {
    SetFluxes(flux_integrators, n_fluxes);
  }

  BH1Element(const GeometryT& geometry, const ApproximatorT& approximator,
             const Quadrature<ValueType>& volume_quadrature,
             const Quadrature<ValueType>* flux_quadratures, int n_fluxes)
      : Base(geometry, approximator, volume_quadrature) {
    SetFluxes(flux_quadratures, n_fluxes);
  }

  BH1Element(const GeometryT& geometry, const ApproximatorT& approximator,
             const Integrator<ValueType>& volume_integrator,
             std::initializer_list<Integrator<ValueType>> flux_integrators)
      : Base(geometry, approximator, volume_integrator) {
    SetFluxes(flux_integrators);
  }

  BH1Element(const GeometryT& geometry, const ApproximatorT& approximator,
             const Quadrature<ValueType>& volume_quadrature,
             std::initializer_list<Quadrature<ValueType>> flux_quadratures)
      : Base(geometry, approximator, volume_quadrature) {
    SetFluxes(flux_quadratures);
  }

  int GetNFluxes() const { return static_cast<int>(flux_.size()); }

  const ElementIntegrationData<ValueType>& GetFlux(int local_flux) const {
    ValidateLocalFlux(local_flux);
    return flux_[static_cast<size_t>(local_flux)];
  }

  ElementIntegrationData<ValueType>& GetFlux(int local_flux) {
    ValidateLocalFlux(local_flux);
    return flux_[static_cast<size_t>(local_flux)];
  }

  void SetFluxes(const Integrator<ValueType>* flux_integrators,
                 int n_fluxes) {
    MDECPP_VERIFY(n_fluxes >= 0, "Number of fluxes must be nonnegative");
    MDECPP_VERIFY(n_fluxes == 0 || flux_integrators != nullptr,
                  "Flux integrator pointer must be non-null");
    flux_.clear();
    flux_.reserve(static_cast<size_t>(n_fluxes));
    for (int i = 0; i < n_fluxes; ++i) {
      ElementIntegrationData<ValueType> data(flux_integrators[i]);
      data.SetValues(this->approximator_.GetBasis());
      flux_.push_back(data);
    }
  }

  void SetFluxes(const Quadrature<ValueType>* flux_quadratures,
                 int n_fluxes) {
    MDECPP_VERIFY(n_fluxes >= 0, "Number of fluxes must be nonnegative");
    MDECPP_VERIFY(n_fluxes == 0 || flux_quadratures != nullptr,
                  "Flux quadrature pointer must be non-null");
    flux_.clear();
    flux_.reserve(static_cast<size_t>(n_fluxes));
    for (int i = 0; i < n_fluxes; ++i) {
      ElementIntegrationData<ValueType> data(flux_quadratures[i]);
      data.SetValues(this->approximator_.GetBasis());
      flux_.push_back(data);
    }
  }

  void SetFluxes(std::initializer_list<Integrator<ValueType>> flux_integrators) {
    flux_.clear();
    flux_.reserve(flux_integrators.size());
    for (const auto& integrator : flux_integrators) {
      ElementIntegrationData<ValueType> data(integrator);
      data.SetValues(this->approximator_.GetBasis());
      flux_.push_back(data);
    }
  }

  void SetFluxes(std::initializer_list<Quadrature<ValueType>> flux_quadratures) {
    flux_.clear();
    flux_.reserve(flux_quadratures.size());
    for (const auto& quadrature : flux_quadratures) {
      ElementIntegrationData<ValueType> data(quadrature);
      data.SetValues(this->approximator_.GetBasis());
      flux_.push_back(data);
    }
  }

 private:
  std::vector<ElementIntegrationData<ValueType>> flux_;

  void ValidateLocalFlux(int local_flux) const {
    MDECPP_VERIFY(local_flux >= 0 && local_flux < GetNFluxes(),
                  "Local flux index is out of range");
  }
};

}  // namespace mdecpp

#endif  // MDECPP_FEM_ELEMENT_ELEMENT_H_
