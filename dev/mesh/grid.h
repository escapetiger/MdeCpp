// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/grid.h
// Author: Yi Cai
// Date: 2025-07-04
// ============================================================================

#ifndef MESH_GRID_H_
#define MESH_GRID_H_

#include <array>
#include <vector>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <numeric>
#include "utils/globals.h"

namespace mde {

template <typename T>
class Grid {
 public:
  explicit Grid(const int ndims)
      : ndims_(ndims), resolution_(ndims), nodes_(ndims), centroids_(ndims) {}

  explicit Grid(const std::vector<int> &resolution)
      : ndims_(resolution.size()),
        resolution_(resolution),
        nodes_(resolution.size()),
        centroids_(resolution.size()) {}

  int NDims() const { return ndims_; }

  std::vector<int> &Resolution() { return resolution_; }
  const std::vector<int> &Resolution() const { return resolution_; }

  std::vector<T> &Centroids(int d) { return centroids_[d]; }
  const std::vector<T> &Centroids(int d) const { return centroids_[d]; }

  std::vector<T> &Nodes(int d) { return nodes_[d]; }
  const std::vector<T> &Nodes(int d) const { return nodes_[d]; }

  virtual void Print(std::ostream &os = mde::mout) const {
    os << ndims_ << "D Grid Information:\n";

    for (int d = 0; d < ndims_; ++d) {
      os << "  Dimension " << d << ":\n";
      os << "    Resolution: " << resolution_[d] << "\n";

      os << "    Nodes: ";
      for (size_t i = 0; i < nodes_[d].size(); ++i) {
        MdePrint(os, nodes_[d][i]);
        if (i < nodes_[d].size() - 1) os << ", ";
      }
      os << "\n";

      os << "    Centroids: ";
      for (size_t i = 0; i < centroids_[d].size(); ++i) {
        MdePrint(os, centroids_[d][i]);
        if (i < centroids_[d].size() - 1) os << ", ";
      }
      os << "\n";
    }
  }

 protected:
  int ndims_;
  std::vector<int> resolution_;
  std::vector<std::vector<T>> nodes_;
  std::vector<std::vector<T>> centroids_;

  void UpdateCentroids() {
    for (int d = 0; d < ndims_; ++d) {
      centroids_[d].resize(resolution_[d]);
      for (int i = 0; i < resolution_[d]; ++i) {
        centroids_[d][i] = (nodes_[d][i] + nodes_[d][i + 1]) * 0.5;
      }
    }
  }
};

template <typename T>
class UniformGrid : public Grid<T> {
 public:
  UniformGrid(const std::vector<int> &resolution, const std::vector<T> &bbox)
      : Grid<T>(resolution), spacings_(resolution.size()) {
    for (int d = 0; d < resolution.size(); ++d) {
      spacings_[d] = (bbox[2 * d + 1] - bbox[2 * d]) / resolution[d];
      this->nodes_[d].resize(resolution[d] + 1);
      for (int i = 0; i <= resolution[d]; ++i) {
        this->nodes_[d][i] = bbox[2 * d] + i * spacings_[d];
      }
    }
    this->UpdateCentroids();
  }

  std::vector<T> &Spacings() { return spacings_; }
  const std::vector<T> &Spacings() const { return spacings_; }

  void Print(std::ostream &os = mde::mout) const override {
    Grid<T>::Print(os);
    os << "  Spacings: ";
    for (int d = 0; d < this->ndims_; ++d) {
      MdePrint(os, spacings_[d]);
      if (d < this->ndims_ - 1) os << ", ";
    }
    os << "\n";
  }

 private:
  std::vector<T> spacings_;
};

template <typename T>
class NonUniformGrid : public Grid<T> {
 public:
  explicit NonUniformGrid(const std::vector<std::vector<T>> &nodes)
      : Grid<T>(nodes.size()), spacings_(nodes.size()) {
    this->nodes_ = nodes;
    for (int d = 0; d < this->ndims_; ++d) {
      this->resolution_[d] = nodes[d].size() - 1;
      spacings_[d].resize(this->resolution_[d]);
      for (int i = 0; i < this->resolution_[d]; ++i) {
        spacings_[d][i] = nodes[d][i + 1] - nodes[d][i];
      }
    }
    this->UpdateCentroids();
  }

  std::vector<std::vector<T>> &Spacings() { return spacings_; }
  const std::vector<std::vector<T>> &Spacings() const { return spacings_; }

  void Print(std::ostream &os = mde::mout) const override {
    Grid<T>::Print(os);
    for (int d = 0; d < this->ndims_; ++d) {
      os << "    Spacings: ";
      for (int i = 0; i < spacings_[d].size(); ++i) {
        MdePrint(os, spacings_[d][i]);
        if (i < spacings_[d].size() - 1) os << ", ";
      }
      os << "\n";
    }
  }

 private:
  std::vector<std::vector<T>> spacings_;
};

}  // namespace mde

#endif  // MESH_GRID_H_
