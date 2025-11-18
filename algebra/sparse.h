// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/sparse.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SPARSE_H_
#define MDECPP_SPARSE_H_

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <vector>

#include "generic/concepts.h"

namespace mdecpp {

/******************************************************************
 * Helper struct for defining a connectivity graph.
 ******************************************************************/
struct Connection {
  int from, to;
  Connection() = default;
  Connection(int from, int to) : from(from), to(to) {}

  bool operator==(const Connection& rhs) const {
    return (from == rhs.from) && (to == rhs.to);
  }
  bool operator<(const Connection& rhs) const {
    return (from == rhs.from) ? (to < rhs.to) : (from < rhs.from);
  }
};

/******************************************************************
 * Sparse Connectivity Graph.
 * Table stores the connectivity of elements of TYPE I to
 * elements of TYPE II, for example, it may be Element-To-Face
 * connectivity table, etc.
 *
 * For instance, suppose that there is an adjacent matrix
 *       0 1 2 3 4
 *     ---------
 *   0 | 0 0 0 0 0
 *   1 | 0 1 1 0 0
 *   2 | 0 1 0 1 0
 *   3 | 0 0 1 0 0
 *   4 | 0 0 0 1 0
 *   5 | 0 0 0 0 1
 * The table looks
 *  I : [0, 0, 2, 4, 5, 6, 7]
 *  J : [1, 2, 1, 3, 2, 3, 4]
 * Each component of I denotes the number of nonzero entries of
 * the first i rows, while that of J is the column index.
 *
 * For usage, there are three methods:
 * 1. Given the number of elements of TYPE I and maximal number of
 *    connections for each element, use Init() + Set().
 * 2. Given the number of elements of TYPE I and total number of
 *    connections in graph, use SetSize() + Connect().
 * 3. Given a list of connections, use MakeFromList().
 ******************************************************************/
class Topology {
 private:
  int size_i_;
  std::vector<int> I_;
  std::vector<int> J_;

 public:
  Topology() : size_i_(0), I_(), J_() {}

  // Inialize graph with @ni the number of element I and @m capacity of each
  // row.
  void Init(int ni, int m);

  // Set size of graph, namely, call SetSizeI(ni) and SetSizeJ(nj).
  void SetSize(int ni, int nj);

  // Add a connection from i to j.
  /******************************************************************
   * @note The array I is unchanged when calling this function.
   ******************************************************************/
  void Set(int i, int j);

  // Insert a connection from i to j.
  /******************************************************************
   * @note The array I is changed dynamically when calling this function.
   ******************************************************************/
  void Connect(int i, int j);

  // Make graph by a list of connections.
  void MakeFromList(int ni, const std::vector<Connection>& list);

  // Finalize the graph initialization.
  /******************************************************************
   * The function may be called only once, after the graph has been
   * initialized. The main target is to compress array J by erasing -1's.
   ******************************************************************/
  void Finalize();

  // Return size of array I, i.e., number of elements of TYPE I.
  int SizeI() const { return size_i_; }

  // Return size of array J, i.e., number of connections from elements of TYPE I
  // to elements of TYPE II.
  int SizeJ() const { return I_[size_i_]; }

  // Return number of elements of TYPE II.
  int SizeII() const;

  // Return number of connections starting from element i of TYPE I.
  int RowSize(int i) const { return I_[i + 1] - I_[i]; }

  // Return data of array I.
  int* GetDataI() { return I_.data(); }
  const int* GetDataI() const { return I_.data(); }

  // Return data of array J.
  int* GetDataJ() { return J_.data(); }
  const int* GetDataJ() const { return J_.data(); }

  // Return data of row i.
  int* GetDataRow(int i) { return J_.data() + I_[i]; }
  const int* GetDataRow(int i) const { return J_.data() + I_[i]; }

  // Return connections starting from element i of TYPE I.
  std::vector<int> GetRow(int i) const {
    return std::vector<int>(J_.begin() + I_[i], J_.begin() + I_[i + 1]);
  }

  // Find operation.
  /** Returns index of the connection between element i of TYPE I and
      element j of TYPE II. If there is no connection between element i
      and element j established in the table, then the return value is -1. */
  int Find(int i, int j) const;

  // Clear graph.
  void Clear();

  // Print graph in matrix form.
  void Print(std::ostream& out = std::cout) const;

  // Print graph in CSR form.
  void PrintCSR(std::ostream& out = std::cout) const;

 private:
  // Set size of array I and fill it with zeros.
  void SetSizeI(int ni);

  // Set size of array J and fill it with -1's.
  void SetSizeJ(int nj);
};

/******************************************************************
 * Make transpose of graph G, namely extract connectivity graph.
 *
 * Suppose that there is a connectivity graph for connections
 * from element of TYPE I to element of TYPE II. This function
 * will make a connectivity graph for connections from element
 * of TYPE II to element of TYPE I.
 ******************************************************************/
void Transpose(const Topology& G, Topology* Gt);

void Topology::Init(int ni, int m) {
  SetSizeI(ni);

  I_[0] = 0;
  for (int k = 1; k < size_i_ + 1; k++) {
    I_[k] = I_[k - 1] + m;
  }

  J_.resize(I_[size_i_]);
  std::fill(J_.begin(), J_.end(), -1);
}

void Topology::Set(int i, int j) {
  for (int k = I_[i]; k < I_[i + 1]; k++) {
    if (J_[k] == -1) {
      J_[k] = j;
      return;
    }
  }
  throw std::runtime_error("overflow");
}

void Topology::SetSize(int ni, int nj) {
  SetSizeI(ni);
  SetSizeJ(nj);
}

void Topology::Connect(int i, int j) {
  for (int k = i + 1; k < size_i_ + 1; k++) {
    I_[k]++;
  }

  Set(i, j);
}

void Topology::MakeFromList(int ni, const std::vector<Connection>& list) {
  Clear();

  SetSizeI(ni);
  J_.resize(list.size());

  for (int i = 0, k = 0; i <= size_i_; ++i) {
    I_[i] = k;
    auto compare = [=](Connection conn) { return conn.from == i; };
    for (auto it = list.begin(); it != list.end();) {
      it = std::find_if(it, list.end(), compare);
      if (it != list.end()) {
        J_[k] = it->to;
        k++;
        it++;
      }
    }
  }
}

void Topology::Finalize() {
  int nnz = 0;
  for (int i = 0; i < I_[size_i_]; ++i) {
    if (J_[i] != -1) {
      nnz++;
    }
  }

  if (nnz != I_[size_i_]) {
    std::vector<int> NewJ;
    NewJ.reserve(nnz);

    int n = 0, NewI = 0;
    for (int i = 0; i < size_i_; ++i) {
      for (int j = I_[i]; j < I_[i + 1]; ++j) {
        if (J_[j] == -1) {
          break;
        }
        NewJ.push_back(J_[j]);
        n++;
      }
      I_[i] = NewI;
      NewI = n;
    }
    I_[size_i_] = n;

    J_ = NewJ;
  }
}

int Topology::SizeII() const {
  int width = -1, nnz = I_[size_i_];
  for (int k = 0; k < nnz; k++) {
    if (J_[k] > width) {
      width = J_[k];
    }
  }
  return width + 1;
}

int Topology::Find(int i, int j) const {
  for (int it = I_[i]; it < I_[i + 1]; it++) {
    if (J_[it] == j) {
      return it;
    }
  }
  return -1;
}

void Topology::Clear() {
  size_i_ = 0;
  I_.clear();
  I_.resize(0);
  J_.clear();
  J_.resize(0);
}

void Topology::Print(std::ostream& out) const {
  const int width = 4;
  int i, j;

  for (i = 0; i < size_i_; ++i) {
    out << "[row " << i << "]\n";
    for (j = I_[i]; j < I_[i + 1]; ++j) {
      out << std::setw(9) << J_[j];
      if (!((j + 1 - I_[i]) % width)) {
        out << '\n';
      }
    }
    if ((j - I_[i]) % width) {
      out << '\n';
    }
  }
}

void Topology::PrintCSR(std::ostream& out) const {
  out << "size of I = " << size_i_ << '\n';
  out << "I = ";
  for (auto const& i : I_) {
    out << ' ' << i;
  }
  out << '\n';

  out << "size of J = " << I_[size_i_] << '\n';
  out << "J = ";
  for (auto const& j : J_) {
    out << ' ' << j;
  }
  out << '\n';
}

void Topology::SetSizeI(int ni) {
  size_i_ = ni;
  I_.resize(size_i_ + 1);
  std::fill(I_.begin(), I_.end(), 0);
}

void Topology::SetSizeJ(int nj) {
  J_.resize(nj);
  std::fill(J_.begin(), J_.end(), -1);
}

void Transpose(const Topology& G, Topology* Gt) {
  const int* i_G = G.GetDataI();
  const int* j_G = G.GetDataJ();
  const int nrows_G = G.SizeI();
  const int ncols_G = G.SizeII();
  const int nnz_G = i_G[nrows_G];

  Gt->SetSize(ncols_G, nnz_G);

  int* i_Gt = Gt->GetDataI();
  int* j_Gt = Gt->GetDataJ();

  for (int i = 0; i <= ncols_G; ++i) {
    i_Gt[i] = 0;
  }
  for (int i = 0; i < nnz_G; ++i) {
    i_Gt[j_G[i] + 1]++;
  }
  for (int i = 1; i < ncols_G; ++i) {
    i_Gt[i + 1] += i_Gt[i];
  }

  for (int i = 0; i < nrows_G; ++i) {
    for (int j = i_G[i]; j < i_G[i + 1]; ++j) {
      j_Gt[i_Gt[j_G[j]]++] = i;
    }
  }
  for (int i = ncols_G; i > 0; --i) {
    i_Gt[i] = i_Gt[i - 1];
  }
  i_Gt[0] = 0;

  Gt->Finalize();
}

}  // namespace mdecpp

#endif  // MDECPP_SPARSE_H_
