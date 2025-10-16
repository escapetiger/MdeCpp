// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: algebra/eigen_api.h
// Author: Yi Cai
// ============================================================================

#ifndef ALGEBRA_EIGEN_H_
#define ALGEBRA_EIGEN_H_

#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>

#ifdef USE_EIGEN_MKL
#define EIGEN_USE_MKL_ALL
#include "mkl.h"
#ifdef USE_EIGEN_MKL_PARDISO
#include <Eigen/PardisoSupport>
#endif
#endif
#include <Eigen/Dense>
#include <Eigen/Sparse>

// Eigen Matrix/SparseMatrix IO (binary version)
namespace Eigen {
// https://stackoverflow.com/a/25389481/11927397
template <typename Matrix>
void WriteDenseMatrix(std::string filename, const Matrix &matrix) {
  std::ofstream out(filename,
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (out.is_open()) {
    typename Matrix::Index rows = matrix.rows(), cols = matrix.cols();
    out.write(reinterpret_cast<char *>(&rows), sizeof(typename Matrix::Index));
    out.write(reinterpret_cast<char *>(&cols), sizeof(typename Matrix::Index));
    out.write(reinterpret_cast<const char *>(matrix.data()),
              rows * cols *
                  static_cast<typename Matrix::Index>(
                      sizeof(typename Matrix::Scalar)));
    out.close();
  } else {
    std::cout << "Can not write to file: " << filename << std::endl;
  }
}

template <typename Matrix>
void ReadDenseMatrix(std::string filename, Matrix &matrix) {
  std::ifstream in(filename, std::ios::in | std::ios::binary);
  if (in.is_open()) {
    typename Matrix::Index rows = 0, cols = 0;
    in.read(reinterpret_cast<char *>(&rows), sizeof(typename Matrix::Index));
    in.read(reinterpret_cast<char *>(&cols), sizeof(typename Matrix::Index));
    matrix->resize(rows, cols);
    in.read(reinterpret_cast<char *>(matrix.data()),
            rows * cols *
                static_cast<typename Matrix::Index>(
                    sizeof(typename Matrix::Scalar)));
    in.close();
  } else {
    std::cout << "Can not open binary matrix file: " << filename << std::endl;
  }
}

// https://scicomp.stackexchange.com/a/21438
template <class SparseMatrix>
void WriteSparseMatrix(std::string filename, const SparseMatrix &matrix) {
  assert(matrix.isCompressed() == true);

  std::ofstream out(filename,
                    std::ios::binary | std::ios::out | std::ios::trunc);
  if (out.is_open()) {
    typename SparseMatrix::Index rows, cols, nnzs, outS, innS;
    typename SparseMatrix::Index size_index =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::Index));
    typename SparseMatrix::Index size_scalar =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::Scalar));
    typename SparseMatrix::Index size_storage_index =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::StorageIndex));

    rows = matrix.rows();
    cols = matrix.cols();
    nnzs = matrix.nonZeros();
    outS = matrix.outerSize();
    innS = matrix.innerSize();

    out.write(reinterpret_cast<const char *>(&rows), size_index);
    out.write(reinterpret_cast<const char *>(&cols), size_index);
    out.write(reinterpret_cast<const char *>(&nnzs), size_index);
    out.write(reinterpret_cast<const char *>(&outS), size_index);
    out.write(reinterpret_cast<const char *>(&innS), size_index);
    out.write(reinterpret_cast<const char *>(matrix.valuePtr()),
              size_scalar * nnzs);
    out.write(reinterpret_cast<const char *>(matrix.outerIndexPtr()),
              size_storage_index * (outS + 1));
    out.write(reinterpret_cast<const char *>(matrix.innerIndexPtr()),
              size_storage_index * nnzs);

    out.close();
  } else {
    std::cout << "Can not write to file: " << filename << std::endl;
  }
}

template <class SparseMatrix>
void ReadSparseMatrix(std::string filename, SparseMatrix &matrix) {
  // Bug: When the number of nonzero is 1,
  //      and it locates at the right bottom corner of the matrix, this routine
  //      fails!!!
  std::ifstream in(filename, std::ios::binary | std::ios::in);
  if (in.is_open()) {
    typename SparseMatrix::Index rows, cols, nnz, outS, innS;
    typename SparseMatrix::Index size_index =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::Index));
    typename SparseMatrix::Index size_scalar =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::Scalar));
    typename SparseMatrix::Index size_scalar_index =
        static_cast<typename SparseMatrix::Index>(
            sizeof(typename SparseMatrix::StorageIndex));

    in.read(reinterpret_cast<char *>(&rows), size_index);
    in.read(reinterpret_cast<char *>(&cols), size_index);
    in.read(reinterpret_cast<char *>(&nnz), size_index);
    in.read(reinterpret_cast<char *>(&outS), size_index);
    in.read(reinterpret_cast<char *>(&innS), size_index);

    matrix.resize(rows, cols);
    matrix.makeCompressed();
    matrix.resizeNonZeros(nnz);

    in.read(reinterpret_cast<char *>(matrix.valuePtr()), size_scalar * nnz);
    in.read(reinterpret_cast<char *>(matrix.outerIndexPtr()),
            size_scalar_index * (outS + 1));
    in.read(reinterpret_cast<char *>(matrix.innerIndexPtr()),
            size_scalar_index * nnz);

    matrix.finalize();
    in.close();
  } else {
    std::cout << "Can not open binary sparse matrix file: " << filename
              << std::endl;
  }
}
}  // namespace Eigen

namespace mde {

template <typename Scalar, int Options = Eigen::ColMajor>
using DenseVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Options>;

template <typename Scalar, int Size, int Options = Eigen::ColMajor>
using StaticDenseVector = Eigen::Matrix<Scalar, Size, 1, Options>;

template <typename Scalar, int Options = Eigen::ColMajor>
using DenseMatrix =
    Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Options>;

template <typename Scalar, int _Row, int _Col, int Options = Eigen::ColMajor>
using StaticDenseMatrix = Eigen::Matrix<Scalar, _Row, _Col, Options>;

template <typename Scalar, int Options = Eigen::ColMajor>
using SparseMatrix = Eigen::SparseMatrix<Scalar, Options>;

// sparse lapack
template <typename Scalar>
using SparseLU = Eigen::SparseLU<SparseMatrix<Scalar>>;

template <typename Scalar>
using SparseLLT = Eigen::SimplicialLLT<SparseMatrix<Scalar>>;

template <typename Scalar>
using SparseLDLT = Eigen::SimplicialLDLT<SparseMatrix<Scalar>>;

template <typename Scalar>
using SparseCG = Eigen::ConjugateGradient<SparseMatrix<Scalar>, Eigen::Upper>;

template <typename Scalar>
using SparseBiCGStab =
    Eigen::BiCGSTAB<SparseMatrix<Scalar>, Eigen::IdentityPreconditioner>;

#ifdef USE_EIGEN_MKL_PARDISO

template <typename Scalar>
using SparsePardisoLU = Eigen::PardisoLU<SparseMatrix<Scalar>>;

template <typename Scalar>
using SparsePardisoLLT = Eigen::PardisoLDLT<SparseMatrix<Scalar>>;

template <typename Scalar>
using SparsePardisoLDLT = Eigen::PardisoLDLT<SparseMatrix<Scalar>>;

#endif

enum SparseLinearSolverType {
  kNone = 0,      ///< empty
  kLU = 1,        ///< Eigen built-in: LU, Square
  kLLT = 2,       ///< Eigen built-in: LLt, SPD
  kLDLT = 3,      ///< Eigen built-in, SPD
  kCG = 4,        ///< Eigen built-in: conjugate gradient, SPD
  kBiCGStab = 5,  ///< Eigen built-in: stabilized bi-conjugate gradient, Square
#ifdef USE_EIGEN_MKL_PARDISO
  kPardisoLU = 6,    ///< Intel MKL Pardiso: LU, Square
  kPardisoLLT = 7,   ///< Intel MKL Pardiso: LLt, SPD
  kPardisoLDLT = 8,  ///< Intel MKL Pardiso: LDLt, SPD
#endif
};

template <typename Scalar>
class SparseLinearSolver {
 public:
  int type_;    ///< solver type
  int status_;  ///< solver status : 0 - not computed; 1 - computed
  SparseMatrix<Scalar> lhs_;    ///< LHS matrix
  DenseVector<Scalar> rhs_;     ///< RHS vector
  DenseVector<Scalar> result_;  ///< result vector
  std::string lhs_tmp_file_;    ///< LHS temporary file
  std::string rhs_tmp_file_;    ///< RHS temporary file

  explicit SparseLinearSolver(const int size, std::string lhs_tmp_file = "",
                              std::string rhs_tmp_file = "")
      : type_(kNone),
        status_(0),
        lhs_(size, size),
        rhs_(size),
        result_(size),
        lhs_tmp_file_(std::move(lhs_tmp_file)),
        rhs_tmp_file_(std::move(rhs_tmp_file)) {}

  virtual ~SparseLinearSolver() = default;

  void SetStatus(int st) { status_ = st; }
  void SetType(int tp) { type_ = tp; }
  void SaveLHS() { Eigen::WriteSparseMatrix(lhs_tmp_file_.c_str(), &lhs_); }
  void SaveRHS() { Eigen::WriteDenseMatrix(rhs_tmp_file_.c_str(), &rhs_); }

  virtual void SetType() = 0;
  virtual void Init() = 0;
  virtual void Compute() = 0;
  virtual void Solve() = 0;

 protected:
  bool CheckSymmetric() { return lhs_.isApprox(lhs_.transpose()); }
  bool CheckPostiveDefinite() {
    // check diagonal elements first
    if (!(lhs_.diagonal().array() > 0.).any()) {
      return false;
    }
    // try cholesky decomposition
#ifndef USE_EIGEN_MKL_PARDISO
    SparseLDLT<Scalar> check;
#else
    SparsePardisoLDLT<Scalar> check;
#endif
    check.compute(lhs_);
    return (check.info() == Eigen::Success);
  }
};

// direct method
template <typename Scalar>
class SparseDirect : public SparseLinearSolver<Scalar> {
 public:
  std::unique_ptr<SparseLU<Scalar>> lu_;
  std::unique_ptr<SparseLLT<Scalar>> llt_;
  std::unique_ptr<SparseLDLT<Scalar>> ldlt_;

  explicit SparseDirect(const int size)
      : SparseLinearSolver<Scalar>(size),
        lu_(nullptr),
        llt_(nullptr),
        ldlt_(nullptr) {}

  virtual ~SparseDirect() = default;

  void SetType() override;
  void Init() override;
  void Compute() override;
  void Solve() override;

 private:
  void ComputeLU();
  void ComputeLLT();
  void ComputeLDLT();
};

template <typename Scalar>
inline void SparseDirect<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kLDLT : kLU;
}

template <typename Scalar>
void SparseDirect<Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kLU:
      lu_.reset(new SparseLU<Scalar>);
      break;
    case kLLT:
      llt_.reset(new SparseLLT<Scalar>);
      break;
    case kLDLT:
      ldlt_.reset(new SparseLDLT<Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}

template <typename Scalar>
void SparseDirect<Scalar>::Compute() {
  if (1 == this->status_) {
    return;
  }

  switch (this->type_) {
    case kLU:
      ComputeLU();
      return;
    case kLLT:
      ComputeLLT();
      return;
    case kLDLT:
      ComputeLDLT();
      return;
  }
}

template <typename Scalar>
void SparseDirect<Scalar>::Solve() {
  switch (this->type_) {
    case kLU:
      this->result_ = lu_->solve(this->rhs_);
      return;
    case kLLT:
      this->result_ = llt_->solve(this->rhs_);
      return;
    case kLDLT:
      this->result_ = ldlt_->solve(this->rhs_);
      return;
  }
}

template <typename Scalar>
inline void SparseDirect<Scalar>::ComputeLU() {
  this->status_ = 1;
  lu_->compute(this->lhs_);
  if (lu_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
inline void SparseDirect<Scalar>::ComputeLLT() {
  this->status_ = 1;
  llt_->compute(this->lhs_);
  if (llt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
inline void SparseDirect<Scalar>::ComputeLDLT() {
  this->status_ = 1;
  ldlt_->compute(this->lhs_);
  if (ldlt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

// Krylov subspace method
template <typename Scalar>
class SparseKrylov : public SparseLinearSolver<Scalar> {
 public:
  std::unique_ptr<SparseCG<Scalar>> cg_;
  std::unique_ptr<SparseBiCGStab<Scalar>> bicg_;

  explicit SparseKrylov(const int size)
      : SparseLinearSolver<Scalar>(size), cg_(nullptr), bicg_(nullptr) {}

  virtual ~SparseKrylov() = default;

  void SetType() override;
  void Init() override;
  void Compute() override;
  void Solve() override;

 private:
  void ComputeCG();
  void ComputeBiCGStab();
};

template <typename Scalar>
inline void SparseKrylov<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kCG : kBiCGStab;
}

template <typename Scalar>
void SparseKrylov<Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kCG:
      cg_.reset(new SparseCG<Scalar>);
      break;
    case kBiCGStab:
      bicg_.reset(new SparseBiCGStab<Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}

template <typename Scalar>
void SparseKrylov<Scalar>::Compute() {
  if (1 == this->status_) {
    return;
  }
  switch (this->type_) {
    case kCG:
      ComputeCG();
      return;
    case kBiCGStab:
      ComputeBiCGStab();
      return;
  }
}

template <typename Scalar>
void SparseKrylov<Scalar>::Solve() {
  switch (this->type_) {
    case kCG:
      this->result_ = cg_->solve(this->rhs_);
      return;
    case kBiCGStab:
      this->result_ = bicg_->solve(this->rhs_);
      return;
  }
}

template <typename Scalar>
inline void SparseKrylov<Scalar>::ComputeCG() {
  this->status_ = 1;
  cg_->compute(this->lhs_);
  if (cg_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
inline void SparseKrylov<Scalar>::ComputeBiCGStab() {
  this->status_ = 1;
  bicg_->compute(this->lhs_);
  if (bicg_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

// parallelized direct method
#ifdef USE_EIGEN_MKL_PARDISO
template <typename Scalar>
class SparsePardisoDirect : public SparseLinearSolver<Scalar> {
 public:
  std::unique_ptr<SparsePardisoLU<Scalar>> plu_;
  std::unique_ptr<SparsePardisoLLT<Scalar>> pllt_;
  std::unique_ptr<SparsePardisoLDLT<Scalar>> pldlt_;

  explicit SparsePardisoDirect(const int size)
      : SparseLinearSolver<Scalar>(size),
        plu_(nullptr),
        pllt_(nullptr),
        pldlt_(nullptr) {}

  virtual ~SparsePardisoDirect() = default;

  void SetType() override;
  void Init() override;
  void Compute() override;
  void Solve() override;

 private:
  void ComputeLU();
  void ComputeLLT();
  void ComputeLDLT();
};

template <typename Scalar>
inline void SparsePardisoDirect<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kPardisoLDLT : kPardisoLU;
}

template <typename Scalar>
void SparsePardisoDirect<Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kPardisoLU:
      plu_.reset(new SparsePardisoLU<Scalar>);
      break;
    case kPardisoLLT:
      pllt_.reset(new SparsePardisoLLT<Scalar>);
      break;
    case kPardisoLDLT:
      pldlt_.reset(new SparsePardisoLDLT<Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}

template <typename Scalar>
void SparsePardisoDirect<Scalar>::Compute() {
  if (1 == this->status_) {
    return;
  }
  switch (this->type_) {
    case kPardisoLU:
      ComputeLU();
      return;
    case kPardisoLLT:
      ComputeLLT();
      return;
    case kPardisoLDLT:
      ComputeLDLT();
      return;
  }
}

template <typename Scalar>
void SparsePardisoDirect<Scalar>::Solve() {
  switch (this->type_) {
    case kPardisoLU:
      this->result_ = plu_->solve(this->rhs_);
      return;
    case kPardisoLLT:
      this->result_ = pllt_->solve(this->rhs_);
      return;
    case kPardisoLDLT:
      this->result_ = pldlt_->solve(this->rhs_);
      return;
  }
}

template <typename Scalar>
inline void SparsePardisoDirect<Scalar>::ComputeLU() {
  this->status_ = 1;
  plu_->compute(this->lhs_);
  if (plu_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
inline void SparsePardisoDirect<Scalar>::ComputeLLT() {
  this->status_ = 1;
  pllt_->compute(this->lhs_);
  if (pllt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
inline void SparsePardisoDirect<Scalar>::ComputeLDLT() {
  this->status_ = 1;
  pldlt_->compute(this->lhs_);
  if (pldlt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
#endif

template <typename Scalar>
void CArrayToDenseVector(const int size, const Scalar *src,
                         DenseVector<Scalar> &dest) {
  dest.resize(size);
  dest = Eigen::Map<DenseVector<Scalar>>(src, size);
}

template <typename Scalar, int Size>
void CArrayToDenseVector(Scalar (&src)[Size], DenseVector<Scalar> &dest) {
  dest.resize(Size);
  dest = Eigen::Map<DenseVector<Scalar>>(src, Size);
}

template <typename Scalar, int Size>
void CArrayToStaticDenseVector(Scalar (&src)[Size],
                               StaticDenseVector<Scalar, Size> &dest) {
  dest = Eigen::Map<StaticDenseVector<Scalar, Size>>(src, Size);
}

template <typename Scalar, int Rows, int Cols>
void CArrayToDenseMatrix(Scalar (&src)[Rows][Cols], DenseMatrix<Scalar> &dest) {
  dest.resize(Rows, Cols);
  for (int i = 0; i < Rows; ++i) {
    dest.row(i) = Eigen::Map<DenseVector<Scalar>>(src[i], Cols);
  }
}

template <typename Scalar, int Rows, int Cols>
void CArrayToStaticDenseMatrix(Scalar (&src)[Rows][Cols],
                               StaticDenseMatrix<Scalar, Rows, Cols> &dest) {
  for (int i = 0; i < Rows; ++i) {
    dest.row(i) = Eigen::Map<StaticDenseVector<Scalar, Cols>>(src[i], Cols);
  }
}

template <typename Scalar>
void DenseVectorToCArray(const int size, DenseVector<Scalar> &src,
                         Scalar *dest) {
  Eigen::Map<DenseVector<Scalar>>(dest, size) = src;
}

template <typename Scalar, int Size>
void DenseVectorToCArray(DenseVector<Scalar> &src, Scalar (&dest)[Size]) {
  Eigen::Map<DenseVector<Scalar>>(dest, Size) = src;
}

template <typename Scalar, int Size>
void StaticDenseVectorToCArray(StaticDenseVector<Scalar, Size> &src,
                               Scalar (&dest)[Size]) {
  Eigen::Map<StaticDenseVector<Scalar, Size>>(dest, Size) = src;
}

template <typename Scalar, int Rows, int Cols>
void DenseMatrixToCArray(DenseMatrix<Scalar> &src, Scalar (&dest)[Rows][Cols]) {
  for (int i = 0; i < Rows; ++i) {
    Eigen::Map<DenseVector<Scalar>>(dest[i], Cols) = src.row(i);
  }
}

template <typename Scalar, int Rows, int Cols>
void StaticDenseMatrixToCArray(StaticDenseMatrix<Scalar, Rows, Cols> &src,
                               Scalar (&dest)[Rows][Cols]) {
  for (int i = 0; i < Rows; ++i) {
    Eigen::Map<StaticDenseVector<Scalar, Cols>>(dest[i], Cols) = src.row(i);
  }
}

}  // namespace mde

#endif  // ALGEBRA_EIGEN_H_
