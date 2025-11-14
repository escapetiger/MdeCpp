// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/algebra/eigen.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_EIGEN_H_
#define MDECPP_EIGEN_H_

#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include "../generic/globals.h"
#include "../generic/error.h"
#include "../generic/marray.h"
#include "../generic/mspan.h"

#ifdef MDECPP_USE_MKL
#define EIGEN_USE_MKL_ALL
#include "mkl.h"
#ifdef MDECPP_MKL_USE_parallel
#include <Eigen/PardisoSupport>
#endif
#endif
#include <Eigen/Dense>
#include <Eigen/Sparse>

// Eigen Matrix/SparseMatrix IO (binary version)
namespace Eigen {

// https://stackoverflow.com/a/25389481/11927397
template <class Matrix>
void WriteDenseMatrix(std::string filename, const Matrix& matrix) {
  std::ofstream out(filename,
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (out.is_open()) {
    typename Matrix::Index rows = matrix.rows(), cols = matrix.cols();
    out.write(reinterpret_cast<char*>(&rows), sizeof(typename Matrix::Index));
    out.write(reinterpret_cast<char*>(&cols), sizeof(typename Matrix::Index));
    out.write(reinterpret_cast<const char*>(matrix.data()),
              rows * cols *
                  static_cast<typename Matrix::Index>(
                      sizeof(typename Matrix::Scalar)));
    out.close();
  } else {
    MDECPP_ABORT("Can not write to file: " << filename);
  }
}

template <class Matrix>
void ReadDenseMatrix(std::string filename, Matrix& matrix) {
  std::ifstream in(filename, std::ios::in | std::ios::binary);
  if (in.is_open()) {
    typename Matrix::Index rows = 0, cols = 0;
    in.read(reinterpret_cast<char*>(&rows), sizeof(typename Matrix::Index));
    in.read(reinterpret_cast<char*>(&cols), sizeof(typename Matrix::Index));
    matrix->resize(rows, cols);
    in.read(reinterpret_cast<char*>(matrix.data()),
            rows * cols *
                static_cast<typename Matrix::Index>(
                    sizeof(typename Matrix::Scalar)));
    in.close();
  } else {
    MDECPP_ABORT("Can not open binary matrix file: " << filename);
  }
}

// https://scicomp.stackexchange.com/a/21438
template <class SparseMatrix>
void WriteSparseMatrix(std::string filename, const SparseMatrix& matrix) {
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

    out.write(reinterpret_cast<const char*>(&rows), size_index);
    out.write(reinterpret_cast<const char*>(&cols), size_index);
    out.write(reinterpret_cast<const char*>(&nnzs), size_index);
    out.write(reinterpret_cast<const char*>(&outS), size_index);
    out.write(reinterpret_cast<const char*>(&innS), size_index);
    out.write(reinterpret_cast<const char*>(matrix.valuePtr()),
              size_scalar * nnzs);
    out.write(reinterpret_cast<const char*>(matrix.outerIndexPtr()),
              size_storage_index * (outS + 1));
    out.write(reinterpret_cast<const char*>(matrix.innerIndexPtr()),
              size_storage_index * nnzs);

    out.close();
  } else {
    MDECPP_ABORT("Can not write to file: " << filename);
  }
}

template <class SparseMatrix>
void ReadSparseMatrix(std::string filename, SparseMatrix& matrix) {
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

    in.read(reinterpret_cast<char*>(&rows), size_index);
    in.read(reinterpret_cast<char*>(&cols), size_index);
    in.read(reinterpret_cast<char*>(&nnz), size_index);
    in.read(reinterpret_cast<char*>(&outS), size_index);
    in.read(reinterpret_cast<char*>(&innS), size_index);

    matrix.resize(rows, cols);
    matrix.makeCompressed();
    matrix.resizeNonZeros(nnz);

    in.read(reinterpret_cast<char*>(matrix.valuePtr()), size_scalar * nnz);
    in.read(reinterpret_cast<char*>(matrix.outerIndexPtr()),
            size_scalar_index * (outS + 1));
    in.read(reinterpret_cast<char*>(matrix.innerIndexPtr()),
            size_scalar_index * nnz);

    matrix.finalize();
    in.close();
  } else {
    MDECPP_ABORT("Can not open binary sparse matrix file: " << filename);
  }
}

}  // namespace Eigen

namespace mdecpp {

// ============================================================================
// Eigen Type Aliases
// ============================================================================

/// @brief Default Eigen storage order based on MdeCpp's DefaultLayout
/// LayoutLeft (column-major) → Eigen::ColMajor
/// LayoutRight (row-major) → Eigen::RowMajor
constexpr int kDefaultEigenOptions = std::is_same_v<DefaultLayout, LayoutLeft>
                                         ? Eigen::ColMajor
                                         : Eigen::RowMajor;

/// @brief Eigen dynamic-size vector (column vector)
template <typename Scalar, int Options = kDefaultEigenOptions>
using EDVector = Eigen::Matrix<Scalar, Eigen::Dynamic, 1, Options>;

/// @brief Eigen static-size vector (column vector)
template <typename Scalar, int Size, int Options = kDefaultEigenOptions>
using ESVector = Eigen::Matrix<Scalar, Size, 1, Options>;

/// @brief Eigen dynamic-size matrix
template <typename Scalar, int Options = kDefaultEigenOptions>
using EDMatrix = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, Options>;

/// @brief Eigen static-size matrix
template <typename Scalar, int Row, int Col, int Options = kDefaultEigenOptions>
using ESMatrix = Eigen::Matrix<Scalar, Row, Col, Options>;

template <typename Scalar, int Options = kDefaultEigenOptions>
using SpMatrix = Eigen::SparseMatrix<Scalar, Options>;

// sparse lapack
template <typename Scalar>
using SpLU = Eigen::SparseLU<SpMatrix<Scalar>>;

template <typename Scalar>
using SpLLT = Eigen::SimplicialLLT<SpMatrix<Scalar>>;

template <typename Scalar>
using SpLDLT = Eigen::SimplicialLDLT<SpMatrix<Scalar>>;

template <typename Scalar>
using SpCG = Eigen::ConjugateGradient<SpMatrix<Scalar>, Eigen::Upper>;

template <typename Scalar>
using SpBiCGStab =
    Eigen::BiCGSTAB<SpMatrix<Scalar>, Eigen::IdentityPreconditioner>;

#ifdef MKL_USE_parallel

template <typename Scalar>
using SpPardisoLU = Eigen::PardisoLU<SpMatrix<Scalar>>;

template <typename Scalar>
using SpPardisoLLT = Eigen::PardisoLDLT<SpMatrix<Scalar>>;

template <typename Scalar>
using SpPardisoLDLT = Eigen::PardisoLDLT<SpMatrix<Scalar>>;

#endif

enum SpLinearSolverType {
  kNone = 0,      ///< empty
  kLU = 1,        ///< Eigen built-in: LU, Square
  kLLT = 2,       ///< Eigen built-in: LLt, SPD
  kLDLT = 3,      ///< Eigen built-in, SPD
  kCG = 4,        ///< Eigen built-in: conjugate gradient, SPD
  kBiCGStab = 5,  ///< Eigen built-in: stabilized bi-conjugate gradient, Square
#ifdef MKL_USE_parallel
  kPardisoLU = 6,    ///< Intel MKL Pardiso: LU, Square
  kPardisoLLT = 7,   ///< Intel MKL Pardiso: LLt, SPD
  kPardisoLDLT = 8,  ///< Intel MKL Pardiso: LDLt, SPD
#endif
};

enum SpLinearSolverStatus : unsigned {
  kInitialized = 1 << 0,  ///< solver is initialized
  kComputed = 1 << 1,     ///< matrix is factorized
};

template <typename Scalar>
class SpLinearSolver {
 public:
  int type_;                  ///< solver type
  int status_;                ///< solver status
  SpMatrix<Scalar> lhs_;      ///< LHS matrix
  EDVector<Scalar> rhs_;      ///< RHS vector
  EDVector<Scalar> result_;   ///< result vector
  std::string lhs_tmp_file_;  ///< LHS temporary file
  std::string rhs_tmp_file_;  ///< RHS temporary file

  explicit SpLinearSolver(const int size, std::string lhs_tmp_file = "",
                          std::string rhs_tmp_file = "")
      : type_(kNone),
        status_(0),
        lhs_(size, size),
        rhs_(size),
        result_(size),
        lhs_tmp_file_(std::move(lhs_tmp_file)),
        rhs_tmp_file_(std::move(rhs_tmp_file)) {}

  virtual ~SpLinearSolver() = default;

  bool IsComputed() const { return status_ & kComputed; }
  bool IsInitialized() const { return status_ & kInitialized; }
  void SetType(int tp) { type_ = tp; }
  void SaveLHS() { Eigen::WriteSparseMatrix(lhs_tmp_file_.c_str(), &lhs_); }
  void SaveRHS() { Eigen::WriteDenseMatrix(rhs_tmp_file_.c_str(), &rhs_); }

  virtual void SetType() { throw std::runtime_error("undefined"); }
  virtual void Init() { throw std::runtime_error("undefined"); }
  virtual void Compute() { throw std::runtime_error("undefined"); }
  virtual void Solve() { throw std::runtime_error("undefined"); }

 protected:
  bool CheckSymmetric() { return lhs_.isApprox(lhs_.transpose()); }
  bool CheckPostiveDefinite() {
    // check diagonal elements first
    if (!(lhs_.diagonal().array() > 0.).any()) {
      return false;
    }
    // try cholesky decomposition
#ifndef MKL_USE_parallel
    SpLDLT<Scalar> check;
#else
    SpPardisoLDLT<Scalar> check;
#endif
    check.compute(lhs_);
    return (check.info() == Eigen::Success);
  }
};

// direct method
template <typename Scalar>
class SpDirect : public SpLinearSolver<Scalar> {
 public:
  SpLU<Scalar>* lu_;
  SpLLT<Scalar>* llt_;
  SpLDLT<Scalar>* ldlt_;

  explicit SpDirect(const int size)
      : SpLinearSolver<Scalar>(size),
        lu_(nullptr),
        llt_(nullptr),
        ldlt_(nullptr) {}

  virtual ~SpDirect() {
    delete lu_;
    delete llt_;
    delete ldlt_;
  }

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
void SpDirect<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kLDLT : kLU;
}
template <typename Scalar>
void SpDirect<Scalar>::Init() {
  if (this->IsInitialized()) return;

  switch (this->type_) {
    case kLU:
      lu_ = new SpLU<Scalar>;
      break;
    case kLLT:
      llt_ = new SpLLT<Scalar>;
      break;
    case kLDLT:
      ldlt_ = new SpLDLT<Scalar>;
      break;
    default:
      MDECPP_ABORT("invalid sparse linear solver type");
  }
  this->status_ |= kInitialized;
}
template <typename Scalar>
void SpDirect<Scalar>::Compute() {
  if (this->IsComputed()) return;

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
void SpDirect<Scalar>::Solve() {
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
void SpDirect<Scalar>::ComputeLU() {
  this->status_ |= kComputed;
  lu_->compute(this->lhs_);

  MDECPP_VERIFY(lu_->info() == Eigen::Success, "precomputation failed");
}

template <typename Scalar>
void SpDirect<Scalar>::ComputeLLT() {
  this->status_ |= kComputed;
  llt_->compute(this->lhs_);
  MDECPP_VERIFY(llt_->info() == Eigen::Success, "precomputation failed");
}

template <typename Scalar>
void SpDirect<Scalar>::ComputeLDLT() {
  this->status_ |= kComputed;
  ldlt_->compute(this->lhs_);
  MDECPP_VERIFY(ldlt_->info() == Eigen::Success, "precomputation failed");
}

// Krylov subspace method
template <typename Scalar>
class SpKrylov : public SpLinearSolver<Scalar> {
 public:
  SpCG<Scalar>* cg_;
  SpBiCGStab<Scalar>* bicg_;

  explicit SpKrylov(const int size)
      : SpLinearSolver<Scalar>(size), cg_(nullptr), bicg_(nullptr) {}

  virtual ~SpKrylov() {
    delete cg_;
    delete bicg_;
  }

  void SetType() override;
  void Init() override;
  void Compute() override;
  void Solve() override;

 private:
  void ComputeCG();
  void ComputeBiCGStab();
};
template <typename Scalar>
void SpKrylov<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kCG : kBiCGStab;
}
template <typename Scalar>
void SpKrylov<Scalar>::Init() {
  if (this->IsInitialized()) return;

  switch (this->type_) {
    case kCG:
      cg_ = new SpCG<Scalar>;
      break;
    case kBiCGStab:
      bicg_ = new SpBiCGStab<Scalar>;
      break;
    default:
      MDECPP_ABORT("invalid sparse linear solver type");
  }
  this->status_ |= kInitialized;
}
template <typename Scalar>
void SpKrylov<Scalar>::Compute() {
  if (this->IsComputed()) return;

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
void SpKrylov<Scalar>::Solve() {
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
void SpKrylov<Scalar>::ComputeCG() {
  this->status_ |= kComputed;
  cg_->compute(this->lhs_);
  if (cg_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

template <typename Scalar>
void SpKrylov<Scalar>::ComputeBiCGStab() {
  this->status_ |= kComputed;
  bicg_->compute(this->lhs_);
  MDECPP_VERIFY(bicg_->info() == Eigen::Success, "precomputation failed");
}

// parallelized direct method
#ifdef MKL_USE_parallel
template <typename Scalar>
class SpPardisoDirect : public SpLinearSolver<Scalar> {
 public:
  SpPardisoLU<Scalar>* plu_;
  SpPardisoLLT<Scalar>* pllt_;
  SpPardisoLDLT<Scalar>* pldlt_;

  explicit SpPardisoDirect(const int size)
      : SparseLinearSolver<Scalar>(size),
        plu_(nullptr),
        pllt_(nullptr),
        pldlt_(nullptr) {}

  virtual ~SpPardisoDirect() {
    delete plu_;
    delete pllt_;
    delete pldlt_;
  }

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
void SpPardisoDirect<Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kPardisoLDLT : kPardisoLU;
}

template <typename Scalar>
void SpPardisoDirect<Scalar>::Init() {
  if (this->IsInitialized()) return;

  this->status_ = 0;
  switch (this->type_) {
    case kPardisoLU:
      plu_ = new SpPardisoLU<Scalar>;
      break;
    case kPardisoLLT:
      pllt_ = new SpPardisoLLT<Scalar>;
      break;
    case kPardisoLDLT:
      pldlt_ = new SpPardisoLDLT<Scalar>;
      break;
    default:
      MDECPP_ABORT("invalid sparse linear solver type");
  }
  this->status_ |= kInitialized;
}

template <typename Scalar>
void SpPardisoDirect<Scalar>::Compute() {
  if (this->IsComputed()) return;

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
void SpPardisoDirect<Scalar>::Solve() {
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
void SpPardisoDirect<Scalar>::ComputeLU() {
  this->status_ |= kComputed;
  plu_->compute(this->lhs_);
  MDECPP_VERIFY(plu_->info() == Eigen::Success, "precomputation failed");
}
template <typename Scalar>
void SpPardisoDirect<Scalar>::ComputeLLT() {
  this->status_ |= kComputed;
  pllt_->compute(this->lhs_);
  MDECPP_VERIFY(pllt_->info() == Eigen::Success, "precomputation failed");
}

template <typename Scalar>
void SpPardisoDirect<Scalar>::ComputeLDLT() {
  this->status_ |= kComputed;
  pldlt_->compute(this->lhs_);
  MDECPP_VERIFY(pldlt_->info() == Eigen::Success, "precomputation failed");
}

#endif

template <typename Scalar, int Size>
void CVectorToEigen(Scalar (&src)[Size], EDVector<Scalar>& dest) {
  dest.resize(Size);
  dest = Eigen::Map<EDVector<Scalar>>(src, Size);
}

template <typename Scalar, int Size>
void CVectorToEigen(Scalar (&src)[Size], ESVector<Scalar, Size>& dest) {
  dest = Eigen::Map<ESVector<Scalar, Size>>(src, Size);
}

template <typename Scalar, int Rows, int Cols>
void CMatrixToEigen(Scalar (&src)[Rows][Cols], EDMatrix<Scalar>& dest) {
  dest.resize(Rows, Cols);
  for (int i = 0; i < Rows; ++i) {
    dest.row(i) = Eigen::Map<EDVector<Scalar>>(src[i], Cols);
  }
}

template <typename Scalar, int Rows, int Cols>
void CMatrixToEigen(Scalar (&src)[Rows][Cols],
                    ESMatrix<Scalar, Rows, Cols>& dest) {
  for (int i = 0; i < Rows; ++i) {
    dest.row(i) = Eigen::Map<ESVector<Scalar, Cols>>(src[i], Cols);
  }
}

template <typename Scalar, int Size>
void CVectorFromEigen(EDVector<Scalar>& src, Scalar (&dest)[Size]) {
  MDECPP_VERIFY(src.size() >= Size,
                "invalid copy from eigen vector to plain array");
  Eigen::Map<EDVector<Scalar>>(dest, Size) = src;
}

template <typename Scalar, int Size>
void CVectorFromEigen(ESVector<Scalar, Size>& src, Scalar (&dest)[Size]) {
  Eigen::Map<ESVector<Scalar, Size>>(dest, Size) = src;
}

template <typename Scalar, int Rows, int Cols>
void CMatrixFromEigen(EDMatrix<Scalar>& src, Scalar (&dest)[Rows][Cols]) {
  MDECPP_VERIFY(src.rows() >= Rows && src.cols() >= Cols,
                "invalid copy from eigen matrix to nested plain array");
  for (int i = 0; i < Rows; ++i) {
    Eigen::Map<EDVector<Scalar>>(dest[i], Cols) = src.row(i);
  }
}

template <typename Scalar, int Rows, int Cols>
void CMatrixFromEigen(ESMatrix<Scalar, Rows, Cols>& src,
                      Scalar (&dest)[Rows][Cols]) {
  for (int i = 0; i < Rows; ++i) {
    Eigen::Map<ESVector<Scalar, Cols>>(dest[i], Cols) = src.row(i);
  }
}

/// @brief Convert MdeCpp DVector to Eigen EDVector (zero-copy via Map)
/// @param src Source MdeCpp DVector
/// @param dest Destination Eigen EDVector (will be resized and mapped)
template <typename T>
void DVectorToEigen(const DVector<T>& src, EDVector<T>& dest) {
  dest.resize(src.GetSize());
  dest = Eigen::Map<const EDVector<T>>(src.Read(), src.GetSize());
}

/// @brief Convert MdeCpp SVector to Eigen ESVector (zero-copy via Map)
/// @param src Source MdeCpp SVector
/// @param dest Destination Eigen ESVector (mapped to source data)
template <typename T, int N>
void SVectorToEigen(const SVector<T, N>& src, ESVector<T, N>& dest) {
  dest = Eigen::Map<const ESVector<T, N>>(src.Read());
}

/// @brief Convert MdeCpp DMatrix to Eigen EDMatrix (zero-copy via Map)
/// @param src Source MdeCpp DMatrix
/// @param dest Destination Eigen EDMatrix (will be resized and mapped)
template <typename T>
void DMatrixToEigen(const DMatrix<T>& src, EDMatrix<T>& dest) {
  auto shape = src.GetShape();
  dest.resize(shape[0], shape[1]);
  dest = Eigen::Map<const EDMatrix<T>>(src.Read(), shape[0], shape[1]);
}

/// @brief Convert MdeCpp SMatrix to Eigen ESMatrix (zero-copy via Map)
/// @param src Source MdeCpp SMatrix
/// @param dest Destination Eigen ESMatrix (mapped to source data)
template <typename T, int M, int N>
void SMatrixToEigen(const SMatrix<T, M, N>& src, ESMatrix<T, M, N>& dest) {
  dest = Eigen::Map<const ESMatrix<T, M, N>>(src.Read());
}

/// @brief Convert Eigen EDVector to MdeCpp DVector (copy)
/// @param src Source Eigen EDVector
/// @param dest Destination MdeCpp DVector (will be resized)
template <typename T>
void DVectorFromEigen(const EDVector<T>& src, DVector<T>& dest) {
  dest.SetShape(DShape<1>(src.size()));
  T* dest_ptr = dest.ReadWrite();
  for (int i = 0; i < src.size(); ++i) {
    dest_ptr[i] = src(i);
  }
}

/// @brief Convert Eigen ESVector to MdeCpp SVector (copy)
/// @param src Source Eigen ESVector
/// @param dest Destination MdeCpp SVector
template <typename T, int N>
void SVectorFromEigen(const ESVector<T, N>& src, SVector<T, N>& dest) {
  T* dest_ptr = dest.ReadWrite();
  for (int i = 0; i < N; ++i) {
    dest_ptr[i] = src(i);
  }
}

/// @brief Convert Eigen EDMatrix to MdeCpp DMatrix (copy)
/// @param src Source Eigen EDMatrix
/// @param dest Destination MdeCpp DMatrix (will be resized)
template <typename T>
void DMatrixFromEigen(const EDMatrix<T>& src, DMatrix<T>& dest) {
  dest.SetShape(DShape<2>(src.rows(), src.cols()));
  T* dest_ptr = dest.ReadWrite();
  // Copy column-major data (both Eigen and MdeCpp use LayoutLeft)
  for (int j = 0; j < src.cols(); ++j) {
    for (int i = 0; i < src.rows(); ++i) {
      dest_ptr[i + j * src.rows()] = src(i, j);
    }
  }
}

/// @brief Convert Eigen ESMatrix to MdeCpp SMatrix (copy)
/// @param src Source Eigen ESMatrix
/// @param dest Destination MdeCpp SMatrix
template <typename T, int M, int N>
void SMatrixFromEigen(const ESMatrix<T, M, N>& src, SMatrix<T, M, N>& dest) {
  T* dest_ptr = dest.ReadWrite();
  // Copy column-major data (both Eigen and MdeCpp use LayoutLeft)
  for (int j = 0; j < N; ++j) {
    for (int i = 0; i < M; ++i) {
      dest_ptr[i + j * M] = src(i, j);
    }
  }
}

}  // namespace mdecpp

#endif  // MDECPP_EIGEN_H_
