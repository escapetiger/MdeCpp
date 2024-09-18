/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-20 22:04:53
 * @Last Modified by: mikey.zhaopeng
 * @Last Modified time: 2024-07-20 23:48:16
 */

#ifndef MDE_LINALG_EIGEN_API_H_
#define MDE_LINALG_EIGEN_API_H_

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../utils/error.h"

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
template <class _Matrix>
void WriteDenseMatrix(std::string_view filename, const _Matrix *matrix) {
  std::ofstream out(filename,
                    std::ios::out | std::ios::binary | std::ios::trunc);
  if (out.is_open()) {
    typename _Matrix::Index rows = matrix->rows(), cols = matrix->cols();
    out.write(reinterpret_cast<char *>(&rows), sizeof(typename _Matrix::Index));
    out.write(reinterpret_cast<char *>(&cols), sizeof(typename _Matrix::Index));
    out.write(reinterpret_cast<const char *>(matrix->data()),
              rows * cols *
                  static_cast<typename _Matrix::Index>(
                      sizeof(typename _Matrix::_Scalar)));
    out.close();
  } else {
    std::cout << "Can not write to file: " << filename << std::endl;
  }
}

template <class _Matrix>
void ReadDenseMatrix(std::string_view filename, _Matrix *matrix) {
  std::ifstream in(filename, std::ios::in | std::ios::binary);
  if (in.is_open()) {
    typename _Matrix::Index rows = 0, cols = 0;
    in.read(reinterpret_cast<char *>(&rows), sizeof(typename _Matrix::Index));
    in.read(reinterpret_cast<char *>(&cols), sizeof(typename _Matrix::Index));
    matrix->resize(rows, cols);
    in.read(reinterpret_cast<char *>(matrix->data()),
            rows * cols *
                static_cast<typename _Matrix::Index>(
                    sizeof(typename _Matrix::_Scalar)));
    in.close();
  } else {
    std::cout << "Can not open binary matrix file: " << filename << std::endl;
  }
}

// https://scicomp.stackexchange.com/a/21438
template <class _SparseMatrix>
void WriteSparseMatrix(std::string_view filename, const _SparseMatrix *matrix) {
  assert(matrix.isCompressed() == true);

  std::ofstream out(filename,
                    std::ios::binary | std::ios::out | std::ios::trunc);
  if (out.is_open()) {
    typename _SparseMatrix::Index rows, cols, nnzs, outS, innS;
    typename _SparseMatrix::Index size_index =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::Index));
    typename _SparseMatrix::Index size_scalar =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::_Scalar));
    typename _SparseMatrix::Index size_storage_index =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::StorageIndex));

    rows = matrix->rows();
    cols = matrix->cols();
    nnzs = matrix->nonZeros();
    outS = matrix->outerSize();
    innS = matrix->innerSize();

    out.write(reinterpret_cast<const char *>(&rows), size_index);
    out.write(reinterpret_cast<const char *>(&cols), size_index);
    out.write(reinterpret_cast<const char *>(&nnzs), size_index);
    out.write(reinterpret_cast<const char *>(&outS), size_index);
    out.write(reinterpret_cast<const char *>(&innS), size_index);
    out.write(reinterpret_cast<const char *>(matrix->valuePtr()),
              size_scalar * nnzs);
    out.write(reinterpret_cast<const char *>(matrix->outerIndexPtr()),
              size_storage_index * (outS + 1));
    out.write(reinterpret_cast<const char *>(matrix->innerIndexPtr()),
              size_storage_index * nnzs);

    out.close();
  } else {
    std::cout << "Can not write to file: " << filename << std::endl;
  }
}

template <class _SparseMatrix>
void ReadSparseMatrix(std::string_view filename, _SparseMatrix *matrix) {
  // Bug: When the number of nonzero is 1,
  //      and it locates at the right bottom corner of the matrix, this routine
  //      fails!!!
  std::ifstream in(filename, std::ios::binary | std::ios::in);
  if (in.is_open()) {
    typename _SparseMatrix::Index rows, cols, nnz, outS, innS;
    typename _SparseMatrix::Index size_index =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::Index));
    typename _SparseMatrix::Index size_scalar =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::_Scalar));
    typename _SparseMatrix::Index size_scalar_index =
        static_cast<typename _SparseMatrix::Index>(
            sizeof(typename _SparseMatrix::StorageIndex));

    in.read(reinterpret_cast<char *>(&rows), size_index);
    in.read(reinterpret_cast<char *>(&cols), size_index);
    in.read(reinterpret_cast<char *>(&nnz), size_index);
    in.read(reinterpret_cast<char *>(&outS), size_index);
    in.read(reinterpret_cast<char *>(&innS), size_index);

    matrix->resize(rows, cols);
    matrix->makeCompressed();
    matrix->resizeNonZeros(nnz);

    in.read(reinterpret_cast<char *>(matrix->valuePtr()), size_scalar * nnz);
    in.read(reinterpret_cast<char *>(matrix->outerIndexPtr()),
            size_scalar_index * (outS + 1));
    in.read(reinterpret_cast<char *>(matrix->innerIndexPtr()),
            size_scalar_index * nnz);

    matrix->finalize();
    in.close();
  } else {
    std::cout << "Can not open binary sparse matrix file: " << filename
              << std::endl;
  }
}
}  // namespace Eigen

// Multivariate normal distribution
// Copied from https://github.com/beniz/eigenmvn/blob/master/eigenmvn.h
namespace Eigen {

namespace internal {
template <typename _Scalar> struct scalar_normal_dist_op {
  static std::mt19937 rng;  // The uniform pseudo-random algorithm
  mutable std::normal_distribution<_Scalar> norm;  // gaussian combinator

  EIGEN_EMPTY_STRUCT_CTOR(scalar_normal_dist_op)

  template <typename Index>
  inline const _Scalar operator()(Index, Index = 0) const {
    return norm(rng);
  }
  inline void seed(const uint64_t &s) { rng.seed(s); }
};

template <typename _Scalar> std::mt19937 scalar_normal_dist_op<_Scalar>::rng;

template <typename _Scalar>
struct functor_traits<scalar_normal_dist_op<_Scalar>> {
  enum {
    Cost = 50 * NumTraits<_Scalar>::MulCost,
    PacketAccess = false,
    IsRepeatable = false
  };
};

}  // end namespace internal

/**
  Find the eigen-decomposition of the covariance matrix
  and then store it for sampling from a multi-variate normal
*/

template <typename _Scalar, int _Size> class MultivariateNormal {
  Matrix<_Scalar, _Size, _Size> _covar;
  Matrix<_Scalar, _Size, _Size> _transform;
  Matrix<_Scalar, _Size, 1> _mean;
  internal::scalar_normal_dist_op<_Scalar> randN;  // Gaussian functor
  bool _use_cholesky;
  SelfAdjointEigenSolver<Matrix<_Scalar, _Size, _Size>>
      _eigenSolver;  // drawback: this creates a useless eigenSolver when using
                     // Cholesky decomposition, but it yields access to
                     // eigenvalues and vectors

 public:
  MultivariateNormal(
      const Matrix<_Scalar, _Size, 1> &mean = Matrix<_Scalar, _Size, 1>::Zero(),
      const Matrix<_Scalar, _Size, _Size> &covar =
          Matrix<_Scalar, _Size, _Size>::Identity(),
      const bool use_cholesky = false,
      const uint64_t &seed = std::mt19937::default_seed)
      : _use_cholesky(use_cholesky) {
    randN.seed(seed);
    setMean(mean);
    setCovar(covar);
  }

  void setMean(const Matrix<_Scalar, _Size, 1> &mean) { _mean = mean; }
  void setCovar(const Matrix<_Scalar, _Size, _Size> &covar) {
    _covar = covar;

    // Assuming that we'll be using this repeatedly,
    // compute the transformation matrix that will
    // be applied to unit-variance independent normals

    if (_use_cholesky) {
      Eigen::LLT<Eigen::Matrix<_Scalar, _Size, _Size>> cholSolver(_covar);
      // We can only use the cholesky decomposition if
      // the covariance matrix is symmetric, pos-definite.
      // But a covariance matrix might be pos-semi-definite.
      // In that case, we'll go to an EigenSolver
      if (cholSolver.info() == Eigen::Success) {
        // Use cholesky solver
        _transform = cholSolver.matrixL();
      } else {
        throw std::runtime_error(
            "Failed computing the Cholesky decomposition. Use solver instead");
      }
    } else {
      _eigenSolver =
          SelfAdjointEigenSolver<Matrix<_Scalar, _Size, _Size>>(_covar);
      _transform =
          _eigenSolver.eigenvectors() *
          _eigenSolver.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal();
    }
  }

  /// Draw n samples from the gaussian and return them
  /// as columns in a Dynamic by n matrix
  void sample(int n, Matrix<_Scalar, _Size, Dynamic> *sampleMat) {
    *sampleMat = (_transform * Matrix<_Scalar, _Size, Dynamic>::NullaryExpr(
                                   _covar.rows(), n, randN))
                     .colwise() +
                 _mean;
  }
};

}  // end namespace Eigen

namespace mde {

namespace linalg {

template <typename _Scalar, int _Size = Eigen::Dynamic,
          int _Options = Eigen::ColMajor>
using DenseVector = Eigen::Matrix<_Scalar, _Size, 1, _Options>;

template <typename _Scalar, int _Rows = Eigen::Dynamic,
          int _Cols = Eigen::Dynamic, int _Options = Eigen::ColMajor>
using DenseMatrix = Eigen::Matrix<_Scalar, _Rows, _Cols, _Options>;

template <typename _Scalar, int _Options = Eigen::ColMajor>
using SparseMatrix = Eigen::SparseMatrix<_Scalar, _Options>;

// sparse lapack
template <typename _Scalar>
using SparseLU = Eigen::SparseLU<SparseMatrix<_Scalar>>;

template <typename _Scalar>
using SparseLLT = Eigen::SimplicialLLT<SparseMatrix<_Scalar>>;

template <typename _Scalar>
using SparseLDLT = Eigen::SimplicialLDLT<SparseMatrix<_Scalar>>;

template <typename _Scalar>
using SparseCG = Eigen::ConjugateGradient<SparseMatrix<_Scalar>, Eigen::Upper>;

template <typename _Scalar>
using SparseBiCGStab =
    Eigen::BiCGSTAB<SparseMatrix<_Scalar>, Eigen::IdentityPreconditioner>;

#ifdef USE_EIGEN_MKL_PARDISO

template <typename _Scalar>
using SparsePardisoLU = Eigen::PardisoLU<SparseMatrix<_Scalar>>;

template <typename _Scalar>
using SparsePardisoLLT = Eigen::PardisoLDLT<SparseMatrix<_Scalar>>;

template <typename _Scalar>
using SparsePardisoLDLT = Eigen::PardisoLDLT<SparseMatrix<_Scalar>>;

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

template <typename _Scalar> class SparseLinearSolver {
 public:
  int type_;    ///< solver type
  int status_;  ///< solver status : 0 - not computed; 1 - computed
  SparseMatrix<_Scalar> lhs_;    ///< LHS matrix
  DenseVector<_Scalar> rhs_;     ///< RHS vector
  DenseVector<_Scalar> result_;  ///< result vector
  std::string lhs_tmp_file_;     ///< LHS temporary file
  std::string rhs_tmp_file_;     ///< RHS temporary file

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
#ifndef USE_EIGEN_MKL_PARDISO
    SparseLDLT<_Scalar> check;
#else
    SparsePardisoLDLT<_Scalar> check;
#endif
    check.compute(lhs_);
    return (check.info() == Eigen::Success);
  }
};

// direct method
template <typename _Scalar>
class SparseDirect : public SparseLinearSolver<_Scalar> {
 public:
  std::shared_ptr<SparseLU<_Scalar>> lu_;
  std::shared_ptr<SparseLLT<_Scalar>> llt_;
  std::shared_ptr<SparseLDLT<_Scalar>> ldlt_;

  explicit SparseDirect(const int size)
      : SparseLinearSolver<_Scalar>(size),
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
template <typename _Scalar> void SparseDirect<_Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kLDLT : kLU;
}
template <typename _Scalar> void SparseDirect<_Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kLU:
      lu_.reset(new SparseLU<_Scalar>);
      break;
    case kLLT:
      llt_.reset(new SparseLLT<_Scalar>);
      break;
    case kLDLT:
      ldlt_.reset(new SparseLDLT<_Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}
template <typename _Scalar> void SparseDirect<_Scalar>::Compute() {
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
template <typename _Scalar> void SparseDirect<_Scalar>::Solve() {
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
template <typename _Scalar> void SparseDirect<_Scalar>::ComputeLU() {
  this->status_ = 1;
  lu_->compute(this->lhs_);
  if (lu_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
template <typename _Scalar> void SparseDirect<_Scalar>::ComputeLLT() {
  this->status_ = 1;
  llt_->compute(this->lhs_);
  if (llt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
template <typename _Scalar> void SparseDirect<_Scalar>::ComputeLDLT() {
  this->status_ = 1;
  ldlt_->compute(this->lhs_);
  if (ldlt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

// Krylov subspace method
template <typename _Scalar>
class SparseKrylov : public SparseLinearSolver<_Scalar> {
 public:
  std::shared_ptr<SparseCG<_Scalar>> cg_;
  std::shared_ptr<SparseBiCGStab<_Scalar>> bicg_;

  explicit SparseKrylov(const int size)
      : SparseLinearSolver<_Scalar>(size), cg_(nullptr), bicg_(nullptr) {}

  virtual ~SparseKrylov() = default;

  void SetType() override;
  void Init() override;
  void Compute() override;
  void Solve() override;

 private:
  void ComputeCG();
  void ComputeBiCGStab();
};
template <typename _Scalar> void SparseKrylov<_Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kCG : kBiCGStab;
}
template <typename _Scalar> void SparseKrylov<_Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kCG:
      cg_.reset(new SparseCG<_Scalar>);
      break;
    case kBiCGStab:
      bicg_.reset(new SparseBiCGStab<_Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}
template <typename _Scalar> void SparseKrylov<_Scalar>::Compute() {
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
template <typename _Scalar> void SparseKrylov<_Scalar>::Solve() {
  switch (this->type_) {
    case kCG:
      this->result_ = cg_->solve(this->rhs_);
      return;
    case kBiCGStab:
      this->result_ = bicg_->solve(this->rhs_);
      return;
  }
}
template <typename _Scalar> void SparseKrylov<_Scalar>::ComputeCG() {
  this->status_ = 1;
  cg_->compute(this->lhs_);
  if (cg_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
template <typename _Scalar> void SparseKrylov<_Scalar>::ComputeBiCGStab() {
  this->status_ = 1;
  bicg_->compute(this->lhs_);
  if (bicg_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}

// parallelized direct method
#ifdef USE_EIGEN_MKL_PARDISO
template <typename _Scalar>
class SparsePardisoDirect : public SparseLinearSolver<_Scalar> {
 public:
  std::shared_ptr<SparsePardisoLU<_Scalar>> plu_;
  std::shared_ptr<SparsePardisoLLT<_Scalar>> pllt_;
  std::shared_ptr<SparsePardisoLDLT<_Scalar>> pldlt_;

  explicit SparsePardisoDirect(const int size)
      : SparseLinearSolver<_Scalar>(size),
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
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::SetType() {
  bool spd = (!this->CheckSymmetric()) ? false : this->CheckPostiveDefinite();
  this->type_ = (spd) ? kPardisoLDLT : kPardisoLU;
}
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::Init() {
  this->status_ = 0;
  switch (this->type_) {
    case kPardisoLU:
      plu_.reset(new SparsePardisoLU<_Scalar>);
      break;
    case kPardisoLLT:
      pllt_.reset(new SparsePardisoLLT<_Scalar>);
      break;
    case kPardisoLDLT:
      pldlt_.reset(new SparsePardisoLDLT<_Scalar>);
      break;
    default:
      throw std::runtime_error("invalid sparse linear solver type");
  }
}
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::Compute() {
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
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::Solve() {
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
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::ComputeLU() {
  this->status_ = 1;
  plu_->compute(this->lhs_);
  if (plu_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::ComputeLLT() {
  this->status_ = 1;
  pllt_->compute(this->lhs_);
  if (pllt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
template <typename _Scalar> void SparsePardisoDirect<_Scalar>::ComputeLDLT() {
  this->status_ = 1;
  pldlt_->compute(this->lhs_);
  if (pldlt_->info() != Eigen::Success) {
    throw std::runtime_error("precomputation failed");
  }
}
#endif

template <typename _Scalar, int _Size>
void PlainArrayToDynamicSizeEigenVector(
    _Scalar (&src)[_Size], DenseVector<_Scalar, Eigen::Dynamic> *dest) {
  dest->resize(_Size);
  (*dest) = Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(src, _Size);
}

template <typename _Scalar, int _Size>
void PlainArrayToFixedSizeEigenVector(_Scalar src[_Size],
                                      DenseVector<_Scalar, _Size> *dest) {
  (*dest) = Eigen::Map<DenseVector<_Scalar, _Size>>(src, _Size);
}

template <typename _Scalar, size_t _Size>
void STLArrayToDynamicSizeEigenVector(
    std::array<_Scalar, _Size> *src,
    DenseVector<_Scalar, Eigen::Dynamic> *dest) {
  dest->resize(_Size);
  (*dest) =
      Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(src->data(), _Size);
}

template <typename _Scalar, size_t _Size>
void STLArrayToFixedSizeEigenVector(
    std::array<_Scalar, _Size> *src,
    DenseVector<_Scalar, static_cast<int>(_Size)> *dest) {
  (*dest) = Eigen::Map<DenseVector<_Scalar, static_cast<int>(_Size)>>(
      src->data(), _Size);
}

template <typename _Scalar>
void STLVectorToDynamicSizeEigenVector(
    std::vector<_Scalar> *src, DenseVector<_Scalar, Eigen::Dynamic> *dest) {
  (*dest) = Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(src->data(),
                                                             src->size());
}

template <typename _Scalar, int _Rows, int _Cols>
void NestedPlainArrayToDynamicSizeEigenMatrix(
    _Scalar (&src)[_Rows][_Cols],
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *dest) {
  dest->resize(_Rows, _Cols);
  for (int i = 0; i < _Rows; ++i)
    dest->row(i) =
        Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(src[i], _Cols);
}

template <typename _Scalar, int _Rows, int _Cols>
void NestedPlainArrayToFixedSizeEigenMatrix(
    _Scalar (&src)[_Rows][_Cols], DenseMatrix<_Scalar, _Rows, _Cols> *dest) {
  for (int i = 0; i < _Rows; ++i)
    dest->row(i) = Eigen::Map<DenseVector<_Scalar, _Cols>>(src[i], _Cols);
}

template <typename _Scalar, size_t _Rows, size_t _Cols>
void NestedSTLArrayToFixedSizeEigenMatrix(
    std::array<std::array<_Scalar, _Cols>, _Rows> *src,
    DenseMatrix<_Scalar, static_cast<int>(_Rows), static_cast<int>(_Cols)>
        *dest) {
  for (int i = 0; i < _Rows; ++i)
    dest->row(i) = Eigen::Map<DenseVector<_Scalar, static_cast<int>(_Cols)>>(
        (*src)[i].data(), _Cols);
}

template <typename _Scalar, size_t _Rows, size_t _Cols>
void NestedSTLArrayToDynamicSizeEigenMatrix(
    std::array<std::array<_Scalar, _Cols>, _Rows> *src,
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *dest) {
  dest->resize(_Rows, _Cols);
  for (int i = 0; i < _Rows; ++i)
    dest->row(i) = Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(
        (*src)[i].data(), _Cols);
}

template <typename _Scalar>
void NestedSTLVectorToDynamicSizeEigenMatrix(
    std::vector<std::vector<_Scalar>> *src,
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *dest) {
  dest->resize(src->size(), src[0].size());
  for (int i = 0; i < src->size(); ++i)
    dest->row(i) = Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(
        (*src)[i].data(), src[0].size());
}

template <typename _Scalar, int _Size>
void DynamicSizeEigenVectorToPlainArray(
    DenseVector<_Scalar, Eigen::Dynamic> *src, _Scalar (&dest)[_Size]) {
  MDE_VERIFY(src->size() >= _Size,
             "invalid copy from eigen vector to plain array");
  Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(dest, _Size) = *src;
}

// Eigen Matrix/Vector to C array or C++ STL vectors/arrays
template <typename _Scalar, int _Size>
void FixedSizeEigenVectorToPlainArray(DenseVector<_Scalar, _Size> *src,
                                      _Scalar (&dest)[_Size]) {
  Eigen::Map<DenseVector<_Scalar, _Size>>(dest, _Size) = *src;
}

template <typename _Scalar, size_t _Size>
void DynamicSizeEigenVectorToSTLArray(DenseVector<_Scalar, Eigen::Dynamic> *src,
                                      std::array<_Scalar, _Size> *dest) {
  MDE_VERIFY(src->size() >= _Size,
             "invalid copy from eigen vector to STL array");
  Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(dest->data(), _Size) = *src;
}

template <typename _Scalar, size_t _Size>
void FixedSizeEigenVectorToSTLArray(
    DenseVector<_Scalar, static_cast<int>(_Size)> *src,
    std::array<_Scalar, _Size> *dest) {
  Eigen::Map<DenseVector<_Scalar, static_cast<int>(_Size)>>(dest->data(),
                                                            _Size) = *src;
}

template <typename _Scalar>
void DynamicSizeEigenVectorToSTLVector(
    DenseVector<_Scalar, Eigen::Dynamic> *src, std::vector<_Scalar> *dest) {
  dest->resize(src->size());
  Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(dest->data(), src->size()) =
      *src;
}

template <typename _Scalar, int _Rows, int _Cols>
void DynamicSizeEigenMatrixToPlainArray(
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *src,
    _Scalar (&dest)[_Rows][_Cols]) {
  MDE_VERIFY(src->rows() >= _Rows && src->cols() >= _Cols,
             "invalid copy from eigen matrix to nested plain array");
  for (int i = 0; i < _Rows; ++i) {
    Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(dest[i], _Cols) =
        src->row(i);
  }
}

template <typename _Scalar, int _Rows, int _Cols>
void FixedSizeEigenMatrixToPlainArray(DenseMatrix<_Scalar, _Rows, _Cols> *src,
                                      _Scalar (&dest)[_Rows][_Cols]) {
  for (int i = 0; i < _Rows; ++i) {
    Eigen::Map<DenseVector<_Scalar, _Cols>>(dest[i], _Cols) = src->row(i);
  }
}

template <typename _Scalar, size_t _Rows, size_t _Cols>
void DynamicSizeEigenMatrixToNestedSTLArray(
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *src,
    std::array<std::array<_Scalar, _Cols>, _Rows> *dest) {
  MDE_VERIFY(src->rows() >= _Rows && src->cols() >= _Cols,
             "invalid copy from eigen matrix to nested plain array");
  for (int i = 0; i < static_cast<int>(_Rows); ++i) {
    Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>(
        (*dest)[i].data(), static_cast<int>(_Cols)) = src->row(i);
  }
}

template <typename _Scalar, size_t _Rows, size_t _Cols>
void FixedSizeEigenMatrixToNestedSTLArray(
    DenseMatrix<_Scalar, static_cast<int>(_Rows), static_cast<int>(_Cols)> *src,
    std::array<std::array<_Scalar, _Cols>, _Rows> *dest) {
  for (int i = 0; i < static_cast<int>(_Rows); ++i) {
    Eigen::Map<DenseVector<_Scalar, static_cast<int>(_Cols)>>(
        (*dest)[i].data(), static_cast<int>(_Cols)) = src->row(i);
  }
}

template <typename _Scalar>
void DynamicSizeEigenMatrixToNestedSTLVector(
    DenseMatrix<_Scalar, Eigen::Dynamic, Eigen::Dynamic> *src,
    std::vector<std::vector<_Scalar>> *dest) {
  dest->resize(src->rows());
  for (int i = 0; i < src->rows(); ++i) {
    (*dest)[i].resize(src->cols());
    Eigen::Map<DenseVector<_Scalar, Eigen::Dynamic>>((*dest)[i].data(),
                                                     src->cols()) = src->row(i);
  }
}

}  // namespace linalg

}  // namespace mde

#endif  // MDE_LINALG_EIGEN_API_H_
