/*
 * Copyright (C) 2024 Xiamen University
 *
 * @Author: Yi Cai
 * @Date:   2024-07-22 23:36:25
 * @Last Modified by: Yi Cai
 * @Last Modified time: 2024-07-22 23:36:25
 */

#ifndef MDE_INTEGRATE_MONTECARLO_H_
#define MDE_INTEGRATE_MONTECARLO_H_

#include <memory>
#include <utility>
#include <vector>

#include "../linalg/eigen_api.h"
#include "../random/sampler.h"
#include "rule.h"

namespace mde {

namespace integrate {

// template <typename _T, int _Dimension,
//           typename Sampler = sampling::PseudoSampler<_T, _Dimension>>
// class MonteCarloRuleOnUnitCube : public UnitCubeRule<_T, _Dimension> {
//  private:
//   std::shared_ptr<Sampler> sampler_;

//  public:
//   explicit MonteCarloRuleOnUnitCube(std::shared_ptr<Sampler> sampler, int size,
//                                     _T shift = 0.)
//       : UnitCubeRule<_T, _Dimension>(size, shift), sampler_(sampler) {
//     this->weights_ = std::vector<_T>(size, _T(1.) / size);
//     Sample();
//   }
//   inline void Sample() { sampler_->Sample(this->size_, &this->coordinates_); }
// };

// // Monte Carlo rule within a unit sphere
// template <typename _T, int _Dimension>
// class MonteCarloRuleOnUnitSphere : public UnitSphereRule<_T, _Dimension> {
//  private:
//   Eigen::MultivariateNormal<_T, _Dimension> dist_;

//  public:
//   explicit MonteCarloRuleOnUnitSphere(int size)
//       : UnitSphereRule<_T, _Dimension>(size),
//         dist_(Eigen::Matrix<_T, _Dimension, 1>::Zero(),
//               Eigen::Matrix<_T, _Dimension, _Dimension>::Identity(), false,
//               sampling::DeviceSeed()()) {
//     this->weights_ = std::vector<_T>(size, _T(1.) / size);
//     Sample();
//   }
//   void Sample() {
//     Eigen::Matrix<_T, _Dimension, Eigen::Dynamic> result;
//     dist_.sample(this->size_, &result);
//     result = result.colwise().normalized();
//     for (int i = 0; i < result.rows(); i++) {
//       for (int j = 0; j < result.cols(); j++) {
//         this->coordinates_[i][j] = result(i, j);
//       }
//     }
//   }
// };


}  // namespace integrate

}  // namespace mde

#endif  // MDE_INTEGRATE_MONTECARLO_H_
