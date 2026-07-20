// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: random/sampler.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_SAMPLER_H_
#define MDECPP_SAMPLER_H_

#include <limits>
#include <memory>

#include "generic/core/globals.h"
#include "generic/core/error.h"
#include "generic/core/numeric.h"
#include "random/generator.h"

namespace mdecpp {

/// @brief Clamp a value to [0, 1) range for quasi-random sequences
/// @tparam T Floating-point type
/// @param x Input value
/// @return Value clamped to [0, 1 - epsilon]
template <FloatingPoint T>
T Variate(T x) {
  return Min(x, T(1) - std::numeric_limits<T>::epsilon());
}

/// @brief Base class for all random samplers
///
/// Provides common interface and generator management for random number
/// sampling strategies.
///
/// @tparam T The floating-point type for samples (float or double)
/// @tparam Generator The random number generator type (default:
/// UniformGenerator<T>)
template <FloatingPoint T, typename Generator = UniformGenerator<T>>
class RandomSampler {
 protected:
  std::unique_ptr<Generator> owned_generator_;
  Generator* generator_;  ///< Pointer to the active random number generator

 public:
  /// @brief Default constructor - creates and owns a new generator
  RandomSampler()
      : owned_generator_(std::make_unique<Generator>()),
        generator_(owned_generator_.get()) {
    Reset();
  }

  /// @brief Constructor with external generator
  /// @param generator Pointer to external generator (not owned)
  explicit RandomSampler(Generator* generator)
      : owned_generator_(nullptr), generator_(generator) {
    MDECPP_VERIFY(generator_ != nullptr, "random sampler generator is null");
    Reset();
  }

  /// @brief Virtual destructor
  virtual ~RandomSampler() = default;

  /// @brief Reset the generator with a new seed
  void Reset() { generator_->Reset(); }
};

}  // namespace mdecpp

// Include all sampler implementations
#include "random/pseudo.h"
#include "random/latin.h"
#include "random/halton.h"
#include "random/hammersley.h"
#include "random/sobol.h"
#include "random/normal.h"
#include "random/spherical.h"

#endif  // MDECPP_SAMPLER_H_
