// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/functional/basis.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "basis.h"

namespace mdecpp {

// Explicit template instantiations for HermiteBasis
template class HermiteBasis<double>;
template class HermiteBasis<float>;

// Explicit template instantiations for LegendreBasis
template class LegendreBasis<double>;
template class LegendreBasis<float>;

// Explicit template instantiations for ChebyshevBasis
template class ChebyshevBasis<double>;
template class ChebyshevBasis<float>;

// Explicit template instantiations for FourierBasis
template class FourierBasis<double>;
template class FourierBasis<float>;

// Explicit template instantiations for SphericalHarmonicBasis
template class SphericalHarmonicBasis<double>;
template class SphericalHarmonicBasis<float>;

// Explicit template instantiations for RbfKernelBasis
template class RadialBasis<double>;
template class RadialBasis<float>;

}  // namespace mdecpp
