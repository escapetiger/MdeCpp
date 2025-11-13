// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/functional/linear.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "linear.h"

namespace mdecpp {

// Explicit template instantiations for Constant
template class Constant<double>;
template class Constant<float>;

// Explicit template instantiations for Linear
template class Linear<double>;
template class Linear<float>;

// Explicit template instantiations for Affine
template class Affine<double>;
template class Affine<float>;

}  // namespace mdecpp
