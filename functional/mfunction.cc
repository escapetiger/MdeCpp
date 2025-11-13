// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/functional/function.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "mfunction.h"

namespace mdecpp {

// Explicit template instantiations for Composition
template class Composition<double>;
template class Composition<float>;

// Explicit template instantiations for Product
template class Product<double>;
template class Product<float>;

// Explicit template instantiations for Sum
template class Sum<double>;
template class Sum<float>;

}  // namespace mdecpp
