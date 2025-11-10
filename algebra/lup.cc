// ============================================================================
// Copyright (C) 2025, Xiamen University, School of Mathematical Sciences.
// All rights reserved. See files LICENSE for details.
//
// File: MdeCpp/algebra/lup.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "algebra/lup.h"

namespace mdecpp {

// LUP decomposition explicit instantiations
template void LUP<double>(double**, double**, double**, int*, int);
template void LUP<float>(float**, float**, float**, int*, int);
template bool LUP<double>(double**, int*, int);
template bool LUP<float>(float**, int*, int);

// LUPSolve explicit instantiations
template void LUPSolve<double>(double**, double**, int*, double*, int, double*);
template void LUPSolve<float>(float**, float**, int*, float*, int, float*);
template void LUPSolve<double>(double**, int*, double*, int, double*);
template void LUPSolve<float>(float**, int*, float*, int, float*);

}  // namespace mdecpp
