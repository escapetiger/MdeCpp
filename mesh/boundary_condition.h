// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: mesh/boundary_condition.h
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#ifndef MDECPP_MESH_BOUNDARY_CONDITION_H_
#define MDECPP_MESH_BOUNDARY_CONDITION_H_

namespace mdecpp {

enum class MeshBoundaryCondition {
  kEmpty,
  kPeriodic,
  kDirichlet,
};

}  // namespace mdecpp

#endif  // MDECPP_MESH_BOUNDARY_CONDITION_H_
