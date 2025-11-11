// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: tests/gpu_unit_test_main.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <gtest/gtest.h>
#include "mdecpp.h"

int main(int argc, char** argv) {
  mdecpp::Device device("gpu");

  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
