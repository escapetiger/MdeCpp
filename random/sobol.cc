// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: random/sobol.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include "random/sobol.h"

#include <cstdio>
#include <cstring>
#include <string>

#include "generic/core/error.h"

namespace mdecpp {

void InitializeSobolDirectionNumbers(
    int64_t (&v)[kSobolDimMax2][kSobolLogMax]) {
  // Find the data file path relative to this source file
  // Assuming sobol.dat is in the same directory as this source file
  const char* data_file = MDECPP_SOURCE_DIR "/random/data/sobol.bin";

  // Open the binary file
  FILE* fp = fopen(data_file, "rb");
  MDECPP_VERIFY(fp != nullptr,
                "Failed to open Sobol data file: " + std::string(data_file));

  // Read the entire array from the binary file
  // Data is stored in row-major order: v[0][0], v[0][1], ..., v[0][61],
  // v[1][0], ...
  size_t expected_size = kSobolDimMax2 * kSobolLogMax * sizeof(int64_t);
  size_t bytes_read = fread(v, 1, expected_size, fp);

  MDECPP_VERIFY(bytes_read == expected_size,
                "Failed to read complete Sobol data from file. Expected " +
                    std::to_string(expected_size) + " bytes, got " +
                    std::to_string(bytes_read) + " bytes");

  fclose(fp);
}

}  // namespace mdecpp
