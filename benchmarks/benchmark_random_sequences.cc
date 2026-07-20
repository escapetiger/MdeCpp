// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: benchmarks/benchmark_random_sequences.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

#include <algorithm>
#include <cstdlib>
#include <iostream>

#include "mdecpp.h"

namespace {

int ArgOrDefault(int argc, char** argv, int index, int fallback) {
  if (argc <= index) {
    return fallback;
  }
  return std::max(1, std::atoi(argv[index]));
}

template <typename Sampler>
mdecpp::real_t TimeSampler(const char* name, Sampler& sampler, int samples,
                           int dims, int repeats) {
  mdecpp::DMatrix<mdecpp::real_t> points(mdecpp::MemoryType::kHost, samples,
                                         dims);
  mdecpp::Timer timer;
  mdecpp::real_t checksum = 0;

  for (int r = 0; r < repeats; ++r) {
    timer.Start();
    sampler.Reset();
    sampler.Sample(points);
    timer.Stop();

    const mdecpp::real_t* data = points.HostRead();
    checksum += data[(r * 9973) % points.GetSize()];
  }

  std::cout << name << ": " << timer.TotalTime(mdecpp::kMilliSecond)
            << " ms total, " << timer.AverageTime() * 1000
            << " ms/iteration, checksum=" << checksum << '\n';
  return checksum;
}

}  // namespace

int main(int argc, char** argv) {
  const int samples = ArgOrDefault(argc, argv, 1, 16384);
  const int dims = ArgOrDefault(argc, argv, 2, 4);
  const int repeats = ArgOrDefault(argc, argv, 3, 20);

  mdecpp::HaltonSampler<mdecpp::real_t> halton(dims);
  mdecpp::SobolSampler<mdecpp::real_t> sobol;

  std::cout << "samples=" << samples << ", dims=" << dims
            << ", repeats=" << repeats << '\n';
  const mdecpp::real_t checksum =
      TimeSampler("halton", halton, samples, dims, repeats) +
      TimeSampler("sobol", sobol, samples, dims, repeats);

  return checksum >= 0 ? 0 : 1;
}
