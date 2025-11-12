// ============================================================================
// Copyright (C) 2025, MdeCpp team.
// All rights reserved. See files LICENSE for details.
//
// File: examples/ex_mindex.cc
// Author: Yi Cai
// E-mail: yicaim@stu.xmu.edu.cn
// ============================================================================

/// @file ex_mindex.cc
/// @brief Example demonstrating MIndex and MIterator usage

#include <iostream>
#include "generic/mindex.h"
#include "generic/globals.h"

using namespace mdecpp;

int main() {
  mout << "=== MIndex and MIterator Examples ===\n\n";

  // Example 1: MIndex with LayoutLeft (column-major)
  {
    mout << "Example 1: MIndex with LayoutLeft (3x4 array)\n";
    using Shape = MShape<3, 4>;
    MIndex<Shape, LayoutLeft> idx(Shape{});

    mout << "Shape: " << idx.GetExtent(0) << " x " << idx.GetExtent(1) << "\n";
    mout << "Total size: " << idx.GetSize() << "\n";
    mout << "Strides: [" << idx.GetStride(0) << ", " << idx.GetStride(1) << "]\n\n";

    mout << "Multi-dimensional to linear conversion (column-major):\n";
    for (int j = 0; j < 4; ++j) {
      for (int i = 0; i < 3; ++i) {
        mout << "  (" << i << "," << j << ") -> " << idx(i, j) << "\n";
      }
    }

    mout << "\nLinear to multi-dimensional conversion:\n";
    for (int linear = 0; linear < 6; ++linear) {
      auto multi = idx.LinearToMulti(linear);
      mout << "  " << linear << " -> (" << multi[0] << "," << multi[1] << ")\n";
    }
    mout << "\n";
  }

  // Example 2: MIndex with LayoutRight (row-major)
  {
    mout << "Example 2: MIndex with LayoutRight (3x4 array)\n";
    using Shape = MShape<3, 4>;
    MIndex<Shape, LayoutRight> idx(Shape{});

    mout << "Shape: " << idx.GetExtent(0) << " x " << idx.GetExtent(1) << "\n";
    mout << "Total size: " << idx.GetSize() << "\n";
    mout << "Strides: [" << idx.GetStride(0) << ", " << idx.GetStride(1) << "]\n\n";

    mout << "Multi-dimensional to linear conversion (row-major):\n";
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 4; ++j) {
        mout << "  (" << i << "," << j << ") -> " << idx(i, j) << "\n";
      }
    }
    mout << "\n";
  }

  // Example 3: MIterator with LayoutLeft
  {
    mout << "Example 3: MIterator with LayoutLeft (2x3 array)\n";
    using Shape = MShape<2, 3>;
    MIterator<Shape, LayoutLeft> it(Shape{});

    mout << "Iterating in column-major order:\n";
    while (!it.IsExhausted()) {
      mout << "  Linear: " << it.GetLinear()
           << " -> Multi: (" << it[0] << "," << it[1] << ")\n";
      ++it;
    }
    mout << "\n";
  }

  // Example 4: MIterator with LayoutRight
  {
    mout << "Example 4: MIterator with LayoutRight (2x3 array)\n";
    using Shape = MShape<2, 3>;
    MIterator<Shape, LayoutRight> it(Shape{});

    mout << "Iterating in row-major order:\n";
    while (!it.IsExhausted()) {
      mout << "  Linear: " << it.GetLinear()
           << " -> Multi: (" << it[0] << "," << it[1] << ")\n";
      ++it;
    }
    mout << "\n";
  }

  // Example 5: 3D iteration with LayoutLeft
  {
    mout << "Example 5: 3D MIterator with LayoutLeft (2x2x2 array)\n";
    using Shape = MShape<2, 2, 2>;
    MIterator<Shape, LayoutLeft> it(Shape{});

    mout << "Iterating in column-major order:\n";
    while (!it.IsExhausted()) {
      mout << "  Linear: " << it.GetLinear()
           << " -> Multi: (" << it[0] << "," << it[1] << "," << it[2] << ")\n";
      ++it;
    }
    mout << "\n";
  }

  // Example 6: Dynamic shape
  {
    mout << "Example 6: Dynamic shape MIndex and MIterator\n";
    using Shape = MShape<kDynamicExtent, kDynamicExtent>;

    // Create 4x3 array at runtime
    MIndex<Shape, LayoutLeft> idx(Shape{4, 3});
    mout << "Runtime shape: " << idx.GetExtent(0) << " x " << idx.GetExtent(1) << "\n";
    mout << "Total size: " << idx.GetSize() << "\n";

    MIterator<Shape, LayoutLeft> it(Shape{4, 3});
    mout << "First 6 iterations:\n";
    int count = 0;
    while (!it.IsExhausted() && count < 6) {
      mout << "  Linear: " << it.GetLinear()
           << " -> Multi: (" << it[0] << "," << it[1] << ")\n";
      ++it;
      ++count;
    }
    mout << "\n";
  }

  // Example 7: Range-based loop (C++11 style)
  {
    mout << "Example 7: Range-based iteration (2x3 array)\n";
    using Shape = MShape<2, 3>;
    MIterator<Shape, LayoutLeft> iter(Shape{});

    mout << "Using range-based for loop:\n";
    for (auto& it : iter) {
      mout << "  [" << it[0] << "," << it[1] << "] = " << it.GetLinear() << "\n";
      if (it.GetLinear() >= 5) break;  // Limit output
    }
    mout << "\n";
  }

  mout << "=== All examples completed successfully ===\n";
  return 0;
}
