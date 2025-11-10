#include <iostream>
#include "mdecpp.h"

using namespace mdecpp;

int main() {
  // Example 1: Static 3x4 matrix (12 elements)
  mout << "=== Example 1: Static 3x4 Matrix ===" << std::endl;

  // Create memory for 12 double values
  Memory<double> data(12);
  double* ptr = data.ReadWrite(MemoryClass::kHost, 12);

  // Fill with test data
  for (int i = 0; i < 12; ++i) {
    ptr[i] = i + 1.0;  // Values 1.0 to 12.0
  }

  // Create a 3x4 matrix view (column-major by default)
  Shape<3, 4> shape;
  MSpan<decltype(shape)> matrix(shape);

  mout << "Matrix layout info:" << std::endl;
  mout << "Rank: " << matrix.Rank() << std::endl;
  mout << "Rows: " << matrix.Extent(0) << std::endl;
  mout << "Cols: " << matrix.Extent(1) << std::endl;
  mout << "Total size: " << matrix.Size() << std::endl;
  mout << "Row stride: " << matrix.Stride(0) << std::endl;
  mout << "Col stride: " << matrix.Stride(1) << std::endl;

  // Access elements using MSpan
  mout << "\nMatrix elements (column-major):" << std::endl;
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 4; ++col) {
      int offset = matrix.Offset(row, col);
      mout << "(" << row << "," << col << ") = " << ptr[offset]
           << " (offset=" << offset << ") ";
    }
    mout << std::endl;
  }

  // Example 2: Dynamic shape with row-major layout
  mout << "\n=== Example 2: Dynamic 2x5 Matrix (Row-major) ===" << std::endl;

  Memory<int> int_data(10);
  int* int_ptr = int_data.ReadWrite(MemoryClass::kHost, 10);

  // Fill with values 10, 20, 30, ...
  for (int i = 0; i < 10; ++i) {
    int_ptr[i] = (i + 1) * 10;
  }

  // Create dynamic shape and row-major layout
  Shape<kDynamicExtent, kDynamicExtent> dynamic_shape(2, 5);
  MSpan<decltype(dynamic_shape), LayoutRight> row_matrix(dynamic_shape);

  mout << "Row-major matrix:" << std::endl;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 5; ++col) {
      int offset = row_matrix.Offset(row, col);
      mout << int_ptr[offset] << " ";
    }
    mout << std::endl;
  }

  // Example 3: Custom stride layout (every other element)
  mout << "\n=== Example 3: Strided Layout ===" << std::endl;

  Memory<float> stride_data(20);
  float* stride_ptr = stride_data.ReadWrite(MemoryClass::kHost, 20);

  // Fill with values
  for (int i = 0; i < 20; ++i) {
    stride_ptr[i] = i * 0.5f;
  }

  // Create a 2x3 view that accesses every other element
  Shape<2, 3> stride_shape;
  std::array<int, 2> custom_strides = {2, 6};  // Skip 2 for rows, 6 for columns
  LayoutStride::Mapping<decltype(stride_shape)> stride_mapping(stride_shape,
                                                               custom_strides);
  MSpan<decltype(stride_shape), LayoutStride> stride_matrix(stride_mapping);

  mout << "Strided matrix (every other element):" << std::endl;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 3; ++col) {
      int offset = stride_matrix.Offset(row, col);
      mout << "(" << row << "," << col << ") -> offset " << offset << " = "
           << stride_ptr[offset] << std::endl;
    }
  }

  // Example 4: Integration with MDECPP_FORALL
  mout << "\n=== Example 4: Using with MDECPP_FORALL ===" << std::endl;

  Memory<double> parallel_data(6);
  double* parallel_ptr = parallel_data.ReadWrite(MemoryClass::kHost, 6);

  Shape<2, 3> parallel_shape;
  MSpan<decltype(parallel_shape), LayoutLeft> parallel_matrix(parallel_shape);

  // Initialize matrix using parallel loop
  Forall(parallel_matrix.Size(),
         [=] MDECPP_HOST_DEVICE(int idx) { parallel_ptr[idx] = idx * 2.0; });

  // Access using matrix indexing
  mout << "Matrix filled using Forall:" << std::endl;
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 3; ++col) {
      int offset = parallel_matrix.Offset(row, col);
      mout << parallel_ptr[offset] << " ";
    }
    mout << std::endl;
  }

  return 0;
}