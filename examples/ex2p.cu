#include <iostream>
#include "mdecpp.h"

using namespace mdecpp;

void HostExample() {
  std::cout << "=== Host Example ===" << std::endl;

  // Create a 2D dynamic array (3x4 matrix)
  MatrixNr matrix(Shape<kDynamicExtent, kDynamicExtent>(3, 4));

  // Fill with data on host
  real_t* host_data = matrix.HostWrite();
  for (int i = 0; i < matrix.Size(); ++i) {
    host_data[i] = static_cast<real_t>(i + 1);
  }

  // Access using operator()
  for (int i = 0; i < matrix.Extent(0); ++i) {
    for (int j = 0; j < matrix.Extent(1); ++j) {
      std::cout << matrix(i, j) << " ";
    }
    std::cout << std::endl;
  }

  // Print using built-in Print method
  std::cout << "\nUsing Print method:" << std::endl;
  matrix.Print();
}

void DeviceExample() {
  std::cout << "\n=== Device Example ===" << std::endl;

  // Create array with device memory preference
  VectorNr vector(MemoryType::kDevice, 10);

  // Initialize on host first
  real_t host_buffer[10];
  for (int i = 0; i < 10; ++i) {
    host_buffer[i] = static_cast<real_t>(i * 2.0);
  }

  // Copy from host to device
  vector.CopyFromHost(host_buffer);
  vector.UseDevice(true);

  // Get device pointer for kernel operations
  real_t* device_data = vector.ReadWrite(true);  // on_dev = true

  // Simulate device operation (in real code, launch kernel here)
  std::cout << "Device data pointer: " << device_data << std::endl;
  std::cout << "Array size: " << vector.Size() << std::endl;
  std::cout << "Memory type: " << (vector.UseDevice() ? "Device" : "Host")
            << std::endl;

  // Copy back to host for verification
  real_t result_buffer[10];
  vector.CopyToHost(result_buffer);

  std::cout << "Data copied back from device: ";
  for (int i = 0; i < 10; ++i) {
    std::cout << result_buffer[i] << " ";
  }
  std::cout << std::endl;
}

void StaticArrayExample() {
  std::cout << "\n=== Static Array Example ===" << std::endl;

  // Create fixed-size 3x3 matrix
  Matrix3r fixed_matrix;

  // Fill with identity matrix
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      fixed_matrix(i, j) = (i == j) ? 1.0 : 0.0;
    }
  }

  std::cout << "3x3 Identity Matrix:" << std::endl;
  fixed_matrix.Print();

  // Demonstrate memory usage
  std::cout << "Memory usage: " << fixed_matrix.MemoryUsage() << " bytes"
            << std::endl;
}

void CopyAndAssignExample() {
  std::cout << "\n=== Copy and Assignment Example ===" << std::endl;

  // Create source array
  VectorNr source(5);
  real_t* data = source.HostWrite();
  for (int i = 0; i < 5; ++i) {
    data[i] = static_cast<real_t>(i * i);
  }

  std::cout << "Source array: ";
  source.Print();

  // Copy to destination
  VectorNr destination;
  source.CopyTo(destination);

  std::cout << "Copied array: ";
  destination.Print();

  // Assignment operator
  VectorNr assigned_array;
  assigned_array = source;

  std::cout << "Assigned array: ";
  assigned_array.Print();
}

void ReferenceExample() {
  std::cout << "\n=== Reference Example ===" << std::endl;

  // Create master array
  real_t raw_data[6] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};

  // Create reference to existing data
  MatrixNr ref_matrix;
  ref_matrix.MakeRef(raw_data, Shape<kDynamicExtent, kDynamicExtent>(2, 3),
                     false);

  std::cout << "Reference matrix (2x3):" << std::endl;
  ref_matrix.Print();

  // Modify through reference
  ref_matrix(1, 1) = 99.0;

  std::cout << "After modification:" << std::endl;
  ref_matrix.Print();

  std::cout << "Original data: ";
  for (int i = 0; i < 6; ++i) {
    std::cout << raw_data[i] << " ";
  }
  std::cout << std::endl;
}

int main() {
  try {
    HostExample();
    DeviceExample();
    StaticArrayExample();
    CopyAndAssignExample();
    ReferenceExample();

    std::cout << "\n=== All examples completed successfully ===" << std::endl;

  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}