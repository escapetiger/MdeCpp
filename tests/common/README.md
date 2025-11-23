# MdeCpp Test Infrastructure

This directory contains shared test utilities and infrastructure for the MdeCpp project.

## Architecture Overview

The MdeCpp test suite uses a **unified architecture** where CPU and GPU tests share the same code through GoogleTest's typed test framework. This eliminates code duplication and ensures consistency between CPU and GPU test coverage.

### Key Design Principles

1. **Single Test Files**: All tests are in `unit_test_*.cc` files
   - No separate `gpu_unit_test_*.cc` files needed
   - Same test code runs on both CPU and GPU memory

2. **Typed Test Framework**: Uses `TYPED_TEST_SUITE` to parameterize tests
   - Tests automatically run with `CPUMemory` type (always)
   - Tests automatically run with `GPUMemory` type (when CUDA enabled)

3. **Shared Fixtures**: `MdeCppTest<MemType>` base class
   - Provides memory-type-aware helper methods
   - Automatic memory allocation based on test type parameter

## File Structure

```
tests/
├── common/                          # Shared test infrastructure
│   ├── common.h                    # Base fixtures and memory type tags
│   └── README.md                   # This file
├── algebra/
│   ├── common.h                    # Includes common/common.h
│   └── unit_test_*.cc              # Algebra tests
├── generic/
│   ├── common.h                    # Includes common/common.h
│   └── unit_test_*.cc              # Generic tests
└── CMakeLists.txt                  # Build configuration
```

## Usage Example

### Writing a New Test

```cpp
#include <gtest/gtest.h>
#include "common.h"              // Include layer-specific common.h
#include "algebra/decomp.h"

namespace mdecpp {

// Define test fixture as alias to MdeCppTest
template <typename MemType>
using MyTest = MdeCppTest<MemType>;

// Register typed test suite
TYPED_TEST_SUITE(MyTest, AllMemoryTypes);

// Write test using fixture methods
TYPED_TEST(MyTest, TestName) {
  const int N = 10;

  // CreateMatrix/CreateVector use memory type from MemType parameter
  auto A = this->template CreateMatrix<double>(N, N);
  auto b = this->template CreateVector<double>(N);

  // Initialize from host data
  double A_data[N*N] = { /* ... */ };
  this->InitMatrix(A, A_data);

  // Test your functionality
  // Code works identically for CPU and GPU memory
  MyFunction(A, b);

  // Verify results
  const double* result = b.Read(false);
  EXPECT_NEAR(result[0], expected_value, 1e-10);
}

}  // namespace mdecpp
```

### Generated Test Names

The above example generates:
- **CPU Test**: `MyTest/CPUMemory.TestName` (always compiled)
- **GPU Test**: `MyTest/GPUMemory.TestName` (only when `MDECPP_USE_CUDA=ON`)

### Running Tests

```bash
# Build all tests
make tests

# Run all tests
ctest

# Run tests for specific layer
ctest -R algebra
ctest -R generic

# Run specific test
ctest -R "MyTest.*TestName" -V

# Run only CPU or GPU tests
ctest -R "CPUMemory"
ctest -R "GPUMemory"
```

## Memory Type Tags

Defined in `common/common.h`:

- **`CPUMemory`**: Tag for host memory tests
  - `value = MemoryType::kHost`
  - Always available

- **`GPUMemory`**: Tag for device memory tests
  - `value = MemoryType::kDevice`
  - Only available when `MDECPP_USE_CUDA` is defined

- **`AllMemoryTypes`**: Type list for TYPED_TEST_SUITE
  - `Types<CPUMemory>` when CUDA disabled
  - `Types<CPUMemory, GPUMemory>` when CUDA enabled

## Base Test Fixture

The `MdeCppTest<MemType>` provides:

### Factory Methods
- `CreateVector<T>(size)` - Create 1D array
- `CreateMatrix<T>(rows, cols)` - Create 2D array (column-major)
- `Create3DArray<T>(d0, d1, d2)` - Create 3D array

### Initialization Methods
- `InitVector(vec, data)` - Copy from host array
- `InitMatrix(mat, data)` - Copy from host array (column-major)
- `Init3DArray(arr, data)` - Copy from host array

### Memory Type Access
- `kMemType` - Static constexpr for current memory type

## Benefits

1. **No Code Duplication**: Write once, test everywhere
2. **Consistent Coverage**: CPU and GPU tests use identical logic
3. **Easy Maintenance**: Single test file to update
4. **Automatic Adaptation**: Tests adapt to CUDA availability
5. **Clear Test Names**: Memory type visible in test output

## Migration from Old Structure

Old structure (deprecated):
```
unit_test_foo.cc         # CPU tests
gpu_unit_test_foo.cc     # GPU tests (duplicate code)
```

New unified structure:
```
unit_test_foo.cc         # Both CPU and GPU tests
```

The new structure eliminates ~50% of test code while providing identical coverage.
