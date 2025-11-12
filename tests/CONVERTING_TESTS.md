# Converting Tests to Unified TYPED_TEST_SUITE Pattern

This document explains how to convert existing unit tests to use the unified `TYPED_TEST_SUITE` pattern that automatically runs tests on both CPU and GPU memory.

## Why Convert?

- **Eliminate code duplication**: Write once, test everywhere
- **Consistent coverage**: CPU and GPU tests use identical logic
- **Automatic adaptation**: Tests adapt to CUDA availability
- **Better organization**: All tests in one file

## Conversion Pattern

### Step 1: Add common.h Include

**Before**:
```cpp
#include "gtest/gtest.h"
#include "algebra/algops.h"
```

**After**:
```cpp
#include "gtest/gtest.h"
#include "algebra/algops.h"
#include "common.h"  // Add this
```

### Step 2: Define Typed Test Suite

**Add this after includes**:
```cpp
template <typename MemType>
using AlgOpsTest = MdeCppTest<MemType>;

TYPED_TEST_SUITE(AlgOpsTest, AllMemoryTypes);
```

### Step 3: Convert TEST to TYPED_TEST

**Before**:
```cpp
TEST(AlgOpsTest, Abs) {
  DVector<double> x(5);
  x[0] = -1.0;
  x[1] = 2.0;
  // ...

  DVector<double> y = Abs(x);

  EXPECT_DOUBLE_EQ(y[0], 1.0);
  EXPECT_DOUBLE_EQ(y[1], 2.0);
}
```

**After**:
```cpp
TYPED_TEST(AlgOpsTest, Abs) {
  auto x = this->template CreateVector<double>(5);
  double x_data[5] = {-1.0, 2.0, -3.0, 4.0, -5.0};
  this->InitVector(x, x_data);

  auto y = Abs(x);

  const double* y_ptr = y.Read(false);
  EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
  EXPECT_DOUBLE_EQ(y_ptr[1], 2.0);
}
```

## Key Changes Explained

### 1. Array Creation

**Before**: Direct construction
```cpp
DVector<double> x(5);
```

**After**: Use fixture method (memory type aware)
```cpp
auto x = this->template CreateVector<double>(5);
```

### 2. Initialization

**Before**: Direct element assignment
```cpp
x[0] = -1.0;
x[1] = 2.0;
```

**After**: Initialize from host array
```cpp
double x_data[5] = {-1.0, 2.0, -3.0, 4.0, -5.0};
this->InitVector(x, x_data);
```

### 3. Reading Results

**Before**: Direct element access
```cpp
EXPECT_DOUBLE_EQ(y[0], 1.0);
```

**After**: Read pointer first (works for both CPU/GPU)
```cpp
const double* y_ptr = y.Read(false);
EXPECT_DOUBLE_EQ(y_ptr[0], 1.0);
```

## Complete Example

```cpp
// ============================================================================
// Before
// ============================================================================
TEST(AlgOpsTest, BinaryAdd) {
  DVector<double> x(3);
  x[0] = 1.0;
  x[1] = 2.0;
  x[2] = 3.0;

  DVector<double> y(3);
  y[0] = 4.0;
  y[1] = 5.0;
  y[2] = 6.0;

  DVector<double> z = x + y;

  EXPECT_DOUBLE_EQ(z[0], 5.0);
  EXPECT_DOUBLE_EQ(z[1], 7.0);
  EXPECT_DOUBLE_EQ(z[2], 9.0);
}

// ============================================================================
// After
// ============================================================================
TYPED_TEST(AlgOpsTest, BinaryAdd) {
  auto x = this->template CreateVector<double>(3);
  auto y = this->template CreateVector<double>(3);

  double x_data[3] = {1.0, 2.0, 3.0};
  double y_data[3] = {4.0, 5.0, 6.0};

  this->InitVector(x, x_data);
  this->InitVector(y, y_data);

  auto z = x + y;

  const double* z_ptr = z.Read(false);
  EXPECT_DOUBLE_EQ(z_ptr[0], 5.0);
  EXPECT_DOUBLE_EQ(z_ptr[1], 7.0);
  EXPECT_DOUBLE_EQ(z_ptr[2], 9.0);
}
```

## Matrix Tests

For 2D arrays (matrices):

**Before**:
```cpp
DMatrix<double> A(2, 3);
A(0, 0) = 1.0;
A(0, 1) = 2.0;
// ...
```

**After**:
```cpp
auto A = this->template CreateMatrix<double>(2, 3);
double A_data[6] = {
    1.0, 4.0,  // Column 0
    2.0, 5.0,  // Column 1
    3.0, 6.0   // Column 2
};  // Column-major!
this->InitMatrix(A, A_data);
```

**Important**: Remember matrices use column-major layout!

## Tests That Don't Need Conversion

Some tests don't allocate memory and don't need conversion:

- Tests of pure computational structures (MShape, MIndex)
- Tests of utility classes (OptParser, CArray)
- Static type tests (using `static_assert`)

These can stay as regular `TEST()` macros.

## Files Converted So Far

- ✅ `tests/algebra/unit_test_lup.cc` - Fully converted (9 tests → 18 test instances)
- ✅ `tests/algebra/unit_test_algops.cc` - Partially converted (6 tests shown as example)

## Files To Convert

- `tests/algebra/unit_test_eigen.cc` - If it uses MArray
- `tests/generic/unit_test_marray.cc` - Memory allocation tests
- `tests/generic/unit_test_uarray.cc` - Memory allocation tests

## Running Converted Tests

```bash
# Build
make tests

# Run all instances of a test
ctest -R "AlgOpsTest.Abs" -V

# This runs:
#   - AlgOpsTest/CPUMemory.Abs
#   - AlgOpsTest/GPUMemory.Abs (if CUDA enabled)

# Run only CPU or GPU variants
ctest -R "CPUMemory"
ctest -R "GPUMemory"
```

## Tips

1. **Batch initialize**: Prepare all data in arrays before calling `InitVector`/`InitMatrix`
2. **Read once**: Get pointer with `.Read(false)` then access multiple times
3. **Stay const-correct**: Use `const T*` for read-only access
4. **Test both**: Always run tests with both CPU and GPU to ensure coverage

## Questions?

See the fully converted `unit_test_lup.cc` for a complete reference implementation.
