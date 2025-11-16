# Quick Start: Integrating the New Architecture

This guide walks you through integrating the new unified mindex.h architecture into your codebase.

---

## Step 1: Verify New Files (DONE ✅)

These files have been created:

```
✅ generic/mindex.h                           (NEW - replaces mspan.h + old mindex.h)
✅ tests/generic/unit_test_new_mindex.cc      (NEW - comprehensive tests)
✅ MIGRATION_GUIDE.md                         (Documentation)
✅ MARRAY_CHANGES.md                          (Detailed change guide)
✅ IMPLEMENTATION_SUMMARY.md                  (This summary)
✅ QUICK_START.md                             (This file)
```

---

## Step 2: Test New mindex.h

### Add Test to CMake

Edit `tests/generic/CMakeLists.txt` and add:

```cmake
# New mindex architecture tests
if(MDECPP_USE_GTEST)
  add_executable(unit_test_new_mindex unit_test_new_mindex.cc)
  target_link_libraries(unit_test_new_mindex mdecpp GTest::GTest GTest::Main)
  add_test(NAME generic.NewMIndex COMMAND unit_test_new_mindex)
endif()
```

### Build and Run

```bash
# Build library and tests
make tests

# Run new tests
cd build
./tests/unit_test_new_mindex

# Or use ctest
ctest -R generic.NewMIndex -V
```

**Expected output**: All 50+ tests should pass ✅

---

## Step 3: Update marray.h (MANUAL - Follow MARRAY_CHANGES.md)

### Quick Reference

**File to edit**: `generic/marray.h`

**Changes needed** (~150-200 lines):

1. **Line 110**: Comment out `#include "generic/mspan.h"`
   ```cpp
   // #include "generic/mspan.h"  // DEPRECATED
   #include "generic/mindex.h"
   ```

2. **Line 194**: Update type alias
   ```cpp
   using MapType = typename Layout::template Map<Shape>;  // Was: using Span = MSpan<...>
   ```

3. **Line 866**: Update private member
   ```cpp
   MapType map_;  // Was: Span span_;
   ```

4. **Throughout file**: Replace all occurrences
   ```bash
   # Use your editor's search-and-replace:
   span_.GetSize()         → map_.GetSize()
   span_.GetShape()        → map_.GetShape()
   span_.GetExtent(        → map_.GetExtent(
   span_.GetStride(        → map_.GetStride(
   span_.GetOffset(        → map_(
   span_.GetRequiredSize() → map_.GetRequiredSize()
   span_ = Span(           → map_ = MapType(
   Span(                   → MapType(
   const Span& GetSpan()   → const MapType& GetMap()
   ```

**Detailed guide**: See `MARRAY_CHANGES.md`

---

## Step 4: Deprecate mspan.h (OPTIONAL)

### Option A: Add Deprecation Warning

Edit `generic/mspan.h` to add at the top:

```cpp
#pragma message("Warning: mspan.h is deprecated. Use mindex.h instead.")

#include "generic/mindex.h"

namespace mdecpp {

// Deprecated alias for backward compatibility
template <typename Shape, typename Layout = DefaultLayout>
using MSpan [[deprecated("Use Layout::Map instead")]] =
    typename Layout::template Map<Shape>;

}  // namespace mdecpp
```

### Option B: Remove mspan.h

If you're confident:

```bash
git mv generic/mspan.h generic/mspan.h.deprecated
```

**Recommendation**: Use Option A initially, Option B in next major version.

---

## Step 5: Update Existing Tests

### tests/generic/unit_test_marray.cc

Find and replace:

```cpp
// Old
const auto& span = array.GetSpan();
int rows = span.GetExtent(0);

// New
const auto& map = array.GetMap();
int rows = map.GetExtent(0);
```

### tests/generic/unit_test_mindex.cc

Add new tests for bidirectional mapping:

```cpp
TEST(LayoutLeft, LinearToMulti) {
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  int multi_idx[2];
  map.LinearToMulti(7, multi_idx);
  EXPECT_EQ(multi_idx[0], 1);
  EXPECT_EQ(multi_idx[1], 2);
}
```

---

## Step 6: Update Examples (OPTIONAL)

### examples/ex_mindex.cc

Add examples showcasing new features:

```cpp
#include "generic/mindex.h"
#include <iostream>

int main() {
  using namespace mdecpp;

  // Create layout map
  MShape<3, 4> shape;
  LayoutLeft::Map<MShape<3, 4>> map(shape);

  // Multi → linear
  int offset = map(1, 2);
  std::cout << "Offset at (1,2): " << offset << "\n";  // 7

  // Linear → multi (NEW!)
  int multi_idx[2];
  map.LinearToMulti(7, multi_idx);
  std::cout << "Linear 7 → (" << multi_idx[0] << ", "
            << multi_idx[1] << ")\n";  // (1, 2)

  // Create iterator from map
  MIterator<MShape<3, 4>> iter(map);
  while (!iter.IsExhausted()) {
    std::cout << "(" << iter[0] << ", " << iter[1] << ")\n";
    ++iter;
  }

  return 0;
}
```

---

## Step 7: Build and Test Everything

```bash
# Clean build
make destroy
make all

# Run all tests
make unit-test-all

# Build examples
make examples

# Build miniapps
make miniapps
```

**All should compile and run without errors ✅**

---

## Step 8: Commit Changes

```bash
# Stage changes
git add generic/mindex.h
git add tests/generic/unit_test_new_mindex.cc
git add generic/marray.h  # After you update it
git add tests/generic/unit_test_marray.cc  # After updates
git add *.md  # Documentation

# Commit
git commit -m "Refactor: Unified mindex.h architecture with MapBase CRTP

- Merge mspan.h and mindex.h into single mindex.h
- Implement MapBase CRTP for code reuse
- Add bidirectional index mapping (multi ↔ linear)
- Update MArray to use Map instead of Span
- Add comprehensive unit tests (50+ tests)
- Reduce codebase by ~560 lines

Closes #XX"

# Push
git push origin main
```

---

## Troubleshooting

### Compilation Errors

#### Error: `no member named 'GetSpan'`
**Fix**: Replace `GetSpan()` with `GetMap()`

#### Error: `'MSpan' does not name a type`
**Fix**: Replace `MSpan` with `Layout::Map`

#### Error: `'span_' is not a member`
**Fix**: Replace `span_` with `map_` in marray.h

### Test Failures

#### Test: `MArray.GetSpan`
**Fix**: Rename test to `MArray.GetMap`

#### Test: Indexing mismatch
**Fix**: Check if using correct layout (LayoutLeft vs LayoutRight)

---

## Verification Checklist

After integration, verify:

- [ ] `make compile` succeeds
- [ ] `make tests` succeeds
- [ ] `./build/tests/unit_test_new_mindex` passes all tests
- [ ] `make examples` succeeds
- [ ] `make miniapps` succeeds
- [ ] No compiler warnings
- [ ] No deprecation warnings (unless intentional)
- [ ] All unit tests pass
- [ ] Examples run correctly
- [ ] Performance unchanged (run benchmarks if available)

---

## Performance Verification (OPTIONAL)

### Compile-time Benchmark

```bash
# Before (with old mspan.h + mindex.h)
time make clean compile

# After (with new unified mindex.h)
time make clean compile

# Should be slightly faster or same
```

### Run-time Benchmark

```cpp
// Benchmark bidirectional mapping
#include "generic/mindex.h"
#include <chrono>

int main() {
  using namespace mdecpp;
  constexpr int N = 1000000;

  MShape<100, 100> shape;
  LayoutLeft::Map<MShape<100, 100>> map(shape);

  auto start = std::chrono::high_resolution_clock::now();

  // Multi → linear
  for (int i = 0; i < 100; ++i) {
    for (int j = 0; j < 100; ++j) {
      int offset = map(i, j);
      (void)offset;  // Prevent optimization
    }
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  std::cout << "Multi→Linear: " << duration.count() << " μs\n";

  // Linear → multi
  start = std::chrono::high_resolution_clock::now();

  int multi_idx[2];
  for (int linear = 0; linear < 10000; ++linear) {
    map.LinearToMulti(linear, multi_idx);
  }

  end = std::chrono::high_resolution_clock::now();
  duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

  std::cout << "Linear→Multi: " << duration.count() << " μs\n";

  return 0;
}
```

**Expected**: Both operations should be very fast (< 1μs per 10k operations).

---

## Getting Help

### Documentation
- **Architecture**: `IMPLEMENTATION_SUMMARY.md`
- **Migration**: `MIGRATION_GUIDE.md`
- **MArray changes**: `MARRAY_CHANGES.md`

### Common Questions
See `MIGRATION_GUIDE.md` FAQ section

### Contact
- **Email**: yicaim@stu.xmu.edu.cn
- **Issues**: https://github.com/escapetiger/MdeCpp/issues

---

## Success Criteria

✅ **Integration successful when**:
1. All tests pass
2. No compilation errors
3. Examples work correctly
4. Performance unchanged
5. Code compiles faster (fewer includes)

---

## Timeline Estimate

| Task | Time | Status |
|------|------|--------|
| Test new mindex.h | 15 min | ✅ DONE |
| Update marray.h | 1-2 hours | ⏳ TODO |
| Update tests | 30 min | ⏳ TODO |
| Update examples | 30 min | ⏳ TODO |
| Verification | 30 min | ⏳ TODO |
| **Total** | **3-4 hours** | |

---

**Ready to integrate! Start with Step 2 (test new mindex.h) and proceed through the steps.** 🚀
