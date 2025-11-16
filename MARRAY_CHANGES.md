# MArray.h Changes for Map-Centric Design

This document outlines the exact changes needed to update `generic/marray.h` to use the new Map-centric design.

## Summary of Changes

1. **Include**: Replace `#include "generic/mspan.h"` with comment (already includes mindex.h)
2. **Type Aliases**: Replace `using Span = MSpan<Shape, Layout>` with `using MapType = typename Layout::template Map<Shape>`
3. **Private Members**: Replace `Span span_` with `MapType map_`
4. **All API Methods**: Replace `span_.*` with `map_.*`

---

## Detailed Changes

### 1. Header Includes (Line ~110)

**Before:**
```cpp
#include "generic/mspan.h"
#include "generic/mindex.h"
```

**After:**
```cpp
// #include "generic/mspan.h"  // DEPRECATED - functionality now in mindex.h
#include "generic/mindex.h"
```

---

### 2. Type Aliases (Line ~194)

**Before:**
```cpp
template <typename T, typename Shape, typename Layout>
class MArray {
 public:
  using Span = MSpan<Shape, Layout>;
  using DType = T;
```

**After:**
```cpp
template <typename T, typename Shape, typename Layout>
class MArray {
 public:
  using MapType = typename Layout::template Map<Shape>;
  using DType = T;
```

---

### 3. Private Members (Line ~865-866)

**Before:**
```cpp
 private:
  Memory<T> data_;  ///< Underlying memory storage
  Span span_;       ///< Multi-dimensional indexing and shape
```

**After:**
```cpp
 private:
  Memory<T> data_;   ///< Underlying memory storage
  MapType map_;      ///< Layout map (shape + strides + mapping logic)
```

---

### 4. Constructors

All constructors that initialize `span_` need to be updated to initialize `map_`.

#### Example 1: Default Constructor (around line ~930)

**Before:**
```cpp
template <typename T, typename Shape, typename Layout>
MArray<T, Shape, Layout>::MArray() : data_(), span_() {
  if constexpr (Shape::IsStatic()) {
    data_.New(span_.GetRequiredSize());
  }
}
```

**After:**
```cpp
template <typename T, typename Shape, Layout>
MArray<T, Shape, Layout>::MArray() : data_(), map_() {
  if constexpr (Shape::IsStatic()) {
    data_.New(map_.GetRequiredSize());
  }
}
```

#### Example 2: Shape Constructor (around line ~950)

**Before:**
```cpp
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape)
    : data_(), span_(shape) {
  data_.New(span_.GetRequiredSize());
}
```

**After:**
```cpp
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const Shape& shape)
    : data_(), map_(shape) {
  data_.New(map_.GetRequiredSize());
}
```

#### Example 3: Map Constructor (NEW - add this)

**After line ~960, add:**
```cpp
/// @brief Construct from layout map (PRIMARY CONSTRUCTOR)
/// @param map Layout map defining shape and strides
/// @param mt Memory type for allocation
template <typename T, typename Shape, typename Layout>
inline MArray<T, Shape, Layout>::MArray(const MapType& map, MemoryType mt)
    : data_(mt), map_(map) {
  data_.New(map_.GetRequiredSize());
}
```

---

### 5. API Methods - Replace span_. with map_.

**Pattern**: Search and replace `span_.` with `map_.` in all method bodies.

#### GetShape() (Line ~321)

**Before:**
```cpp
inline const Shape& GetShape() const { return span_.GetShape(); }
```

**After:**
```cpp
inline const Shape& GetShape() const { return map_.GetShape(); }
```

#### SetShape() (Line ~325)

**Before:**
```cpp
inline void SetShape(const Shape& shape) {
  if (shape.GetSize() > data_.GetCapacity()) {
    GrowMemory(shape.GetSize());
  }
  span_ = Span(shape);
}
```

**After:**
```cpp
inline void SetShape(const Shape& shape) {
  if (shape.GetSize() > data_.GetCapacity()) {
    GrowMemory(shape.GetSize());
  }
  map_ = MapType(shape);
}
```

#### GetSpan() → GetMap() (Line ~353)

**Before:**
```cpp
inline const Span& GetSpan() const { return span_; }
```

**After:**
```cpp
inline const MapType& GetMap() const { return map_; }
```

#### GetSize() (Line ~375)

**Before:**
```cpp
inline int GetSize() const { return span_.GetSize(); }
```

**After:**
```cpp
inline int GetSize() const { return map_.GetSize(); }
```

#### GetExtent() (Line ~380)

**Before:**
```cpp
inline int GetExtent(int dim) const { return span_.GetExtent(dim); }
```

**After:**
```cpp
inline int GetExtent(int dim) const { return map_.GetExtent(dim); }
```

#### GetIterator() (Line ~388-398)

**Before:**
```cpp
inline MIterator<Shape, Layout> GetIterator() const {
  if constexpr (Shape::IsStatic()) {
    return MIterator<Shape, Layout>();
  } else if constexpr (std::is_same_v<Layout, LayoutStride>) {
    return MIterator<Shape, Layout>(GetShape());
  } else {
    return MIterator<Shape, Layout>(GetShape());
  }
}
```

**After:**
```cpp
inline MIterator<Shape, Layout> GetIterator() const {
  return MIterator<Shape, Layout>(map_);  // Always use map constructor
}
```

---

### 6. Indexing Operators

#### operator() - Multi-dimensional (Line ~475-490)

**Before:**
```cpp
template <typename... Indices>
MDECPP_HOST_DEVICE inline const T& operator()(Indices... indices) const {
  CheckBounds(indices...);
  return data_[span_.GetOffset(indices...)];
}

template <typename... Indices>
MDECPP_HOST_DEVICE inline T& operator()(Indices... indices) {
  CheckBounds(indices...);
  return data_[span_.GetOffset(indices...)];
}
```

**After:**
```cpp
template <typename... Indices>
MDECPP_HOST_DEVICE inline const T& operator()(Indices... indices) const {
  CheckBounds(indices...);
  return data_[map_(indices...)];  // Use map's operator()
}

template <typename... Indices>
MDECPP_HOST_DEVICE inline T& operator()(Indices... indices) {
  CheckBounds(indices...);
  return data_[map_(indices...)];  // Use map's operator()
}
```

---

### 7. MakeRef Methods

#### MakeRef with Shape (around line ~600)

**Before:**
```cpp
inline void MakeRef(T* data, const Shape& shape, bool own = false) {
  data_.MakeRef(data, shape.GetSize(), own);
  span_ = Span(shape);
}
```

**After:**
```cpp
inline void MakeRef(T* data, const Shape& shape, bool own = false) {
  data_.MakeRef(data, shape.GetSize(), own);
  map_ = MapType(shape);
}
```

#### MakeRef with Map (NEW - add this)

**After line ~605, add:**
```cpp
/// @brief Create non-owning reference from map
/// @param data Pointer to external data
/// @param map Layout map defining shape and strides
/// @param own Whether this array owns the data
inline void MakeRef(T* data, const MapType& map, bool own = false) {
  data_.MakeRef(data, map.GetRequiredSize(), own);
  map_ = map;
}
```

---

### 8. Swap Function (Line ~904-907)

**Before:**
```cpp
template <typename T, typename Shape, typename Layout>
inline void Swap(MArray<T, Shape, Layout>& lhs, MArray<T, Shape, Layout>& rhs) {
  std::swap(lhs.data_, rhs.data_);
  std::swap(lhs.span_, rhs.span_);
}
```

**After:**
```cpp
template <typename T, typename Shape, typename Layout>
inline void Swap(MArray<T, Shape, Layout>& lhs, MArray<T, Shape, Layout>& rhs) {
  std::swap(lhs.data_, rhs.data_);
  std::swap(lhs.map_, rhs.map_);
}
```

---

### 9. All Other Methods

**Global replacement**: In all method bodies (lines ~920-1800), replace:
- `span_.GetSize()` → `map_.GetSize()`
- `span_.GetShape()` → `map_.GetShape()`
- `span_.GetExtent(dim)` → `map_.GetExtent(dim)`
- `span_.GetStride(dim)` → `map_.GetStride(dim)`
- `span_.GetOffset(...)` → `map_(...)`  // Note: GetOffset renamed to operator()
- `span_.GetRequiredSize()` → `map_.GetRequiredSize()`
- `Span(shape)` → `MapType(shape)`

---

## Systematic Search and Replace

To update the entire file, run these replacements in order:

1. **Type alias:**
   ```
   using Span = MSpan<Shape, Layout>;
   →
   using MapType = typename Layout::template Map<Shape>;
   ```

2. **Member variable:**
   ```
   Span span_;
   →
   MapType map_;
   ```

3. **All usages:**
   ```
   span_.GetSize()          → map_.GetSize()
   span_.GetShape()         → map_.GetShape()
   span_.GetExtent(         → map_.GetExtent(
   span_.GetStride(         → map_.GetStride(
   span_.GetOffset(         → map_(
   span_.GetRequiredSize()  → map_.GetRequiredSize()
   span_ = Span(            → map_ = MapType(
   Span(                    → MapType(
   ```

4. **API changes:**
   ```
   const Span& GetSpan()    → const MapType& GetMap()
   ```

5. **Comments:**
   ```
   /// Multi-dimensional indexing and shape
   →
   /// Layout map (shape + strides + mapping logic)
   ```

---

## Files to Update

1. **generic/marray.h** - Main changes (this document)
2. **generic/marray.cc** - If implementation file exists, same changes
3. **tests/generic/unit_test_marray.cc** - Update GetSpan() → GetMap()
4. **examples/ex_*.cc** - Update any GetSpan() calls

---

## Verification Checklist

After making changes:

- [ ] Code compiles without errors
- [ ] All unit tests pass
- [ ] No references to `MSpan` in marray.h
- [ ] All `span_.*` replaced with `map_.*`
- [ ] `GetSpan()` renamed to `GetMap()`
- [ ] New `MArray(MapType, MemoryType)` constructor added
- [ ] New `MakeRef(T*, MapType, bool)` method added
- [ ] Swap function updated
- [ ] All examples still work

---

## Estimated Changes

- **Lines modified**: ~150-200
- **New lines added**: ~20-30
- **Lines removed**: 0
- **Net change**: +20-30 lines (new constructors/methods)

---

## Testing

After changes, run:

```bash
# Build library
make compile

# Run unit tests
make unit-test-generic
make unit-test-algebra

# Build examples
make examples

# Test specific functionality
./build/tests/unit_test_generic --gtest_filter="MArray*"
```

---

## Notes

1. **Backward Compatibility**: The `GetSpan()` method is removed and replaced with `GetMap()`. This is a breaking API change but easy to migrate.

2. **Performance**: No performance impact - same inline functions, same memory layout, just different naming.

3. **CUDA**: All `MDECPP_HOST_DEVICE` macros preserved - CUDA code unaffected.

4. **Memory Management**: No changes to Memory<T> usage - only shape/stride management affected.

5. **Views**: LayoutStride-based views now work more naturally with Map instead of Span.

---

## Example: Full Method Before/After

### SetShape(const Shape& shape, MemoryType mt)

**Before:**
```cpp
template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetShape(const Shape& shape, MemoryType mt) {
  if (shape.GetSize() > data_.GetCapacity() || data_.GetMemoryType() != mt) {
    data_.Delete();
    data_.SetMemoryType(mt);
    data_.New(std::max(shape.GetSize(), 2 * data_.GetCapacity()));
  }
  span_ = Span(shape);
}
```

**After:**
```cpp
template <typename T, typename Shape, typename Layout>
inline void MArray<T, Shape, Layout>::SetShape(const Shape& shape, MemoryType mt) {
  if (shape.GetSize() > data_.GetCapacity() || data_.GetMemoryType() != mt) {
    data_.Delete();
    data_.SetMemoryType(mt);
    data_.New(std::max(shape.GetSize(), 2 * data_.GetCapacity()));
  }
  map_ = MapType(shape);
}
```

**Change**: One line - `span_ = Span(shape)` → `map_ = MapType(shape)`

---

This is a systematic, mechanical transformation that can be done with confidence!
