# Layout Architecture Redesign

## Current Problem
- LayoutLeft::Map and LayoutRight::Map can be constructed from Shape alone (they compute strides)
- LayoutStride::Map requires both Shape and Strides (user-provided strides)
- This asymmetry breaks SFINAE-based constructor overloading in MIndex/MIterator

## Proposed Solution

### Option 1: Unified Constructor Interface
Add a Shape+Strides constructor to LayoutLeft and LayoutRight (even though they don't use the strides parameter). This makes all three layouts have consistent constructor signatures.

**Pros:**
- Minimal code change
- All layouts have same constructor signatures
- SFINAE becomes unnecessary

**Cons:**
- Conceptually weird to pass strides to LayoutLeft/Right when they're ignored
- Not semantically clean

### Option 2: Layout Traits + Factory Pattern
Define traits to distinguish layouts that can compute strides vs those that need explicit strides.

**Pros:**
- Semantically clean
- Type-safe

**Cons:**
- More complex
- Requires traits infrastructure

### Option 3: Remove LayoutStride Constructor Overloads
For LayoutStride, don't provide convenience constructors in MIndex/MIterator. Users must construct the Map explicitly and pass it.

**Pros:**
- Clean separation
- No SFINAE complexity

**Cons:**
- Less convenient for users

### Option 4: Two-Phase Construction
Separate shape initialization from stride initialization. All layouts start with shape, then optionally set strides.

**Pros:**
- Flexible
- Uniform interface

**Cons:**
- Not constexpr-friendly
- Two-step construction is error-prone

## Recommendation: Option 1 (Unified Constructor)

Add `Map(const Shape& shape, const int* strides)` constructor to LayoutLeft and LayoutRight that ignores the strides parameter and computes them internally. This gives all three layouts the same constructor signature while maintaining their semantic differences internally.
