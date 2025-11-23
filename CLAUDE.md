# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MdeCpp is a performance-oriented scientific C++ library for solving differential equations, designed with a strictly layered architecture. The library supports CPU and CUDA backends with optional dependencies on Eigen, MKL, OpenMP, and CGAL. Its goal is to enable high-performance, scalable, multiscale physical simulation research on a wide variety of devices.

**Inspiration**: Based on MFEM (modular parallel C++ library for finite element methods).

**Philosophy**: Performance-oriented, readable, testable, and maintainable scientific C++. Minimal surprises, explicit ownership, and consistent APIs. Do not introduce new third-party dependencies without prior approval.

## Build System

### Configuration

Configuration is managed through CMake with two key files:

- `config/defaults.cmake`: Default build options
- `config/user.cmake`: Optional user overrides (not tracked in git)

Key CMake options (set via `-D` flags or in `config/user.cmake`):

- `BUILD_SHARED_LIBS`: Build shared library (default: OFF)
- `CMAKE_BUILD_TYPE`: Debug or Release (default: Release)
- `MDECPP_PRECISION`: single or double (default: double)
- `MDECPP_USE_CUDA`: Enable CUDA backend (default: OFF)
- `MDECPP_USE_EIGEN`: Enable Eigen library (default: OFF)
- `MDECPP_USE_MKL`: Enable Intel MKL (default: OFF)
- `MDECPP_USE_OPENMP`: Enable OpenMP (default: OFF)
- `MDECPP_DEBUG`: Enable debug mode (default: ON)
- `MDECPP_USE_EXCEPTION`: Enable exceptions (default: ON)
- `MDECPP_USE_GTEST`: Enable GoogleTest library (default: ON)
- `MDECPP_USE_TESTING`: Enable unit tests (default: ON)
- `MDECPP_USE_EXAMPLES`: Build examples (default: ON)
- `MDECPP_USE_MINIAPPS`: Build miniapps (default: ON)
- `CUDA_ARCH`: Target CUDA architecture (default: sm_86)

### Building

Out-of-source builds are required. The project includes a root-level Makefile with convenient shortcuts:

```bash
# Quick build (recommended)
make all              # Configure and compile
make compile          # Build library only

# Build specific components
make examples         # Build all examples
make miniapps         # Build all miniapps
make tests            # Build all tests

# Or use CMake directly
mkdir -p build && cd build
cmake ..
make -j$(nproc)

# Build specific targets with CMake
cd build
make mdecpp           # Build the library only
make examples         # Build all examples
make miniapps         # Build all miniapps
make tests            # Build all tests
```

**Clean commands**:

```bash
make clean            # Clean build artifacts
make destroy          # Remove entire build/ directory
```

### Testing

The project uses GoogleTest for unit testing with automatic test grouping by layer.

```bash
# Build and run all tests (using Makefile shortcuts)
make tests                  # Build all tests
make unit-test-all          # Run all tests
make unit-test-generic      # Run only generic layer tests
make unit-test-algebra      # Run only algebra layer tests
make unit-test-functional   # Run only functional module tests
make unit-test-random       # Run only random module tests

# Or use ctest directly
cd build
ctest                               # Run all tests
ctest --output-on-failure           # Show output only for failures
ctest -R algebra.* -V               # Run all algebra tests with verbose output
ctest -R generic.gpu.* -V           # Run GPU tests for generic layer
ctest -R algebra.OpsTest.Abs -V     # Run a specific test case
```

**Test organization**:

- Tests are organized by layer: `tests/generic/`, `tests/algebra/`, `tests/functional/`, `tests/random/` (note: random module compilation can be slow)
- Test files follow naming patterns:
  - `unit_test_*.cc`: CPU test files
  - `gpu_unit_test_*.cc`: GPU-specific test files (only built when `MDECPP_USE_CUDA=ON`)
- CMake automatically groups tests by directory and builds one executable per layer:
  - `unit_test_generic`: CPU tests for generic layer
  - `unit_test_algebra`: CPU tests for algebra layer
  - `gpu_unit_test_generic`: GPU tests for generic layer (if CUDA enabled)
  - `gpu_unit_test_algebra`: GPU tests for algebra layer (if CUDA enabled)
- Test naming convention: `<layer>.<TestSuite>.<TestCase>` (e.g., `algebra.OpsTest.Abs`)
  - GPU tests add `.gpu.` prefix: `<layer>.gpu.<TestSuite>.<TestCase>`
- Each test file uses GoogleTest macros (`TEST()`, `EXPECT_EQ()`, etc.)

### Installing

```bash
cd build
cmake -DCMAKE_INSTALL_PREFIX=/path/to/install ..
make install
```

## Architecture

The codebase follows a **strictly layered architecture** where each layer depends only on lower layers to prevent circular dependencies:

| Layer | Purpose | Directory |
|-------|---------|-----------|
| **0 (Foundation)** | Core utilities: memory management, error handling, device abstraction, timers, option parsing, multi-dimensional arrays | `generic/` |
| **1 (Algebra)** | Multilinear algebra operations, Eigen integration, linear solvers | `algebra/` |
| **2 (Geometry)** | Computational geometry toolkits (in development) | `geometry/` |
| **3 (Approximation)** | Function approximation toolkits (in development) | `approx/` |
| **4 (Physics)** | High-level physical simulators (in development) | `physics/` |

**Important architectural rules**:

- Each layer may **only include headers** from itself or lower layers
- Higher layers cannot be included in lower layers (prevents circular dependencies)
- The `dev/` directory contains experimental/work-in-progress modules not yet integrated into the main library

### Source Directories

The library is built from the following source directories (as defined in CMakeLists.txt):

- `generic/`: Foundation layer (Layer 0), organized into subdirectories:
  - `generic/core/`: Fundamental types, concepts, error handling
  - `generic/device/`: Device abstraction, memory management, CUDA support
  - `generic/array/`: Multi-dimensional arrays (dense and sparse)
  - `generic/utility/`: Timer, option parser, and other utilities
- `algebra/`: Algebra layer (Layer 1)
- `functional/`: Function basis and operators (recently integrated as of 2025/11/13)
- `random/`: Random number generation utilities (recently integrated; compilation may be slow)

### Core Components

**Core Utilities (`generic/core/`)**:

- `typedefs.h`: Basic type definitions (`real_t`, precision settings)
- `concepts.h`: C++20 concepts for type constraints
- `error.h`: `MDECPP_ASSERT` (debug), `MDECPP_VERIFY` (release)
- `operators.h`: Functor operators (`AddOp`, `MulOp`, etc.)

**Device Abstraction (`generic/device/`)**:

- `device.h`: Device types (cpu, omp, cuda), configuration
- `cuda.h`: CUDA-specific utilities
- `memory.h`: `Memory<T>` class for host/device memory with auto-sync
- `forall.h`: `MDECPP_FORALL_SWITCH` parallel loop abstraction

**Multi-dimensional Arrays (`generic/array/`)**:

- `dsmarray.h`: `DenseMArray` owning container with compile-time or runtime shape
- `spmarray.h`: `SparseMArray` for sparse multi-dimensional data
- `mshape.h`, `mlayout.h`: Shape and layout (LayoutLeft/LayoutRight/LayoutStride)
- `mindex.h`, `miterator.h`: Multi-dimensional indexing and iteration
- `mobject.h`: CRTP base class for mathematical objects
- `expr.h`: Expression templates for lazy evaluation
- `carray.h`, `uarray.h`: C-style and utility array wrappers
- `marray.h`: Master include for all array types

**Utility Classes (`generic/utility/`)**:

- `timer.h`: Performance timing
- `optparser.h`: Command-line option parsing

## Coding Standards

This project strictly follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with specific modifications documented in `docs/std.md`:

### Naming Conventions

| Object | Style | Example |
|--------|-------|---------|
| **Files** | snake_case | `my_header.h`, `my_source.cc` |
| **Types/Classes** | PascalCase | `MyClassName` |
| **Functions (actions)** | PascalCase | `ComputeValue()` |
| **Functions (accessors/mutators)** | snake_case | `value()`, `set_value()` |
| **Variables** | snake_case | `my_variable` |
| **Constants** | PascalCase with `k` prefix | `kMyConstant` |
| **Class data members** | snake_case with `_` suffix | `my_member_` |
| **Struct data members** | snake_case without suffix | `my_member` |
| **Macros** | UPPER_CASE | `MY_MACRO` |

### Header Hygiene

- Use `#ifndef`/`#define`/`#endif` header guards (not `#pragma once`)
- Include order: (1) corresponding header, (2) C++ stdlib, (3) third-party, (4) project headers
- Minimize includes in headers; prefer forward declarations
- Never use `using namespace` in headers
- All public headers must be self-contained

### Language Standards

- **C++ Standard**: C++20 required
- **Integer types**: Use `int` by default; `size_t` only when necessary for STL compatibility
- **Floating-point**: Use `real_t` (configured via `MDECPP_PRECISION` as float or double)
  - Use `_r` suffix for literals: `3.14_r` for portable real literals
- **Assertions**: Use `MDECPP_ASSERT` for debug-only checks, `MDECPP_VERIFY` for release checks
- **Concepts**: Use C++20 concepts (defined in `generic/concepts.h`) instead of SFINAE for template constraints

### Documentation

- Use Doxygen-style comments for all public APIs
- **Preferred style**: Always use `///` for consistency (as per `docs/std.md`)
- Multi-line comments can also use `/** ... */` format
- Every public class, function, and constant must have a Doxygen block

## Code Linting

The project uses cpplint with configuration in `CPPLINT.cfg`:

- Line length limit: 100 characters
- Disabled filters: C++11 checks, pragma once, include subdir, copyright, runtime references, whitespace newline
- Excluded directories: `doc/*`, `config/*`

To lint your code:

```bash
cpplint --recursive generic/ algebra/ tests/ examples/
```

## Common Development Patterns

### Working with MArray

```cpp
// Create dynamic array
mdecpp::VectorNr vec(10);              // 1D array of real_t with 10 elements
mdecpp::MatrixNr mat(3, 4);            // 2D array 3x4

// Static-size arrays
mdecpp::Vector3r v3;                   // 3D vector of real_t
mdecpp::Matrix3r m3;                   // 3x3 matrix

// Access elements
vec[i] = 1.0;
mat(i, j) = 2.0;

// CUDA memory
mdecpp::VectorNr gpu_vec(mdecpp::MemoryType::DEVICE, 100);
gpu_vec.UseDevice(true);
const real_t* dev_ptr = gpu_vec.Read(true);  // Get device pointer
```

### CUDA Support

When `MDECPP_USE_CUDA` is enabled:

- Use `MDECPP_HOST_DEVICE` macro for functions callable from both host and device
- Source files with CUDA code use `.cu` extension
- Memory objects can allocate on host or device via `MemoryType` enum
- The build system automatically sets CUDA architecture via `CUDA_ARCH`

### Third-Party Integration

- **Eigen**: When `MDECPP_USE_EIGEN` is enabled, include `algebra/eigen.h` for interop utilities
- **MKL**: Requires sourcing Intel's `mklvars.sh` before building; provides BLAS/LAPACK and optionally Eigen-MKL-Pardiso integration
- **OpenMP**: Enabled via `MDECPP_USE_OPENMP` for parallel CPU execution

## Git Workflow

The root Makefile includes convenient git shortcuts for common operations:

```bash
# Quick save: add, commit, and push
make git-save MSG="your commit message"
make save MSG="your commit message"      # Alias for git-save

# Status and information
make git-status       # Show repository status
make git-log          # Show commit history (last 10)
make git-diff         # Show diff of changes
make git-info         # Show branch and remote info

# Common operations
make git-add          # Stage all changes
make git-commit MSG="message"   # Commit with message
make git-ac MSG="message"       # Add and commit
make git-push         # Push to remote
make git-pull         # Pull from remote

# Branch management
make git-branch-create BRANCH=name
make git-branch-switch BRANCH=name

# User configuration
make git-whoami       # Show current git user config
make git-login NAME="Your Name" EMAIL="you@example.com"

# See all git shortcuts
make git-help
```

## File Structure Notes

- `mdecpp.h`: Master header that includes all public APIs
- `config/_config.h`: Auto-generated during CMake configuration (in build directory)
- `build/`: Out-of-source build directory (not tracked in git)
- `examples/`: Example programs demonstrating library usage
- `tests/`: Unit tests using GoogleTest (when `MDECPP_USE_GTEST` is enabled)
- `miniapps/`: Mini-applications for specific use cases (e.g., `vpfp/` for Vlasov-Poisson-Fokker-Planck)
- `legacy/`: Legacy modules and previous implementations (not actively maintained)
- `functional/`: Function basis and operator module (integrated as of 2025/11/13)
- `random/`: Random number generation module (integrated as of 2025/11/13; note: compilation can be slow)
- `docs/std.md`: Detailed coding standards document - authoritative source for style rules
