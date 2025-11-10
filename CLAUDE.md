# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MdeCppCpp is a performance-oriented scientific C++ library for multilinear algebra and computational geometry, designed with a strictly layered architecture. The library supports CPU and CUDA backends with optional dependencies on Eigen, MKL, OpenMP, and MPI.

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
- `MDECPP_USE_TESTING`: Enable unit tests (default: ON)
- `MDECPP_USE_EXAMPLES`: Build examples (default: ON)
- `CUDA_ARCH`: Target CUDA architecture (default: sm_86)

### Building

Out-of-source builds are required:

```bash
# Configure and build
mkdir -p build && cd build
cmake ..
make -j$(nproc)

# Build specific targets
make mdecpp           # Build the library only
make examples      # Build all examples
make miniapps      # Build all miniapps
make tests         # Build all tests
make exec          # Build everything (tests + examples + miniapps)
```

### Testing

```bash
# Run all tests
cd build
ctest

# Run specific test
ctest -R unit_tests -V

# Build and run tests
make tests
ctest
```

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
| **0 (Foundation)** | Core utilities: memory management, error handling, device abstraction, timers, option parsing | `generic/` |
| **1 (Algebra)** | Multilinear algebra: multi-dimensional arrays (MArray), array views (MSpan), Eigen integration | `algebra/` |
| **2 (Geometry)** | Computational geometry toolkits (in development) | `geometry/` |
| **3 (Approximation)** | Function approximation toolkits (in development) | `approx/` |
| **4 (Physics)** | High-level physical simulators (in development) | `physics/` |

The `dev/` directory contains experimental/work-in-progress modules (fem, integrate, mesh, random, etc.) not yet integrated into the main library.

### Core Components

**Memory Management (`generic/memory.h`)**: Unified memory abstraction supporting host and device (CUDA) memory with automatic synchronization. The `Memory<T>` class handles allocation, deallocation, and data movement between host and device.

**Multi-dimensional Arrays (`algebra/marray.h`, `algebra/mspan.h`)**:

- `MArray`: Owning container for multi-dimensional data with compile-time or runtime shape
- `MSpan`: Non-owning view with layout policies (LayoutLeft for column-major, LayoutRight for row-major)
- Both support heterogeneous computing (CPU/GPU) and integrate with the Memory layer

**Device Abstraction (`generic/device.h`, `generic/cuda.h`)**: Abstracts CPU/CUDA execution with unified device configuration and kernel launch interfaces.

**Error Handling (`generic/error.h`)**: MDECPP_ASSERT macro for runtime checks in debug builds, MDECPP_VERIFY for release builds.

## Coding Standards

This project strictly follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with specific modifications documented in `doc/std.md`:

### Naming Conventions

- **Files**: snake_case (e.g., `my_header.h`, `my_source.cc`)
- **Types/Classes**: PascalCase (e.g., `MyClassName`)
- **Functions (actions)**: PascalCase (e.g., `ComputeValue()`)
- **Functions (accessors/mutators)**: snake_case (e.g., `value()`, `set_value()`)
- **Variables**: snake_case (e.g., `my_variable`)
- **Constants**: PascalCase with `k` prefix (e.g., `kMyConstant`)
- **Class data members**: snake_case with `_` suffix (e.g., `my_member_`)
- **Struct data members**: snake_case without suffix (e.g., `my_member`)
- **Macros**: UPPER_CASE (e.g., `MY_MACRO`)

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
- **Assertions**: Use `MDECPP_ASSERT` for debug-only checks, `MDECPP_VERIFY` for release checks

## Code Linting

The project uses cpplint with configuration in `CPPLINT.cfg`:

- Line length limit: 100 characters
- Disabled filters: C++11 checks, pragma once, include subdir, runtime references, readability braces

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

## File Structure Notes

- `mdecpp.h`: Master header that includes all public APIs
- `config/_config.h`: Auto-generated during CMake configuration (in build directory)
- `build/`: Out-of-source build directory (not tracked in git)
- `examples/`: Example programs demonstrating library usage
- `tests/`: Unit tests using GoogleTest (when `MDECPP_USE_GTEST` is enabled)
- `miniapps/`: Mini-applications for specific use cases
