# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

MdeCpp is a performance-oriented scientific C++ library for solving differential equations, designed
with a strictly layered architecture. The library supports CPU and CUDA backends with optional
dependencies on Eigen, MKL, OpenMP, and CGAL. Its goal is to enable high-performance, scalable,
multiscale physical simulation research on a wide variety of devices.

**Inspiration**: Based on MFEM (modular parallel C++ library for finite element methods).

**Provenance**: MdeCpp is a C++ port of a MATLAB project, `MdeMat` (mirrored at `legacy/MdeMat`). It is
not a line-by-line translation — MdeMat is treated as the mathematical reference, while MdeCpp provides
a tested, typed, performance-oriented implementation. `docs/migration.md`, `docs/approx_migration.md`,
and `docs/physics_migration.md` track which MdeMat package maps to which MdeCpp module and how far each
migration has progressed; consult them before porting new functionality from MdeMat so work isn't
duplicated or sequenced out of order.

**Philosophy**: Performance-oriented, readable, testable, and maintainable scientific C++. Minimal
surprises, explicit ownership, and consistent APIs. Do not introduce new third-party dependencies
without prior approval (Eigen, MKL, CUDA, CGAL, and VTK are pre-approved).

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
- `MDECPP_USE_MPI`: Enable MPI backend (default: OFF)
- `MDECPP_DEBUG`: Enable debug mode (default: ON)
- `MDECPP_USE_EXCEPTION`: Enable exceptions (default: ON)
- `MDECPP_USE_GTEST`: Enable GoogleTest library (default: ON)
- `MDECPP_USE_TESTING`: Enable unit tests (default: ON)
- `MDECPP_USE_EXAMPLES`: Build examples (default: ON)
- `MDECPP_USE_MINIAPPS`: Build miniapps (default: ON)
- `MDECPP_USE_BENCHMARKS`: Build benchmarks (default: OFF)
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
make benchmarks       # Build all benchmarks (requires MDECPP_USE_BENCHMARKS=ON)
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
make unit-test-all          # Run generic + algebra tests only (not other layers)
make unit-test-generic      # Run only generic layer tests
make unit-test-algebra      # Run only algebra layer tests
make unit-test-functional   # Run only functional module tests
make unit-test-random       # Run only random module tests

# Or use ctest directly for any layer, including ones without a Makefile shortcut
# (e.g. geometry, integrate, mesh, fem, odeint, analyze, visualize, simulate)
cd build
ctest                               # Run all tests
ctest -R geometry.* -V              # Run all geometry tests with verbose output
ctest -R mesh.* --output-on-failure # Show output only for failures
ctest -R generic.gpu.* -V           # Run GPU tests for generic layer
ctest -R algebra.OpsTest.Abs -V     # Run a specific test case
```

**Test organization**:

- Tests live under `tests/<layer>/` mirroring the source layers (`tests/generic/`, `tests/algebra/`,
  `tests/functional/`, `tests/random/`, `tests/geometry/`, `tests/integrate/`, `tests/mesh/`,
  `tests/fem/`, `tests/odeint/`, `tests/analyze/`, `tests/visualize/`, `tests/simulate/`). Note: the
  `random` module's tests compile slowly.
- Test files follow naming patterns:
  - `unit_test_*.cc`: CPU test files
  - `gpu_unit_test_*.cc`: GPU-specific test files (only built when `MDECPP_USE_CUDA=ON`)
- `tests/CMakeLists.txt` auto-groups test files by their top-level directory and builds one executable
  per group (e.g. `unit_test_generic`, `unit_test_algebra`) — dropping a new `unit_test_*.cc` file into
  an existing `tests/<layer>/` directory is picked up automatically without editing CMake.
- Test naming convention: `<layer>.<TestSuite>.<TestCase>` (e.g., `algebra.OpsTest.Abs`)
  - GPU tests add `.gpu.` prefix: `<layer>.gpu.<TestSuite>.<TestCase>`

**Writing CPU/GPU portable tests** (`tests/common/common.h`):

New tests that allocate `MArray`-based types should use the `TYPED_TEST_SUITE` pattern so they run
automatically on both CPU and GPU memory:

```cpp
#include "common.h"  // provides MdeCppTest<MemType> and AllMemoryTypes

template <typename MemType>
using MyTest = MdeCppTest<MemType>;
TYPED_TEST_SUITE(MyTest, AllMemoryTypes);

TYPED_TEST(MyTest, SomeCase) {
  auto vec = this->template CreateVector<double>(5);
  double data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
  this->InitVector(vec, data);
  const double* ptr = vec.Read(false);  // false = host
  EXPECT_DOUBLE_EQ(ptr[0], 1.0);
}
```

See `tests/CONVERTING_TESTS.md` for the full conversion guide. Tests that don't allocate MArray (e.g.,
`MShape`, `OptParser`) can stay as plain `TEST()` macros.

### Installing

```bash
cd build
cmake -DCMAKE_INSTALL_PREFIX=/path/to/install ..
make install
```

## Architecture

The codebase follows a **strictly layered architecture** where each layer depends only on lower layers
to prevent circular dependencies. The authoritative layer order is `MDECPP_SOURCE_DIRS` in the top-level
`CMakeLists.txt`, which matches the include order in the master header `mdecpp.h`:

```
generic → random → algebra → functional → geometry → integrate → mesh → fem → odeint → analyze → visualize → simulate
```

| Layer | Purpose | Directory |
| ----- | ------- | --------- |
| **Foundation** | Core utilities: memory management, error handling, device abstraction, timers, option/config parsing, multi-dimensional arrays | `generic/` |
| **Random** | Random number generation, low-discrepancy sequences, sampling | `random/` |
| **Algebra** | Multilinear algebra operations, Eigen integration, linear solvers | `algebra/` |
| **Functional** | Function/operator abstraction, polynomial/spectral bases | `functional/` |
| **Geometry** | Computational geometry primitives (balls, spheres, polytopes, simplices, orthotopes, intersectors) | `geometry/` |
| **Integrate** | Quadrature rules (orthotope, sphere, Monte Carlo, Lebedev) and integrator value storage | `integrate/` |
| **Mesh** | Timelines, graphs, structured grids, simplicial triangulations | `mesh/` |
| **FEM** | Finite-element bases (`element/`), spaces (`space/`), assembly kernels (`assembly/`), approximators (`linear/`) | `fem/` |
| **Odeint** | ODE time integrators: explicit RK, implicit/DIRK/BDF, IMEX, operator splitting, matrix exponentials | `odeint/` |
| **Analyze** | Error metrics and convergence-order analysis | `analyze/` |
| **Visualize** | Backend-independent dataset/database/visualizer data layer (no rendering dependency) | `visualize/` |
| **Simulate** | Simulation lifecycle: state containers, scheme configuration, domain setup | `simulate/` |

**Important architectural rules**:

- Each layer may **only include headers** from itself or lower layers.
- Higher layers cannot be included in lower layers (prevents circular dependencies).
- The `develop/` directory contains experimental/work-in-progress modules not yet integrated into the
  main library.
- The `legacy/` directory holds prior implementations (including the MdeMat MATLAB source and earlier
  `mdecpp_v1`/`v0`/`v1`/`v2` C++ attempts) and is not actively maintained — do not build on it directly,
  but it (and MdeMat specifically) is the reference to consult when porting math.
- Concrete PDE solvers belong in `miniapps/`, reusing `simulate` for lifecycle/configuration, `analyze`
  for error studies, and `visualize` for output data preparation — not in the core library layers.
- `docs/std.md`'s layer table (`generic → algebra → geometry → approx → physics`) predates this
  finer-grained split and is stale; treat the table above and `MDECPP_SOURCE_DIRS` as authoritative for
  architecture, but `docs/std.md` still governs naming/style/formatting rules.

### Source Directories

- `generic/`: Foundation layer, organized into subdirectories:
  - `generic/core/`: Fundamental types (`string.h`, `numeric.h`, `operators.h`), error handling, casts
  - `generic/device/`: Device abstraction, memory management, CUDA support
  - `generic/array/`: Multi-dimensional arrays (dense and sparse); `forwards.h` provides forward
    declarations and `concepts.h` provides `DenseMArrayLike`/`SparseMArrayLike`/`MArrayLike` C++20
    concepts, both kept separate from `marray.h` so lighter headers can depend on them without pulling
    in full array implementations
  - `generic/utility/`: Timer, option parser, `ConfigValue`/config-file parsing, other utilities
- `algebra/`: `blas.h` (NumPy-style tensor ops), `decomp.h` (LUP decomposition), `eigen.h` (Eigen
  interop, MKL/Pardiso), `lapack.h` (`LinearSolver` with MATLAB backslash-style method selection),
  `types.h` (shared enums: `TransposeMode`, `TriangleMode`, `DiagonalMode`, `SideMode`)
- `functional/`: `basis.h`, `linear.h`, `nonlinear.h`, `operator.h`
- `random/`: Random number generation utilities (compilation may be slow)
- `geometry/`: `gobject.h` (base geometric object), `ball.h`, `sphere.h`, `simplex.h`, `orthotope.h`,
  `polytope.h`, `intersector.h`
- `integrate/`: `integrate.h`, `integration_rule.h`, `orthotope_rule.h`, `sphere_rule.h`,
  `monte_carlo_rule.h`, `lebedev_rule.h`/`lebedev_tables.h`, `multi_level_integrator.h`, `quadrature.h`
- `mesh/`: `timeline.h`, `graph.h`, `grid.h`, `triangulation.h`, `indexer.h`/`.cc`,
  `boundary_condition.h`
- `fem/`: subdirectories `element/`, `space/`, `assembly/`, `linear/`
- `odeint/`: `explicit.h`, `implicit.h`, `imex.h`, `exponential.h`, `splitting.h`
- `analyze/`: `analyzer.h`, `metric.h`/`.cc`, `finite_element_metric.h`
- `visualize/`: `database.h`, `dataset.h`, `visualizer.h`
- `simulate/`: `state.h`, `scheme.h`, `domain.h`, `kinetic.h`, `config.h`

### Core Components

**Core Utilities (`generic/core/`)**:

- `error.h`: `MDECPP_ASSERT` (debug), `MDECPP_VERIFY` (release)
- `operators.h`: Functor operators (`AddOp`, `MulOp`, etc.)
- `globals.h`: Global I/O streams (`mout`, `merr`) with enable/disable, pretty printing
- `numeric.h`: Numeric constants, fuzzy floating-point comparisons, math functions (`Sqrt`, `Factorial`, `Binomial`)
- `casts.h`: Type conversion utilities (`ToString`, checked numeric casts)
- `string.h`: ASCII-safe string helpers (`ToLowerAscii`, `EqualsIgnoreCase`, etc.)

**Device Abstraction (`generic/device/`)**:

- `device.h`: Device types (cpu, omp, cuda), configuration
- `cuda.h`: CUDA-specific utilities
- `memory.h`: `Memory<T>` class for host/device memory with auto-sync
- `forall.h`: `MDECPP_FORALL_SWITCH` parallel loop abstraction

**Multi-dimensional Arrays (`generic/array/`)**:

- `dsmarray.h`: `DenseMArray` owning container with compile-time or runtime shape
- `spmarray.h`: `SparseMArray` for sparse multi-dimensional data; `spmindex.h`, `spmiterator.h`, `spmlayout.h` are the sparse-specific index/iterator/layout counterparts
- `mshape.h`, `mlayout.h`: Shape and layout (LayoutLeft/LayoutRight/LayoutStride)
- `mindex.h`, `miterator.h`: Multi-dimensional indexing and iteration
- `mobject.h`: CRTP base class for mathematical objects
- `expr.h`: Expression templates for lazy evaluation
- `carray.h`, `uarray.h`: C-style and utility array wrappers
- `marray.h`: Master include for all array types

**Utility Classes (`generic/utility/`)**:

- `timer.h`: Performance timing
- `optparser.h`: Command-line option parsing
- `config.h`/`.cc`: `ConfigValue` variant type (bool/int/double/string/`DVector`/`DMatrix`) and config-file parsing, used by `simulate/` scheme configuration

## Coding Standards

This project strictly follows the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) with specific modifications documented in `docs/std.md` — treat that file as authoritative for naming/style (its architecture table is stale; see above).

### Naming Conventions

| Object | Style | Example |
| ------ | ----- | ------- |
| **Files** | snake_case | `my_header.h`, `my_source.cc` |
| **Types/Classes/Concepts** | PascalCase | `MyClassName` |
| **Template parameters** | PascalCase | `MyParameter` |
| **Functions (actions)** | PascalCase | `ComputeValue()` |
| **Functions (accessors/mutators)** | snake_case | `value()`, `set_value()` |
| **Variables** | snake_case | `my_variable` |
| **Constants/Enumerators** | PascalCase with `k` prefix | `kMyConstant`, `kMyEnum` |
| **Class data members** | snake_case with `_` suffix | `my_member_` |
| **Struct data members** | snake_case without suffix | `my_member` |
| **Macros** | UPPER_CASE | `MY_MACRO` |

The `internal` namespace is an exception: it uses **lowercase only** (ISO/Boost convention).

### Header Hygiene

- Use `#ifndef`/`#define`/`#endif` header guards (not `#pragma once`)
- Include order: (1) corresponding header, (2) C++ stdlib, (3) third-party, (4) project headers
- Minimize includes in headers; prefer forward declarations (e.g. `generic/array/forwards.h`)
- Never use `using namespace` in headers
- All public headers must be self-contained

### Language Standards

- **C++ Standard**: C++20 required
- **Integer types**: Use `int` by default; `size_t` only when necessary for STL compatibility
- **Floating-point**: Use `real_t` (configured via `MDECPP_PRECISION` as float or double)
  - Use `_r` suffix for literals: `3.14_r` for portable real literals
- **Assertions**: Use `MDECPP_ASSERT` for debug-only checks, `MDECPP_VERIFY` for release checks
- **Concepts**: Use C++20 concepts (e.g. `generic/array/concepts.h`) instead of SFINAE for template constraints

### Documentation

- Use Doxygen-style comments for all public APIs
- **Preferred style**: Always use `///` for consistency (as per `docs/std.md`)
- Multi-line comments can also use `/** ... */` format
- Every public class, function, and constant must have a Doxygen block

## Code Linting

The project uses cpplint with configuration in `CPPLINT.cfg`:

- Line length limit: 100 characters
- Disabled filters: C++11 checks, pragma once, include subdir, copyright, runtime references, whitespace newline, readability/braces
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

- `mdecpp.h`: Master header that includes all public APIs, in strict layer-dependency order
- `config/_config.h`: Auto-generated during CMake configuration (in build directory)
- `build/`: Out-of-source build directory (not tracked in git)
- `examples/`: Minimal example programs (`ex0.cc`, `ex0p.cu`) demonstrating library usage
- `tests/`: Unit tests using GoogleTest (when `MDECPP_USE_GTEST` is enabled)
- `miniapps/`: Mini-applications for specific PDE workflows — `advection/`, `diffusion/`, `poisson/`,
  `radiation/`, `plasma/`, `vpfp/` (Vlasov-Poisson-Fokker-Planck), plus `physics_common.h`
- `benchmarks/`: Performance benchmarks (e.g. random sequence generation), built only when
  `MDECPP_USE_BENCHMARKS=ON`
- `legacy/`: Legacy modules and previous implementations (not actively maintained), including the
  `MdeMat` MATLAB reference source
- `develop/`: Experimental/work-in-progress modules not yet wired into the build
- `docs/std.md`: Detailed coding standards document — authoritative source for style rules (its layer
  table is stale; see Architecture above)
- `docs/migration.md`, `docs/approx_migration.md`, `docs/physics_migration.md`: Living trackers for the
  MdeMat → MdeCpp port, module-by-module status, and design notes — check these before starting new
  migration work
