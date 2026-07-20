# MdeMat to MdeCpp Migration Plan

This document tracks the translation of the MATLAB project MdeMat into the C++
project MdeCpp. The goal is not a line-by-line translation. MdeMat should be
treated as the mathematical reference, while MdeCpp should provide a tested,
typed, performance-oriented C++ implementation.

## Migration Rules

- Port from low-level utilities to high-level solvers.
- Keep public C++ APIs centered on MdeCpp types such as `DVector`, `DMatrix`,
  `DTensor`, `SpDMatrix`, `Operator`, and basis classes.
- Use MATLAB outputs as golden reference data for small deterministic cases.
- Preserve MATLAB's column-major assumptions where possible. MdeCpp defaults to
  `LayoutLeft`, so this is a good fit.
- Convert indexing carefully: MATLAB uses 1-based indexing; C++ uses 0-based
  indexing.
- Prefer Eigen/MKL as backend implementation details, not as the main public API.

## Module Migration Table

| Priority | MdeMat Area | MdeMat Files | MdeCpp Target | Current MdeCpp State | Migration Work | Verification |
| --- | --- | --- | --- | --- | --- | --- |
| P0 | Numeric constants, tolerances, utility math | TODO | `generic/core/numeric.h`, `generic/core/globals.h` | Partly present | Map MATLAB helper functions and naming to C++ equivalents | Unit tests for fuzzy comparisons, powers, norms, constants |
| P0 | Error handling and assertions | TODO | `generic/core/error.h` | Present | Decide when MATLAB errors become `MDECPP_VERIFY`, `MDECPP_ASSERT`, or exceptions | Tests for expected failure paths where practical |
| P0 | Dense vector, matrix, tensor storage | TODO | `generic/array/dsmarray.h` | Strongly present | Match MATLAB shape conventions, reshape behavior, slicing, transpose, and broadcasting | Golden tests for indexing, layout, reshape, transpose, slice |
| P0 | Boundary indexing and finite index sets | MATLAB runtime indexing helpers | `generic/array/mlayout.h`, `generic/array/mindex.h` | Boundary behavior is part of layout maps via padding policies; finite static-rank sets use `MIndexArray` | Use layout padding for boundary lookup and `MIndexArray` for static-rank index enumeration | Unit tests for layout padding, box sets, and total-degree sets |
| P0 | Sparse matrices and sparse tensors | TODO | `generic/array/spmarray.h` | Present, but not included by `marray.h` | Confirm COO/CSR/CSC behavior against MATLAB sparse workflows | Sparse construction, conversion, indexing, reductions |
| P0 | Basic linear algebra operations | TODO | `algebra/blas.h` | Broadly present | Match MATLAB elementwise ops, reductions, products, Kronecker, tensor contractions | Golden tests for small vectors, matrices, tensors |
| P1 | Dense linear solvers | TODO | `algebra/lapack.h`, `algebra/eigen.h` | Eigen-backed solver present | Match MATLAB backslash behavior for diagonal, triangular, SPD, square, rectangular systems | Golden solves and residual checks |
| P1 | Sparse linear solvers | TODO | `algebra/lapack.h`, `algebra/eigen.h` | Eigen sparse solver path present | Validate sparse method selection and conversions | Golden sparse solves and residual checks |
| P1 | Matrix decompositions | TODO | `algebra/decomp.h` | LUP present | Port any MATLAB LU/QR/Cholesky/SVD helpers not covered by Eigen solver | Factorization identities and solve tests |
| P1 | Random number generators | TODO | `random/generator.h` | Present | Decide whether exact MATLAB RNG compatibility is required | Distribution/range tests, seeded reproducibility if required |
| P1 | Sampling and low-discrepancy sequences | TODO | `random/sampler.h`, `random/halton.h`, `random/sobol.h`, etc. | Present | Map MdeMat sampling APIs to C++ samplers | Golden sequence prefixes and statistical sanity checks |
| P1 | Normal and spherical sampling | TODO | `random/normal.h`, `random/spherical.h` | Present | Match input/output shape conventions from MATLAB | Mean/covariance checks, geometric constraints |
| P2 | Function/operator abstraction | TODO | `functional/operator.h` | Present | Map MATLAB function handles/classes to CRTP operators | Eval, derivative, Jacobian, forward/backward tests |
| P2 | Linear and affine functions | TODO | `functional/linear.h` | Present | Match MATLAB function signatures and batch shapes | Golden values and derivatives |
| P2 | Nonlinear distributions/functions | TODO | `functional/nonlinear.h` | Maxwellian present | Port remaining nonlinear functions | Golden values and derivative tests |
| P2 | Polynomial and spectral bases | TODO | `functional/basis.h` | Many bases present | Validate Legendre, Hermite, Chebyshev, Fourier, radial, cardinal, spherical harmonic behavior | Golden basis values, derivatives, mass matrices |
| P3 | Geometry domains | `+core/+geometry/{Geometry,Ball,Sphere,Polytope,Simplex,Orthotope,SegmentByPlaneIntersector,SegmentBySegmentIntersector}.m` | `geometry/{gobject,polytope,ball,sphere,simplex,orthotope,intersector}.h` | Core port complete | Keep adding edge-case golden tests as geometry is used by higher-level modules | CPU/GPU unit tests for magnitude, inside/boundary, coordinates, barycentric maps, and segment intersections |
| P3 | Mesh/discretization structures | TODO | TODO, likely new module | Not present | Identify MdeMat abstractions before designing C++ APIs | Golden mesh counts, connectivity, coordinates |
| P3 | Approximation/projection/interpolation | TODO | `functional/` or new `approx/` module | Partly present via bases | Port projection, interpolation, quadrature-related routines | Golden coefficients, reconstruction errors |
| P4 | PDE/time integration solvers | TODO | New solver/physics modules or `miniapps/` | Mostly not present | Port one complete solver workflow at a time | End-to-end regression against MATLAB output |
| P4 | Full MdeMat examples/scripts | TODO | `examples/`, `miniapps/` | Minimal examples present | Translate scripts into executable examples or miniapps | Reproduce plots/data tables numerically |

## Per-File Inventory Template

Use this table while reading MdeMat source files. One MATLAB file may map to an
existing C++ function, a class method, a new class, or a test-only golden data
generator.

| MdeMat File | Purpose | Inputs | Outputs | Dependencies | C++ Target | Status | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TODO | TODO | TODO | TODO | TODO | TODO | Not started | TODO |

## Suggested Porting Order

1. Freeze shape/layout semantics for dense and sparse arrays.
2. Validate algebra operations against MATLAB golden outputs.
3. Stabilize Eigen conversion and solver behavior.
4. Port random and sampling APIs used by higher-level algorithms.
5. Port functional operators and basis functions.
6. Finish geometry only when a higher-level MdeMat component needs it.
7. Port one end-to-end MdeMat script into a C++ example or miniapp.
8. Repeat by vertical slice: data structures, math kernels, solver, example,
   tests.

## Golden Test Data

For each migrated MATLAB function, save tiny deterministic reference cases. A
good golden case should include:

- simple inputs with hand-checkable results,
- at least one non-square or nontrivial shape if relevant,
- edge cases such as zero, identity, diagonal, empty, or singleton data,
- expected output values and tolerance,
- the MdeMat commit or source version used to generate the reference.

Suggested location:

```text
tests/golden/<module>/<name>.txt
```

For floating-point comparisons, prefer tolerance-based tests rather than exact
equality unless the result is integer or mathematically exact.
