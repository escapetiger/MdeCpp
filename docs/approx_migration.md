# Approx Module Migration

This document tracks the staged migration from MdeMat `+approx` to MdeCpp.

| MdeMat package | MdeCpp target | First C++ milestone | Status |
| --- | --- | --- | --- |
| `+approx/+integrate` | `integrate` | `Quadrature`, orthotope tensor rules, lightweight `Integrator` | Core migrated |
| `+approx/+mesh` | `mesh` | timelines, graphs, separable grids, triangulation topology | Core migrated |
| `+approx/+odeint` | `odeint` | explicit/DIRK/BDF foundations over `DVector` states | Core migrated |
| `+approx/+element` | `fem/element` | L2/H1 element bases over orthotopes and spheres | Core migrated |
| `+approx/+space` | `fem/space` | affine, mesh, spectral, finite-element spaces | Core migrated |
| `+approx/+assembly` | `fem/assembly` | mass/source/elliptic assembly kernels | Core migrated |
| `+approx/+linear` | `fem/linear` or `functional` | modal/nodal approximators after spaces are available | Core migrated |

## Migration Order

1. `integrate`: deterministic quadrature rules and integration value storage.
2. `mesh`: topology and geometry containers without plotting.
3. `fem/element`: local basis/evaluation objects that depend on `integrate`.
4. `fem/space`: global indexing and mappings that depend on `mesh` and elements.
5. `fem/assembly`: operators built from spaces, elements, and quadrature.
6. `odeint`: time integrators, then examples that combine ODE/FEM pieces.

## C++ Design Notes

- Use MdeCpp array types (`DVector`, `DMatrix`, `DTensor`) at public boundaries.
- Prefer CRTP/static APIs for small numerical kernels; use runtime polymorphism
  only where ownership of heterogeneous objects is required.
- Separate data generation from evaluation. For example, quadrature rules return
  `Quadrature<T>`, while `Integrator<T>` stores nodes, weights, and values.
- Keep MATLAB compatibility where it defines numerical semantics, but choose
  stricter validation and explicit shapes in C++.

## Completed Integrate Pieces

- Orthotope tensor-product rule generation.
- Periodic trapezoidal and closed Newton-Cotes rules.
- Gauss-Legendre, Gauss-Lobatto, and standard-normal Gauss-Hermite rules.
- Gauss-trapezoidal sphere rules with Cartesian, standard-spherical, and
  cosine-spherical output modes.
- Seedable Monte Carlo rules for orthotopes and spheres.
- Lebedev sphere rules for all generated point counts advertised by MdeMat
  (`6, 14, 26, 38, 50, 74, 86, 110, 146, 170, 194, 230, 266, 302, 350,
  434, 590, 770, 974, 1202, 1454, 1730, 2030, 2354, 2702, 3074, 3470,
  3890, 4334, 4802, 5810`).
- Lightweight integration value storage, callable/object value evaluation,
  derivative-order partial caching with multi-index metadata, callable
  weight-function application, and weighted summation.
- Explicit deep-copy convenience and MATLAB-style callable extra-argument
  forwarding for value evaluation, weight functions, and one-shot integration.
- Multi-level orthotope integration by recursive subdivision, callable value
  evaluation, derivative-order partial cache propagation, callable weight-function
  application, selected-level integration, Richardson extrapolation, explicit
  deep-copy convenience, and callable extra-argument forwarding.

## Completed Mesh Pieces

- Static and dynamic timelines with step advancement and validation.
- Tensor-product index conversion with empty and periodic padding modes.
- Explicit graph and packed separable graph representations.
- Structured grids from packed axis vertices and uniform bounds.
- Grid boundary/internal element queries, neighbor lookup, graphification,
  collocation, refinement, uniform-grid typed refinement, and diagonal
  Jacobian data.
- Grid and triangulation face scaling factors and deterministic face-side
  direction vectors used by DG flux assemblies.
- Simplicial triangulations over 1D, 2D, and 3D vertex/element arrays with
  orientation repair, face topology, boundary and neighbor queries,
  graphification, collocation, Jacobian data, outward normals, and 1D/2D/3D
  midpoint refinement.
- Triangulation periodic face maps for bounding-box periodicity, periodic
  neighbor lookup, selected-element boundary/internal face filters, neighbor
  local-face lookup, and 3D tetrahedral midpoint refinement.

## Completed FEM Pieces

- Linear, modal, and nodal approximator foundations over existing basis
  objects, including basis evaluation, coefficient evaluation, first
  derivatives, derivative-order vectors for supported bases, mass/design
  construction, projection, fitting, and modal/nodal embedding.
- Tensor-product and total-degree separable bases over one-dimensional factor
  bases, derivative-order evaluation including higher-order Legendre factor
  derivatives, and generic multi-index caches reused from the generic module.
- L2 and H1 element containers with precomputed volume basis values and
  first-derivative integration data.
- Broken-H1 element containers with precomputed volume derivative data and
  indexed flux integration data.
- Modal orthotope element factories for L2, H1, and broken H1 elements using
  tensor-product or total-degree Legendre bases, initialized mass/design
  operators, and nondegenerate face quadrature on collapsed orthotope faces.
- Nodal Gauss-Legendre Lagrange orthotope basis and L2/H1/broken-H1 element
  factories, including first-derivative volume data and nodal
  semi-Lagrangian broken-H1 support.
- Hermite L2 orthotope factories over Gaussian quadrature, including
  temperature-scaled basis evaluation for standard kinetic bases.
- Modal zero-sphere, symmetric-interval, circle, and spherical-surface L2
  element factories using Legendre, Fourier, and spherical-harmonic bases,
  with angular quadrature and automatic Lebedev precision selection.
- Nodal zero-sphere, symmetric-interval, circle, and spherical-surface L2
  element factories using radial basis functions over quadrature nodes.
- Spectral, affine, scaled-affine, mesh, and discontinuous finite-element
  space foundations with reference-element evaluation, collocation forwarding,
  MATLAB-style default volume-node evaluation/collocation, scalar callable
  evaluation/fitting at physical collocation points, direct sample-value
  fitting, element-wise callable means, MATLAB-style callable extra-argument
  forwarding, derivative-order vector evaluation, refinement forwarding, and
  local/global DOF maps.
- Weighted two-space `SumSpace` with split/combine/evaluation helpers.
- Sparse finite-element assembly foundations for zero matrices, repeated and
  element-wise local matrices, local vectors, batched local vectors, subset
  element/DOF assembly, and duplicate-safe sparse accumulation.
- Reference mass, source-vector, multiplier, and reference elliptic stiffness
  assembly helpers with named source/multiplier/elliptic assembly wrappers,
  including source vectors evaluated from scalar callables on physical
  collocation points and multiplier matrices from pointwise/scalar-callable
  coefficients, with source/multiplier callable extra-argument forwarding.
- Reference flux mass/vector kernels, boundary trace assembly, and
  constant-field upwind matrix/vector assemblers using mesh neighbor/local-face
  data and inflow Dirichlet boundary evaluation, with callable extra-argument
  forwarding for trace batches and upwind boundary data.
- Batched boundary trace vector assembly for repeated and element-wise flux
  data, reusing the global sparse vector-batch assembly path.
- Callable all-boundary trace vector-batch assembly that accumulates
  normal-scaled contributions into one sparse batch per spatial dimension.
- Elliptic force-completion helper that augments singular systems with the
  finite-element mean constraint and matching zero right-hand side entry.
- DG adjoint block assembly for constant and element-wise diffusion tensors,
  including MATLAB-style penalty scope/bias descriptors, internal/Dirichlet
  flux penalties, Dirichlet boundary vectors, and elliptic matrix/vector
  composition from adjoint blocks.
- Pointwise scalar coefficient functions for adjoint volume, flux, and
  Dirichlet boundary-vector assembly, matching the MATLAB `function_handle`
  adjoint field path, including extra-argument forwarding for pointwise fields
  and boundary callables.
- Semi-Lagrangian broken-H1 orthotope volume clipping with eulerian
  first-partial cache data, and finite-element transport assembly for uniform
  grids, including periodic transport matrices and Dirichlet boundary source
  vectors from characteristic intersections with return-value,
  output-argument, or extra-argument boundary callables.
- Semi-Lagrangian broken-H1 orthotope flux-piece clipping with per-face
  inflow/outflow and upstream integration data for transport formulations.

## Completed Generic Support Pieces

- Empty compressed sparse matrices now initialize their outer pointer data, so
  zero matrices produced through COO-to-CSR/CSC conversion can safely
  participate in later sparse accumulation.

## Completed Odeint Pieces

- Dynamic-timeline explicit ODE integration foundation over `DVector` states.
- `DMatrix`-backed state history shared by one-step and multistep integrators.
- Base custom-step hooks that commit through the common timeline and state
  history path, matching MATLAB's `fn` escape hatch for specialized steps.
- Forward Euler, explicit midpoint, Heun, SSPRK2, SSPRK3, and classic RK4
  coefficients and step methods.
- RHS evaluation supports either output-argument callables or callables that
  return a `DVector`.
- Explicit Runge-Kutta linear stepping for `M du/dt = L u + s`, including
  optional mass solves, source vectors, and time-dependent callable sources.
- Linear implicit stepping through existing algebra `LinearSolve`.
- DIRK and BDF linear solve helpers for mass/source systems, including
  time-dependent callable sources.
- BDF augmented linear stepping and solve loops for coupled constraint systems
  with explicit state and auxiliary-variable output.
- Backward Euler, implicit midpoint, SDIRK2, SDIRK3, SDIRK4, and ESDIRK3
  coefficient tables.
- Variable-step BDF2 and BDF3 coefficients with first-step order reduction
  matching the MATLAB logic.
- ARS111, ARS222, and ARS443 IMEX Runge-Kutta coefficient tables with linear
  implicit solves, callable explicit RHS evaluation, and callable implicit
  source terms.
- Lie-Trotter and Strang splitting foundations using variadic `DVector`
  factor step callables.
- Matrix exponential and `ExpSeq` phi-function sequence utility returning
  `DTensor` terms, with Padé scaling-and-squaring for `phi_0` and stable
  series handling for small or singular matrices.

## Release Notes

- MATLAB plotting helpers and demo scripts are not part of the core library
  migration; translate them into examples or miniapps only when a numerical
  workflow needs an executable regression.
- MATLAB's mutable ODE `setLhs`/`setRhs`/`stage` façade is represented in C++
  by direct `Step*` and `Solve*` methods over explicit `DVector`/`DMatrix`
  inputs, plus custom step hooks and callable source overloads.
- Public migrated APIs use MdeCpp array types (`DVector`, `DMatrix`,
  `DTensor`) at numerical boundaries; internal STL containers remain only for
  ownership of variable-length implementation details.
