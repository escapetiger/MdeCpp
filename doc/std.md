# MdeCppCpp Coding Standard

**Scope.**  
This standard specifies coding, naming, documentation, and project structure rules for the **MdeCppCpp** codebase.  
It is normative for all modules and contributions.

**Philosophy.**  
Performance-oriented, readable, testable, and maintainable scientific C++.  
Minimal surprises, explicit ownership, and consistent APIs.

All unspecified conventions **inherit directly** from the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html).

## Project layout

The codebase follows a **strictly layered architecture**, where each layer depends only on lower layers.

| Layer | Purpose | Directory |
| :---- | :------- | :--------- |
| **0 (Foundation)** | Base utilities: logging, memory, config, and error handling | `generic/` |
| **1 (Algebra)** | Multilinear algebra toolkits | `algebra/` |
| **2 (Geometry)** | Computational geometry toolkits | `geometry/` |
| **3 (Approximation)** | Function approximation toolkits | `approx/` |
| **4 (Physics)** | High-level physical simulators | `physics/` |

Each layer must only include headers from **itself or lower layers** to avoid circular dependencies.

## Language

* **Standard:** C++20
* **Dependencies:** Eigen, MKL, CUDA, CGAL, and VTK are permitted.
* **Policy:** Do not introduce new third-party dependencies without prior approval.
* **Headers:** Public headers must not use compiler-specific extensions.
* **STL vs custom utilities:** Prefer project-specific utilities when they provide better control, consistency, or performance portability.

## Style

### General Rule

Follow the [Google C++ Style Guide](https://google.github.io/styleguide/cppguide.html) strictly, except where explicitly modified below.

### Naming Rule

* The **`internal`** namespace follows the ISO/Boost convention (lowercase only).  
* All other symbols follow the unified **MdeCppCpp naming convention** as below.

| Object                      | Style                                 | Example               |
| ---------------------------- | ------------------------------------- | --------------------- |
| Header file (`.h`)           | snake_case                            | `my_header_file.h`    |
| Source file (`.cc`)          | snake_case                            | `my_source_file.cc`   |
| Type / Class / Struct        | PascalCase                            | `MyClassName`         |
| Concept                      | PascalCase                            | `MyConceptName`       |
| Non-constant variable        | snake_case                            | `my_variable`         |
| Constant variable            | PascalCase with prefix `k`            | `kMyConstantVariable` |
| Class data member            | snake_case with postfix `_`           | `my_member_`          |
| Struct data member           | snake_case                            | `my_member`           |
| Function (ordinary)          | PascalCase                            | `ComputeValue()`      |
| Function (accessor/mutator)  | snake_case                            | `value()`, `set_value()` |
| Enumerator                   | PascalCase with prefix `k`            | `kMyEnum`             |
| Macro                        | UPPER_CASE                            | `MY_MACRO`            |
| Template parameter           | PascalCase                            | `MyParameter`         |

**Notes:**

* Public APIs must use self-explanatory names.  
* Ordinary functions (actions) use **PascalCase**.  
* Accessors and mutators use **snake_case** for clarity.  
* Constants and enumerators always begin with `k`.  
* Macros are reserved for diagnostics or compile-time guards.  
* File names must exactly match the primary class or module they define.

### Include Order

Use a **4-level inclusion hierarchy** with blank lines between groups:

1. **Corresponding header:** `"discrete_spectrum.h"`
2. **C++ standard library headers:** `<vector>`, `<cmath>`
3. **Third-party headers:** `<Eigen/Dense>`
4. **Project headers:** `"mdecpp/geometry/..."`

Do **not** use wildcard or relative includes that escape the module directory.

### Header Hygiene

* Always protect headers with a **header guard** (`#ifndef` / `#define` / `#endif`).  
  Use `#pragma once` only when explicitly approved for a given compiler environment.
* Minimize includes in headers; prefer **forward declarations**.
* Never use `using namespace` directives in headers.
* Keep public headers self-contained and include all required dependencies.

### Sketch of comment rule

### Comment and Documentation Rule

Follow [Doxygen’s documentation standard](https://www.doxygen.nl/manual/docblocks.html).

* Use `/** ... */` for multi-line docstrings.  
* Use `///` for short one-line comments.  
* Every public class, function, and constant must have a Doxygen block.  

## Coding habits

### int or size_t

We always use `int` for integer type, `size_t` is only used when it is necessary,
e.g., STL-based utilities.
