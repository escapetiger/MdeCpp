# Developing Guide

As every progammer knows, C++ language is powerful and complex. Different programmer has different habits, which may cause codes bug-prone and hard to read.

The goal of this guide is to provide a unified coding style for all developers who participate in this project.

## Project architecture

TBA.

## Naming rule

The house naming rule is based on [Google Guide](https://google.github.io/styleguide/cppguide.html).

For `internal` namespace, ISO standard (lower case only) is applied to fit standard/boost library.

### Sketch of MDE naming rule

| object                      | style                                 | usage               |
| --------------------------- | ------------------------------------- | ------------------- |
| header file (.h)            | snake case                            | my_header_file.h    |
| source file (.cc)           | snake case                            | my_source_file.cc   |
| type                        | captical camel case                   | MyTypeName          |
| concept                     | captical camel case                   | MyConceptName       |
| class                       | captical camel case                   | MyClassName         |
| struct                      | captical camel case                   | MyStructName        |
| non-constant variable       | snake case                            | my_variable         |
| constant variable           | captical camel case with a prefix 'k' | kMyConstantVariable |
| class data member           | snake case with a postfix '_'         | my_member_          |
| struct data member          | snake case                            | my_member           |
| function (ordinary)         | captical camel case                   | MyFunction()        |
| function (accessor/mutator) | snake case                            | my_accessor()       |
| enumartor                   | captical camel case with a prefix 'k' | kMyEnum             |
| macro                       | upper case                            | MY_MACRO            |
| (*) template parameter      | captical camel case with a prefix '_' | _MyParameter        |

### Sketch of comment rule

See [DoxyGen Tutorial](https://www.doxygen.nl/manual/docblocks.html).

## Coding habits

### int or size_t

We always use `int` for integer type, `size_t` is only used when it is necessary,
e.g., STL-based utilities.
