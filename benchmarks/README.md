# MdeCpp Benchmarks

Benchmarks are opt-in so normal development builds stay quick.

```sh
cmake -S . -B build -DMDECPP_USE_BENCHMARKS=ON
cmake --build build --target benchmarks
./build/benchmarks/benchmark_random_sequences 16384 4 20
```

Use these executables to compare C++-specific changes such as cache layout,
allocation strategy, sparse assembly, and sampler state management. Keep each
benchmark deterministic and print a checksum so dead-code elimination or
accidental behavior changes are visible.
