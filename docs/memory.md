# Memory System Documentation

## Table of Contents

1. [Introduction](#introduction)
2. [Core Concepts](#core-concepts)
3. [Memory Types](#memory-types)
4. [Allocation Strategies](#allocation-strategies)
5. [Synchronization](#synchronization)
6. [Usage Examples](#usage-examples)
7. [Performance Tips](#performance-tips)
8. [API Reference](#api-reference)
9. [Common Patterns](#common-patterns)
10. [Troubleshooting](#troubleshooting)

## Introduction

The MdeCpp Memory system provides a unified abstraction for managing data across different memory spaces, particularly CPU (host) and GPU (device) memory. This system enables seamless heterogeneous computing by automatically handling data transfers between host and device while providing a simple, intuitive API.

### Key Features

- **Unified Interface**: Single API works with both host and device memory
- **Automatic Synchronization**: Data transfers happen automatically when needed
- **Lazy Allocation**: Memory is allocated only when necessary
- **Validity Tracking**: System tracks which memory space has current data
- **Zero-Copy Views**: Create aliases to existing data without copying

### When to Use

Use the Memory system when:

- Your code needs to run on both CPU and GPU
- You want to minimize manual data transfers
- You need automatic synchronization between host and device
- You're working with large datasets that benefit from device acceleration

## Core Concepts

### Dual Pointer System

The Memory system maintains two pointers:

```cpp
void* h_ptr;  // Host (CPU) pointer
void* d_ptr;  // Device (GPU) pointer
```

**Important**: These two pointers are **NOT always pointing to the same data**. The system tracks which one has the current valid data.

### Lazy Allocation

Memory is allocated **lazily** (on-demand):

1. When you create a `Memory<T>` object with `MemoryType::kDevice`:
   - Device memory is allocated immediately (d_ptr)
   - Host memory is **NOT** allocated yet (h_ptr = nullptr)

2. When you first access host memory:
   - Host memory is allocated automatically
   - Data is copied from device to host if needed

**Benefit**: Saves memory when you only need device operations.

### Validity Flags

The system uses flags to track which memory space has current data:

```cpp
kValidHost    // Host memory has current data
kValidDevice  // Device memory has current data
```

**Possible States**:

| State         | kValidHost | kValidDevice | Meaning                             |
| ------------- | ---------- | ------------ | ----------------------------------- |
| Host only     | ✓          | ✗            | Data is current on host             |
| Device only   | ✗          | ✓            | Data is current on device           |
| Both valid    | ✓          | ✓            | Data is synchronized (same on both) |
| Neither valid | ✗          | ✗            | Memory allocated but uninitialized  |

### Automatic Synchronization

The system automatically transfers data when needed:

```cpp
// Create device memory
Memory<float> mem(MemoryType::kDevice, 100);

// Write on device
float* d_data = mem.Write(MemoryClass::kDevice);  // kValidDevice=true, kValidHost=false
// ... modify d_data on GPU ...

// Read on host - automatic transfer!
const float* h_data = mem.Read(MemoryClass::kHost);  // Copies device→host
                                                      // kValidHost=true, kValidDevice=true
```

**No manual cudaMemcpy required!**

## Memory Types

The `MemoryType` enum defines where memory is allocated:

### Basic Types

| Type       | Location | Description         | Use Case            |
| ---------- | -------- | ------------------- | ------------------- |
| `kHost`    | CPU RAM  | Standard CPU memory | CPU-only operations |
| `kDevice`  | GPU VRAM | GPU device memory   | GPU computations    |
| `kManaged` | Unified  | CUDA managed memory | Automatic migration |

### Aligned Types

| Type      | Location | Alignment | Description               |
| --------- | -------- | --------- | ------------------------- |
| `kHost32` | CPU RAM  | 32 bytes  | SIMD-optimized memory     |
| `kHost64` | CPU RAM  | 64 bytes  | Cache-line aligned memory |

**Note**: Aligned memory types improve CPU vectorization performance.

### Choosing Memory Type

**Use `kHost` when**:

- CPU-only operations
- No GPU available
- Small datasets

**Use `kDevice` when**:

- GPU-accelerated operations
- Large datasets
- Parallel computations

**Use `kManaged` when**:

- Frequent host-device transfers
- Prototyping (slower but more convenient)
- CUDA hardware supports efficient page migration

## Allocation Strategies

### Device-First Allocation

When you create Memory with `MemoryType::kDevice`:

```cpp
Memory<float> mem(MemoryType::kDevice, 1000);
```

**What happens**:

1. Device memory (d_ptr) allocated: 1000 × sizeof(float) bytes on GPU
2. Host memory (h_ptr) = nullptr (not allocated yet)
3. Flags: kOwnsDevice=true, kValidDevice=false (allocated but uninitialized)

### Lazy Host Allocation

When you first access host memory:

```cpp
float* h_data = mem.HostWrite();  // or mem.Read(MemoryClass::kHost)
```

**What happens**:

1. Host memory (h_ptr) allocated: 1000 × sizeof(float) bytes on CPU
2. If device has valid data, copies device→host
3. Flags: kOwnsHost=true, kValidHost=true

### Memory Lifecycle

```
Creation (kDevice)
    ↓
[d_ptr allocated, h_ptr=nullptr]
    ↓
First host access
    ↓
[h_ptr allocated, data synchronized]
    ↓
Continue using...
    ↓
Destruction
    ↓
[Both h_ptr and d_ptr freed automatically]
```

## Synchronization

### How Synchronization Works

The system uses three key methods with different synchronization behaviors:

#### Read Access

```cpp
const T* Read(MemoryClass mc);
```

- Does **NOT** invalidate other memory
- Synchronizes data if needed
- Both host and device remain valid after read

**Example**:
```cpp
Memory<int> mem(MemoryType::kDevice, 100);
int* d_data = mem.Write(MemoryClass::kDevice);  // Write on device
// State: kValidDevice=true, kValidHost=false

const int* h_data = mem.Read(MemoryClass::kHost);  // Read on host
// State: kValidDevice=true, kValidHost=true (both valid!)
```

#### Write Access

```cpp
T* Write(MemoryClass mc);
```

- **Invalidates** other memory space
- Only the written memory is valid after write
- Next read from other space will trigger synchronization

**Example**:
```cpp
Memory<int> mem(MemoryType::kDevice, 100);
int* d_data = mem.Write(MemoryClass::kDevice);
// State: kValidDevice=true, kValidHost=false

int* h_data = mem.Write(MemoryClass::kHost);  // Write on host
// State: kValidDevice=false, kValidHost=true (device invalidated!)

const int* d_data2 = mem.Read(MemoryClass::kDevice);  // Copies host→device
// State: kValidDevice=true, kValidHost=true
```

#### ReadWrite Access

```cpp
T* ReadWrite(MemoryClass mc);
```

- Synchronizes data if needed
- Does **NOT** invalidate other memory immediately
- Use when you plan to both read and write

**When to use**: Modifying existing data (e.g., `array[i] += 1`)

### Synchronization State Diagram

```
Initial State (after device write)
┌─────────────────────────────┐
│ kValidDevice = true         │
│ kValidHost = false          │
└─────────────────────────────┘
              ↓
      Read(kHost) called
              ↓
    [Device → Host copy]
              ↓
┌─────────────────────────────┐
│ kValidDevice = true         │
│ kValidHost = true           │  ← Both valid
└─────────────────────────────┘
              ↓
      Write(kHost) called
              ↓
┌─────────────────────────────┐
│ kValidDevice = false        │  ← Device invalidated
│ kValidHost = true           │
└─────────────────────────────┘
              ↓
      Read(kDevice) called
              ↓
    [Host → Device copy]
              ↓
┌─────────────────────────────┐
│ kValidDevice = true         │
│ kValidHost = true           │  ← Both valid again
└─────────────────────────────┘
```

## Usage Examples

### Example 1: Basic Device Memory

```cpp
#include "generic/memory.h"

// Create device memory for 1000 floats
Memory<float> mem(MemoryType::kDevice, 1000);

// Write on device
float* d_ptr = mem.Write(MemoryClass::kDevice);
// ... launch CUDA kernel to fill d_ptr ...

// Read on host (automatic device→host copy)
const float* h_ptr = mem.Read(MemoryClass::kHost);
for (int i = 0; i < 1000; ++i) {
  std::cout << h_ptr[i] << " ";
}
```

### Example 2: Host-to-Device Workflow

```cpp
// Create host memory
Memory<double> mem(MemoryType::kHost, 500);

// Fill data on host
double* h_data = mem.HostWrite();
for (int i = 0; i < 500; ++i) {
  h_data[i] = i * 0.5;
}

// Access on device (automatic host→device copy)
const double* d_data = mem.Read(MemoryClass::kDevice);
// ... use d_data in CUDA kernel ...
```

### Example 3: Using MArray (High-Level API)

```cpp
#include "generic/marray.h"

// Create 1D array on device
VectorNr vec(MemoryType::kDevice, 100);

// Write on device
real_t* d_ptr = vec.Write(true);  // true = device
// ... fill data on device ...

// Read on host
const real_t* h_ptr = vec.Read(false);  // false = host
// Data automatically synchronized!

// Or use convenience methods
real_t* h_write = vec.HostWrite();
const real_t* h_read = vec.HostRead();
```

### Example 4: Avoiding Unnecessary Copies

```cpp
Memory<float> mem(MemoryType::kDevice, 1000);

// ❌ BAD: Causes multiple copies
float* d_data = mem.Write(MemoryClass::kDevice);
// ... GPU work ...
const float* h_data = mem.Read(MemoryClass::kHost);  // Copy 1: device→host
// ... CPU work ...
float* d_data2 = mem.Write(MemoryClass::kDevice);    // Copy 2: host→device

// ✅ GOOD: Batch operations
float* d_data = mem.Write(MemoryClass::kDevice);
// ... do ALL GPU work here ...
const float* h_data = mem.Read(MemoryClass::kHost);  // Single copy
// ... do ALL CPU work here ...
```

### Example 5: Zero-Copy Alias

```cpp
Memory<int> original(MemoryType::kDevice, 1000);
// ... fill original with data ...

// Create alias (shares same memory)
Memory<int> alias;
alias.MakeAlias(original, 0, 1000);

// Modifying alias modifies original!
int* alias_ptr = alias.Write(MemoryClass::kDevice);
alias_ptr[0] = 42;

const int* orig_ptr = original.Read(MemoryClass::kDevice);
// orig_ptr[0] == 42 (same memory)
```

## Performance Tips

### 1. Minimize Host-Device Transfers

**Problem**: Data transfers between host and device are slow (PCIe bandwidth).

**Solution**: Batch operations on the same device.

```cpp
// ❌ SLOW: Ping-pong between host and device
for (int i = 0; i < 100; ++i) {
  float* d_data = mem.Write(MemoryClass::kDevice);  // Host→Device copy
  // ... small GPU work ...
  const float* h_data = mem.Read(MemoryClass::kHost);  // Device→Host copy
}

// ✅ FAST: Keep data on device
float* d_data = mem.Write(MemoryClass::kDevice);  // Single copy
for (int i = 0; i < 100; ++i) {
  // ... all GPU work here ...
}
const float* h_data = mem.Read(MemoryClass::kHost);  // Single copy
```

### 2. Use Device-Only Workflow When Possible

If you don't need host access, don't request it!

```cpp
// Device-only workflow (no host allocation)
Memory<float> mem(MemoryType::kDevice, 1000);
float* d_data = mem.Write(MemoryClass::kDevice);
// ... GPU kernels ...
const float* d_result = mem.Read(MemoryClass::kDevice);
// ... more GPU work ...
// h_ptr never allocated → saves memory!
```

### 3. Prefer Read Over ReadWrite

Use the most restrictive access level:

```cpp
// If you only need to read:
const float* data = mem.Read(MemoryClass::kHost);  // ✅ Clear intent

// Don't use write if you don't modify:
float* data = mem.Write(MemoryClass::kHost);  // ❌ Invalidates device unnecessarily
```

### 4. Reuse Memory Objects

Creating/destroying memory repeatedly is expensive:

```cpp
// ❌ SLOW: Repeated allocation
for (int iter = 0; iter < 100; ++iter) {
  Memory<float> temp(MemoryType::kDevice, 1000);  // Allocate
  // ... use temp ...
}  // Deallocate

// ✅ FAST: Allocate once
Memory<float> workspace(MemoryType::kDevice, 1000);
for (int iter = 0; iter < 100; ++iter) {
  // ... reuse workspace ...
}
```

### 5. Understand When Copies Happen

The key rule: **Write invalidates, Read synchronizes**

```cpp
Memory<float> mem(MemoryType::kDevice, 1000);

// Scenario A: Multiple reads (NO copies after first)
mem.Write(MemoryClass::kDevice);              // d_valid=T, h_valid=F
const float* h1 = mem.Read(MemoryClass::kHost);  // Copy 1: device→host
                                               // d_valid=T, h_valid=T
const float* h2 = mem.Read(MemoryClass::kHost);  // No copy! Both valid
const float* h3 = mem.Read(MemoryClass::kHost);  // No copy!

// Scenario B: Write invalidates (causes copy on next read)
mem.Write(MemoryClass::kDevice);              // d_valid=T, h_valid=F
mem.Write(MemoryClass::kHost);                // d_valid=F, h_valid=T
const float* d = mem.Read(MemoryClass::kDevice); // Copy 2: host→device
```

## API Reference

### Constructors

```cpp
// Default constructor (empty memory)
Memory();

// Allocate memory
Memory(MemoryType mt, size_t size);

// From raw pointer (does not take ownership)
Memory(T* ptr, size_t size, MemoryType mt, bool own);
```

### Access Methods

```cpp
// Read access (synchronizes, doesn't invalidate)
const T* Read(MemoryClass mc, int size = -1) const;

// Write access (invalidates other memory)
T* Write(MemoryClass mc, int size = -1);

// ReadWrite access (synchronizes, doesn't invalidate)
T* ReadWrite(MemoryClass mc, int size = -1);
```

### Convenience Methods (MArray)

```cpp
// Host access
const T* HostRead() const;        // Read on host
T* HostWrite();                   // Write on host
T* HostReadWrite();               // ReadWrite on host

// Device access
const T* Read(bool on_device) const;
T* Write(bool on_device);
T* ReadWrite(bool on_device);
```

### Memory Management

```cpp
// Create alias (zero-copy view)
void MakeAlias(const Memory& base, size_t offset, size_t size);

// Delete memory
void Delete();

// Check properties
MemoryType GetMemoryType() const;
size_t Capacity() const;
bool OwnsHostPtr() const;
bool OwnsDevicePtr() const;
```

### Device Control

```cpp
// Set device preference
void UseDevice(bool use_dev);

// Check device preference
bool UseDevice() const;

// Synchronize explicitly
void Sync(MemoryClass mc) const;
```

## Common Patterns

### Pattern 1: Initialize on Host, Compute on Device

```cpp
// Create device memory
VectorNr vec(MemoryType::kDevice, 1000);

// Initialize on host (easier)
real_t* h_data = vec.HostWrite();
for (int i = 0; i < 1000; ++i) {
  h_data[i] = std::sin(i * 0.01);
}

// Compute on device (faster)
vec.UseDevice(true);
const real_t* d_data = vec.Read();  // Automatic host→device copy
// ... launch CUDA kernels ...
```

### Pattern 2: Device-Only Workflow

```cpp
// All operations on device
MatrixNr mat(MemoryType::kDevice, 100, 100);
mat.UseDevice(true);

real_t* d_mat = mat.Write();
// ... initialize on device ...

// All computations on device (no host transfers)
// ... matrix operations ...

// Only copy back final result
const real_t* h_result = mat.HostRead();
```

### Pattern 3: Hybrid CPU/GPU Workflow

```cpp
VectorNr vec(MemoryType::kDevice, 10000);

// Step 1: CPU preprocessing
real_t* h_data = vec.HostWrite();
Preprocess(h_data, 10000);

// Step 2: GPU computation
vec.UseDevice(true);
real_t* d_data = vec.Write();  // Copies host→device
GPUCompute<<<blocks, threads>>>(d_data, 10000);

// Step 3: CPU postprocessing
const real_t* h_result = vec.HostRead();  // Copies device→host
Postprocess(h_result, 10000);
```

### Pattern 4: Multiple Views of Same Data

```cpp
// Original array
VectorNr original(MemoryType::kDevice, 100);
original.HostWrite();  // Initialize...

// Create view as 2D matrix (zero-copy)
MatrixNr mat = original.ViewAs<DShape<2>>(10, 10);

// Modifying mat modifies original (same memory)
mat(0, 0) = 42.0;
// original[0] == 42.0 (same data!)
```

## Troubleshooting

### Problem 1: Slow Performance with Many Small Transfers

**Symptoms**: Code runs slower on GPU than CPU, despite GPU being faster.

**Cause**: Frequent host-device transfers dominate execution time.

**Solution**: Batch operations and minimize transfers.

```cpp
// Check for this antipattern:
for (int i = 0; i < n; ++i) {
  vec.Write(true);   // Transfer each iteration
  vec.Read(false);   // Transfer back
}

// Fix: Keep data on device
real_t* d_data = vec.Write(true);
for (int i = 0; i < n; ++i) {
  // All operations on device
}
const real_t* h_data = vec.Read(false);  // Single transfer
```

### Problem 2: Unexpected Copies

**Symptoms**: Code slower than expected, profiler shows many cudaMemcpy calls.

**Cause**: Write invalidates other memory, causing copy on next read.

**Solution**: Use Read instead of Write when you don't modify data.

```cpp
// ❌ BAD: Causes copy
float* data = mem.Write(MemoryClass::kHost);  // Invalidates device
const float* d_data = mem.Read(MemoryClass::kDevice);  // Copies!

// ✅ GOOD: No copy
const float* data = mem.Read(MemoryClass::kHost);  // Doesn't invalidate
const float* d_data = mem.Read(MemoryClass::kDevice);  // No copy!
```

### Problem 3: Memory Leaks

**Symptoms**: GPU memory usage grows over time.

**Cause**: Creating Memory objects without destroying them.

**Solution**: Use RAII (automatic cleanup) or explicit Delete().

```cpp
// ✅ GOOD: Automatic cleanup
{
  Memory<float> mem(MemoryType::kDevice, 1000);
  // ... use mem ...
}  // mem automatically cleaned up

// Manual cleanup if needed
Memory<float> mem(MemoryType::kDevice, 1000);
// ... use mem ...
mem.Delete();  // Explicit cleanup
```

### Problem 4: Segfault on Host Access

**Symptoms**: Crash when accessing h_ptr after device-only operations.

**Cause**: Host pointer not allocated yet (lazy allocation).

**Solution**: Use proper access methods (Read/Write), not raw pointers.

```cpp
// ❌ BAD: h_ptr might be nullptr
Memory<float> mem(MemoryType::kDevice, 1000);
float* raw_ptr = mem.h_ptr;  // Don't access directly!
raw_ptr[0] = 1.0;  // May crash!

// ✅ GOOD: Use access methods
const float* h_data = mem.Read(MemoryClass::kHost);  // Safe
// h_data guaranteed valid
```

### Problem 5: Data Not Synchronized

**Symptoms**: Modified data on device not visible on host (or vice versa).

**Cause**: Using Write() which invalidates other memory.

**Solution**: Use Read() to trigger synchronization.

```cpp
// Modify on device
float* d_data = mem.Write(MemoryClass::kDevice);
ModifyOnDevice(d_data, size);

// ❌ BAD: Get old data
float* h_data = mem.h_ptr;  // Don't access directly!

// ✅ GOOD: Trigger synchronization
const float* h_data = mem.Read(MemoryClass::kHost);  // Copies device→host
```

---

## Additional Resources

- **Source Code**: `generic/memory.h`, `generic/memory.cc`
- **Examples**: `examples/ex_memory.cc` (if available)
- **Tests**: `tests/generic/unit_test_marray.cc` (shows usage patterns)
- **Google C++ Style Guide**: See `docs/std.md` for project coding standards

## Summary

The MdeCpp Memory system provides:

- ✅ Automatic synchronization between host and device
- ✅ Lazy allocation to save memory
- ✅ Validity tracking to avoid unnecessary copies
- ✅ Simple API that hides complexity
- ✅ Zero-copy views for efficient data sharing

**Key Takeaways**:

1. Host and device pointers are separate; data is synchronized on-demand
2. Write invalidates other memory, Read synchronizes without invalidating
3. Minimize host-device transfers for best performance
4. Use the most restrictive access method (Read > ReadWrite > Write)
5. Batch operations on the same device whenever possible

For questions or issues, please refer to the project repository or contact the development team.
