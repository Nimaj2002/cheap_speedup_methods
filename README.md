# Cheap Speedup Methods — 2D Convolution Benchmarks

A benchmark suite comparing several low-level optimization techniques for 2D convolution on flat (contiguous) arrays. Built for the **Advanced Computer Architecture** course to demonstrate how simple code transformations affect performance.

## Optimization Techniques

| # | Variant | Key Idea |
|---|---------|----------|
| 1 | **Baseline** | Naïve 4-nested-loop convolution with bounds checking |
| 2 | **Loop Unrolling** | Manually unrolled 3×3 kernel (eliminates inner loops) |
| 3 | **Register Hints** | `register` keyword on hot variables (`sum`, indices) |
| 4 | **SIMD (AVX)** | AVX intrinsics — processes 4 doubles per iteration (`_mm256_*`) |
| 5 | **Optimized** | Border/interior separation + cache-friendly loop order + registers |
| 6 | **Prefetch** | Software prefetching (`_mm_prefetch`) for upcoming image rows/columns |
| 7 | **Ultimate** | All of the above combined: AVX + FMA + prefetch + `__restrict__` pointers + registers |

## Prerequisites

- **Compiler:** g++ with C++20 support
- **CPU:** x86-64 with AVX, AVX2, and FMA instruction sets

## Building

```bash
# Default build (no optimization flag)
make

# Build with specific optimization levels
make o0    # -O0
make o1    # -O1
make o2    # -O2
make o3    # -O3

# Clean build artifacts
make clean
```

## Running

```bash
# Run with defaults (n=1024, k=3)
./speedups

# Custom image size and kernel size
./speedups -n 2048 -k 5

# Enable correctness comparison between all variants
./speedups --compare
./speedups -c -n 512 -k 3
```

### Command-Line Options

| Flag | Description | Default |
|------|-------------|---------|
| `-n <size>` | Image dimension (n×n) | 1024 |
| `-k <size>` | Kernel dimension (k×k) | 3 |
| `-c`, `--compare` | Verify all outputs match the baseline | off |

## Profiling

```bash
# Build with gprof instrumentation, run, and generate report
make profiler
# Output: profiler_report.txt
```

## Make Targets

| Target | Description |
|--------|-------------|
| `make` / `make all` | Build the default `speedups` binary |
| `make o0` | Build with `-O0` (no compiler optimization) |
| `make o1` | Build with `-O1` |
| `make o2` | Build with `-O2` |
| `make o3` | Build with `-O3` (full compiler optimization) |
| `make profiler` | Build with `-pg`, run the binary, generate `profiler_report.txt` via gprof |
| `make clean` | Remove all binaries, object files, and profiler output |

## Output

The program prints execution time (microseconds) for each variant followed by speedup ratios relative to the baseline:

```
Time taken for simple 2D convolution: ...
Time taken for 2D convolution with loop unrolling (k=3): ...
...
Speedup (ultimate):  X.XXx
```
