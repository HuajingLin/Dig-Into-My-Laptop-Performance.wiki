# Stage 5 — register-blocked + persistent pool
Partitions rows into contiguous, tile-aligned chunks across the pool's worker threads -- same static partitioning scheme as Stage 4's matmul_threaded, just dispatched through a persistent pool instead of std::thread's create/join per call.
    
4x8 register-blocked micro-kernel -- 4x more FMAs per B load -- run on a persistent thread pool created once, not per call.    
$\color{red}{\text{Reuse the data as much as possible each time it is loaded.}}$    
4×8 → Makes it easier to fit all C accumulators into registers; 8×8 → Requires more registers, potentially leading to register spilling and actually slowing down performance.    

max|diff| should stay tiny (floating-point rounding only, ~1e-2 or less even at n=1024); a large value means a stage has a bug.   
### Two further refinements targeting the two bottlenecks the earlier stages' own numbers point at.
(`src/matmul_micro_kernel.cpp`, `src/thread_pool.cpp`)
  - *Register blocking (micro-kernel)*: Stage 3/4 vectorize 8 floats of a
    single output row at a time, so every AVX2 load of a row of `B` is
    used for exactly one FMA before being discarded. `stage5`
    instead computes a 4-row x 8-column micro-tile of `C` per call, with
    4 accumulator registers — each `B` vector loaded is reused across 4
    FMAs (one per row) before moving on, quadrupling useful work per byte
    of `B` read. This is a simplified version of the micro-kernel
    technique real BLAS libraries (OpenBLAS, BLIS) build their GEMM
    around, and it directly targets the memory-bandwidth bottleneck
    Stage 3's numbers show (SIMD only gaining ~1.1-1.3x over tiled,
    nowhere near the theoretical 8x from vector width alone).
  - *Persistent thread pool* (`ThreadPool` in `thread_pool.h`/`.cpp`):
    worker threads are created once and reused across every call via a
    lock-free generation counter, instead of Stage 4's spawn-and-join
    per call. Irrelevant for a single huge matrix multiply, but real if
    this kernel is called repeatedly (e.g. inside a training loop).

## Sample output (11th Gen Intel i7-1185G7):
```diff
- micro kernel 4x8
n      naive     tiled     simd      threaded  micro-kernel  (GFLOP/s)
 ----------------------------------------------------------------------------------------
256    2.15      23.04     36.90     59.56     97.09       max|diff|=5.7e-06
                   10.71x     1.60x     1.61x     1.63x       (speedup over previous stage)
512    2.06      21.28     29.89     100.64    143.19      max|diff|=9.5e-06
                   10.33x     1.40x     3.37x     1.42x       (speedup over previous stage)
768    2.00      20.11     30.60     118.59    193.36      max|diff|=1.7e-05
                   10.06x     1.52x     3.87x     1.63x       (speedup over previous stage)
1024   1.13      18.48     25.40     79.54     255.86      max|diff|=1.9e-05
                   16.35x     1.37x     3.13x     3.22x       (speedup over previous stage)
1536   0.80      15.47     22.96     76.25     166.76      max|diff|=2.7e-05
                   19.34x     1.48x     3.32x     2.19x       (speedup over previous stage)
```
> [!IMPORTANT]
> In conclusion:   
> Stage 5: register-blocked + persistent pool, performance improvement of 2 to 3 times.