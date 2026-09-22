# Stage 5 — register-blocked + persistent pool
 (`src/matmul_micro_kernel.cpp`, `src/thread_pool.cpp`):    
### two further refinements targeting the two bottlenecks the earlier stages' own numbers point at.
  - *Register blocking (micro-kernel)*: Stage 3/4 vectorize 8 floats of a
    single output row at a time, so every AVX2 load of a row of `B` is
    used for exactly one FMA before being discarded. `matmul_stage5`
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