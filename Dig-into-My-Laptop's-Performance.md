This project aims to dig into my laptop's performance.    
> [!TIP]
>### Hardware environment:   
>CPU: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (1.80 GHz)    
>Graphics Card: Intel(R) Iris(R) Xe Graphics (128 MB)  
>RAM: 16GB    

> [!TIP]
> ### Software environment: 
>OS: $\color{orange}{\text{WSL2 Ubuntu 26.04.1 LTS}}$   
>OS: Windows 11 Pro,  Version:25H2   
>System type:  64-bit operating system, x64-based processor   

> [!TIP] 
> ### Preparation
>(1) Matrix multiplication performance testing is using square matrices.   
>(2) Matrix uses 64-byte aligned memory allocation.   
>(3) Uses a standard microbenchmark timing tool.   
>(4) The performance metric of matrix multiplication is the GFLOPS (Giga-Floating-point Operations Per Second).
    
# Stage 1: Naive Matrix multiplication:   
Performance displayed after execution:        
<img width="389" height="134" alt="Image" src="https://github.com/user-attachments/assets/df4cf1ad-76f6-4035-baaf-8f23b0c026f4" />   
Each matrix multiplication was calculated few times and returns the fastest one. it is the standard way to filter out OS jitter/scheduling noise.   
What I care about is the "best performance this implementation can achieve."

# Stage 2: loop-reordered (i-k-j) + cache-blocked (tiled)    (matmul_tiled.cpp)
## $\color{purple}{\text{Why this design?}}$
## (1) Naive matrix multiplication (i-j-k) : 
```diff
# textbook triple-nested loop, i-j-k order.
void matmul_naive(const float* A, const float* B, float* C, std::size_t n) {
     for (std::size_t i = 0; i < n; ++i) {
         for (std::size_t j = 0; j < n; ++j) {
             float sum = 0.0f;
             for (std::size_t k = 0; k < n; ++k) {
-                sum += A[i * n + k] * B[k * n + j];
             }
-            C[i * n + j] = sum;
         }
     }
}
``` 
For fixed i, j, we walk k across a full row of A (fine, unit stride) but a full COLUMN of B (stride = n floats). Once n is large enough that   
a column of B no longer fits in cache, every single access to B[k*n + j] is a cache miss. $\color{red}{\text{Cache misses become a major factor affecting performance.}}$   
Without altering the calculation results, just change the order of the i, j, and k loops to ensure that CPU memory access is as contiguous as possible.   
   
## (2) loop-reordered (i-k-j) : 
```diff   
# textbook triple-nested loop, i-k-j order
 for (int i = 0; i < N; i++) {
     for (int k = 0; k < N; k++) {
        for (int j = 0; j < N; j++) {
-             C[i][j] += A[i][k] * B[k][j];
         }
     }
 }
```
Fix i = 0 and k = 0.   
Then, as j increments:   
&emsp;C[0][j]   
&emsp;A[0][0]   
&emsp;B[0][j]   
$\color{red}{\text{Memory access is contiguous!}}$

* $\color{purple}{\text{Why not simply transpose matrix B?}}$   
This also allows for more continuous memory access—a very common optimization technique in high-performance matrix multiplication.   
However, this incurs the overhead of transposition. Furthermore, if matrix B cannot be modified, data copying is also required.   
Therefore, modifying the algorithm itself is the most cost-effective approach.   


## (3) cache-blocked (tiled)
Divide the matrix into small blocks that fit the cache size, so that the data for each block can $\color{red}{\text{reside in the L1/L2 cache}}$.    
This allows the CPU to repeatedly $\color{red}{\text{reuse data}}$ that has already been brought into the cache, rather than fetching it from DRAM on every traversal.   
In other words, don’t waste time moving data when you could be spending that time processing it.   

So, when allocating memory for the matrix, we should ensure **$\color{red}{\text{64-byte alignment}}$** at first.    
### (3.1) 64-byte alignment
* $\color{purple}{\text{Why 64-byte alignment?}}$ Because on modern x86 CPUs, the L1/L2/L3 caches typically use a **64-byte cache line** as $\color{red}{\text{the basic unit of data transfer}}$.

* $\color{orange}{\text{Note: 64-byte alignment ≠ allocating 64 bytes}}$   
This is one of the easiest things to get confused about.   
&emsp; (a) The returned address is a multiple of 64 — this is **alignment**.   
&emsp; (b) The allocated memory size is a multiple of 64. Any extra bytes are **internal padding**; they are not used, but are simply there to satisfy the interface requirements.

Memory alignment solves the issue of the starting address of data in memory and enables the hardware to load data efficiently.   
   
Code implement
```diff
# round up to a multiple of the alignment, as required by std::aligned_alloc
std::size_t alloc_bytes = (bytes + 63) & ~std::size_t(63);
```
An equivalent, more intuitive, but slower way to write it is:
```diff
# C++
std::size_t alloc_bytes = ((bytes + 63) / 64) * 64;
```

### (3.2) blocking / tiling
Blocking solves the issues of how to place data into the cache and how to reuse it.   
   
```diff
Divide the matrix into small blocks
A =   
┌──────┬──────┬──────┬──────┐   
│ A00  │ A01  │ A02  │ A03  │   
├──────┼──────┼──────┼──────┤   
│ A10  │ A11  │ A12  │ A13  │   
├──────┼──────┼──────┼──────┤   
│ A20  │ A21  │ A22  │ A23  │   
├──────┼──────┼──────┼──────┤   
│ A30  │ A31  │ A32  │ A33  │   
└──────┴──────┴──────┴──────┘   
```
It thus becomes the multiplication of matrix blocks.
```diff
        B
       B00 B01 B02 B03
      ┌───┬───┬───┬───┐
A00   │   │   │   │   │
A01   │   │   │   │   │
A02   │   │   │   │   │
A03   │   │   │   │   │
      └───┴───┴───┴───┘

C00 = A00×B00 + A01×B10 + A02×B20 + A03×B30
```
Code implement
```diff
# textbook Six-level nested loop, i-k-j order
for (int ii = 0; ii < N; ii += BLOCK) {
    for (int kk = 0; kk < N; kk += BLOCK) {
        for (int jj = 0; jj < N; jj += BLOCK) {

            for (int i = ii; i < ii + BLOCK; i++) { //computation within the block
                for (int k = kk; k < kk + BLOCK; k++) {
                    for (int j = jj; j < jj + BLOCK; j++) {

                        C[i][j] += A[i][k] * B[k][j];

                    }
                }
            }

        }
    }
}
```
```diff
# code in the project (Six-level nested loop)
void matmul_tiled(const float* A, const float* B, float* C, std::size_t n, std::size_t tile_size) {
    for (std::size_t ii = 0; ii < n; ii += tile_size) {     //Cut into block
        std::size_t i_max = std::min(ii + tile_size, n);    //The end boundary of the tile. This handles the case where n is not divisible by tile_size.
        for (std::size_t kk = 0; kk < n; kk += tile_size) {
            std::size_t k_max = std::min(kk + tile_size, n);
            for (std::size_t jj = 0; jj < n; jj += tile_size) {
                std::size_t j_max = std::min(jj + tile_size, n);

                for (std::size_t i = ii; i < i_max; ++i) {  //computation within the block
                    for (std::size_t k = kk; k < k_max; ++k) {
                        float a_ik = A[i * n + k];
                        const float* b_row = &B[k * n];     //The address of B is calculated in advance.
                        float* c_row = &C[i * n];
                        for (std::size_t j = jj; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
```
$\color{red}{\text{The difference}}$ is that my code is doing some address/index calculation once instead of repeatedly.
   
$\color{purple}{\text{ Why a-ik is useful?}}$   
loading it once makes the intent explicit and can help the compiler optimize.
   
$\color{purple}{\text{Why b-row and c-row are particularly useful?}}$  
instead of repeatedly calculating:
k * n + j
i * n + j

So blocking makes CPU repeatedly works on smaller regions.   
The goal is to keep the currently active portions of A, B, and C in the CPU's cache for as long as possible.   
The computational complexity remains, but the memory behavior is substantially better.   
Overall, this implementation is done: tiling + boundary handling + row pointers + reuse of A[i][k] + contiguous inner-loop accesses.  
   
## (4) Sample output (11th Gen Intel i7-1185G7):   

```diff
- tile size: 32 
n        naive (s / GFLOP/s) tiled (s / GFLOP/s) speedup    max|diff|
 ----------------------------------------------------------------------
128       0.002 / 2.05       0.000 / 25.28      12.34x    2.86e-06
256       0.014 / 2.45       0.001 / 25.40      10.38x    7.63e-06
512       0.119 / 2.25       0.014 / 19.74       8.78x    1.14e-05
768       0.421 / 2.15       0.036 / 24.95      11.58x    1.62e-05
1024      2.050 / 1.05       0.120 / 17.94      17.12x    2.67e-05
```
`max|diff|` is the largest absolute difference between the naive and tiled results.   
it should stay tiny (floating-point rounding only). If it's large, the tiled implementation has a bug.   

```diff
- tile size: 64 
n        naive (s / GFLOP/s) tiled (s / GFLOP/s) speedup    max|diff|
 ----------------------------------------------------------------------
128       0.002 / 1.74       0.000 / 26.95      15.47x    2.86e-06
256       0.014 / 2.46       0.001 / 27.43      11.16x    7.63e-06
512       0.118 / 2.28       0.011 / 25.40      11.14x    1.14e-05
768       0.420 / 2.16       0.034 / 26.51      12.29x    1.62e-05
1024      2.014 / 1.07       0.093 / 23.15      21.71x    2.67e-05
```
```diff
- tile size: 128 
n        naive (s / GFLOP/s) tiled (s / GFLOP/s) speedup    max|diff|
 ----------------------------------------------------------------------
128       0.002 / 1.96       0.000 / 34.26      17.49x    2.86e-06
256       0.014 / 2.45       0.001 / 33.68      13.75x    7.63e-06
512       0.119 / 2.26       0.009 / 30.03      13.31x    1.14e-05
768       0.422 / 2.15       0.030 / 30.45      14.20x    1.62e-05
1024      2.052 / 1.05       0.079 / 27.23      26.03x    2.67e-05
```
```diff
- tile size: 128
n        naive (s / GFLOP/s) tiled (s / GFLOP/s) speedup    max|diff|
 ---------------------------------------------------------------------
256       0.014 / 2.44       0.001 / 33.72      13.80x    5.72e-06
512       0.118 / 2.28       0.009 / 30.28      13.26x    9.54e-06
768       0.422 / 2.15       0.030 / 30.00      13.98x    1.72e-05
1024      2.044 / 1.05       0.079 / 27.22      25.90x    1.91e-05
1536      7.792 / 0.93       0.269 / 26.91      28.93x    2.67e-05 <---
```
```diff
- tile size: 256
n        naive (s / GFLOP/s) tiled (s / GFLOP/s) speedup    max|diff|
 ---------------------------------------------------------------------
256       0.014 / 2.43       0.001 / 30.36      12.51x    5.72e-06
512       0.120 / 2.25       0.009 / 29.07      12.94x    9.54e-06
768       0.430 / 2.11       0.034 / 26.80      12.71x    1.72e-05
1024      2.065 / 1.04       0.083 / 25.88      24.89x    1.91e-05
1536      7.814 / 0.93       0.281 / 25.82      27.84x    2.67e-05
```
>[!IMPORTANT]
> In conclusion:   
> Based on the data, Stage 2: loop-reordered (i-k-j) + cache-blocked (tiled):   
> a. Performance improvement of $\color{red}{\text{10 to 30 times}}$.   
> b. $\color{red}{\text{Tile size: 128}}$ is the value that best matches my laptop CPU's L1/L2 cache size.   

# Stage 3: SIMD (Single Instruction, Multiple Data)

 (src/matmul_simd.cpp): same tile/loop structure as Stage 2, but the innermost `j` loop is hand-vectorized with AVX512 FMA intrinsics — 16 floats processed per instruction instead of 1, with the multiply and add fused into a single op (`_mm512_fmadd_ps`). Falls back to a scalar loop at compile time if AVX512 + FMA isn't available, so the project still builds everywhere, just without the speedup.

$\color{orange}{\text{Performance improved by 1.5 times.}}$

## AVX-512 Microarchitecture Design   
Use `<immintrin.h>` to hand-write a micro-kernel (e.g., an **8 × 32** core unrolling).

By using instructions such as `_mm512_load_ps` and `_mm512_fmadd_ps`, fully utilize the CPU’s **32 512-bit vector registers (zmm0–zmm31)** to hide instruction latency.

* **Scalar** → one data element
* **Vector** → a group of data elements
* **Vectorization** → transforming element-by-element processing into group processing
* **SIMD** → processing the entire group of data with a single instruction

## $\color{green}{\text{AVX512 FMA:}}$   
FMA = Fused Multiply-Add   
Perform a multiplication and an addition on each element simultaneously.
```diff
# Code in the project
 __m512  a_vec = _mm512_set1_ps(a_ik);      //broadcast a float to 16 units
    std::size_t j = jj;
    for (; j < j_vec_end; j += kLanes) {    //One float is 32 bit, 512 / 32 = 16
         __m512  b_vec = _mm512_loadu_ps(&b_row[j]);  //load a float for 16 times
         __m512  c_vec = _mm512_loadu_ps(&c_row[j]);  // ~
         c_vec = _mm512_fmadd_ps(a_vec, b_vec, c_vec);   //core: Fused Multiply-Add completed 8 floats a time.
         _mm512_storeu_ps(&c_row[j], c_vec);         // store to C
    }
```

It can be understood as:   
```diff 
                 a_ik
                   │
                   ▼
            broadcast 8 个 a
                   │
                   ▼
        ┌─────────────────────┐
        │                     │
        │  AVX512 Main loop   │
        │                     │
b ──────┤  [16 float]         │
        │       ×             │
a ──────┤  [16 same 'a']      │
        │       +             │
c ──────┤  [16 float]         │
        │                     │
        │  FMA completes 16   │
        └─────────┬───────────┘
                  │
                  ▼
             Write back to c
```

### $\color{red}{\text{verify vectorization actually happened:}}$    
use "add_compile_options(-fopt-info-vec-optimized)" in CMakeLists.txt

If it displays:   
/src/matmul_naive.cpp:8:39: optimized: loop vectorized using 16 byte vectors   
/src/matmul_tiled.cpp:22:52: optimized: loop vectorized using 32 byte vectors    
/src/matmul_tiled.cpp:22:52: optimized:  loop versioned for vectorization because of possible aliasing    
/src/matmul_tiled.cpp:22:52: optimized: loop vectorized using 16 byte vectors    
/src/matmul_simd.cpp:50:34: optimized: loop vectorized using 32 byte vectors    
/src/matmul_simd.cpp:50:34: optimized:  loop versioned for vectorization because of possible aliasing    
/src/matmul_simd.cpp:50:34: optimized: loop vectorized using 16 byte vectors    

### $\color{green}{\text{This demonstrates that the compiler is indeed using 256-bit vectors.}}$

## Sample output (11th Gen Intel i7-1185G7):
```diff
# SIMD AVX256
n      naive GFLOP/s    tiled GFLOP/s    simd GFLOP/s     tiled/nv  simd/tld
 ----------------------------------------------------------------------------
256    2.43             33.76            28.16            13.90x    0.83x  (max|diff|=5.7e-06)
512    2.24             30.04            26.54            13.43x    0.88x  (max|diff|=9.5e-06)
768    2.15             30.11            25.32            14.03x    0.84x  (max|diff|=1.7e-05)
1024   1.03             26.45            24.24            25.59x    0.92x  (max|diff|=1.9e-05)
1536   0.91             26.27            23.36            29.00x    0.89x  (max|diff|=2.7e-05)
```
```diff
# SIMD AVX512
n      naive GFLOP/s    tiled GFLOP/s    simd GFLOP/s     tiled/nv  simd/tld
 ----------------------------------------------------------------------------
256    2.41             33.68            42.87            13.96x    1.27x  (max|diff|=5.7e-06)
512    2.23             29.77            36.79            13.35x    1.24x  (max|diff|=9.5e-06)
768    2.11             29.69            36.15            14.04x    1.22x  (max|diff|=1.7e-05)
1024   0.93             25.24            30.69            27.28x    1.22x  (max|diff|=1.9e-05)
1536   0.78             23.53            34.38            30.11x    1.46x  (max|diff|=2.7e-05)
```
> [!IMPORTANT]
> In conclusion:   
> SIMD another ~1.1-1.5x over tiled (memory bandwidth, not FMA throughput, is the bottleneck at this problem size)


# Stage 4: threaded
Stage 3's kernel is parallelized across a std::thread pool.

Parallelizes matmul_simd_AVX512_block across a fixed set of threads. Each thread gets a contiguous, disjoint range of output rows [row_begin, row_end) and runs the exact same tiled+SIMD kernel from Stage 3 on just that range. Because every thread only ever reads A/B and writes its own slice of C, there's no shared mutable state and therefore no locking needed.

Row ranges are aligned to tile_size boundaries where possible so a tile's rows stay owned by a single thread (avoids splitting a tile's
cache-friendly access pattern across threads, and keeps each thread's writes to C reasonably far apart in memory, which matters for avoiding false sharing on the cache lines at chunk boundaries).

 
## std::thread::hardware_concurrency()
 is a function in the C++ standard library used to **obtain the "suggested number of concurrent threads"** for the current machine.

For example, if the $\color{green}{\text{output is 8}}$:   
What exactly does this represent?    
It can generally be understood as:   
A hint regarding the number of concurrent execution threads supported by the system hardware.   

For instance, if your CPU has:   
4 physical cores   
Each core supports 2 hardware threads (SMT/Hyper-Threading)   
4 * 2 = 8

```diff
# thread pool
std::vector<std::thread> pool;
pool.reserve(8);

```
## Sample output (11th Gen Intel i7-1185G7):
```diff
- hardware_concurrency() reports 8 threads

n      naive GFLOP/s    tiled GFLOP/s    simd GFLOP/s     threaded GFLOP/s tiled/nv  simd/tld  thrd/simd
 -------------------------------------------------------------------------------------------------------
256    2.44             33.97            43.78            53.36            13.91x    1.29x     1.22x  (max|diff|=5.7e-06)
512    2.24             30.16            39.09            106.04           13.47x    1.30x     2.71x  (max|diff|=9.5e-06)
768    2.15             29.87            35.57            121.56           13.92x    1.19x     3.42x  (max|diff|=1.7e-05)
1024   1.04             26.75            34.08            135.98           25.76x    1.27x     3.99x  (max|diff|=1.9e-05)
1536   0.95             26.39            35.02            123.23           27.92x    1.33x     3.52x  (max|diff|=2.7e-05)
```


> [!IMPORTANT]
> In conclusion:   
> Stage 4: threaded, performance improvement of 2 to 4 times.


# Stage 5: register-blocked + persistent pool
Partitions rows into contiguous, tile-aligned chunks across the pool's worker threads -- same static partitioning scheme as Stage 4's matmul_threaded, just dispatched through a persistent pool instead of std::thread's create/join per call.
    
4x8 register-blocked micro-kernel -- 4x more FMAs per B load -- run on a persistent thread pool created once, not per call.    
$\color{red}{\text{Reuse the data as much as possible each time it is loaded.}}$    
4×8 → Makes it easier to fit all C accumulators into registers; 8×8 → Requires more registers, potentially leading to register spilling and actually slowing down performance.    

At the innermost level, use **AVX-512 + loop unrolling + register blocking** to compute an **MR × NR** micro-tile (e.g., **8 × 16**) in a single operation.

(max|diff| should stay tiny (floating-point rounding only, ~1e-2 or less even at n=1024); a large value means a stage has a bug. )  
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

### I also tried 8x8 micro-kernel tile shapes (more accumulator  registers).   
Look at the comparison of results below:

## Sample output (11th Gen Intel i7-1185G7):
```diff
- micro kernel 4 x 8
n      naive     tiled     simd      threaded  micro-kernel  (GFLOP/s)
 ------------------------------------------------------------------------------------------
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
```diff
- micro kernel 8 x 8
n      naive     tiled     simd      threaded  micro-kernel  (GFLOP/s)
 ------------------------------------------------------------------------------------------
256    2.16      22.75     36.67     56.29     109.97      max|diff|=5.7e-06
                   10.53x     1.61x     1.53x     1.95x       (speedup over previous stage)
512    2.02      20.08     28.40     75.62     197.99      max|diff|=9.5e-06
                    9.92x     1.41x     2.66x     2.62x       (speedup over previous stage)
768    1.92      19.86     29.63     111.70    244.32      max|diff|=1.7e-05
                   10.36x     1.49x     3.77x     2.19x       (speedup over previous stage)
1024   1.05      17.23     24.51     63.26     237.92      max|diff|=1.9e-05
                   16.46x     1.42x     2.58x     3.76x       (speedup over previous stage)
1536   0.74      11.23     16.82     68.75     135.37      max|diff|=2.7e-05
                   15.15x     1.50x     4.09x     1.97x       (speedup over previous stage)
```
$\color{green}{\text{The real bottleneck is FMA throughput, so an 8×8 won't yield a significant speedup.}}$

> [!IMPORTANT]
> In conclusion:   
> Stage 5: register-blocked + persistent pool, performance improvement of 2 to 3 times.

# 6. Comparison with OpenBLAS

(1) Install OpenBLAS
Linux (Debian/Ubuntu):
```
 sudo apt install libopenblas-dev
```
(2) In CMake
```
find_package(BLAS REQUIRED)
target_link_libraries(perf_matmul PRIVATE ${BLAS_LIBRARIES})
```
(3) Call it the same way
```
#include <cblas.h>

void matmul_openblas(const float* A, const float* B, float* C, std::size_t n) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                n, n, n,           // M, N, K
                1.0f, A, n,        // alpha, A, lda
                B, n,              // B, ldb
                0.0f, C, n);       // beta, C, ldc
}
```
cblas_sgemm performs single-precision floating-point matrix multiplication: C = αAB + βC.

(4) The part people usually get wrong: control thread count explicitly
OpenBLAS multithreads internally by default (via its own pthread or OpenMP backend), completely independent of your code. If you don't pin it down, you're not comparing what you think you're comparing:
```diff
- for a fair fight against matmul_micro_kernel
openblas_set_num_threads(hw_threads); //The same number of threads is used when comparing the two.
```

## (5) Code Explanation
```diff
struct Stage {
    std::string name;
    std::unique_ptr<Matrix> result;      //it is exclusive ownership.
    std::function<void(float*)> compute; // fills the given C buffer for one n x n run
};
```
### $\color{green}{\text{A 'Stage' object = stage name + result storage space + computation method.}}$

```diff
std::vector<Stage> stages;
auto add_stage = [&](const std::string& name, std::function<void(float*)> compute) {
      stages.push_back(Stage{name, std::make_unique<Matrix>(n), std::move(compute)});
};
```
### A lambda function named `add_stage` is defined here.   
A lambda expression is essentially an unnamed inline function (an anonymous function).   
You can think of it as a small function: `add_stage(name, compute);`   
It accepts two parameters:   
&emsp;&emsp;`const std::string& name`: the name of the stage (the `&` indicates a reference, avoiding string copying).   
&emsp;&emsp;`std::function<void(float*)> compute`: a callable object representing a function.    
Input: `float*`, Return type: `void`   
   
You can pass something like: `[](float* data) { data[0] *= 2; }`   
### `[&]` is the lambda's capture list.
It means that if the lambda needs to use variables from the outer scope, it can capture them by reference.   
In my code, the lambda uses the external variables `stages` and `n`, accessing them by reference.   

### std::make_unique<Matrix>(n)
Modern C++ recommends using `make_unique` because it automatically manages memory. It creates a smart pointer.   
It is equivalent to `new Matrix(n)`.   

### std::move(compute)
`std::move(fn)` casts an object of type `std::function<void(float*)>` to an rvalue, allowing for the efficient transfer of the function object's ownership or state.

$\color{green}{\text{It is primarily used to avoid unnecessary heap memory allocations and deep copies. }}$  

After the move, the original `std::function` enters an empty state; do not call it again.   
```diff
# for example
using Callback = std::function<void(float*)>;
Callback fn1 = [](float* data) { /* ... */ };

// Triggers the move constructor: fn1's internal resources are transferred to fn2
Callback fn2 = std::move(fn1);

// Note: At this point, fn1 is in a "moved-from" state (valid but unspecified);
// in the vast majority of implementations, fn1 becomes empty (i.e., bool(fn1) == false).
```
The following code uses references, no copying occurs too.
```diff
Matrix& result = *stages[i].result; 
const auto& compute = stages[i].compute;
```
## (6) Sample output ( Comparison with OpenBLAS )
```
n     my_matmul OpenBLAS    (GFLOP/s)
--------------------------------------
256   9.53      4.36        max|diff|=0.0e+00
                   0.46x      (speedup over mine)
512   33.56     33.58       max|diff|=3.6e-05
                   1.00x      (speedup over mine)
768   75.59     133.32      max|diff|=7.2e-05
                   1.76x      (speedup over mine)
1024  107.38    134.20      max|diff|=9.2e-05
                   1.25x      (speedup over mine)
1536  211.55    221.13      max|diff|=1.1e-04
                   1.05x      (speedup over mine)
2048  246.42    320.68      max|diff|=1.5e-04
                   1.30x      (speedup over mine)
```

> [!IMPORTANT]
> In conclusion:   
> Comparison with OpenBLAS: OpenBLAS is faster than mine 1-2x.  $\color{red}{\text{I lost.}}$   
> OpenBLAS's GEMM kernels are hand-written in assembly per microarchitecture, use much wider register blocking than my 8×8 tile, often saturate AVX-512 where available, and pack A/B into cache-friendly layouts before the compute even starts (a technique — "packing" ).

# 7. Roofline model
How to use the "perf stat" tool to plot a Roofline model and determine whether performance bottlenecks are limited by memory bandwidth or computational capacity.    
    
## (1)  peak_gflops.cpp   
Measure the actual GFLOPS achieved under sustained high load.  
```diff
$ ./build/peak_gflops --threads=1
threads=1 elapsed_seconds=1.500 total_fma_instrs=12863078400 peak_compute_gflops=137.19 CSV, peak_compute_gflops,137.19

 ./build/peak_gflops
threads=8 elapsed_seconds=1.500 total_fma_instrs=49346904064 peak_compute_gflops=526.20 CSV,peak_compute_gflops,526.20
```

## (2) stream_bandwidth.cpp    
Measures this machine's actual sustained DRAM bandwidth (GB/s) for the Roofline model's diagonal ceiling (slope = peak GB/s), using the classic STREAM Triad kernel: a[i] = b[i] + scalar * c[i].    
```diff
$ ./build/stream_bandwidth
threads=8 array_mb=256 passes=26 best_pass_seconds=0.0568 peak_bandwidth_gbps=14.37 CSV,peak_bandwidth_gbps,14.37
```
## (3) collect roofline data
default Sizes: 256, 512, 1024.
```diff
$ LLC_EVENTS="cache-misses" STAGES="tiled simd threaded micro_kernel" ./tools/collect_roofline_data.sh
```
## (4) roofline plot 
```diff
$ python3 tools/roofline_plot.py roofline_data.csv --peak-gflops=526.20 --peak-gbps=14.37 --peak-gflops-1thread=137.19 --out=roofline.png
```
## roofline.png   
<img width="965" height="699" alt="Image" src="https://github.com/user-attachments/assets/7e4c6618-6d13-4519-b59a-2aa9788ec882" />

#### Micro-kernel: It is already very close to the single-core computational roof. The micro-kernel itself effectively utilizes the CPU's vector computing resources.
    
# 8. Optimize micro_kernel 
## (1) '-march=native' Changed to '-march=skylake-avx512'.    
<img width="1067" height="763" alt="Image" src="https://github.com/user-attachments/assets/28d25a92-4488-4930-b7da-610115c02e9c" />
    
The micro-kernel still achieved the highest performance at ~150 GFLOP/s—and was even slightly faster.   
Therefore, `-march=skylake-avx512` did not fundamentally resolve the SIMD/tiling/threading issues. 

## (2) Change 8 × 8 to 4 × 32 register blocks
### The modification involves changing the computation within the tile to use 4 × 32 register blocks:
4 rows of C   
2 `__m512` registers per row   
A total of 8 ZMM accumulators   
C remains in the registers throughout the k-loop   
For each k-iteration, only 2 B-vectors need to be loaded, followed by 8 FMA operations   
C is stored only at the very end   

```diff
# Sample output (11th Gen Intel i7-1185G7):
hardware_concurrency() reports 8 threads
n     naive     tiled     simd      threaded  micro_kernel blas-Nt     (GFLOP/s)
 ----------------------------------------------------------------------------------------
256   2.18      23.01     38.38     9.27      133.25       2.80        max|diff|=5.7e-06
                10.54x    1.67x     0.24x     14.37x       0.02x       (speedup over previous stage)
512   2.06      19.70     30.66     110.87    238.88       68.01       max|diff|=3.4e-05
                9.56x     1.56x     3.62x     2.15x        0.28x       (speedup over previous stage)
768   1.94      19.90     31.10     103.99    358.97       39.60       max|diff|=6.9e-05
                10.27x    1.56x     3.34x     3.45x        0.11x       (speedup over previous stage)
1024  1.14      19.54     26.24     94.56     265.56       240.58      max|diff|=8.8e-05
                17.14x    1.34x     3.60x     2.81x        0.91x       (speedup over previous stage)
1536  0.83      15.85     23.26     112.04    276.61       249.17      max|diff|=1.1e-04
                19.14x    1.47x     4.82x     2.47x        0.90x       (speedup over previous stage)
```
$\color{green}{\text{micro-kernel performance has been boosted.}}$

## run a single stage to compare with OpenBLAS
```bash
- exampe:
$./build/dig_perf --stage="micro_kernel" --n="1024" --iters="50"
$./build/dig_perf --stage="blas-Nt" --n="1024" --iters="50"

n     micro_kernel OpenBLAS    (GFLOP/s)
 ------------------------------------------------
1024  264.16       169.20      
                      0.64x   (speedup)
2048  305.47       388.62      
                      1.27x   (speedup)
```

## Roofline model
<img width="1068" height="766" alt="Image" src="https://github.com/user-attachments/assets/5c3da7cb-a5cf-4c9b-8bdb-277cf6e47815" />
   
With threading and n=1024, it remains compute-bound rather than memory-bandwidth-bound.   
   
## For Sizes: 256 512 1024 2048
<img width="1075" height="768" alt="Image" src="https://github.com/user-attachments/assets/4281cc2f-7db6-42ed-8c93-088fa44e7857" />
   
judging from the Roofline plot, `micro_kernel` has entered a region of quite good computational throughput.
Based on the `micro_kernel` data point in the Roofline plot:   
Memory bandwidth ceiling = 14.4 GB/s   
N-thread compute ceiling = 526.2 GFLOP/s   
1-thread compute ceiling = 137.2 GFLOP/s   
High-performance point for `micro_kernel` ≈ 230–250 GFLOP/s   
Corresponding AI (Arithmetic Intensity) ≈ 200–300 FLOP/byte   
```diff
- The Roofline determination is: P_roof = min(P_compute, AI × BW)   
For example, AI (Arithmetic Intensity) take: AI≈200   
So, the performance permitted by the memory bandwidth is: 200×14.4=2880 GFLOP/s
for calculating the ceiling, there is only: 526.2 GFLOP/s
2880 ≫ 526.2

Therefore, the factor that truly limits performance is the compute ceiling.
My micro_kernel achieves approximately: 230–250 GFLOP/s
- It is in the compute-bound region but has not yet reached the multithreaded computing limit.
```
## End.