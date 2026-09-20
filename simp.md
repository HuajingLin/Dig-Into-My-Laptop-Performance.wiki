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
> SIMD another ~1.1-1.5x over tiled (memory bandwidth, not FMA throughput, is the bottleneck at this problem size)