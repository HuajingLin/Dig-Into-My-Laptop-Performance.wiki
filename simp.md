


$\color{red}{\text{verify vectorization actually happened:}}$    
/src/matmul_naive.cpp:8:39: optimized: loop vectorized using 16 byte vectors   
/src/matmul_tiled.cpp:22:52: optimized: loop vectorized using 32 byte vectors    
/src/matmul_tiled.cpp:22:52: optimized:  loop versioned for vectorization because of possible aliasing    
/src/matmul_tiled.cpp:22:52: optimized: loop vectorized using 16 byte vectors    
/src/matmul_simd.cpp:50:34: optimized: loop vectorized using 32 byte vectors    
/src/matmul_simd.cpp:50:34: optimized:  loop versioned for vectorization because of possible aliasing    
/src/matmul_simd.cpp:50:34: optimized: loop vectorized using 16 byte vectors    

$\color{green}{\text{This demonstrates that the compiler is indeed using 256-bit vectors.}}$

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