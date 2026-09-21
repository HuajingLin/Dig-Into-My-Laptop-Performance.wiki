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