# Stage 4: threaded optimization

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