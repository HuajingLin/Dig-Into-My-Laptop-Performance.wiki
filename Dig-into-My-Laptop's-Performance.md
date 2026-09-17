This project aims to dig into my laptop's performance.    
> [!TIP]
>### Hardware environment:   
>CPU: 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (1.80 GHz)    
>Graphics Card: Intel(R) Iris(R) Xe Graphics (128 MB)  
>RAM: 16GB    

> [!TIP]
> ### Software environment: 
>OS: WSL2 Ubuntu 26.04.1 LTS   
>OS: Windows 11 Pro,  Version:25H2   
>System type:  64-bit operating system, x64-based processor   

> [!TIP] 
> ### Preparation
>(1) Matrix multiplication performance testing is using square matrices.   
>(2) Matrix uses 64-byte aligned memory allocation.   
>(3) Uses a standard microbenchmark timing tool.   
>(4) The performance metric of matrix multiplication is the GFLOPS (Giga-Floating-point Operations Per Second).
    
## Stage 1: Naive Matrix multiplication:   
Performance displayed after execution:        
<img width="389" height="134" alt="Image" src="https://github.com/user-attachments/assets/df4cf1ad-76f6-4035-baaf-8f23b0c026f4" />   
Each matrix multiplication was calculated few times and returns the fastest one. it is the standard way to filter out OS jitter/scheduling noise.   
What I care about is the "best performance this implementation can achieve."

## Stage 2: loop-reordered (i-k-j) + cache-blocked (tiled)    (matmul_tiled.cpp)
### Why this design?
### (1) loop-reordered (i-k-j) : 
Because naive matmul walks `B` column-wise in the innermost loop, cache misses dominate once matrix size grows past a few hundred.
Without altering the calculation results,just change the order of the i, j, and k loops to ensure that CPU memory access is as contiguous as possible.
```diff
+ for (int i = 0; i < N; i++) {
+     for (int k = 0; k < N; k++) {
+        for (int j = 0; j < N; j++) {
-             C[i][j] += A[i][k] * B[k][j];
+         }
+     }
+ }

Fix i = 0 and k = 0.
Then, as j increments:
C[0][j]
A[0][0]
B[0][j]
Memory access is contiguous!

```
 ### (2) cache-blocked (tiled)
processes the matrices in cache-sized blocks so each block's data stays resident in L1/L2 instead of being re-fetched from DRAM on every pass.

so it is 64-byte alignment required.
