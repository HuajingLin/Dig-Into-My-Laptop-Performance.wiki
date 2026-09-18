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
### (1) Naive matrix multiplication (i-j-k) : 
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
a column of B no longer fits in cache, every single access to B[k*n+j] is a cache miss. $\color{red}{\text{Cache misses become a major factor affecting performance.}}$   
Without altering the calculation results,just change the order of the i, j, and k loops to ensure that CPU memory access is as contiguous as possible.   
   
### (2) loop-reordered (i-k-j) : 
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


 ### (2) cache-blocked (tiled)
processes the matrices in cache-sized blocks so each block's data stays resident in L1/L2 instead of being re-fetched from DRAM on every pass.

so it is 64-byte alignment required.
