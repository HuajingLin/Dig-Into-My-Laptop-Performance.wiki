# Comparison with OpenBLAS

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
- for a fair fight against matmul_threaded / matmul_micro_kernel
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
> Comparison with OpenBLAS: OpenBLAS is faster than mine 1-2x.  I lost.
> OpenBLAS's GEMM kernels are hand-written in assembly per microarchitecture, use much wider register blocking than your 4×8 tile, often saturate AVX-512 where available, and pack A/B into cache-friendly layouts before the compute even starts (a technique — "packing" — your Stage 5 doesn't do yet).