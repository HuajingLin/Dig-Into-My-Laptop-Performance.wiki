# Comparison with OpenBLAS

(1) Install OpenBLAS
```
Linux (Debian/Ubuntu): sudo apt install libopenblas-dev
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
(4) The part people usually get wrong: control thread count explicitly
OpenBLAS multithreads internally by default (via its own pthread or OpenMP backend), completely independent of your code. If you don't pin it down, you're not comparing what you think you're comparing:
```diff
- for a fair fight against matmul_threaded / matmul_micro_kernel
openblas_set_num_threads(hw_threads); 
```

## (5) Code Explanation
```diff
struct Stage {
    std::string name;
    std::unique_ptr<Matrix> result;      //it is exclusive ownership.
    std::function<void(float*)> compute; // fills the given C buffer for one n x n run
};
```
A 'Stage' object = stage name + result storage space + computation method.

```diff
std::vector<Stage> stages;
auto add_stage = [&](const std::string& name, std::function<void(float*)> compute) {
      stages.push_back(Stage{name, std::make_unique<Matrix>(n), std::move(compute)});
};
```
A lambda function named `add_stage` is defined here.   
A lambda expression is essentially an unnamed inline function (an anonymous function).   
You can think of it as a small function: `add_stage(name, compute);`   
It accepts two parameters:   
&emsp;&emsp;`const std::string& name`: the name of the stage (the `&` indicates a reference, avoiding string copying).   
&emsp;&emsp;`std::function<void(float*)> compute`: a callable object representing a function.    
Input: `float*`, Return type: `void`   
   
You can pass something like: `[](float* data) { data[0] *= 2; }`   
`[&]` is the lambda's capture list.   
It means that if the lambda needs to use variables from the outer scope, it can capture them by reference.   
In my code, the lambda uses the external variables `stages` and `n`, accessing them by reference.   

```diff
Matrix& result = *stages[i].result; 
const auto& compute = stages[i].compute;
```
Both use `&` to denote a reference, so no copying occurs.
