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
    
## 1. Naive Matrix multiplication:   
Performance displayed after execution:        
<img width="389" height="134" alt="Image" src="https://github.com/user-attachments/assets/df4cf1ad-76f6-4035-baaf-8f23b0c026f4" />   
Each matrix multiplication was calculated few times and returns the fastest one. it is the standard way to filter out OS jitter/scheduling noise.   
What I care about is the "best performance this implementation can achieve."
> [!NOTE]
> 蓝色的通知信息框

> [!TIP]
> 绿色的提示信息框

> [!WARNING]
> 黄色的警告信息框

> [!CAUTION]
> 偏红色的注意信息框

> [!IMPORTANT]
> 紫色的重要信息框