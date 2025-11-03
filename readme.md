# CUDA Matrix Multiplication

This repository demonstrates a simple matrix multiplication implemented on CPU and GPU in [main.cu](main.cu). Key symbols:

- Kernel: [`matrixMultiplyKernel`](main.cu)
- CPU function: [`CPUMultiply`](main.cu)
- Entry point: [`main`](main.cu)

Prerequisites

- CUDA Toolkit (nvcc) installed and in PATH.
- Compatible NVIDIA GPU and drivers.

Compile (Windows)

- x64 native tools cmd :
  ```
  nvcc main.cu -o main.exe
  ```

Notes:

- If compilation fails, verify CUDA installation and that `nvcc` is available.
- I used x64 native cmd frm Visual Studio

Run

- x64 native tools cmd :
  ```
  main.exe
  ```

Expected output (example):

```
Vector addition correctness: PASSED
CPU time: <milliseconds> ms
GPU time: <milliseconds> ms
```

Adjusting workload

- The vector size is defined in [main.cu](main.cu) (variable `N` in [`main`](main.cu)). Edit it to run different sizes.
