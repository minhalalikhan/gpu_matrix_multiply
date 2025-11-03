#include <iostream>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

using namespace std;



__global__ void matrixMultiplyKernel(const float *A, const float *B, float *C, int N)
{

 int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N)
    {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k)
        {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}




void CPUMultiply(const vector<float> &A, const vector<float> &B, vector<float> &C, int N)
{
    for (int row = 0; row < N; ++row)
    {
        for (int col = 0; col < N; ++col)
        {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k)
            {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}


int main()
{

    const int N = 1024;
    size_t bytes = N * N * sizeof(float);


    vector<float> h_a(N*N, 1.0f);
    vector<float> h_b(N*N, 2.0f);
    vector<float> h_c_cpu(N*N, 0.0f);
    vector<float> h_c_gpu(N*N, 0.0f);

    // allocate device memory
    float *d_A, *d_B, *d_C;
   cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaEvent_t start,stop;

cudaEventCreate(&start);
cudaEventCreate(&stop);

// copy input to device
    cudaMemcpy(d_A, h_a.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_b.data(), bytes, cudaMemcpyHostToDevice);

    int THREADS = 32;
    dim3 threadsPerBlock(THREADS, THREADS);
    dim3 blocksPerGrid((N + THREADS - 1) / THREADS, (N + THREADS - 1) / THREADS);

    cudaEventRecord(start);
    matrixMultiplyKernel<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    cudaEventRecord(stop);
    
    cudaEventSynchronize(stop);

     float gpu_milliseconds = 0;
    cudaEventElapsedTime(&gpu_milliseconds, start, stop);


    // Copy result back to host
    cudaMemcpy(h_c_gpu.data(), d_C, bytes, cudaMemcpyDeviceToHost);


     // CPU matrix multiplication timing
    auto cpu_start = std::chrono::high_resolution_clock::now();
    CPUMultiply(h_a, h_b, h_c_cpu, N);
    auto cpu_end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> cpu_duration = cpu_end - cpu_start;



    bool correct = true;
    for (int i = 0; i < N * N; ++i)
    {
        if (fabs(h_c_cpu[i] - h_c_gpu[i]) > 1e-3)
        {
            correct = false;
            break;
        }
    }
    cout << "Matrix Multiplication correctness: " << (correct ? "Results match!" : "Mismatch!") << endl;
    cout << "GPU Time: " << gpu_milliseconds << " ms" << endl;
    cout << "CPU Time: " << cpu_duration.count() << " ms" << endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

        cudaEventDestroy(start);
    cudaEventDestroy(stop);



    return 0;
}
