#include <stdio.h>
#include <cuda_runtime.h>

#define N (1024 * 1024)
#define THREADS_PER_BLOCK 256

__global__ void vecAddKernel(float *a, float *b, float *c)
{
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx < N)
    {
        c[idx] = a[idx] + b[idx];
    }
}

int main(void)
{
    printf("--- Task 7: Single Stream with Pinned Memory ---\n");

    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;
    int size = N * sizeof(float);

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaHostAlloc((void **)&h_a, size, cudaHostAllocDefault);
    cudaHostAlloc((void **)&h_b, size, cudaHostAllocDefault);
    cudaHostAlloc((void **)&h_c, size, cudaHostAllocDefault);

    cudaMalloc((void **)&d_a, size);
    cudaMalloc((void **)&d_b, size);
    cudaMalloc((void **)&d_c, size);

    for (int i = 0; i < N; i++)
    {
        h_a[i] = 10.0f;
        h_b[i] = 20.0f;
    }

    int blocksPerGrid = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    cudaMemcpyAsync(d_a, h_a, size, cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_b, h_b, size, cudaMemcpyHostToDevice, stream);
    vecAddKernel<<<blocksPerGrid, THREADS_PER_BLOCK, 0, stream>>>(d_a, d_b, d_c);
    cudaMemcpyAsync(h_c, d_c, size, cudaMemcpyDeviceToHost, stream);

    // 3. Synchronize Stream
    cudaStreamSynchronize(stream);

    printf("Operations complete. Checking result (h_c[0]): %.2f\n", h_c[0]);

    // Cleanup
    cudaFreeHost(h_a);
    cudaFreeHost(h_b);
    cudaFreeHost(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    cudaStreamDestroy(stream);

    cudaDeviceReset();
    return 0;
}