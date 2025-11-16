#include <stdio.h>
#include <cuda_runtime.h>

#define N 10

__global__ void checkIndex()
{
    printf("threadIdx: (%d, %d, %d) blockIdx: (%d, %d, %d) blockDim: (%d, %d, %d) gridDim: (%d, %d, %d)\n",
           threadIdx.x, threadIdx.y, threadIdx.z,
           blockIdx.x, blockIdx.y, blockIdx.z,
           blockDim.x, blockDim.y, blockDim.z,
           gridDim.x, gridDim.y, gridDim.z);
}

__global__ void vecAddGPU(int *a, int *b, int *c)
{
    int i = threadIdx.x;
    if (i < N)
    {
        c[i] = a[i] + b[i];
    }
}

int main(void)
{
    printf("--- Task 2.1: Display grid and block structure ---\n");

    dim3 grid(2, 1, 1);
    dim3 block(3, 1, 1);
    printf("Host: gridDim(x=%d, y=%d, z=%d), blockDim(x=%d, y=%d, z=%d)\n",
           grid.x, grid.y, grid.z, block.x, block.y, block.z);

    checkIndex<<<grid, block>>>();
    cudaDeviceSynchronize();

    printf("\n--- Task 2.2: Vector Addition on GPU ---\n");

    int h_a[N], h_b[N], h_c[N];
    int *d_a, *d_b, *d_c;
    int size = N * sizeof(int);

    cudaMalloc((void **)&d_a, size);
    cudaMalloc((void **)&d_b, size);
    cudaMalloc((void **)&d_c, size);

    for (int i = 0; i < N; i++)
    {
        h_a[i] = -i;
        h_b[i] = i * i;
    }

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    vecAddGPU<<<1, N>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    printf("Result (a[i] + b[i] = c[i]):\n");
    for (int i = 0; i < N; i++)
    {
        printf("%d + %d = %d\n", h_a[i], h_b[i], h_c[i]);
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    cudaDeviceReset();
    return 0;
}