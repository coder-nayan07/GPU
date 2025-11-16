#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#define DATA_N 1024
#define MASK_N 5 // Must be odd
#define THREADS_PER_BLOCK 256

__global__ void conv1D_kernel(float *d_data, float *d_mask, float *d_out, int dataWidth, int maskWidth)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dataWidth) return;

    float sum = 0.0f;
    int halfMask = maskWidth / 2;

    for (int k = 0; k < maskWidth; k++)
    {
        int data_idx = i + k - halfMask;
        
        // Handle boundary conditions (zero padding)
        if (data_idx >= 0 && data_idx < dataWidth)
        {
            sum += d_data[data_idx] * d_mask[k];
        }
    }
    d_out[i] = sum;
}

int main(void)
{
    printf("--- Task 8.1: 1D Parallel Convolution ---\n");

    int dataSize = DATA_N * sizeof(float);
    int maskSize = MASK_N * sizeof(float);
    int outSize = DATA_N * sizeof(float);

    float *h_data = (float *)malloc(dataSize);
    float *h_mask = (float *)malloc(maskSize);
    float *h_out = (float *)malloc(outSize);

    // Initialize data
    for (int i = 0; i < DATA_N; i++) h_data[i] = 1.0f;
    // Simple box filter (average)
    for (int i = 0; i < MASK_N; i++) h_mask[i] = 1.0f / (float)MASK_N;

    float *d_data, *d_mask, *d_out;
    cudaMalloc(&d_data, dataSize);
    cudaMalloc(&d_mask, maskSize);
    cudaMalloc(&d_out, outSize);

    cudaMemcpy(d_data, h_data, dataSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, h_mask, maskSize, cudaMemcpyHostToDevice);

    int blocksPerGrid = (DATA_N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    conv1D_kernel<<<blocksPerGrid, THREADS_PER_BLOCK>>>(d_data, d_mask, d_out, DATA_N, MASK_N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, outSize, cudaMemcpyDeviceToHost);

    printf("1D Convolution complete. Result h_out[N/2]: %.2f\n", h_out[DATA_N / 2]);

    free(h_data);
    free(h_mask);
    free(h_out);
    cudaFree(d_data);
    cudaFree(d_mask);
    cudaFree(d_out);

    cudaDeviceReset();
    return 0;
}