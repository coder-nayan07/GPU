#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

#define DATA_SIZE (1024 * 1024)
#define NUM_BINS 256 // Bins for values 0-255
#define THREADS_PER_BLOCK 256

__global__ void histogram_kernel(unsigned char *d_data, unsigned int *d_bins, int dataSize)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dataSize) return;

    // Get the value (bin index)
    unsigned char val = d_data[i];

    atomicAdd(&d_bins[val], 1);
}

int main(void)
{
    printf("--- Task 10: Parallel Histogram Computation ---\n");

    int dataSize = DATA_SIZE * sizeof(unsigned char);
    int binsSize = NUM_BINS * sizeof(unsigned int);

    unsigned char *h_data = (unsigned char *)malloc(dataSize);
    unsigned int *h_bins_gpu = (unsigned int *)malloc(binsSize);
    unsigned int *h_bins_cpu = (unsigned int *)malloc(binsSize);

    srand(time(NULL));
    for (int i = 0; i < DATA_SIZE; i++)
    {
        h_data[i] = (unsigned char)(rand() % NUM_BINS);
    }

    // Initialize CPU histogram for verification
    for (int i = 0; i < NUM_BINS; i++) h_bins_cpu[i] = 0;

    unsigned char *d_data;
    unsigned int *d_bins;
    cudaMalloc(&d_data, dataSize);
    cudaMalloc(&d_bins, binsSize);

    cudaMemcpy(d_data, h_data, dataSize, cudaMemcpyHostToDevice);
    cudaMemset(d_bins, 0, binsSize); // Zero out bins on GPU

    int blocksPerGrid = (DATA_SIZE + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    histogram_kernel<<<blocksPerGrid, THREADS_PER_BLOCK>>>(d_data, d_bins, DATA_SIZE);
    cudaDeviceSynchronize();

    cudaMemcpy(h_bins_gpu, d_bins, binsSize, cudaMemcpyDeviceToHost);

    for (int i = 0; i < DATA_SIZE; i++)
    {
        h_bins_cpu[h_data[i]]++;
    }

    int success = 1;
    for (int i = 0; i < NUM_BINS; i++)
    {
        if (h_bins_gpu[i] != h_bins_cpu[i])
        {
            success = 0;
            break;
        }
    }

    printf("Histogram calculation complete. Verification: %s\n", (success ? "PASSED" : "FAILED"));

    free(h_data);
    free(h_bins_gpu);
    free(h_bins_cpu);
    cudaFree(d_data);
    cudaFree(d_bins);

    cudaDeviceReset();
    return 0;
}