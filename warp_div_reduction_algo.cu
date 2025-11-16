#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <time.h>

#define N 1024 
#define BD 256

__global__ void sumReduce(float *d_in, float *d_out)
{
    __shared__ float partialSum[BD];

    unsigned int t = threadIdx.x;
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < N)
    {
        partialSum[t] = d_in[i];
    }
    else
    {
        partialSum[t] = 0.0f;
    }
    __syncthreads();

    for (unsigned int stride = 1; stride < blockDim.x; stride *= 2)
    {
        __syncthreads();
        if (t % (2 * stride) == 0)
        {
            partialSum[t] += partialSum[t + stride];
        }
    }
    if (t == 0)
    {
        d_out[blockIdx.x] = partialSum[0];
    }
}

int main(void)
{
    printf("--- Task 5: Sum Reduction (with Warp Divergence) ---\n");
    printf("Input size N=%d, Block size BD=%d\n", N, BD);

    int size = N * sizeof(float);
    float *h_in;
    float *d_in, *d_out;

    int numBlocks = (N + BD - 1) / BD;
    float *h_out = (float *)malloc(numBlocks * sizeof(float));

    h_in = (float *)malloc(size);
    srand(time(NULL));
    float hostSum = 0.0f;
    for (int i = 0; i < N; i++)
    {
        h_in[i] = (float)rand() / (float)(RAND_MAX / 10.0); // 0.0-10.0
        hostSum += h_in[i];
    }

    cudaMalloc((void **)&d_in, size);
    cudaMalloc((void **)&d_out, numBlocks * sizeof(float));

    cudaMemcpy(d_in, h_in, size, cudaMemcpyHostToDevice);

    dim3 grid(numBlocks, 1);
    dim3 block(BD, 1);
    sumReduce<<<grid, block>>>(d_in, d_out);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, numBlocks * sizeof(float), cudaMemcpyDeviceToHost);

    float gpuSum = 0.0f;
    for (int i = 0; i < numBlocks; i++)
    {
        gpuSum += h_out[i];
    }

    printf("Host Sum:   %.2f\n", hostSum);
    printf("GPU Sum:    %.2f\n", gpuSum);
    printf("Difference: %.2f\n", hostSum - gpuSum);

    free(h_in);
    free(h_out);
    cudaFree(d_in);
    cudaFree(d_out);

    cudaDeviceReset();
    return 0;
}