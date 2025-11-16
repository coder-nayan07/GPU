#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>

#define DATA_W 256
#define DATA_H 256
#define MASK_N 3 // Mask is 3x3
#define TILE_W 16 // Block dimension 16x16

__global__ void conv2D_kernel(float *d_data, float *d_mask, float *d_out, int dataWidth, int maskWidth)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;

    if (r >= dataWidth || c >= dataWidth) return;

    float sum = 0.0f;
    int halfMask = maskWidth / 2;

    for (int k_r = 0; k_r < maskWidth; k_r++) // Mask row
    {
        for (int k_c = 0; k_c < maskWidth; k_c++) // Mask col
        {
            int n_r = r + k_r - halfMask;
            int n_c = c + k_c - halfMask;

            // Simple boundary check (zero padding)
            if (n_r >= 0 && n_r < dataWidth && n_c >= 0 && n_c < dataWidth)
            {
                sum += d_data[n_r * dataWidth + n_c] * d_mask[k_r * maskWidth + k_c];
            }
        }
    }
    d_out[r * dataWidth + c] = sum;
}

int main(void)
{
    printf("--- Task 8.2: 2D Parallel Convolution ---\n");

    int dataSize = DATA_W * DATA_H * sizeof(float);
    int maskSize = MASK_N * MASK_N * sizeof(float);
    int outSize = dataSize;

    float *h_data = (float *)malloc(dataSize);
    float *h_mask = (float *)malloc(maskSize);
    float *h_out = (float *)malloc(outSize);

    for (int i = 0; i < DATA_W * DATA_H; i++) h_data[i] = 1.0f;
    for (int i = 0; i < MASK_N * MASK_N; i++) h_mask[i] = 1.0f / (float)(MASK_N * MASK_N);

    float *d_data, *d_mask, *d_out;
    cudaMalloc(&d_data, dataSize);
    cudaMalloc(&d_mask, maskSize);
    cudaMalloc(&d_out, outSize);

    cudaMemcpy(d_data, h_data, dataSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, h_mask, maskSize, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(TILE_W, TILE_W);
    dim3 blocksPerGrid((DATA_W + TILE_W - 1) / TILE_W, (DATA_H + TILE_W - 1) / TILE_W);
    
    conv2D_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_data, d_mask, d_out, DATA_W, MASK_N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_out, d_out, outSize, cudaMemcpyDeviceToHost);

    printf("2D Convolution complete. Result h_out[center]: %.2f\n", h_out[(DATA_H / 2) * DATA_W + (DATA_W / 2)]);

    free(h_data);
    free(h_mask);
    free(h_out);
    cudaFree(d_data);
    cudaFree(d_mask);
    cudaFree(d_out);

    cudaDeviceReset();
    return 0;
}