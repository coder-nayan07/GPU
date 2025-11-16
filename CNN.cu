#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <math.h> // For fmaxf

#define IMG_W 256
#define IMG_H 256
#define MASK_N 3  // Filter is 3x3
#define TILE_W 16 // Block dimension 16x16

// Device function for ReLU activation
__device__ float relu(float x)
{
    return fmaxf(0.0f, x);
}

__global__ void conv_relu_kernel(float *d_input, float *d_filter, float *d_output, int dataWidth, int maskWidth)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;

    if (r >= dataWidth || c >= dataWidth) return;

    float sum = 0.0f;
    int halfMask = maskWidth / 2;

    for (int k_r = 0; k_r < maskWidth; k_r++) // Filter row
    {
        for (int k_c = 0; k_c < maskWidth; k_c++) // Filter col
        {
            int n_r = r + k_r - halfMask;
            int n_c = c + k_c - halfMask;

            // Boundary check (zero padding)
            if (n_r >= 0 && n_r < dataWidth && n_c >= 0 && n_c < dataWidth)
            {
                sum += d_input[n_r * dataWidth + n_c] * d_filter[k_r * maskWidth + k_c];
            }
        }
    }
    // Apply ReLU activation function
    d_output[r * dataWidth + c] = relu(sum);
}

int main(void)
{
    printf("--- Task 9: CNN Layer Forward (Convolution + ReLU) ---\n");

    int dataSize = IMG_W * IMG_H * sizeof(float);
    int maskSize = MASK_N * MASK_N * sizeof(float);
    int outSize = dataSize;

    float *h_input = (float *)malloc(dataSize);
    float *h_filter = (float *)malloc(maskSize);
    float *h_output = (float *)malloc(outSize);

    // Init input with some positive and negative values
    for (int i = 0; i < IMG_W * IMG_H; i++) h_input[i] = (i % 2 == 0) ? 1.0f : -1.0f;
    // Init filter as an averaging filter
    for (int i = 0; i < MASK_N * MASK_N; i++) h_filter[i] = 1.0f / (float)(MASK_N * MASK_N);

    float *d_input, *d_filter, *d_output;
    cudaMalloc(&d_input, dataSize);
    cudaMalloc(&d_filter, maskSize);
    cudaMalloc(&d_output, outSize);

    cudaMemcpy(d_input, h_input, dataSize, cudaMemcpyHostToDevice);
    cudaMemcpy(d_filter, h_filter, maskSize, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(TILE_W, TILE_W);
    dim3 blocksPerGrid((IMG_W + TILE_W - 1) / TILE_W, (IMG_H + TILE_W - 1) / TILE_W);

    conv_relu_kernel<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_filter, d_output, IMG_W, MASK_N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output, outSize, cudaMemcpyDeviceToHost);

    printf("CNN Layer forward pass complete.\n");
    printf("Result h_output[center]: %.2f\n", h_output[(IMG_H / 2) * IMG_W + (IMG_W / 2)]);

    free(h_input);
    free(h_filter);
    free(h_output);
    cudaFree(d_input);
    cudaFree(d_filter);
    cudaFree(d_output);

    cudaDeviceReset();
    return 0;
}