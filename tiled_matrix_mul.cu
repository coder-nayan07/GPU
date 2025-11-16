#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// N x N matrix. TILE_WIDTH must divide N.
#define N 4
#define TILE_WIDTH 2

__global__ void tiledMatrixMulKernel(float *a, float *b, float *c, int width)
{
    // Shared memory tiles
    __shared__ float Mds[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Nds[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    // Global row and column for this thread
    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;

    float pValue = 0.0f;

    // Loop over tiles
    for (int ph = 0; ph < width / TILE_WIDTH; ++ph)
    {
        // Load tiles into shared memory
        Mds[ty][tx] = a[row * width + (ph * TILE_WIDTH + tx)];
        Nds[ty][tx] = b[(ph * TILE_WIDTH + ty) * width + col];
        __syncthreads(); // Wait for all threads to load

        // Multiply tiles from shared memory
        for (int k = 0; k < TILE_WIDTH; ++k)
        {
            pValue += Mds[ty][k] * Nds[k][tx];
        }
        __syncthreads(); // Wait for all threads to finish multiplying
    }

    // Write result to global memory
    if (row < width && col < width)
    {
        c[row * width + col] = pValue;
    }
}

void printMatrix(const char *name, float *m, int width)
{
    printf("%s Matrix:\n", name);
    for (int i = 0; i < width; i++)
    {
        for (int j = 0; j < width; j++)
        {
            printf("%7.2f", m[i * width + j]);
        }
        printf("\n");
    }
}

int main(void)
{
    printf("--- Task 4: Tiled Matrix-Matrix Multiplication (N=%d, TILE=%d) ---\n", N, TILE_WIDTH);

    int size = N * N * sizeof(float);
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;

    h_a = (float *)malloc(size);
    h_b = (float *)malloc(size);
    h_c = (float *)malloc(size);

    // Initialize matrices
    for (int i = 0; i < N * N; i++)
    {
        h_a[i] = (float)i; // 0, 1, 2, 3...
        h_b[i] = (float)1; // 1, 1, 1, 1...
    }

    cudaMalloc((void **)&d_a, size);
    cudaMalloc((void **)&d_b, size);
    cudaMalloc((void **)&d_c, size);

    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(TILE_WIDTH, TILE_WIDTH);
    dim3 blocksPerGrid(N / TILE_WIDTH, N / TILE_WIDTH);

    tiledMatrixMulKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize();

    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    printMatrix("A", h_a, N);
    printMatrix("B", h_b, N);
    printMatrix("C (Result)", h_c, N);

    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    cudaDeviceReset();
    return 0;
}