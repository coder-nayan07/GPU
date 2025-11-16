#include <stdio.h>
#include <cuda_runtime.h>
#include <stdlib.h> // For rand() and srand()
#include <time.h>   // For time()

// Matrix width (N x N)
#define N 3

__global__ void matrixMulKernel(float *a, float *b, float *c, int width)
{
    // Calculate the row and column index of the C element
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < width && col < width)
    {
        float pValue = 0.0f;
        
        // Each thread computes one element of the result matrix C
        for (int k = 0; k < width; k++)
        {
            pValue += a[row * width + k] * b[k * width + col];
        }
        c[row * width + col] = pValue;
    }
}

// Helper function to print a matrix
void printMatrix(const char* name, float* m, int width)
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
    printf("--- Task 3: Matrix-Matrix Multiplication (N=%d) ---\n", N);

    int size = N * N * sizeof(float);
    float *h_a, *h_b, *h_c;
    float *d_a, *d_b, *d_c;

    // Allocate host memory
    h_a = (float *)malloc(size);
    h_b = (float *)malloc(size);
    h_c = (float *)malloc(size);

    // Seed the random number generator
    srand(time(NULL));

    // Initialize host matrices with random values
    for (int i = 0; i < N * N; i++)
    {
        h_a[i] = (float)rand() / (float)(RAND_MAX / 10.0); 
        h_b[i] = (float)rand() / (float)(RAND_MAX / 10.0); /
    }

    // Allocate device memory
    cudaMalloc((void **)&d_a, size);
    cudaMalloc((void **)&d_b, size);
    cudaMalloc((void **)&d_c, size);

    // Copy from host to device
    cudaMemcpy(d_a, h_a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, size, cudaMemcpyHostToDevice);

    // --- Kernel Launch ---
    // Use a 2D block
    dim3 threadsPerBlock(N, N);
    // Use a 2D grid
    dim3 blocksPerGrid(1, 1); 

    matrixMulKernel<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, N);
    cudaDeviceSynchronize();

    // Copy result from device to host
    cudaMemcpy(h_c, d_c, size, cudaMemcpyDeviceToHost);

    // Print matrices
    printMatrix("A", h_a, N);
    printMatrix("B", h_b, N);
    printMatrix("C (Result)", h_c, N);

    // Free memory
    free(h_a);
    free(h_b);
    free(h_c);
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    cudaDeviceReset();
    return 0;
}