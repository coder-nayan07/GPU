#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <math.h> // For fabs

// --- Part 1: Fused Multiply-Add (FMA) ---

__global__ void fmad_kernel(double x, double y, double *out)
{
    int tid = threadIdx.x;
    if (tid == 0)
    {
        *out = x * x + y;
    }
}

double host_fmad_kernel(double x, double y)
{

    return x * x + y;
}

// --- Part 2: Floating-point Inability ---

__global__ void precision_kernel(float *F, double *D)
{
    if (threadIdx.x == 0)
    {
        *F = 128.1f;
        *D = 128.1;
    }
}

int main(void)
{
    printf("--- Task 6.1: Fused Multiply-Add (FMA) Accuracy ---\n");
    
    double d_out, h_out;
    double x = 2.891903;
    double y = -3.980364;

    double host_value = host_fmad_kernel(x, y);

    cudaMalloc((void **)&d_out, sizeof(double));
    fmad_kernel<<<1, 32>>>(x, y, &d_out);
    cudaMemcpy(&h_out, &d_out, sizeof(double), cudaMemcpyDeviceToHost);

    if (host_value == h_out)
    {
        printf("Device and host values are identical.\n");
    }
    else
    {
        printf("Device and host values are different.\n");
        printf("  Host value:   %.20f\n", host_value);
        printf("  Device value: %.20f\n", h_out);
        printf("  Difference:   %e\n", fabs(host_value - h_out));
    }
    cudaFree(&d_out);


    printf("\n--- Task 6.2: Floating-point Inability (float vs double) ---\n");

    float *d_F;
    double *d_D;
    float h_F;
    double h_D;

    cudaMalloc((void **)&d_F, sizeof(float));
    cudaMalloc((void **)&d_D, sizeof(double));

    precision_kernel<<<1, 32>>>(d_F, d_D);

    cudaMemcpy(&h_F, d_F, sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_D, d_D, sizeof(double), cudaMemcpyDeviceToHost);

    printf("  Host float:   %.20f (128.1f)\n", 128.1f);
    printf("  Device float: %.20f\n", h_F);
    
    printf("\n  Host double:  %.20f (128.1)\n", 128.1);
    printf("  Device double:%.20f\n", h_D);

    cudaFree(d_F);
    cudaFree(d_D);
    
    cudaDeviceReset();
    return 0;
}