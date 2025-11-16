#include <stdio.h>
#include <cuda_runtime.h>

__global__ void helloFromGPU()
{
    printf("Hello World from GPU! threadIdx.x: %d\n", threadIdx.x);
}

int main(void)
{
    printf("--- Task 1.1: Hello World & Kernel Call ---\n");
    printf("Hello World from CPU!\n");

    helloFromGPU<<<1, 8>>>();
    cudaDeviceSynchronize();

    printf("\n--- Task 1.2: Check Device Information ---\n");

    int deviceCount = 0;
    cudaGetDeviceCount(&deviceCount);

    if (deviceCount == 0)
    {
        printf("No CUDA devices found.\n");
        return -1;
    }

    printf("Detected %d CUDA Capable device(s)\n", deviceCount);

    for (int dev = 0; dev < deviceCount; dev++)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, dev);

        printf("\n--- Device %d: \"%s\" ---\n", dev, deviceProp.name);

        int driverVersion = 0, runtimeVersion = 0;
        cudaDriverGetVersion(&driverVersion);
        cudaRuntimeGetVersion(&runtimeVersion);
        printf("  CUDA Driver/Runtime Version: %d.%d / %d.%d\n",
               driverVersion / 1000, (driverVersion % 100) / 10,
               runtimeVersion / 1000, (runtimeVersion % 100) / 10);

        printf("  CUDA Capability Major.Minor: %d.%d\n", deviceProp.major, deviceProp.minor);
        printf("  Total Global Memory: %.2f GBytes\n",
               (float)deviceProp.totalGlobalMem / pow(1024.0, 3));
    }

    cudaDeviceReset();
    return 0;
}