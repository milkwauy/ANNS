#include <cuda_runtime.h>
#include <cstdio>
int main() {
    int n; cudaGetDeviceCount(&n);
    printf("CUDA devices: %d\n", n);
    for(int i=0;i<n;i++){
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p,i);
        printf("  [%d] %s\n", i, p.name);
        printf("      CC: %d.%d, SMs: %d\n", p.major, p.minor, p.multiProcessorCount);
        printf("      VRAM: %.1f GB\n", p.totalGlobalMem/1e9);
    }
    float *d; cudaMalloc(&d, 1024);
    printf("  cudaMalloc: %s\n", cudaGetErrorString(cudaGetLastError()));
    cudaFree(d);
    return 0;
}
