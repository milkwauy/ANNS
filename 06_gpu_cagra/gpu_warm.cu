#include <cuda_runtime.h>
#include <cstdio>

__global__ void ip_kernel(const float* q, const float* b, int* ids, float* s, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; int vid = ids[i]; float dot = 0;
    for(int j=0;j<d;j++) dot += q[j]*b[vid*d+j]; s[i]=dot;
}
int main() {
    int N=100000, d=96;
    float *q,*b,*s; int *ids;
    cudaMalloc(&q,d*4); cudaMalloc(&b,(size_t)N*d*4);
    cudaMalloc(&s,N*4); cudaMalloc(&ids,N*4);

    // Warmup
    ip_kernel<<<(N+255)/256,256>>>(q,b,ids,s,N,d);
    cudaDeviceSynchronize();

    // Timed runs
    cudaEvent_t st,sp; cudaEventCreate(&st); cudaEventCreate(&sp);
    float total=0;
    for(int i=0;i<10;i++){
        cudaEventRecord(st);
        ip_kernel<<<(N+255)/256,256>>>(q,b,ids,s,N,d);
        cudaEventRecord(sp);
        cudaEventSynchronize(sp);
        float ms; cudaEventElapsedTime(&ms,st,sp);
        total+=ms;
    }
    printf("GPU kernel (100K×96d IP): %.3f ms avg (10 runs, warm)\n", total/10);
    printf("Per-vector: %.2f ns\n", total/10/N*1e6);

    cudaFree(q);cudaFree(b);cudaFree(s);cudaFree(ids);
    return 0;
}
