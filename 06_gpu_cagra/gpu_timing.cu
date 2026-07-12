#include <cuda_runtime.h>
#include <cstdio>

__global__ void ip_kernel(const float* q, const float* b, int* ids, float* s, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int vid = ids[i];
    float dot = 0.0f;
    for (int j = 0; j < d; ++j) dot += q[j] * b[vid*d + j];
    s[i] = dot;
}

int main() {
    int N=100000, dim=96;
    float *q, *base, *scores;
    int *ids;
    cudaMalloc(&q, dim*4); cudaMalloc(&base, (size_t)N*dim*4);
    cudaMalloc(&scores, N*4); cudaMalloc(&ids, N*4);

    cudaEvent_t start, stop;
    cudaEventCreate(&start); cudaEventCreate(&stop);

    cudaEventRecord(start);
    ip_kernel<<<(N+255)/256, 256>>>(q, base, ids, scores, N, dim);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    printf("GPU kernel time: %.3f ms (100K vectors × 96 dim)\n", ms);
    printf("Throughput: %.1f M vectors/s\n", N / (ms/1000) / 1e6);

    cudaFree(q); cudaFree(base); cudaFree(scores); cudaFree(ids);
    return 0;
}
