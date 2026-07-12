/// GPU Flat Scan OPTIMIZED: GPU top-k + pinned memory
/// Eliminates 400KB score download — only k results transferred
/// Compile: nvcc -O3 -o main_flat_cuda_opt main_flat_cuda_opt.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <set>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <queue>

#define BLOCK_SIZE 256
#define TOPK_PER_BLOCK 256

// ============================================================
// Kernel 1: IP computation (same as before)
// ============================================================
__global__ void dot_kernel(
    const float* __restrict__ query,
    const float* __restrict__ base,
    float* __restrict__ scores,
    int* __restrict__ indices,
    int num_base, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_base) return;
    const float* b = base + idx * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) dot += query[d] * b[d];
    scores[idx] = dot;
    indices[idx] = idx;
}

// ============================================================
// Kernel 2: Block-level top-k reduction
// Each block reduces its chunk to top-k and writes to global
// ============================================================
__global__ void block_topk_kernel(
    const float* __restrict__ scores,
    const int* __restrict__ indices,
    float* __restrict__ topk_scores,
    int* __restrict__ topk_indices,
    int num_total, int k)
{
    __shared__ float sh_scores[TOPK_PER_BLOCK];
    __shared__ int   sh_indices[TOPK_PER_BLOCK];

    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;

    // Init shared memory
    if (tid < k) {
        sh_scores[tid] = -1e10f;
        sh_indices[tid] = -1;
    }
    __syncthreads();

    // Each thread streams its element and inserts into shared top-k
    int my_k = min(k, TOPK_PER_BLOCK);
    if (gid < num_total) {
        float val = scores[gid];
        int idx = indices[gid];

        // Simple insertion sort into shared top-k (k is small)
        for (int pos = 0; pos < my_k; pos++) {
            if (val > sh_scores[pos]) {
                // Shift down
                for (int j = my_k - 1; j > pos; j--) {
                    sh_scores[j] = sh_scores[j-1];
                    sh_indices[j] = sh_indices[j-1];
                }
                sh_scores[pos] = val;
                sh_indices[pos] = idx;
                break;
            }
        }
    }
    __syncthreads();

    // Write block results to global memory
    if (tid < my_k) {
        int out_pos = blockIdx.x * k + tid;
        topk_scores[out_pos] = sh_scores[tid];
        topk_indices[out_pos] = sh_indices[tid];
    }
}

// ============================================================
template<typename T>
T* LoadData(std::string path, size_t& n, size_t& d) {
    std::ifstream fin(path, std::ios::binary);
    fin.read((char*)&n, 4); fin.read((char*)&d, 4);
    T* data = new T[n * d];
    for (int i = 0; i < n; ++i)
        fin.read(((char*)data + i * d * sizeof(T)), d * sizeof(T));
    fin.close();
    return data;
}

// ============================================================
struct Result { float recall; float latency_us; };

int main() {
    size_t tn=0, bn=0, gd=0, vd=0;
    auto tq = LoadData<float>("../anndata/DEEP100K.query.fbin", tn, vd);
    auto gt = LoadData<int>("../anndata/DEEP100K.gt.query.100k.top100.bin", tn, gd);
    auto base = LoadData<float>("../anndata/DEEP100K.base.100k.fbin", bn, vd);
    tn = 2000; const int k = 10;

    // GPU memory (persistent)
    float *d_base, *d_query, *d_scores;
    int *d_indices;
    cudaMalloc(&d_base, bn * vd * sizeof(float));
    cudaMalloc(&d_query, vd * sizeof(float));
    cudaMalloc(&d_scores, bn * sizeof(float));
    cudaMalloc(&d_indices, bn * sizeof(int));
    cudaMemcpy(d_base, base, bn * vd * sizeof(float), cudaMemcpyHostToDevice);

    // Block top-k output: num_blocks × k elements
    int num_blocks = (bn + BLOCK_SIZE - 1) / BLOCK_SIZE;
    float *d_blk_scores; int *d_blk_indices;
    cudaMalloc(&d_blk_scores, (size_t)num_blocks * k * sizeof(float));
    cudaMalloc(&d_blk_indices, (size_t)num_blocks * k * sizeof(int));

    // Pinned host memory for fast transfer of final top-k
    float *h_topk_scores; int *h_topk_indices;
    cudaMallocHost(&h_topk_scores, (size_t)num_blocks * k * sizeof(float));
    cudaMallocHost(&h_topk_indices, (size_t)num_blocks * k * sizeof(int));

    float avg_recall = 0, avg_latency = 0;

    for (int i = 0; i < (int)tn; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        const float* query = tq + i * vd;

        // Upload query only (384 bytes)
        cudaMemcpy(d_query, query, vd * sizeof(float), cudaMemcpyHostToDevice);

        // Phase 1: Compute all IP scores (GPU)
        dim3 b1(BLOCK_SIZE), g1(num_blocks);
        dot_kernel<<<g1, b1>>>(d_query, d_base, d_scores, d_indices, bn, vd);

        // Phase 2: Block-level top-k reduction (GPU)
        dim3 b2(BLOCK_SIZE), g2(num_blocks);
        block_topk_kernel<<<g2, b2>>>(d_scores, d_indices, d_blk_scores, d_blk_indices, bn, k);
        cudaDeviceSynchronize();

        // Phase 3: Download only num_blocks × k results (391 blocks × 10 = 3910 floats ≈ 15KB)
        cudaMemcpy(h_topk_scores, d_blk_scores, (size_t)num_blocks * k * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_topk_indices, d_blk_indices, (size_t)num_blocks * k * sizeof(int), cudaMemcpyDeviceToHost);

        // Phase 4: CPU final top-k from block results
        std::priority_queue<std::pair<float, int>> pq; // max-heap of (score, idx)
        for (int j = 0; j < num_blocks * k; ++j) {
            float s = h_topk_scores[j];
            int id = h_topk_indices[j];
            if (id < 0) continue;
            if (pq.size() < k) pq.push({s, id});
            else if (s > pq.top().first) { pq.pop(); pq.push({s, id}); }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        float diff = (float)std::chrono::duration_cast<std::chrono::microseconds>(t1-t0).count();

        // Recall
        std::set<uint32_t> gtset;
        for (int j=0; j<k; ++j) gtset.insert((uint32_t)gt[j + i*gd]);
        size_t acc = 0;
        while (pq.size()) { if (gtset.find(pq.top().second) != gtset.end()) ++acc; pq.pop(); }

        avg_recall += (float)acc/k;
        avg_latency += diff;
    }

    std::cout << "[GPU Flat OPT] recall: " << avg_recall/tn << std::endl;
    std::cout << "[GPU Flat OPT] latency: " << avg_latency/tn << " us" << std::endl;

    cudaFree(d_base); cudaFree(d_query); cudaFree(d_scores); cudaFree(d_indices);
    cudaFree(d_blk_scores); cudaFree(d_blk_indices);
    cudaFreeHost(h_topk_scores); cudaFreeHost(h_topk_indices);
    delete[] tq; delete[] gt; delete[] base;
    return 0;
}
