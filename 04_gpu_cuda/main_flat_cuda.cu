/// GPU Bruteforce Flat Scan (CUDA)
/// Batch inner product computation on GPU + top-k on host
/// Compile: nvcc -O3 -o main_flat_cuda main_flat_cuda.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>

#define BLOCK_SIZE 256

// Kernel: compute inner product for one query vs all base vectors
__global__ void dot_product_kernel(
    const float* __restrict__ query,
    const float* __restrict__ base,
    float* __restrict__ scores,
    int num_base, int dim)
{
    int base_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (base_idx >= num_base) return;

    const float* q = query;
    const float* b = base + base_idx * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; d++) {
        dot += q[d] * b[d];
    }
    scores[base_idx] = dot;
}

template<typename T>
T* LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4); fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for (int i = 0; i < n; ++i)
        fin.read(((char*)data + i * d * sz), d * sz);
    fin.close();
    std::cerr << "load data " << data_path << "\n";
    std::cerr << "dimension: " << d << "  number:" << n << "  size_per_element:" << sizeof(T) << "\n";
    return data;
}

struct GPUResult { float recall; int64_t latency_us; };

int main(int argc, char* argv[]) {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "../anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;
    const size_t k = 10;

    // GPU memory
    float *d_query, *d_base, *d_scores;
    cudaMalloc(&d_query, vecdim * sizeof(float));
    cudaMalloc(&d_base, base_number * vecdim * sizeof(float));
    cudaMalloc(&d_scores, base_number * sizeof(float));
    cudaMemcpy(d_base, base, base_number * vecdim * sizeof(float), cudaMemcpyHostToDevice);

    // Pinned host memory: ~2-3x faster PCIe transfer than pageable
    float *h_scores;
    cudaMallocHost(&h_scores, base_number * sizeof(float));
    float avg_recall = 0, avg_latency = 0;

    for (int i = 0; i < (int)test_number; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();

        cudaMemcpy(d_query, test_query + i * vecdim, vecdim * sizeof(float), cudaMemcpyHostToDevice);

        dim3 block(BLOCK_SIZE);
        dim3 grid((base_number + BLOCK_SIZE - 1) / BLOCK_SIZE);
        dot_product_kernel<<<grid, block>>>(d_query, d_base, d_scores, base_number, vecdim);
        cudaDeviceSynchronize();

        cudaMemcpy(h_scores, d_scores, base_number * sizeof(float), cudaMemcpyDeviceToHost);

        // Host top-k
        std::priority_queue<std::pair<float, uint32_t>> pq;
        for (int j = 0; j < base_number; j++) {
            float dis = 1.0f - h_scores[j];
            if (pq.size() < k) pq.push({dis, (uint32_t)j});
            else if (dis < pq.top().first) { pq.pop(); pq.push({dis, (uint32_t)j}); }
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        int64_t diff = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        std::set<uint32_t> gtset;
        for (int j = 0; j < k; ++j) gtset.insert((uint32_t)test_gt[j + i * test_gt_d]);
        size_t acc = 0;
        while (pq.size()) { if (gtset.find(pq.top().second) != gtset.end()) ++acc; pq.pop(); }

        avg_recall += (float)acc / k;
        avg_latency += diff;
    }

    std::cout << "[GPU Flat] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[GPU Flat] average latency (us): " << avg_latency / test_number << "\n";

    cudaFree(d_query); cudaFree(d_base); cudaFree(d_scores);
    cudaFreeHost(h_scores);
    delete[] test_query; delete[] test_gt; delete[] base;
    return 0;
}
