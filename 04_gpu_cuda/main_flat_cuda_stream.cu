/// GPU Flat with CUDA Stream pipelining
/// Overlap: GPU compute(query N+1) || PCIe download(query N) || CPU topk(query N-1)
/// Compile: nvcc -O3 -o main_flat_cuda_stream main_flat_cuda_stream.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>

#define BLOCK_SIZE 256
#define PIPELINE_DEPTH 3

__global__ void dot_kernel(
    const float* __restrict__ q, const float* __restrict__ base,
    float* __restrict__ scores, int n, int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* b = base + i * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) dot += q[d] * b[d];
    scores[i] = dot;
}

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

struct QuerySlot {
    float *d_query, *d_scores, *h_scores;
    cudaStream_t stream;
    cudaEvent_t done;
    int query_id;
};

int main() {
    size_t tn=0, bn=0, gd=0, vd=0;
    auto tq = LoadData<float>("../anndata/DEEP100K.query.fbin", tn, vd);
    auto gt = LoadData<int>("../anndata/DEEP100K.gt.query.100k.top100.bin", tn, gd);
    auto base = LoadData<float>("../anndata/DEEP100K.base.100k.fbin", bn, vd);
    tn = 2000; const int k = 10;
    int nb = (bn + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // GPU persistent
    float *d_base;
    cudaMalloc(&d_base, bn * vd * sizeof(float));
    cudaMemcpy(d_base, base, bn * vd * sizeof(float), cudaMemcpyHostToDevice);

    // Pipeline slots
    QuerySlot slots[PIPELINE_DEPTH];
    for (int s = 0; s < PIPELINE_DEPTH; s++) {
        cudaStreamCreate(&slots[s].stream);
        cudaEventCreate(&slots[s].done);
        cudaMalloc(&slots[s].d_query, vd * sizeof(float));
        cudaMalloc(&slots[s].d_scores, bn * sizeof(float));
        cudaMallocHost(&slots[s].h_scores, bn * sizeof(float)); // pinned
        slots[s].query_id = -1;
    }

    float sum_recall = 0, sum_latency = 0;

    for (int i = 0; i < (int)tn; i += PIPELINE_DEPTH) {
        int batch_end = std::min(i + PIPELINE_DEPTH, (int)tn);
        int num_in_flight = batch_end - i;

        auto t_batch_start = std::chrono::high_resolution_clock::now();

        // Issue all GPU work for this batch (non-blocking)
        for (int s = 0; s < num_in_flight; s++) {
            int qi = i + s;
            QuerySlot& slot = slots[s];
            slot.query_id = qi;
            cudaMemcpyAsync(slot.d_query, tq + qi * vd, vd * sizeof(float),
                            cudaMemcpyHostToDevice, slot.stream);
            dot_kernel<<<nb, BLOCK_SIZE, 0, slot.stream>>>(
                slot.d_query, d_base, slot.d_scores, bn, vd);
            cudaMemcpyAsync(slot.h_scores, slot.d_scores, bn * sizeof(float),
                            cudaMemcpyDeviceToHost, slot.stream);
            cudaEventRecord(slot.done, slot.stream);
        }

        // Process results as they become ready
        for (int s = 0; s < num_in_flight; s++) {
            QuerySlot& slot = slots[s];
            cudaEventSynchronize(slot.done);

            int qi = slot.query_id;
            std::priority_queue<std::pair<float, uint32_t>> pq;
            for (int j = 0; j < bn; ++j) {
                float dis = 1.0f - slot.h_scores[j];
                if (pq.size() < k) pq.push({dis, (uint32_t)j});
                else if (dis < pq.top().first) { pq.pop(); pq.push({dis, (uint32_t)j}); }
            }

            std::set<uint32_t> gtset;
            for (int j=0; j<k; ++j) gtset.insert((uint32_t)gt[j + qi*gd]);
            size_t acc=0;
            while(pq.size()){if(gtset.find(pq.top().second)!=gtset.end())++acc; pq.pop();}
            sum_recall += (float)acc/k;
        }

        auto t_batch_end = std::chrono::high_resolution_clock::now();
        float batch_us = (float)std::chrono::duration_cast<std::chrono::microseconds>(t_batch_end - t_batch_start).count();
        sum_latency += batch_us;
    }

    std::cout << "[GPU Flat STREAM] recall: " << sum_recall/tn << std::endl;
    std::cout << "[GPU Flat STREAM] latency: " << sum_latency/(tn/PIPELINE_DEPTH) << " us (pipelined, 3-deep)" << std::endl;
    std::cout << "[GPU Flat STREAM] total wall time: " << sum_latency/1000 << " ms" << std::endl;

    // Cleanup
    for (int s = 0; s < PIPELINE_DEPTH; s++) {
        cudaStreamDestroy(slots[s].stream);
        cudaEventDestroy(slots[s].done);
        cudaFree(slots[s].d_query); cudaFree(slots[s].d_scores);
        cudaFreeHost(slots[s].h_scores);
    }
    cudaFree(d_base);
    delete[] tq; delete[] gt; delete[] base;
    return 0;
}
