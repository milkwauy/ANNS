/// GPU IVF Exact Search (CUDA)
/// CPU: centroid selection, GPU: parallel distance computation in probed clusters
/// Compile: nvcc -O3 -o main_ivf_cuda main_ivf_cuda.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>
#include <algorithm>

#define BLOCK_SIZE 256

__global__ void compute_distances_kernel(
    const float* __restrict__ query,
    const float* __restrict__ base,
    const int* __restrict__ vec_ids,
    float* __restrict__ scores,
    int num_vecs, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vecs) return;
    int vid = vec_ids[idx];
    const float* q = query;
    const float* b = base + vid * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; d++) dot += q[d] * b[d];
    scores[idx] = dot;
}

__global__ void centroid_dot_kernel(
    const float* __restrict__ query,
    const float* __restrict__ centroids,
    float* __restrict__ scores,
    int num_centroids, int dim)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_centroids) return;
    const float* q = query;
    const float* c = centroids + cid * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; d++) dot += q[d] * c[d];
    scores[cid] = dot;
}

template<typename T>
T* LoadData(std::string path, size_t& n, size_t& d) {
    std::ifstream fin(path, std::ios::binary);
    fin.read((char*)&n, 4); fin.read((char*)&d, 4);
    T* data = new T[n * d];
    for (int i = 0; i < n; ++i) fin.read(((char*)data + i * d * sizeof(T)), d * sizeof(T));
    fin.close();
    return data;
}

struct InvLists { int nlist; size_t total_vecs; int* offsets; int* ids; };

void load_invlists(InvLists& inv) {
    std::ifstream ifs("../files/invlists.bin", std::ios::binary);
    if (!ifs) { std::cerr << "Cannot load invlists" << std::endl; exit(1); }
    ifs.read((char*)&inv.nlist, sizeof(int));
    ifs.read((char*)&inv.total_vecs, sizeof(size_t));
    inv.offsets = new int[inv.nlist + 1];
    ifs.read((char*)inv.offsets, (inv.nlist + 1) * sizeof(int));
    int ids_len = inv.offsets[inv.nlist];
    inv.ids = new int[ids_len];
    ifs.read((char*)inv.ids, ids_len * sizeof(int));
}

void load_centroids(std::vector<std::vector<float>>& centroids) {
    std::ifstream ifs("../files/centroids.bin", std::ios::binary);
    if (!ifs) { std::cerr << "Cannot load centroids" << std::endl; exit(1); }
    int nlist, dim;
    ifs.read((char*)&nlist, sizeof(int)); ifs.read((char*)&dim, sizeof(int));
    centroids.resize(nlist, std::vector<float>(dim));
    for (int i = 0; i < nlist; ++i) ifs.read((char*)centroids[i].data(), dim * sizeof(float));
}

int main() {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    auto test_query = LoadData<float>("../anndata/DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>("../anndata/DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>("../anndata/DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;
    const size_t k = 10;
    const int nprobe = 20;

    std::vector<std::vector<float>> centroids; load_centroids(centroids);
    InvLists inv; load_invlists(inv);
    int nlist = (int)centroids.size();

    // Upload static data to GPU
    std::vector<float> h_ct_flat(nlist * vecdim);
    for (int c = 0; c < nlist; c++)
        memcpy(h_ct_flat.data() + c * vecdim, centroids[c].data(), vecdim * sizeof(float));

    float *d_centroids, *d_base, *d_query, *d_ct_scores, *d_scores;
    int *d_vec_ids;
    cudaMalloc(&d_centroids, nlist * vecdim * sizeof(float));
    cudaMalloc(&d_base, base_number * vecdim * sizeof(float));
    cudaMalloc(&d_query, vecdim * sizeof(float));
    cudaMalloc(&d_ct_scores, nlist * sizeof(float));
    cudaMalloc(&d_scores, base_number * sizeof(float));
    cudaMalloc(&d_vec_ids, base_number * sizeof(int));
    cudaMemcpy(d_centroids, h_ct_flat.data(), nlist * vecdim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_base, base, base_number * vecdim * sizeof(float), cudaMemcpyHostToDevice);

    float avg_recall = 0, avg_latency = 0;

    for (int i = 0; i < (int)test_number; ++i) {
        auto t0 = std::chrono::high_resolution_clock::now();
        const float* query = test_query + i * vecdim;
        cudaMemcpy(d_query, query, vecdim * sizeof(float), cudaMemcpyHostToDevice);

        // GPU centroid distances
        centroid_dot_kernel<<<(nlist + 255) / 256, 256>>>(d_query, d_centroids, d_ct_scores, nlist, vecdim);
        cudaDeviceSynchronize();

        std::vector<float> h_ct_scores(nlist);
        cudaMemcpy(h_ct_scores.data(), d_ct_scores, nlist * sizeof(float), cudaMemcpyDeviceToHost);

        // CPU: select nprobe
        std::vector<std::pair<float, int>> ct_pairs;
        for (int c = 0; c < nlist; c++) ct_pairs.emplace_back(h_ct_scores[c], c);
        std::nth_element(ct_pairs.begin(), ct_pairs.begin() + nprobe, ct_pairs.end(), std::greater<>{});
        ct_pairs.resize(nprobe);

        std::vector<int> probed_ids;
        for (auto& p : ct_pairs)
            for (int pos = inv.offsets[p.second]; pos < inv.offsets[p.second + 1]; pos++)
                probed_ids.push_back(inv.ids[pos]);
        int num_probed = (int)probed_ids.size();

        cudaMemcpy(d_vec_ids, probed_ids.data(), num_probed * sizeof(int), cudaMemcpyHostToDevice);

        // GPU exact distances
        compute_distances_kernel<<<(num_probed + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_query, d_base, d_vec_ids, d_scores, num_probed, vecdim);
        cudaDeviceSynchronize();

        std::vector<float> h_scores(num_probed);
        cudaMemcpy(h_scores.data(), d_scores, num_probed * sizeof(float), cudaMemcpyDeviceToHost);

        // Top-k
        std::priority_queue<std::pair<float, uint32_t>> pq;
        for (int j = 0; j < num_probed; j++) {
            float dis = 1.0f - h_scores[j];
            if (pq.size() < k) pq.push({dis, (uint32_t)probed_ids[j]});
            else if (dis < pq.top().first) { pq.pop(); pq.push({dis, (uint32_t)probed_ids[j]}); }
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

    std::cout << "[GPU IVF] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[GPU IVF] average latency (us): " << avg_latency / test_number << "\n";

    cudaFree(d_centroids); cudaFree(d_base); cudaFree(d_query);
    cudaFree(d_ct_scores); cudaFree(d_scores); cudaFree(d_vec_ids);
    delete[] test_query; delete[] test_gt; delete[] base;
    delete[] inv.offsets; delete[] inv.ids;
    return 0;
}
