/// GPU IVF+PQ Search (CUDA)
/// GPU: PQ distance LUT lookup + exact refine
/// Compile: nvcc -O3 -o main_ivf_pq_cuda main_ivf_pq_cuda.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <cmath>

#define BLOCK_SIZE 256

__global__ void pq_distance_kernel(
    const float* __restrict__ lut,
    const uint8_t* __restrict__ pq_codes,
    const int* __restrict__ vec_ids,
    float* __restrict__ scores,
    int num_probed, int M, int k_sub)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_probed) return;
    int vid = vec_ids[idx];
    const uint8_t* code = pq_codes + vid * M;
    float dist = 0.0f;
    for (int m = 0; m < M; ++m) dist += lut[m * k_sub + code[m]];
    scores[idx] = dist;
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

__global__ void exact_distance_kernel(
    const float* __restrict__ query,
    const float* __restrict__ base,
    const int* __restrict__ candidate_ids,
    float* __restrict__ scores,
    int num_candidates, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_candidates) return;
    int vid = candidate_ids[idx];
    const float* q = query;
    const float* b = base + vid * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; d++) dot += q[d] * b[d];
    scores[idx] = dot;
}

float* build_lut_cpu(const float* query, const float* codebooks, int M, int k_sub, int d_sub) {
    float* lut = new float[M * k_sub];
    for (int m = 0; m < M; ++m) {
        const float* q_sub = query + m * d_sub;
        for (int j = 0; j < k_sub; ++j) {
            const float* cb_entry = codebooks + (m * k_sub + j) * d_sub;
            float dist = 0.0f;
            for (int d = 0; d < d_sub; ++d) {
                float diff = q_sub[d] - cb_entry[d];
                dist += diff * diff;
            }
            lut[m * k_sub + j] = dist;
        }
    }
    return lut;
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
    ifs.read((char*)&inv.nlist, sizeof(int));
    ifs.read((char*)&inv.total_vecs, sizeof(size_t));
    inv.offsets = new int[inv.nlist + 1];
    ifs.read((char*)inv.offsets, (inv.nlist + 1) * sizeof(int));
    inv.ids = new int[inv.offsets[inv.nlist]];
    ifs.read((char*)inv.ids, inv.offsets[inv.nlist] * sizeof(int));
}

void load_centroids(std::vector<std::vector<float>>& centroids) {
    std::ifstream ifs("../files/centroids.bin", std::ios::binary);
    int nl, dim; ifs.read((char*)&nl, sizeof(int)); ifs.read((char*)&dim, sizeof(int));
    centroids.resize(nl, std::vector<float>(dim));
    for (int i = 0; i < nl; ++i) ifs.read((char*)centroids[i].data(), dim * sizeof(float));
}

int main() {
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    auto test_query = LoadData<float>("../anndata/DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>("../anndata/DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>("../anndata/DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;

    size_t cb_sz = 0, cb_dim = 0;
    auto codebooks = LoadData<float>("../files/codebooks.fbin", cb_sz, cb_dim);
    size_t enc_n = 0, enc_dim = 0;
    auto pq_codes = LoadData<uint8_t>("../files/DEEP100k.base.100k.pq_codes.bin", enc_n, enc_dim);

    std::vector<std::vector<float>> centroids; load_centroids(centroids);
    InvLists inv; load_invlists(inv);
    int nlist = (int)centroids.size();

    const size_t k = 10, P = 200;
    const int nprobe = 20, M = 12, k_sub = 256, d_sub = 8;

    // Upload static data to GPU
    std::vector<float> h_ct_flat(nlist * vecdim);
    for (int c = 0; c < nlist; c++)
        memcpy(h_ct_flat.data() + c * vecdim, centroids[c].data(), vecdim * sizeof(float));

    float *d_centroids, *d_base, *d_query, *d_ct_scores, *d_scores;
    int *d_vec_ids, *d_cand_ids;
    uint8_t *d_pq_codes;
    cudaMalloc(&d_centroids, nlist * vecdim * sizeof(float));
    cudaMalloc(&d_base, base_number * vecdim * sizeof(float));
    cudaMalloc(&d_pq_codes, base_number * M * sizeof(uint8_t));
    cudaMalloc(&d_query, vecdim * sizeof(float));
    cudaMalloc(&d_ct_scores, nlist * sizeof(float));
    cudaMalloc(&d_scores, base_number * sizeof(float));
    cudaMalloc(&d_vec_ids, base_number * sizeof(int));
    cudaMalloc(&d_cand_ids, P * sizeof(int));
    cudaMemcpy(d_centroids, h_ct_flat.data(), nlist * vecdim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_base, base, base_number * vecdim * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pq_codes, pq_codes, base_number * M * sizeof(uint8_t), cudaMemcpyHostToDevice);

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

        // CPU: build LUT, upload to GPU
        float* h_lut = build_lut_cpu(query, codebooks, M, k_sub, d_sub);
        float* d_lut;
        cudaMalloc(&d_lut, M * k_sub * sizeof(float));
        cudaMemcpy(d_lut, h_lut, M * k_sub * sizeof(float), cudaMemcpyHostToDevice);
        delete[] h_lut;

        cudaMemcpy(d_vec_ids, probed_ids.data(), num_probed * sizeof(int), cudaMemcpyHostToDevice);

        // GPU: PQ distance
        pq_distance_kernel<<<(num_probed + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_lut, d_pq_codes, d_vec_ids, d_scores, num_probed, M, k_sub);
        cudaDeviceSynchronize();

        std::vector<float> h_scores(num_probed);
        cudaMemcpy(h_scores.data(), d_scores, num_probed * sizeof(float), cudaMemcpyDeviceToHost);

        // CPU: top-P from PQ
        std::priority_queue<std::pair<float, uint32_t>> rough_pq;
        for (int j = 0; j < num_probed; j++) {
            float d = h_scores[j];
            if (rough_pq.size() < P) rough_pq.push({d, (uint32_t)probed_ids[j]});
            else if (d < rough_pq.top().first) { rough_pq.pop(); rough_pq.push({d, (uint32_t)probed_ids[j]}); }
        }

        std::vector<uint32_t> cand_ids;
        while (!rough_pq.empty()) { cand_ids.push_back(rough_pq.top().second); rough_pq.pop(); }
        int num_cand = (int)cand_ids.size();

        // GPU: exact refine
        cudaMemcpy(d_cand_ids, cand_ids.data(), num_cand * sizeof(int), cudaMemcpyHostToDevice);
        exact_distance_kernel<<<(num_cand + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE>>>(
            d_query, d_base, d_cand_ids, d_scores, num_cand, vecdim);
        cudaDeviceSynchronize();

        std::vector<float> h_exact(num_cand);
        cudaMemcpy(h_exact.data(), d_scores, num_cand * sizeof(float), cudaMemcpyDeviceToHost);

        // Top-k from exact
        std::priority_queue<std::pair<float, uint32_t>> final_pq;
        for (int j = 0; j < num_cand; j++) {
            float dis = 1.0f - h_exact[j];
            if (final_pq.size() < k) final_pq.push({dis, cand_ids[j]});
            else if (dis < final_pq.top().first) { final_pq.pop(); final_pq.push({dis, cand_ids[j]}); }
        }

        cudaFree(d_lut);
        auto t1 = std::chrono::high_resolution_clock::now();
        int64_t diff = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        std::set<uint32_t> gtset;
        for (int j = 0; j < k; ++j) gtset.insert((uint32_t)test_gt[j + i * test_gt_d]);
        size_t acc = 0;
        while (final_pq.size()) { if (gtset.find(final_pq.top().second) != gtset.end()) ++acc; final_pq.pop(); }

        avg_recall += (float)acc / k;
        avg_latency += diff;
    }

    std::cout << "[GPU IVF+PQ] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[GPU IVF+PQ] average latency (us): " << avg_latency / test_number << "\n";

    cudaFree(d_centroids); cudaFree(d_base); cudaFree(d_pq_codes);
    cudaFree(d_query); cudaFree(d_ct_scores); cudaFree(d_scores);
    cudaFree(d_vec_ids); cudaFree(d_cand_ids);
    delete[] test_query; delete[] test_gt; delete[] base;
    delete[] codebooks; delete[] pq_codes;
    delete[] inv.offsets; delete[] inv.ids;
    return 0;
}
