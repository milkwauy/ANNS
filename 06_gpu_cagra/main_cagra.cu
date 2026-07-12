/// CAGRA GPU Search: NN_DESCENT graph + GPU beam search
/// graph_degree=32, itopk_size=128, nprobe=10
/// Compile: nvcc -O3 -I. -o main_cagra.exe main_cagra.cu

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <queue>
#include <set>
#include <chrono>
#include <cstring>
#include <algorithm>
#include <unordered_set>
#include "cagra_build.h"

#define BLOCK_SIZE 256

// ============================================================
// GPU Kernel: Compute IP distances
// ============================================================
__global__ void ip_kernel(
    const float* __restrict__ query,
    const float* __restrict__ base,
    const int* __restrict__ ids,
    float* __restrict__ scores,
    int n_ids, int dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_ids) return;
    int vid = ids[i];
    const float* b = base + vid * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) dot += query[d] * b[d];
    scores[i] = dot;
}

// ============================================================
// GPU Kernel: Gather neighbors of frontier nodes
// ============================================================
__global__ void gather_kernel(
    const int* __restrict__ adj,
    const int* __restrict__ frontier,
    int* __restrict__ neighbors,
    int fsize, int M)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fsize * M) return;
    int nid = frontier[i / M];
    neighbors[i] = adj[(size_t)nid * M + (i % M)];
}

// ============================================================
template<typename T>
T* LoadData(std::string path, size_t& n, size_t& d) {
    std::ifstream fin(path, std::ios::binary);
    fin.read((char*)&n, 4); fin.read((char*)&d, 4);
    T* data = new T[n * d];
    for (int i = 0; i < n; ++i) fin.read(((char*)data + i * d * sizeof(T)), d * sizeof(T));
    return data;
}

struct InvLists { int nlist; size_t total_vecs; int* offsets; int* ids; };
void load_invlists(InvLists& inv) {
    std::ifstream ifs("../files/invlists.bin", std::ios::binary);
    ifs.read((char*)&inv.nlist, sizeof(int)); ifs.read((char*)&inv.total_vecs, sizeof(size_t));
    inv.offsets = new int[inv.nlist+1]; ifs.read((char*)inv.offsets, (inv.nlist+1)*sizeof(int));
    inv.ids = new int[inv.offsets[inv.nlist]]; ifs.read((char*)inv.ids, inv.offsets[inv.nlist]*sizeof(int));
}
void load_centroids(std::vector<std::vector<float>>& ct) {
    std::ifstream ifs("../files/centroids.bin", std::ios::binary);
    int nl, dim; ifs.read((char*)&nl, sizeof(int)); ifs.read((char*)&dim, sizeof(int));
    ct.resize(nl, std::vector<float>(dim));
    for (int i=0; i<nl; ++i) ifs.read((char*)ct[i].data(), dim*sizeof(float));
}

// ============================================================
// CAGRA Beam Search
// ============================================================
struct SearchResult { float recall; float latency_us; };

std::vector<SearchResult> cagra_beam_search(
    const float* h_base, const float* h_queries,
    const CagraGraph& graph,
    const std::vector<std::vector<float>>& centroids,
    const InvLists& inv,
    const int* h_gt, size_t test_gt_d,
    size_t num_queries, size_t k,
    int nprobe, int itopk_size, int max_iters)
{
    std::vector<SearchResult> results;
    int N = graph.N, M = graph.M, dim = graph.dim, nlist = inv.nlist;

    // Upload graph + base to GPU
    int* d_adj; float* d_base;
    cudaMalloc(&d_adj, (size_t)N * M * sizeof(int));
    cudaMalloc(&d_base, (size_t)N * dim * sizeof(float));
    cudaMemcpy(d_adj, graph.adjacency, (size_t)N * M * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_base, h_base, (size_t)N * dim * sizeof(float), cudaMemcpyHostToDevice);

    float *d_query, *d_scores;
    int *d_frontier, *d_neighbors, *d_ids;
    cudaMalloc(&d_query, dim * sizeof(float));
    cudaMalloc(&d_scores, (size_t)N * sizeof(float));
    cudaMalloc(&d_frontier, itopk_size * sizeof(int));
    cudaMalloc(&d_neighbors, (size_t)itopk_size * M * sizeof(int));
    cudaMalloc(&d_ids, (size_t)N * sizeof(int));

    for (int qi = 0; qi < (int)num_queries; ++qi) {
        auto t0 = std::chrono::high_resolution_clock::now();
        const float* query = h_queries + qi * dim;

        // === Seed: CPU centroid matching → pick seeds from closest clusters ===
        std::vector<std::pair<float, int>> ct_pairs;
        for (int c = 0; c < nlist; ++c) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += query[d] * centroids[c][d];
            ct_pairs.push_back({dot, c});
        }
        std::nth_element(ct_pairs.begin(), ct_pairs.begin()+nprobe, ct_pairs.end(), std::greater<>());
        ct_pairs.resize(nprobe);

        std::unordered_set<int> visited;
        std::vector<int> frontier;
        for (int p = 0; p < nprobe && frontier.size() < itopk_size; ++p) {
            int cid = ct_pairs[p].second;
            for (int pos = inv.offsets[cid]; pos < inv.offsets[cid+1] && frontier.size() < itopk_size; ++pos) {
                int vid = inv.ids[pos];
                if (visited.find(vid) == visited.end()) {
                    frontier.push_back(vid);
                    visited.insert(vid);
                }
            }
        }
        int fsize = (int)frontier.size();

        // === GPU Beam Search ===
        for (int iter = 0; iter < max_iters && fsize > 0; ++iter) {
            // Upload frontier
            cudaMemcpy(d_frontier, frontier.data(), fsize * sizeof(int), cudaMemcpyHostToDevice);

            // GPU: Gather all neighbors
            int n_neighbors = fsize * M;
            dim3 b1(BLOCK_SIZE), g1((n_neighbors + BLOCK_SIZE - 1) / BLOCK_SIZE);
            gather_kernel<<<g1, b1>>>(d_adj, d_frontier, d_neighbors, fsize, M);
            cudaDeviceSynchronize();

            // Download neighbors, deduplicate
            std::vector<int> h_nb(n_neighbors);
            cudaMemcpy(h_nb.data(), d_neighbors, n_neighbors * sizeof(int), cudaMemcpyDeviceToHost);

            std::vector<int> new_cands;
            for (int nb : h_nb) {
                if (nb >= 0 && nb < N && visited.find(nb) == visited.end()) {
                    new_cands.push_back(nb);
                    visited.insert(nb);
                }
            }
            if (new_cands.empty()) break;
            int nc = (int)new_cands.size();

            // Upload candidate IDs
            cudaMemcpy(d_ids, new_cands.data(), nc * sizeof(int), cudaMemcpyHostToDevice);

            // Upload query
            cudaMemcpy(d_query, query, dim * sizeof(float), cudaMemcpyHostToDevice);

            // GPU: Compute IP distances
            dim3 b2(BLOCK_SIZE), g2((nc + BLOCK_SIZE - 1) / BLOCK_SIZE);
            ip_kernel<<<g2, b2>>>(d_query, d_base, d_ids, d_scores, nc, dim);
            cudaDeviceSynchronize();

            // Download scores
            std::vector<float> h_sc(nc);
            cudaMemcpy(h_sc.data(), d_scores, nc * sizeof(float), cudaMemcpyDeviceToHost);

            // CPU: Select top-itopk_size
            std::vector<std::pair<float, int>> scored(nc);
            for (int j = 0; j < nc; ++j) scored[j] = {h_sc[j], new_cands[j]};
            int topk = std::min(itopk_size, nc);
            std::nth_element(scored.begin(), scored.begin()+topk, scored.end(), std::greater<>());

            frontier.clear();
            for (int j = 0; j < topk; ++j) frontier.push_back(scored[j].second);
            fsize = (int)frontier.size();
        }

        auto t1 = std::chrono::high_resolution_clock::now();
        float diff = (float)std::chrono::duration_cast<std::chrono::microseconds>(t1-t0).count();

        // === Recall from visited set ===
        std::set<uint32_t> gtset;
        for (int j=0; j<k; ++j) gtset.insert((uint32_t)h_gt[j+qi*test_gt_d]);

        // Build final top-k from visited (exact CPU)
        std::priority_queue<std::pair<float, uint32_t>> final_pq;
        for (int vid : visited) {
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d) dot += query[d] * h_base[vid*dim + d];
            float dis = 1.0f - dot;
            if (final_pq.size() < k) final_pq.push({dis, (uint32_t)vid});
            else if (dis < final_pq.top().first) { final_pq.pop(); final_pq.push({dis, (uint32_t)vid}); }
        }
        size_t acc = 0;
        while (final_pq.size()) { if (gtset.find(final_pq.top().second) != gtset.end()) ++acc; final_pq.pop(); }

        results.push_back({(float)acc/k, diff});
    }

    cudaFree(d_adj); cudaFree(d_base); cudaFree(d_query);
    cudaFree(d_scores); cudaFree(d_frontier); cudaFree(d_neighbors); cudaFree(d_ids);
    return results;
}

// ============================================================
int main() {
    size_t tn=0,bn=0,gtd=0,vd=0;
    auto tq=LoadData<float>("../anndata/DEEP100K.query.fbin",tn,vd);
    auto gt=LoadData<int>("../anndata/DEEP100K.gt.query.100k.top100.bin",tn,gtd);
    auto base=LoadData<float>("../anndata/DEEP100K.base.100k.fbin",bn,vd);
    tn=2000; const size_t k=10;

    // CAGRA parameters
    const int graph_degree = 32;
    const int intermediate_degree = 64;

    // Build or load NN_DESCENT graph
    CagraGraph graph;
    if (!load_cagra_graph(graph, base, "../files/cagra_nnd.bin")) {
        build_cagra_nndescent(graph, base, (int)bn, (int)vd,
                              graph_degree, intermediate_degree, 10);
        save_cagra_graph(graph, "../files/cagra_nnd.bin");
    }

    std::vector<std::vector<float>> ct; load_centroids(ct);
    InvLists inv; load_invlists(inv);

    std::cout << "\n=== CAGRA NN_DESCENT Parameter Sweep ===" << std::endl;
    std::cout << "nprobe\titopk\titers\trecall\tlatency(us)" << std::endl;

    for (int np : {10, 20}) {
        for (int itopk : {64, 128, 256}) {
            for (int iters : {2, 3, 4}) {
                auto r = cagra_beam_search(base, tq, graph, ct, inv, gt, gtd, tn, k, np, itopk, iters);
                float rec=0, lat=0;
                for(auto& x:r) { rec+=x.recall; lat+=x.latency_us; }
                rec/=tn; lat/=tn;
                std::cout << np << "\t" << itopk << "\t" << iters << "\t" << rec << "\t" << lat << std::endl;
            }
        }
    }

    free_cagra_graph(graph);
    delete[] tq; delete[] gt; delete[] base;
    delete[] inv.offsets; delete[] inv.ids;
    return 0;
}
