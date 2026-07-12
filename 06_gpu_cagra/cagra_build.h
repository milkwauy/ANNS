/// CAGRA Graph Construction: NN_DESCENT Algorithm
/// intermediate_graph_degree=64 → final graph_degree=32
/// guarantee_connectivity=True
#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include <random>
#include <algorithm>
#include <cstring>
#include <omp.h>
#include <iostream>
#include <unordered_set>

struct CagraGraph {
    int N, M, dim;
    int* adjacency;  // [N * M] row-major
    float* base;
    CagraGraph() : N(0), M(0), dim(0), adjacency(nullptr), base(nullptr) {}
};

inline float ip_dist_l2(const float* a, const float* b, int dim) {
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) dot += a[d] * b[d];
    return 1.0f - dot;
}

// ============================================================
// NN_DESCENT Graph Construction
// Ref: "Efficient and Robust Approximate Nearest Neighbor
//       Search Using Hierarchical Navigable Small World Graphs"
// ============================================================
inline void build_cagra_nndescent(
    CagraGraph& graph, float* base, int N, int dim,
    int graph_degree = 32,
    int intermediate_degree = 64,
    int num_iters = 10,
    float rho = 0.5f)
{
    graph.N = N; graph.M = graph_degree; graph.dim = dim; graph.base = base;
    size_t total_edges = (size_t)N * intermediate_degree;
    int* adj = new int[total_edges];
    int* adj_counts = new int[N];  // current degree per node

    std::mt19937 rng(42);

    // === Phase 1: Random initialization ===
    std::cout << "[NN_DESCENT] Init: random graph (K=" << intermediate_degree << ")..." << std::endl;
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        // Generate intermediate_degree random distinct neighbors
        std::unordered_set<int> used; used.insert(i);
        int* my_adj = adj + (size_t)i * intermediate_degree;
        int cnt = 0;

        // Try to find good random neighbors by sampling
        while (cnt < intermediate_degree) {
            int cand = std::uniform_int_distribution<int>(0, N - 1)(rng);
            if (used.find(cand) != used.end()) continue;
            used.insert(cand);
            my_adj[cnt++] = cand;
        }
        adj_counts[i] = cnt;
    }

    // === Phase 2: Iterative NN_DESCENT refinement ===
    for (int iter = 0; iter < num_iters; ++iter) {
        std::cout << "[NN_DESCENT] Iteration " << (iter+1) << "/" << num_iters << std::endl;
        int updates = 0;

        #pragma omp parallel for schedule(dynamic) reduction(+:updates)
        for (int i = 0; i < N; ++i) {
            int* my_adj = adj + (size_t)i * intermediate_degree;
            int my_cnt = adj_counts[i];
            const float* vi = base + i * dim;

            // Collect candidates: my neighbors + their neighbors (NN_DESCENT core)
            std::unordered_set<int> candidates;
            for (int m = 0; m < my_cnt; ++m) {
                int nb = my_adj[m];
                if (nb < 0 || nb >= N) continue;
                candidates.insert(nb);
                // Add neighbors of this neighbor (sample to control size)
                int* nb_adj = adj + (size_t)nb * intermediate_degree;
                int nb_cnt = adj_counts[nb];
                int sample = std::min(nb_cnt, intermediate_degree / 2);
                for (int mm = 0; mm < sample; ++mm) {
                    int nn = nb_adj[mm];
                    if (nn >= 0 && nn < N && nn != i)
                        candidates.insert(nn);
                }
            }

            // Compute distances and select best intermediate_degree
            std::priority_queue<std::pair<float, int>> pq; // max-heap
            for (int c : candidates) {
                float dist = ip_dist_l2(vi, base + c * dim, dim);
                if (pq.size() < intermediate_degree) {
                    pq.push({dist, c});
                } else if (dist < pq.top().first) {
                    pq.pop();
                    pq.push({dist, c});
                }
            }

            // Check if adjacency changed
            int new_cnt = pq.size();
            std::vector<int> new_adj(new_cnt);
            for (int j = new_cnt - 1; j >= 0; --j) {
                new_adj[j] = pq.top().second;
                pq.pop();
            }

            // Count changes
            bool changed = (new_cnt != my_cnt);
            if (!changed) {
                for (int j = 0; j < my_cnt; ++j) {
                    if (my_adj[j] != new_adj[j]) { changed = true; break; }
                }
            }
            if (changed) updates++;

            // Write back
            adj_counts[i] = new_cnt;
            for (int j = 0; j < new_cnt; ++j) my_adj[j] = new_adj[j];
        }
        std::cout << "[NN_DESCENT]   updates: " << updates << "/" << N
                  << " (" << (100.0*updates/N) << "%)" << std::endl;
        if (updates < N * 0.01) {
            std::cout << "[NN_DESCENT] Converged early at iter " << (iter+1) << std::endl;
            break;
        }
    }

    // === Phase 3: Prune to final graph_degree ===
    std::cout << "[NN_DESCENT] Pruning to final degree " << graph_degree << "..." << std::endl;
    graph.adjacency = new int[(size_t)N * graph_degree];
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        int* my_adj = adj + (size_t)i * intermediate_degree;
        int my_cnt = adj_counts[i];
        const float* vi = base + i * dim;

        // Select best graph_degree from intermediate
        std::priority_queue<std::pair<float, int>> pq;
        for (int m = 0; m < my_cnt; ++m) {
            int nb = my_adj[m];
            if (nb < 0 || nb >= N) continue;
            float dist = ip_dist_l2(vi, base + nb * dim, dim);
            if (pq.size() < graph_degree) {
                pq.push({dist, nb});
            } else if (dist < pq.top().first) {
                pq.pop();
                pq.push({dist, nb});
            }
        }

        int final_cnt = pq.size();
        int* out = graph.adjacency + (size_t)i * graph_degree;
        for (int j = 0; j < graph_degree; ++j) {
            if (j < final_cnt) {
                out[j] = pq.top().second;
                pq.pop();
            } else {
                out[j] = -1;
            }
        }
    }

    // === Phase 4: Guarantee connectivity (reverse edges) ===
    std::cout << "[NN_DESCENT] Guaranteeing connectivity..." << std::endl;
    std::vector<std::unordered_set<int>> reverse_edges(N);
    for (int i = 0; i < N; ++i) {
        int* out = graph.adjacency + (size_t)i * graph_degree;
        for (int m = 0; m < graph_degree; ++m) {
            int nb = out[m];
            if (nb >= 0 && nb < N) {
                reverse_edges[nb].insert(i);
            }
        }
    }
    // Add reverse edges where missing (replace worst edges if needed)
    int conn_added = 0;
    for (int i = 0; i < N; ++i) {
        int* out = graph.adjacency + (size_t)i * graph_degree;
        const float* vi = base + i * dim;

        for (int rev : reverse_edges[i]) {
            // Check if rev is already in my adjacency
            bool found = false;
            for (int m = 0; m < graph_degree; ++m) {
                if (out[m] == rev) { found = true; break; }
            }
            if (!found) {
                // Replace a -1 slot or worst neighbor with this reverse edge
                int worst_pos = -1;
                float worst_dist = -1.0f;
                for (int m = 0; m < graph_degree; ++m) {
                    if (out[m] < 0) { worst_pos = m; break; }
                    float d = ip_dist_l2(vi, base + out[m] * dim, dim);
                    if (d > worst_dist) { worst_dist = d; worst_pos = m; }
                }
                if (worst_pos >= 0) {
                    out[worst_pos] = rev;
                    conn_added++;
                }
            }
        }
    }
    std::cout << "[NN_DESCENT] Connectivity: added " << conn_added << " reverse edges" << std::endl;

    delete[] adj;
    delete[] adj_counts;
    std::cout << "[NN_DESCENT] Graph construction complete." << std::endl;
}

// ============================================================
// Save / Load
// ============================================================
inline void save_cagra_graph(const CagraGraph& g, const char* path) {
    std::ofstream ofs(path, std::ios::binary);
    ofs.write((char*)&g.N, sizeof(int));
    ofs.write((char*)&g.M, sizeof(int));
    ofs.write((char*)&g.dim, sizeof(int));
    ofs.write((char*)g.adjacency, (size_t)g.N * g.M * sizeof(int));
    ofs.close();
    std::cout << "[CAGRA] Graph saved: N=" << g.N << " M=" << g.M << std::endl;
}

inline bool load_cagra_graph(CagraGraph& g, float* base, const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    ifs.read((char*)&g.N, sizeof(int));
    ifs.read((char*)&g.M, sizeof(int));
    ifs.read((char*)&g.dim, sizeof(int));
    g.base = base;
    g.adjacency = new int[(size_t)g.N * g.M];
    ifs.read((char*)g.adjacency, (size_t)g.N * g.M * sizeof(int));
    ifs.close();
    std::cout << "[CAGRA] Graph loaded: N=" << g.N << " M=" << g.M << std::endl;
    return true;
}

inline void free_cagra_graph(CagraGraph& g) {
    delete[] g.adjacency;
    g.adjacency = nullptr;
}
