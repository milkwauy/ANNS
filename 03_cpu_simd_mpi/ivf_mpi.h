#pragma once
#include <mpi.h>
#include <vector>
#include <random>
#include <chrono>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include "simd8float32.h"
#include "ivf.h"
#include "kmeans.h"
#include <omp.h>
using namespace std;

// ==================== 辅助函数：float* 格式的 k-means++ 初始化 ====================
// 只在 rank 0 上调用，结果通过 MPI_Bcast 分发
inline void kmeanspp_init_raw(const float* data, int n, int d, int k, float* centroids) {
    unsigned seed = chrono::system_clock::now().time_since_epoch().count();
    mt19937 rng(seed);
    uniform_int_distribution<int> dist(0, n - 1);

    // 1. 随机选第一个中心
    int first_idx = dist(rng);
    memcpy(centroids, data + first_idx * d, d * sizeof(float));

    vector<float> min_dist_sq(n, 0.0f);

    for (int c = 1; c < k; ++c) {
        // 更新每个点到最近中心的最小距离平方
        #pragma omp parallel for
        for (int i = 0; i < n; ++i) {
            float d2 = simd_distance(data + i * d, centroids + (c - 1) * d, d);
            if (c == 1)
                min_dist_sq[i] = d2;
            else if (d2 < min_dist_sq[i])
                min_dist_sq[i] = d2;
        }

        double sum = 0.0;
        for (float v : min_dist_sq) sum += v;
        if (sum == 0.0) break;

        uniform_real_distribution<double> rdist(0.0, sum);
        double target = rdist(rng);
        double accum = 0.0;
        int idx = 0;
        for (idx = 0; idx < n; ++idx) {
            accum += min_dist_sq[idx];
            if (accum >= target) break;
        }
        if (idx >= n) idx = n - 1;
        memcpy(centroids + c * d, data + idx * d, d * sizeof(float));
    }
}

// ==================== MPI 并行 K-means（float* 版本） ====================
// data: n x d 的 float 数组（行主序），每个 rank 持有完整数据
// centroids_out: k x d 的 float 数组（行主序），输出质心
inline void kmeans_mpi_raw(const float* data, int n, int d, int k, int max_iters,
                            float* centroids_out, MPI_Comm comm = MPI_COMM_WORLD) {
    int rank, world_size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &world_size);

    // ---------- 1. k-means++ 初始化（rank 0 负责，广播给所有 rank）----------
    vector<float> centroids(k * d);
    if (rank == 0) {
        kmeanspp_init_raw(data, n, d, k, centroids.data());
    }
    MPI_Bcast(centroids.data(), k * d, MPI_FLOAT, 0, comm);

    // ---------- 2. 数据分区 ----------
    // 将 n 个数据点均匀分配到 world_size 个 rank
    int64_t local_start = (int64_t)n * rank / world_size;
    int64_t local_end   = (int64_t)n * (rank + 1) / world_size;
    int local_n = (int)(local_end - local_start);

    // ---------- 3. 迭代 ----------
    vector<float> local_sums(k * d, 0.0f);   // rank 局部累加器
    vector<int>   local_counts(k, 0);
    vector<float> global_sums(k * d);         // Allreduce 后的全局和
    vector<int>   global_counts(k);           // Allreduce 后的全局计数

    for (int iter = 0; iter < max_iters; ++iter) {
        // 清零累加器
        fill(local_sums.begin(), local_sums.end(), 0.0f);
        fill(local_counts.begin(), local_counts.end(), 0);

        // 3a. 每个 rank 对其局部数据点：找最近质心 + 累加
        // 使用 per-thread 局部累加器，避免临界区竞争
        #pragma omp parallel
        {
            // 每个线程独立的局部累加器
            vector<float> thr_sums(k * d, 0.0f);
            vector<int>   thr_counts(k, 0);

            #pragma omp for schedule(static)
            for (int i = 0; i < local_n; ++i) {
                const float* point = data + (local_start + i) * d;

                int best_c = 0;
                float best_dist = simd_distance(point, centroids.data(), d);
                for (int c = 1; c < k; ++c) {
                    float dist = simd_distance(point, centroids.data() + c * d, d);
                    if (dist < best_dist) {
                        best_dist = dist;
                        best_c = c;
                    }
                }

                // 累加到线程局部统计量（无锁）
                float* sum_ptr = thr_sums.data() + best_c * d;
                for (int j = 0; j < d; ++j) {
                    sum_ptr[j] += point[j];
                }
                thr_counts[best_c]++;
            }

            // 将线程局部结果归约到 rank 局部统计量（加锁仅一次）
            #pragma omp critical
            {
                for (int c = 0; c < k; ++c) {
                    float* local_ptr = local_sums.data() + c * d;
                    const float* thr_ptr = thr_sums.data() + c * d;
                    for (int j = 0; j < d; ++j) {
                        local_ptr[j] += thr_ptr[j];
                    }
                    local_counts[c] += thr_counts[c];
                }
            }
        }

        // 3b. Allreduce：汇总所有 rank 的局部统计量
        MPI_Allreduce(local_sums.data(), global_sums.data(), k * d, MPI_FLOAT, MPI_SUM, comm);
        MPI_Allreduce(local_counts.data(), global_counts.data(), k, MPI_INT, MPI_SUM, comm);

        // 3c. 更新质心（每个 rank 独立计算，结果相同）
        for (int c = 0; c < k; ++c) {
            if (global_counts[c] > 0) {
                float inv = 1.0f / global_counts[c];
                for (int j = 0; j < d; ++j) {
                    centroids[c * d + j] = global_sums[c * d + j] * inv;
                }
            } else {
                // 空簇处理：rank 0 选一个随机数据点，广播给所有 rank
                int rand_idx = 0;
                if (rank == 0) {
                    rand_idx = rand() % n;
                }
                MPI_Bcast(&rand_idx, 1, MPI_INT, 0, comm);
                for (int j = 0; j < d; ++j) {
                    centroids[c * d + j] = data[rand_idx * d + j];
                }
            }
        }
    }

    // ---------- 4. 输出 ----------
    memcpy(centroids_out, centroids.data(), k * d * sizeof(float));
}

// ==================== MPI 并行获取质心（包装函数，返回 vector<vector<float>>） ====================
inline vector<vector<float>> get_centroids_mpi(float* base, size_t base_number, size_t vecdim,
                                                 int k = 100, int max_iters = 30,
                                                 MPI_Comm comm = MPI_COMM_WORLD) {
    int rank;
    MPI_Comm_rank(comm, &rank);

    vector<float> flat_centroids(k * vecdim);
    kmeans_mpi_raw(base, (int)base_number, (int)vecdim, k, max_iters, flat_centroids.data(), comm);

    // 转换为 vector<vector<float>> 格式（与串行版本兼容）
    vector<vector<float>> centroids(k, vector<float>(vecdim));
    for (int c = 0; c < k; ++c) {
        for (size_t d = 0; d < vecdim; ++d) {
            centroids[c][d] = flat_centroids[c * vecdim + d];
        }
    }
    return centroids;
}

// ==================== MPI 并行构建倒排索引 ====================
// 每个 rank 处理一部分向量，最终所有 rank 持有完全相同的 InvLists
inline void build_invlists_mpi(InvLists& inv,
                                const vector<vector<float>>& centroids,
                                const float* base,
                                size_t base_number,
                                size_t vecdim,
                                MPI_Comm comm = MPI_COMM_WORLD) {
    int rank, world_size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &world_size);

    int nlist = (int)centroids.size();
    inv.nlist = nlist;
    inv.total_vecs = base_number;

    // ---------- 1. 将质心转为连续 float 数组，加速距离计算 ----------
    vector<float> flat_centroids(nlist * vecdim);
    for (int c = 0; c < nlist; ++c) {
        for (size_t d = 0; d < vecdim; ++d) {
            flat_centroids[c * vecdim + d] = centroids[c][d];
        }
    }

    // ---------- 2. 数据分区 ----------
    size_t local_start = base_number * rank / world_size;
    size_t local_end   = base_number * (rank + 1) / world_size;
    size_t local_n = local_end - local_start;

    // ---------- 3. 局部计算：每个 rank 为自己的数据点找最近质心 ----------
    // 使用 per-thread 局部累加器避免竞争
    vector<int> local_labels(local_n);
    vector<int> local_cluster_counts(nlist, 0);

    #pragma omp parallel
    {
        vector<int> thr_cluster_counts(nlist, 0);

        #pragma omp for schedule(static)
        for (size_t i = 0; i < local_n; ++i) {
            size_t global_id = local_start + i;
            const float* vec = base + global_id * vecdim;

            int best_c = 0;
            float best_dist = simd_distance(vec, flat_centroids.data(), (int)vecdim);
            for (int c = 1; c < nlist; ++c) {
                float dist = simd_distance(vec, flat_centroids.data() + c * vecdim, (int)vecdim);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = c;
                }
            }
            local_labels[i] = best_c;
            thr_cluster_counts[best_c]++;
        }

        // 归约线程局部计数
        #pragma omp critical
        {
            for (int c = 0; c < nlist; ++c) {
                local_cluster_counts[c] += thr_cluster_counts[c];
            }
        }
    }

    // ---------- 4. Allreduce 簇计数 ----------
    vector<int> global_cluster_counts(nlist);
    MPI_Allreduce(local_cluster_counts.data(), global_cluster_counts.data(), nlist,
                  MPI_INT, MPI_SUM, comm);

    // ---------- 5. 构建偏移数组（每个 rank 独立计算，结果相同）----------
    inv.offsets = new int[nlist + 1];
    inv.offsets[0] = 0;
    for (int c = 0; c < nlist; ++c) {
        inv.offsets[c + 1] = inv.offsets[c] + global_cluster_counts[c];
    }

    // ---------- 6. Allgatherv 收集所有 label ----------
    int my_local_n = (int)local_n;
    vector<int> all_local_n(world_size);
    MPI_Allgather(&my_local_n, 1, MPI_INT, all_local_n.data(), 1, MPI_INT, comm);

    vector<int> displs(world_size);
    int total = 0;
    for (int i = 0; i < world_size; ++i) {
        displs[i] = total;
        total += all_local_n[i];
    }

    vector<int> all_labels(base_number);
    MPI_Allgatherv(local_labels.data(), my_local_n, MPI_INT,
                   all_labels.data(), all_local_n.data(), displs.data(), MPI_INT, comm);

    // ---------- 7. 填充 ids 数组（每个 rank 独立构建，结果相同）----------
    int total_ids = inv.offsets[nlist];
    inv.ids = new int[total_ids];
    vector<int> current_pos(nlist, 0);
    for (size_t id = 0; id < base_number; ++id) {
        int c = all_labels[id];
        int pos = inv.offsets[c] + current_pos[c];
        inv.ids[pos] = (int)id;
        current_pos[c]++;
    }
}
