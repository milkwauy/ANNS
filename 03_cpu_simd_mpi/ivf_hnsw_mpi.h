#pragma once
/// =====================================================================
/// ivf_hnsw_mpi.h — MPI-distributed IVF+HNSW 搜索优化
/// =====================================================================
/// 策略：
///   1. 将所有 IVF 簇按块划分到各个 MPI 进程（rank），每个 rank 只持有
///      自己负责的那部分簇的 HNSW 索引。
///   2. 查询向量广播到所有 rank；每个 rank 独立计算 query-to-centroid
///      距离（质心数据量很小，全部复制），然后在 nprobe 个最近簇中只
///      搜索本地拥有的那部分。
///   3. 各 rank 的 local top-k 通过 MPI_Allgatherv 汇聚，每个 rank
///      再独立合并出全局 top-k。
///   4. 批量查询模式：将查询按块分配给各 rank，rank 内部可继续用 OpenMP
///      并行，实现 MPI+OpenMP 混合并行。
///   5. 构建阶段也可并行：每个 rank 只为自己负责的簇构建 HNSW 索引。
///
/// 注意：
///   - hnswlib/ 目录不可修改
///   - ivf_hnsw.h 中的原始串行/OpenMP 实现保持不变，本文件提供 MPI 版本
/// =====================================================================

#include <mpi.h>
#include <vector>
#include <queue>
#include <set>
#include <string>
#include <fstream>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <sys/time.h>
#include <omp.h>

#include "ivf.h"
#include "ivf_hnsw.h"
#include "simd8float32.h"
#include "hnswlib/hnswlib/hnswlib.h"

using namespace std;
using namespace hnswlib;

// =====================================================================
// MPI 辅助：自定义 MPI 数据类型 —— (float, int) 对
// =====================================================================
inline MPI_Datatype create_mpi_pair_type() {
    static MPI_Datatype MPI_PAIR = MPI_DATATYPE_NULL;
    if (MPI_PAIR != MPI_DATATYPE_NULL) return MPI_PAIR;

    int blocklen[2] = {1, 1};
    MPI_Aint disp[2];
    MPI_Datatype types[2] = {MPI_FLOAT, MPI_INT};

    struct { float d; int id; } dummy;
    disp[0] = reinterpret_cast<char*>(&dummy.d) - reinterpret_cast<char*>(&dummy);
    disp[1] = reinterpret_cast<char*>(&dummy.id) - reinterpret_cast<char*>(&dummy);

    MPI_Type_create_struct(2, blocklen, disp, types, &MPI_PAIR);
    MPI_Type_commit(&MPI_PAIR);
    return MPI_PAIR;
}

// =====================================================================
// MPI 辅助：合并两个 top-k 列表（用于 Allgather 后的本地归并）
// 输入 a 和 b 各有 na/nb 个 (dist, id) 对，输出 top-k（最小距离）
// =====================================================================
inline void merge_topk_pairs(
    const pair<float, int>* a, int na,
    const pair<float, int>* b, int nb,
    pair<float, int>* out, int& nout, int k)
{
    // 简单做法：合并 → 部分排序 → 取前 k
    vector<pair<float, int>> merged;
    merged.reserve(na + nb);
    for (int i = 0; i < na; ++i) merged.push_back(a[i]);
    for (int i = 0; i < nb; ++i) merged.push_back(b[i]);

    if ((int)merged.size() <= k) {
        nout = (int)merged.size();
        for (int i = 0; i < nout; ++i) out[i] = merged[i];
        return;
    }

    nth_element(merged.begin(), merged.begin() + k, merged.end());
    nout = k;
    for (int i = 0; i < k; ++i) out[i] = merged[i];
}

// =====================================================================
// IVF_HNSW_MPI —— 分布式 IVF+HNSW 索引结构
// =====================================================================
struct IVF_HNSW_MPI {
    int nlist_global;         // 全部簇的数量
    int my_first;             // 本 rank 负责的第一个簇（含）
    int my_last;              // 本 rank 负责的最后一个簇（不含）
    int my_nlist;             // 本 rank 负责的簇数量

    int M;
    int ef_construction;
    int ef_search;
    size_t vecdim;

    // 只为本地簇维护 HNSW 索引（下标 0..my_nlist-1，对应全局簇 my_first..my_last-1）
    vector<InnerProductSpace*>   spaces;
    vector<HierarchicalNSW<float>*> indices;

    IVF_HNSW_MPI()
        : nlist_global(0), my_first(0), my_last(0), my_nlist(0),
          M(16), ef_construction(150), ef_search(50), vecdim(0) {}
};

// =====================================================================
// 辅助函数：计算每个 rank 负责的簇范围
// =====================================================================
inline void compute_cluster_range(int nlist, int rank, int nprocs,
                                  int& my_first, int& my_last) {
    int base = nlist / nprocs;
    int rem  = nlist % nprocs;
    if (rank < rem) {
        my_first = rank * (base + 1);
        my_last  = my_first + (base + 1);
    } else {
        my_first = rank * base + rem;
        my_last  = my_first + base;
    }
}

// =====================================================================
// 分布式构建 IVF+HNSW 索引
// 每个 rank 只构建自己负责的簇的 HNSW
// =====================================================================
inline void build_ivf_hnsw_mpi(
    IVF_HNSW_MPI& ivf_hnsw,
    const InvLists& inv,          // 每个 rank 都需要完整的倒排表（数据量小）
    const float* base,
    size_t base_number,
    size_t vecdim,
    MPI_Comm comm = MPI_COMM_WORLD,
    int M = 16,
    int ef_construction = 150,
    int ef_search = 50)
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    int nlist = inv.nlist;
    ivf_hnsw.nlist_global = nlist;
    ivf_hnsw.M = M;
    ivf_hnsw.ef_construction = ef_construction;
    ivf_hnsw.ef_search = ef_search;
    ivf_hnsw.vecdim = vecdim;

    compute_cluster_range(nlist, rank, nprocs,
                          ivf_hnsw.my_first, ivf_hnsw.my_last);
    ivf_hnsw.my_nlist = ivf_hnsw.my_last - ivf_hnsw.my_first;

    ivf_hnsw.spaces.resize(ivf_hnsw.my_nlist, nullptr);
    ivf_hnsw.indices.resize(ivf_hnsw.my_nlist, nullptr);

    // 为本地每个簇构建 HNSW 索引
    #pragma omp parallel for schedule(dynamic)
    for (int local_c = 0; local_c < ivf_hnsw.my_nlist; ++local_c) {
        int global_c = ivf_hnsw.my_first + local_c;
        int start = inv.offsets[global_c];
        int end   = inv.offsets[global_c + 1];
        int cluster_size = end - start;

        if (cluster_size == 0) continue;

        InnerProductSpace* space = new InnerProductSpace(vecdim);
        HierarchicalNSW<float>* hnsw = new HierarchicalNSW<float>(
            space, cluster_size, M, ef_construction);
        hnsw->setEf(ef_search);

        for (int pos = start; pos < end; ++pos) {
            int vid = inv.ids[pos];
            const float* vec = base + vid * vecdim;
            hnsw->addPoint(vec, vid);
        }

        ivf_hnsw.spaces[local_c] = space;
        ivf_hnsw.indices[local_c] = hnsw;
    }
}

// =====================================================================
// 分布式保存 IVF+HNSW 索引
// 每个 rank 只保存自己的那部分
// =====================================================================
inline void save_ivf_hnsw_mpi(
    const IVF_HNSW_MPI& ivf_hnsw,
    MPI_Comm comm = MPI_COMM_WORLD,
    const string& base_path = "../files/ivf_hnsw_mpi")
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    // 元数据文件（每 rank 一个）
    string meta_path = base_path + "_rank" + to_string(rank) + "_meta.bin";
    {
        ifstream test(meta_path, ios::binary);
        if (test.good()) { test.close(); return; }
        test.close();
    }

    ofstream meta(meta_path, ios::binary);
    if (!meta) return;

    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.nlist_global), sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.my_first),   sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.my_last),    sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.M),          sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.ef_construction), sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.ef_search),       sizeof(int));
    size_t vd = ivf_hnsw.vecdim;
    meta.write(reinterpret_cast<const char*>(&vd), sizeof(size_t));

    for (int local_c = 0; local_c < ivf_hnsw.my_nlist; ++local_c) {
        int has_index = (ivf_hnsw.indices[local_c] != nullptr) ? 1 : 0;
        meta.write(reinterpret_cast<const char*>(&has_index), sizeof(int));
    }
    meta.close();

    // 保存每个本地簇的 HNSW 索引
    for (int local_c = 0; local_c < ivf_hnsw.my_nlist; ++local_c) {
        if (ivf_hnsw.indices[local_c] != nullptr) {
            int global_c = ivf_hnsw.my_first + local_c;
            string path = base_path + "_rank" + to_string(rank)
                        + "_c" + to_string(global_c) + ".hnsw";
            ivf_hnsw.indices[local_c]->saveIndex(path);
        }
    }
}

// =====================================================================
// 分布式加载 IVF+HNSW 索引
// =====================================================================
inline void load_ivf_hnsw_mpi(
    IVF_HNSW_MPI& ivf_hnsw,
    MPI_Comm comm = MPI_COMM_WORLD,
    const string& base_path = "../files/ivf_hnsw_mpi")
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    string meta_path = base_path + "_rank" + to_string(rank) + "_meta.bin";
    ifstream meta(meta_path, ios::binary);
    if (!meta) return;

    meta.read(reinterpret_cast<char*>(&ivf_hnsw.nlist_global), sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.my_first),   sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.my_last),    sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.M),          sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.ef_construction), sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.ef_search),       sizeof(int));
    size_t vd;
    meta.read(reinterpret_cast<char*>(&vd), sizeof(size_t));
    ivf_hnsw.vecdim = vd;
    ivf_hnsw.my_nlist = ivf_hnsw.my_last - ivf_hnsw.my_first;

    ivf_hnsw.spaces.resize(ivf_hnsw.my_nlist, nullptr);
    ivf_hnsw.indices.resize(ivf_hnsw.my_nlist, nullptr);

    vector<int> has_index(ivf_hnsw.my_nlist);
    for (int i = 0; i < ivf_hnsw.my_nlist; ++i) {
        meta.read(reinterpret_cast<char*>(&has_index[i]), sizeof(int));
    }
    meta.close();

    for (int local_c = 0; local_c < ivf_hnsw.my_nlist; ++local_c) {
        if (has_index[local_c]) {
            int global_c = ivf_hnsw.my_first + local_c;
            string path = base_path + "_rank" + to_string(rank)
                        + "_c" + to_string(global_c) + ".hnsw";
            InnerProductSpace* space = new InnerProductSpace(ivf_hnsw.vecdim);
            HierarchicalNSW<float>* hnsw = new HierarchicalNSW<float>(
                space, path, false, 0, false);
            hnsw->setEf(ivf_hnsw.ef_search);
            ivf_hnsw.spaces[local_c] = space;
            ivf_hnsw.indices[local_c] = hnsw;
        }
    }
}

// =====================================================================
// 释放分布式 IVF+HNSW 索引
// =====================================================================
inline void free_ivf_hnsw_mpi(IVF_HNSW_MPI& ivf_hnsw) {
    for (int i = 0; i < ivf_hnsw.my_nlist; ++i) {
        if (ivf_hnsw.indices[i] != nullptr) {
            delete ivf_hnsw.indices[i];
            ivf_hnsw.indices[i] = nullptr;
        }
        if (ivf_hnsw.spaces[i] != nullptr) {
            delete ivf_hnsw.spaces[i];
            ivf_hnsw.spaces[i] = nullptr;
        }
    }
    ivf_hnsw.spaces.clear();
    ivf_hnsw.indices.clear();
    ivf_hnsw.my_nlist = 0;
    ivf_hnsw.nlist_global = 0;
}

// =====================================================================
// 核心：MPI 分布式单条查询搜索
//
// 流程：
//   1. 每个 rank 计算 query 到全部质心的距离（质心已复制到所有 rank）
//   2. 选出 nprobe 个最近质心
//   3. 在 nprobe 中筛选本地拥有的簇，搜索其 HNSW 索引
//   4. MPI_Allgatherv 汇总各 rank 的 top-k
//   5. 各 rank 独立合并出全局 top-k（所有 rank 得到相同结果）
//
// 返回：priority_queue<pair<float, uint32_t>> 最大堆（堆顶为最大距离）
// =====================================================================
inline priority_queue<pair<float, uint32_t>>
ivf_hnsw_search_mpi(
    const float* query,
    const vector<vector<float>>& centroids,   // 已复制到所有 rank
    const IVF_HNSW_MPI& ivf_hnsw,
    int k,
    int nprobe,
    int ef_search = -1,
    MPI_Comm comm = MPI_COMM_WORLD)
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    int nlist = static_cast<int>(centroids.size());
    int dim   = static_cast<int>(ivf_hnsw.vecdim);

    // ---- 1. 计算 query 到所有质心的 IP 距离（每个 rank 独立计算） ----
    vector<pair<float, int>> cent_dists;
    cent_dists.reserve(nlist);
    for (int c = 0; c < nlist; ++c) {
        float dist = ip_dist_f(query, centroids[c].data(), dim);
        cent_dists.emplace_back(dist, c);
    }

    // ---- 2. 选出距离最小的 nprobe 个质心 ----
    nprobe = min(nprobe, nlist);
    nth_element(cent_dists.begin(), cent_dists.begin() + nprobe, cent_dists.end());

    // ---- 3. 搜索本 rank 拥有的簇（只设置需要搜索的簇的 ef） ----
    const bool use_custom_ef = (ef_search > 0);
    priority_queue<pair<float, uint32_t>> local_result;  // 最大堆: top-k 最小距离

    for (int i = 0; i < nprobe; ++i) {
        int global_cid = cent_dists[i].second;

        // 检查该簇是否属于本 rank
        if (global_cid < ivf_hnsw.my_first || global_cid >= ivf_hnsw.my_last)
            continue;

        int local_cid = global_cid - ivf_hnsw.my_first;
        if (ivf_hnsw.indices[local_cid] == nullptr) continue;

        // 仅为要搜索的簇临时设置 ef（避免遍历所有簇）
        if (use_custom_ef) {
            ivf_hnsw.indices[local_cid]->setEf(ef_search);
        }

        auto knn_result = ivf_hnsw.indices[local_cid]->searchKnn(query, k);

        // 恢复 ef
        if (use_custom_ef) {
            ivf_hnsw.indices[local_cid]->setEf(ivf_hnsw.ef_search);
        }

        while (!knn_result.empty()) {
            auto item = knn_result.top();
            knn_result.pop();
            if ((int)local_result.size() < k) {
                local_result.push(item);
            } else if (item.first < local_result.top().first) {
                local_result.pop();
                local_result.push(item);
            }
        }
    }

    // ---- 4. 打包本地 top-k 结果 ----
    int local_count = (int)local_result.size();
    vector<pair<float, int>> local_pairs(local_count);
    for (int i = local_count - 1; i >= 0; --i) {
        local_pairs[i] = {local_result.top().first,
                          static_cast<int>(local_result.top().second)};
        local_result.pop();
    }

    // ---- 5. MPI_Allgatherv 汇总 ----
    vector<int> recv_counts(nprocs);
    MPI_Allgather(&local_count, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);

    vector<int> displs(nprocs, 0);
    int total_recv = 0;
    for (int i = 0; i < nprocs; ++i) {
        displs[i] = total_recv;
        total_recv += recv_counts[i];
    }

    MPI_Datatype MPI_PAIR = create_mpi_pair_type();
    vector<pair<float, int>> all_pairs(total_recv);
    MPI_Allgatherv(local_pairs.data(), local_count, MPI_PAIR,
                   all_pairs.data(), recv_counts.data(), displs.data(),
                   MPI_PAIR, comm);

    // ---- 6. 各 rank 独立合并出全局 top-k ----
    priority_queue<pair<float, uint32_t>> global_result;
    if (total_recv <= k) {
        for (const auto& p : all_pairs) {
            global_result.push({p.first, static_cast<uint32_t>(p.second)});
        }
    } else {
        nth_element(all_pairs.begin(), all_pairs.begin() + k, all_pairs.end());
        for (int i = 0; i < k; ++i) {
            global_result.push({all_pairs[i].first,
                                static_cast<uint32_t>(all_pairs[i].second)});
        }
    }

    return global_result;
}

// =====================================================================
// 批量查询 MPI 分布式搜索（吞吐量优化）
//
// 策略：将 num_queries 条查询按块分配给各 rank，每个 rank 独立处理
//       自己的查询子集。各 rank 只搜索本地簇（不做跨 rank 通信的搜索
//       阶段合并），结果通过 MPI_Gatherv 汇聚到 rank 0。
//
// 注意：因为每个 rank 只搜索自己拥有的簇子集，需要适当增大 nprobe
//       来补偿（建议 nprobe_batch = nprobe * nprocs）。
//
// 参数：
//   queries       : 全部查询向量（连续存储，长度 num_queries * vecdim）
//   num_queries   : 查询总数
//   ...           : 同单查询
//   results_out   : 输出，长度 num_queries（仅在 rank 0 有效）
// =====================================================================
inline void ivf_hnsw_search_batch_mpi(
    const float* queries,
    int num_queries,
    const vector<vector<float>>& centroids,
    const IVF_HNSW_MPI& ivf_hnsw,
    int k,
    int nprobe,
    int ef_search,
    vector<priority_queue<pair<float, uint32_t>>>& results_out,
    MPI_Comm comm = MPI_COMM_WORLD)
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    size_t vecdim = ivf_hnsw.vecdim;

    // ---- 计算本 rank 负责的查询范围 ----
    int base_q = num_queries / nprocs;
    int rem_q  = num_queries % nprocs;
    int my_q_start, my_q_end;
    if (rank < rem_q) {
        my_q_start = rank * (base_q + 1);
        my_q_end   = my_q_start + (base_q + 1);
    } else {
        my_q_start = rank * base_q + rem_q;
        my_q_end   = my_q_start + base_q;
    }
    int my_num_queries = my_q_end - my_q_start;

    // ---- 增大 nprobe 以补偿只有本地簇可搜索 ----
    // 在 nprobe 的 top-N 中，本 rank 大概拥有 nprobe/nprocs 个簇
    // 为了搜索的簇数与单机版相当，把 nprobe 放大 nprocs 倍
    int nlist = static_cast<int>(centroids.size());
    int nprobe_local = min(nprobe * nprocs, nlist);

    // ---- 预处理：设置所有本地 HNSW 索引的 ef（在并行区外执行，保证线程安全） ----
    if (ef_search > 0) {
        for (int lc = 0; lc < ivf_hnsw.my_nlist; ++lc) {
            if (ivf_hnsw.indices[lc] != nullptr)
                ivf_hnsw.indices[lc]->setEf(ef_search);
        }
    }

    // ---- 处理本 rank 的查询 ----
    // 使用扁平数组存储结果，避免并行区内的 vector push_back
    int max_total_pairs = my_num_queries * k;
    vector<pair<float, int>> all_my_pairs(max_total_pairs);
    vector<int> my_k_counts(my_num_queries, 0);

    #pragma omp parallel for schedule(dynamic)
    for (int qi = 0; qi < my_num_queries; ++qi) {
        const float* q = queries + (my_q_start + qi) * vecdim;
        int dim = static_cast<int>(vecdim);

        // 计算质心距离
        vector<pair<float, int>> cent_dists;
        cent_dists.reserve(nlist);
        for (int c = 0; c < nlist; ++c) {
            float dist = ip_dist_f(q, centroids[c].data(), dim);
            cent_dists.emplace_back(dist, c);
        }
        int np = min(nprobe_local, nlist);
        nth_element(cent_dists.begin(), cent_dists.begin() + np, cent_dists.end());

        // 搜索本地簇
        priority_queue<pair<float, uint32_t>> local_res;
        for (int i = 0; i < np; ++i) {
            int gcid = cent_dists[i].second;
            if (gcid < ivf_hnsw.my_first || gcid >= ivf_hnsw.my_last)
                continue;
            int lcid = gcid - ivf_hnsw.my_first;
            if (ivf_hnsw.indices[lcid] == nullptr) continue;

            auto knn = ivf_hnsw.indices[lcid]->searchKnn(q, k);
            while (!knn.empty()) {
                auto item = knn.top(); knn.pop();
                if ((int)local_res.size() < k) local_res.push(item);
                else if (item.first < local_res.top().first) {
                    local_res.pop(); local_res.push(item);
                }
            }
        }

        int cnt = (int)local_res.size();
        my_k_counts[qi] = cnt;

        // 写入预分配的扁平数组（每个查询预留 k 个位置）
        int offset = qi * k;
        for (int j = 0; j < cnt; ++j) {
            all_my_pairs[offset + j] = {local_res.top().first,
                                        static_cast<int>(local_res.top().second)};
            local_res.pop();
        }
    }

    // ---- 恢复 ef ----
    if (ef_search > 0) {
        for (int lc = 0; lc < ivf_hnsw.my_nlist; ++lc) {
            if (ivf_hnsw.indices[lc] != nullptr)
                ivf_hnsw.indices[lc]->setEf(ivf_hnsw.ef_search);
        }
    }

    // ---- 逐查询 Gather 合并跨 rank 结果到 rank 0 ----
    MPI_Datatype MPI_PAIR = create_mpi_pair_type();
    results_out.resize(num_queries);

    for (int qi_global = 0; qi_global < num_queries; ++qi_global) {
        // 确定该查询由哪个 rank 处理（负责搜索的 rank 拥有非零结果）
        int owner_rank;
        if (qi_global < rem_q * (base_q + 1)) {
            owner_rank = qi_global / (base_q + 1);
        } else {
            owner_rank = rem_q + (qi_global - rem_q * (base_q + 1)) / base_q;
        }

        vector<pair<float, int>> my_q_pairs;
        if (owner_rank == rank) {
            int local_qi = qi_global - my_q_start;
            if (local_qi >= 0 && local_qi < my_num_queries) {
                int offset = local_qi * k;
                for (int j = 0; j < my_k_counts[local_qi]; ++j) {
                    my_q_pairs.push_back(all_my_pairs[offset + j]);
                }
            }
        }

        int my_cnt = (int)my_q_pairs.size();
        vector<int> q_counts(nprocs);
        MPI_Gather(&my_cnt, 1, MPI_INT, q_counts.data(), 1, MPI_INT, 0, comm);

        vector<int> q_displs(nprocs, 0);
        int total_q = 0;
        if (rank == 0) {
            for (int i = 0; i < nprocs; ++i) {
                q_displs[i] = total_q;
                total_q += q_counts[i];
            }
        }

        vector<pair<float, int>> q_all(total_q);
        MPI_Gatherv(my_q_pairs.data(), my_cnt, MPI_PAIR,
                    q_all.data(), q_counts.data(), q_displs.data(),
                    MPI_PAIR, 0, comm);

        if (rank == 0) {
            priority_queue<pair<float, uint32_t>> merged;
            if (total_q <= k) {
                for (const auto& p : q_all)
                    merged.push({p.first, static_cast<uint32_t>(p.second)});
            } else {
                nth_element(q_all.begin(), q_all.begin() + k, q_all.end());
                for (int j = 0; j < k; ++j)
                    merged.push({q_all[j].first, static_cast<uint32_t>(q_all[j].second)});
            }
            results_out[qi_global] = merged;
        }
    }
}

// =====================================================================
// 批量查询 v2：Allgather 模式
// 每条查询使用全部 rank 分布式搜索，所有 rank 都得到全部结果。
// 适合所有 rank 后续都需要完整结果的场景（如分布式评测）。
// =====================================================================
inline void ivf_hnsw_search_batch_mpi_allgather(
    const float* queries,
    int num_queries,
    const vector<vector<float>>& centroids,
    const IVF_HNSW_MPI& ivf_hnsw,
    int k,
    int nprobe,
    int ef_search,
    vector<priority_queue<pair<float, uint32_t>>>& results_out,
    MPI_Comm comm = MPI_COMM_WORLD)
{
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    size_t vecdim = ivf_hnsw.vecdim;

    results_out.resize(num_queries);

    // 所有 rank 协作处理每条查询（每条查询内部是 MPI 分布式搜索）
    for (int qi = 0; qi < num_queries; ++qi) {
        const float* q = queries + qi * vecdim;
        results_out[qi] = ivf_hnsw_search_mpi(q, centroids, ivf_hnsw,
                                              k, nprobe, ef_search, comm);
    }
}

// =====================================================================
// 高层入口：latency 模式
// 每条查询顺序执行，全部 rank 协作。rank 0 输出平均召回与延迟。
// =====================================================================
inline void run_latency_mode(
    int rank, int nprocs,
    float* test_query, int* test_gt,
    size_t test_number, size_t test_gt_d, size_t vecdim,
    const vector<vector<float>>& centroids,
    IVF_HNSW_MPI& ivf_hnsw,
    int k, int nprobe, int ef_search,
    MPI_Comm comm = MPI_COMM_WORLD)
{
    if (rank == 0) cout << "[latency mode] nprocs=" << nprocs << endl;

    double sum_recall = 0, sum_latency = 0;
    const unsigned long Converter = 1000 * 1000;

    for (int i = 0; i < (int)test_number; ++i) {
        struct timeval val;
        gettimeofday(&val, NULL);

        auto res = ivf_hnsw_search_mpi(
            test_query + i * vecdim, centroids, ivf_hnsw,
            k, nprobe, ef_search, comm);

        struct timeval newVal;
        gettimeofday(&newVal, NULL);
        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec)
                     - (val.tv_sec * Converter + val.tv_usec);

        set<uint32_t> gtset;
        for (int j = 0; j < k; ++j)
            gtset.insert(test_gt[j + i * test_gt_d]);

        int acc = 0;
        while (!res.empty()) {
            if (gtset.find(res.top().second) != gtset.end()) ++acc;
            res.pop();
        }

        if (rank == 0) {
            sum_recall  += (float)acc / k;
            sum_latency += diff;
        }
    }

    if (rank == 0) {
        cout << "average recall: " << sum_recall / test_number << "\n";
        cout << "average latency (us): " << sum_latency / test_number << "\n";
    }
}

// =====================================================================
// 高层入口：batch 模式
// 所有 rank 处理全部查询（各搜本地簇），搜索阶段无通信。
// 搜索结束后逐查询 Gather 合并，rank 0 输出召回与吞吐。
// =====================================================================
inline void run_batch_mode(
    int rank, int nprocs,
    float* test_query, int* test_gt,
    size_t test_number, size_t test_gt_d, size_t vecdim,
    const vector<vector<float>>& centroids,
    IVF_HNSW_MPI& ivf_hnsw,
    int k, int nprobe, int ef_search,
    MPI_Comm comm = MPI_COMM_WORLD)
{
    int nlist = (int)centroids.size();
    int dim   = (int)vecdim;
    int tn    = (int)test_number;

    if (ef_search > 0) {
        for (int lc = 0; lc < ivf_hnsw.my_nlist; ++lc) {
            if (ivf_hnsw.indices[lc] != nullptr)
                ivf_hnsw.indices[lc]->setEf(ef_search);
        }
    }

    MPI_Barrier(comm);
    double t_start = MPI_Wtime();

    // 阶段 1: 所有 rank 处理全部查询（各搜本地簇，无通信）
    vector<pair<float, int>> all_my_pairs(tn * k);
    vector<int> my_k_counts(tn, 0);

    #pragma omp parallel for schedule(dynamic)
    for (int qi = 0; qi < tn; ++qi) {
        const float* q = test_query + qi * vecdim;

        vector<pair<float, int>> cent_dists;
        cent_dists.reserve(nlist);
        for (int c = 0; c < nlist; ++c) {
            float dist = ip_dist_f(q, centroids[c].data(), dim);
            cent_dists.emplace_back(dist, c);
        }
        int np = min(nprobe, nlist);
        nth_element(cent_dists.begin(), cent_dists.begin() + np, cent_dists.end());

        priority_queue<pair<float, uint32_t>> local_res;
        for (int i = 0; i < np; ++i) {
            int gcid = cent_dists[i].second;
            if (gcid < ivf_hnsw.my_first || gcid >= ivf_hnsw.my_last)
                continue;
            int lcid = gcid - ivf_hnsw.my_first;
            if (ivf_hnsw.indices[lcid] == nullptr) continue;

            auto knn = ivf_hnsw.indices[lcid]->searchKnn(q, k);
            while (!knn.empty()) {
                auto item = knn.top(); knn.pop();
                if ((int)local_res.size() < k) local_res.push(item);
                else if (item.first < local_res.top().first) {
                    local_res.pop(); local_res.push(item);
                }
            }
        }

        int cnt = (int)local_res.size();
        my_k_counts[qi] = cnt;
        int offset = qi * k;
        for (int j = 0; j < cnt; ++j) {
            all_my_pairs[offset + j] = {local_res.top().first,
                                        static_cast<int>(local_res.top().second)};
            local_res.pop();
        }
    }

    double t_search_done = MPI_Wtime();

    if (ef_search > 0) {
        for (int lc = 0; lc < ivf_hnsw.my_nlist; ++lc) {
            if (ivf_hnsw.indices[lc] != nullptr)
                ivf_hnsw.indices[lc]->setEf(ivf_hnsw.ef_search);
        }
    }

    // 阶段 2: 逐查询 Gather 合并 → rank 0 计算召回
    MPI_Datatype MPI_PAIR = create_mpi_pair_type();
    double sum_recall = 0;

    for (int qi = 0; qi < tn; ++qi) {
        int my_cnt = my_k_counts[qi];
        vector<pair<float, int>> my_q_pairs(my_cnt);
        int offset = qi * k;
        for (int j = 0; j < my_cnt; ++j)
            my_q_pairs[j] = all_my_pairs[offset + j];

        vector<int> q_counts(nprocs);
        MPI_Gather(&my_cnt, 1, MPI_INT, q_counts.data(), 1, MPI_INT, 0, comm);

        vector<int> q_displs(nprocs, 0);
        int total_q = 0;
        if (rank == 0) {
            for (int i = 0; i < nprocs; ++i) {
                q_displs[i] = total_q;
                total_q += q_counts[i];
            }
        }

        vector<pair<float, int>> q_all(total_q > 0 ? total_q : 1);
        MPI_Gatherv(my_q_pairs.data(), my_cnt, MPI_PAIR,
                    q_all.data(), q_counts.data(), q_displs.data(),
                    MPI_PAIR, 0, comm);

        if (rank == 0) {
            priority_queue<pair<float, uint32_t>> merged;
            if (total_q <= k) {
                for (int j = 0; j < total_q; ++j)
                    merged.push({q_all[j].first, static_cast<uint32_t>(q_all[j].second)});
            } else {
                nth_element(q_all.begin(), q_all.begin() + k, q_all.end());
                for (int j = 0; j < k; ++j)
                    merged.push({q_all[j].first, static_cast<uint32_t>(q_all[j].second)});
            }

            set<uint32_t> gtset;
            for (int j = 0; j < k; ++j)
                gtset.insert(test_gt[j + qi * test_gt_d]);

            int acc = 0;
            while (!merged.empty()) {
                if (gtset.find(merged.top().second) != gtset.end()) ++acc;
                merged.pop();
            }
            sum_recall += (float)acc / k;
        }
    }

    double t_end = MPI_Wtime();

    if (rank == 0) {
        double search_time = t_search_done - t_start;
        double merge_time  = t_end - t_search_done;
        double wall_time   = t_end - t_start;

        cout << "[batch mode] nprocs=" << nprocs
             << ", nprobe=" << nprobe << endl;
        cout << "average recall: " << sum_recall / tn << "\n";
        cout << "search time (s): " << search_time << "\n";
        cout << "merge time  (s): " << merge_time << "\n";
        cout << "wall clock  (s): " << wall_time << "\n";
        cout << "throughput (queries/s): " << tn / wall_time << "\n";
    }
}
