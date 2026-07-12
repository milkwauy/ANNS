#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include <algorithm>
#include "kmeans.h"      // 提供 get_dis, get_dis_f96, simd_distance 等
#include "ivf.h"         // 提供 InvLists, load_invlists, build_invlists 等
#include "pq.h"          // 提供 build_lut, encode_base 等 (假设已经实现)
#include <omp.h>
using namespace std;

// ==================== IVF+PQ 粗排 ====================
// 使用 IVF 选出 nprobe 个簇，然后在簇内使用 PQ 查表估算距离，返回 top-P 个候选 (近似距离, id)
// 参数：
//   query         : 查询向量指针 (长度 vecdim)
//   ivf_centroids : IVF 质心 (nlist × vecdim)
//   inv           : 倒排列表 (存储向量 id)
//   pq_codes      : 编码后的 base 数据 (base_number × M 字节)
//   codebooks     : PQ 码本 (M × k_sub × d_sub)
//   M, k_sub, d_sub : PQ 参数 (M=12, k_sub=256, d_sub=8)
//   nprobe        : IVF 要搜索的簇数
//   P             : 返回的候选数 (通常 > k)
inline priority_queue<pair<float, uint32_t>>
ivf_pq_search_rough(const float* query,const vector<vector<float>>& ivf_centroids,const InvLists& inv,const uint8_t* pq_codes,const float* codebooks,int M, int k_sub, int d_sub,int nprobe, size_t P) {
    int nlist = ivf_centroids.size();
    int vecdim = d_sub * M;   // 完整维度

    // 1. 计算 query 到所有 IVF 质心的距离 (全维度精确距离)
    vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c) {
        dist_to_cent[c] = get_dis_f96(query, ivf_centroids[c].data(), vecdim);
    }

    // 2. 选出距离最小的 nprobe 个质心索引
    vector<int> probe_ids(nprobe);
    vector<pair<float, int>> cent_pairs;
    cent_pairs.reserve(nlist);
    for (int i = 0; i < nlist; ++i) cent_pairs.emplace_back(dist_to_cent[i], i);
    nth_element(cent_pairs.begin(), cent_pairs.begin() + nprobe, cent_pairs.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = cent_pairs[i].second;

    // 3. 为查询构建 PQ 查找表 (LUT)
    float* lut = build_lut(query, codebooks);   // 来自 pq.h

    // 4. 扫描候选簇内的所有向量，用 LUT 估算距离，维护大小为 P 的最大堆
    priority_queue<pair<float, uint32_t>> pq;   // 最大堆 (近似距离, id)
    for (int cid : probe_ids) {
        int start = inv.offsets[cid];
        int end = inv.offsets[cid + 1];
        for (int pos = start; pos < end; ++pos) {
            uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
            const uint8_t* code = pq_codes + vid * M;   // 该向量的 PQ 编码
            float approx_dist = 0.0f;
            for (int m = 0; m < M; ++m) {
                approx_dist += lut[m * k_sub + code[m]];
            }
            if (pq.size() < P) {
                pq.emplace(approx_dist, vid);
            } else if (approx_dist < pq.top().first) {
                pq.pop();
                pq.emplace(approx_dist, vid);
            }
        }
    }
    delete[] lut;
    return pq;
}

// ==================== IVF+PQ 精排 ====================
inline priority_queue<pair<float, uint32_t>>
ivf_pq_search_refine(const priority_queue<pair<float, uint32_t>>& rough_candidates,const float* query,const float* base,size_t vecdim,size_t k) {
    // 提取所有候选 id
    vector<uint32_t> ids;
    auto temp = rough_candidates;
    while (!temp.empty()) {
        ids.push_back(temp.top().second);
        temp.pop();
    }

    // 精确计算每个候选向量的欧氏距离 (全维度 SIMD)
    vector<pair<float, uint32_t>> exact;
    exact.reserve(ids.size());
    for (uint32_t id : ids) {
        const float* vec = base + id * vecdim;
        float dist = get_dis_f96(query, vec, static_cast<int>(vecdim));
        exact.emplace_back(dist, id);
    }

    // 用最大堆选出 top-k 个最小距离
    priority_queue<pair<float, uint32_t>> pq;
    for (const auto& item : exact) {
        if (pq.size() < k) {
            pq.push(item);
        } else if (item.first < pq.top().first) {
            pq.pop();
            pq.push(item);
        }
    }
    return pq;
}


//=======================并行粗排========================//

// 线程参数结构
struct RoughThreadArgs {
    const uint8_t* pq_codes;          // 所有 PQ 编码
    const float* lut;                 // 查询的 LUT
    int M;                            // PQ 子段数
    int k_sub;                        // 每个子码本的码字数
    const InvLists* inv;              // 倒排列表
    const std::vector<int>* probe_ids;// 被选中的簇
    size_t P;                         // 候选数
    size_t start_idx;                 // 全局向量起始索引
    size_t end_idx;                   // 全局向量结束索引（不包括）
    std::priority_queue<std::pair<float, uint32_t>> local_pq; // 输出
};

// 工作函数
void* rough_scan_worker(void* arg) {
    RoughThreadArgs* a = static_cast<RoughThreadArgs*>(arg);
    const auto& probe = *(a->probe_ids);
    const InvLists& inv = *(a->inv);
    const uint8_t* codes = a->pq_codes;
    const float* lut = a->lut;
    int M = a->M, k_sub = a->k_sub;
    size_t P = a->P;
    auto& pq = a->local_pq;

    size_t global = 0;   // 已遍历的向量计数
    for (int cid : probe) {
        int start = inv.offsets[cid];
        int end = inv.offsets[cid + 1];
        size_t sz = static_cast<size_t>(end - start);
        if (global + sz <= a->start_idx) {
            global += sz;
            continue;
        }
        if (global >= a->end_idx) break;

        size_t loc_start = 0, loc_end = sz;
        if (global < a->start_idx)
            loc_start = a->start_idx - global;
        if (global + sz > a->end_idx)
            loc_end = a->end_idx - global;

        for (size_t pos = start + loc_start; pos < start + loc_end; ++pos) {
            uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
            const uint8_t* code = codes + vid * M;
            float approx = 0.0f;
            for (int m = 0; m < M; ++m)
                approx += lut[m * k_sub + code[m]];

            if (pq.size() < P) {
                pq.emplace(approx, vid);
            } else if (approx < pq.top().first) {
                pq.pop();
                pq.emplace(approx, vid);
            }
        }
        global += sz;
    }
    return nullptr;
}

// 并行粗排接口
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_pq_search_rough_parallel(const float* query,const std::vector<std::vector<float>>& ivf_centroids, const InvLists& inv,const uint8_t* pq_codes,const float* codebooks,int M, int k_sub, int d_sub,int nprobe, size_t P,int num_threads = 4) {
    int nlist = static_cast<int>(ivf_centroids.size());
    int vecdim = d_sub * M;

    // 1. 粗排质心距离（单线程）
    std::vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c)
        dist_to_cent[c] = get_dis_f96(query, ivf_centroids[c].data(), vecdim);

    std::vector<int> probe_ids(nprobe);
    std::vector<std::pair<float, int>> cent_pairs;
    cent_pairs.reserve(nlist);
    for (int i = 0; i < nlist; ++i) cent_pairs.emplace_back(dist_to_cent[i], i);
    std::nth_element(cent_pairs.begin(), cent_pairs.begin() + nprobe, cent_pairs.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = cent_pairs[i].second;

    // 2. 构建 LUT
    float* lut = build_lut(query, codebooks);

    // 3. 计算总扫描向量数，若数据量极小则退化为单线程
    size_t total_codes = 0;
    for (int cid : probe_ids)
        total_codes += inv.offsets[cid + 1] - inv.offsets[cid];

    if (num_threads <= 1 || total_codes < static_cast<size_t>(num_threads * P))
        num_threads = 1;

    // 4. 多线程扫描
    std::vector<RoughThreadArgs> args(num_threads);
    std::vector<pthread_t> threads(num_threads);
    size_t chunk = (total_codes + num_threads - 1) / num_threads;
    for (int i = 0; i < num_threads; ++i) {
        args[i].pq_codes = pq_codes;
        args[i].lut = lut;
        args[i].M = M;
        args[i].k_sub = k_sub;
        args[i].inv = &inv;
        args[i].probe_ids = &probe_ids;
        args[i].P = P;
        args[i].start_idx = i * chunk;
        args[i].end_idx = std::min((i + 1) * chunk, total_codes);
        pthread_create(&threads[i], nullptr, rough_scan_worker, &args[i]);
    }
    for (int i = 0; i < num_threads; ++i)
        pthread_join(threads[i], nullptr);

    // 5. 合并所有局部堆
    std::vector<std::pair<float, uint32_t>> all;
    all.reserve(num_threads * P);
    for (int i = 0; i < num_threads; ++i) {
        auto& pq = args[i].local_pq;
        while (!pq.empty()) {
            all.push_back(pq.top());
            pq.pop();
        }
    }
    delete[] lut;

    std::priority_queue<std::pair<float, uint32_t>> final_pq;
    if (all.size() <= P) {
        for (auto& p : all) final_pq.push(p);
    } else {
        std::nth_element(all.begin(), all.begin() + P, all.end());
        for (size_t i = 0; i < P; ++i) final_pq.push(all[i]);
    }
    return final_pq;
}


// 粗排 OpenMP 并行版本
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_pq_search_rough_omp(const float* query,const std::vector<std::vector<float>>& ivf_centroids,const InvLists& inv,const uint8_t* pq_codes,const float* codebooks,int M, int k_sub, int d_sub,int nprobe, size_t P,int num_threads = 0)   // 0 表示自动
{
    int nlist = static_cast<int>(ivf_centroids.size());
    int vecdim = d_sub * M;

    // ---------- 1. 粗排质心距离（单线程，极轻量） ----------
    std::vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c)
        dist_to_cent[c] = get_dis_f96(query, ivf_centroids[c].data(), vecdim);

    std::vector<int> probe_ids(nprobe);
    std::vector<std::pair<float, int>> cent_pairs;
    cent_pairs.reserve(nlist);
    for (int i = 0; i < nlist; ++i) cent_pairs.emplace_back(dist_to_cent[i], i);
    std::nth_element(cent_pairs.begin(), cent_pairs.begin() + nprobe, cent_pairs.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = cent_pairs[i].second;

    // ---------- 2. 构建 LUT（单线程） ----------
    float* lut = build_lut(query, codebooks);   // 来自 pq.h

    // ---------- 3. 确定实际线程数 ----------
    int max_threads = omp_get_max_threads();
    if (num_threads <= 0) num_threads = max_threads;
    int actual_threads = std::min(num_threads, max_threads);

    // 计算总扫描向量数
    size_t total_codes = 0;
    for (int cid : probe_ids)
        total_codes += inv.offsets[cid + 1] - inv.offsets[cid];

    // 数据量太小或单线程 → 直接回退串行
    if (actual_threads <= 1 || total_codes < static_cast<size_t>(actual_threads * P)) {
        auto res = ivf_pq_search_rough(query, ivf_centroids, inv, pq_codes,
                                       codebooks, M, k_sub, d_sub, nprobe, P);
        delete[] lut;
        return res;
    }

    // ---------- 4. 多线程扫描 ----------
    std::vector<std::priority_queue<std::pair<float, uint32_t>>> local_pqs(actual_threads);

    #pragma omp parallel num_threads(actual_threads)
    {
        int tid = omp_get_thread_num();
        size_t chunk = (total_codes + actual_threads - 1) / actual_threads;
        size_t start_idx = tid * chunk;
        size_t end_idx = std::min(start_idx + chunk, total_codes);


        auto& pq = local_pqs[tid];
        size_t global = 0;   // 已遍历的向量计数

        for (int cid : probe_ids) {
            int start = inv.offsets[cid];
            int end = inv.offsets[cid + 1];
            size_t sz = static_cast<size_t>(end - start);

            if (global + sz <= start_idx) {
                global += sz;
                continue;
            }
            if (global >= end_idx) break;

            size_t loc_start = 0;
            if (global < start_idx)
                loc_start = start_idx - global;
            size_t loc_end = sz;
            if (global + sz > end_idx)
                loc_end = end_idx - global;

            // 扫描分配到的向量
            for (size_t pos = start + loc_start; pos < start + loc_end; ++pos) {
                uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
                const uint8_t* code = pq_codes + vid * M;
                float approx = 0.0f;
                for (int m = 0; m < M; ++m)
                    approx += lut[m * k_sub + code[m]];

                if (pq.size() < P) {
                    pq.emplace(approx, vid);
                } else if (approx < pq.top().first) {
                    pq.pop();
                    pq.emplace(approx, vid);
                }
            }
            global += sz;
        }
    }

    // ---------- 5. 归并局部堆 ----------
    std::vector<std::pair<float, uint32_t>> all_candidates;
    all_candidates.reserve(actual_threads * P);
    for (int t = 0; t < actual_threads; ++t) {
        auto& pq = local_pqs[t];
        while (!pq.empty()) {
            all_candidates.push_back(pq.top());
            pq.pop();
        }
    }
    delete[] lut;

    std::priority_queue<std::pair<float, uint32_t>> final_pq;
    if (all_candidates.size() <= P) {
        for (auto& p : all_candidates) final_pq.push(p);
    } else {
        std::nth_element(all_candidates.begin(),
                         all_candidates.begin() + P,
                         all_candidates.end());
        for (size_t i = 0; i < P; ++i) final_pq.push(all_candidates[i]);
    }
    return final_pq;
}