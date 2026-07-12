#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include "kmeans.h"      // 提供 get_dis, get_dis_f, simd_distance 等
#include "ivf.h"         // 提供 InvLists, load_invlists, build_invlists 等
#include "pq.h"          // 提供 build_lut, encode_base 等 (假设已经实现)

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
ivf_pq_search_rough(const float* query,
                    const vector<vector<float>>& ivf_centroids,
                    const InvLists& inv,
                    const uint8_t* pq_codes,
                    const float* codebooks,
                    int M, int k_sub, int d_sub,
                    int nprobe, size_t P) {
    int nlist = ivf_centroids.size();
    int vecdim = d_sub * M;   // 完整维度

    // 1. 计算 query 到所有 IVF 质心的距离 (全维度精确距离)
    vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c) {
        dist_to_cent[c] = get_dis_f(query, ivf_centroids[c].data(), vecdim);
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
// 对粗排候选集进行精确距离计算，返回 top-k 个结果
// 参数：
//   rough_candidates : 粗排返回的堆 (近似距离, id)
//   query            : 查询向量指针
//   base             : 原始向量数据 (float*，长度 base_number × vecdim)
//   vecdim           : 向量维度
//   k                : 最终返回的数量
inline priority_queue<pair<float, uint32_t>>
ivf_pq_search_refine(const priority_queue<pair<float, uint32_t>>& rough_candidates,
                     const float* query,
                     const float* base,
                     size_t vecdim,
                     size_t k) {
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
        float dist = get_dis_f(query, vec, static_cast<int>(vecdim));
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

// ==================== IVF+PQ 单阶段 (只做近似，不精排) ====================
// 直接返回估算距离最小的 k 个结果 (速度快，召回略低)
inline priority_queue<pair<float, uint32_t>>
ivf_pq_search_approx(const float* query,
                     const vector<vector<float>>& ivf_centroids,
                     const InvLists& inv,
                     const uint8_t* pq_codes,
                     const float* codebooks,
                     int M, int k_sub, int d_sub,
                     int nprobe, size_t k) {
    int nlist = ivf_centroids.size();
    int vecdim = d_sub * M;

    // 计算质心距离
    vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c) {
        dist_to_cent[c] = get_dis_f(query, ivf_centroids[c].data(), vecdim);
    }

    // 选择 nprobe 个最近质心
    vector<int> probe_ids(nprobe);
    vector<pair<float, int>> cent_pairs;
    cent_pairs.reserve(nlist);
    for (int i = 0; i < nlist; ++i) cent_pairs.emplace_back(dist_to_cent[i], i);
    nth_element(cent_pairs.begin(), cent_pairs.begin() + nprobe, cent_pairs.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = cent_pairs[i].second;

    // 构建 LUT
    float* lut = build_lut(query, codebooks);

    // 扫描簇内所有向量，用 PQ 距离估算，直接维护大小为 k 的堆
    priority_queue<pair<float, uint32_t>> pq;
    for (int cid : probe_ids) {
        int start = inv.offsets[cid];
        int end = inv.offsets[cid + 1];
        for (int pos = start; pos < end; ++pos) {
            uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
            const uint8_t* code = pq_codes + vid * M;
            float approx_dist = 0.0f;
            for (int m = 0; m < M; ++m) {
                approx_dist += lut[m * k_sub + code[m]];
            }
            if (pq.size() < k) {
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

