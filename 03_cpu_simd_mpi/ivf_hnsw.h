#pragma once
#include <vector>
#include <queue>
#include <string>
#include <fstream>
#include <algorithm>
#include <omp.h>
#include "ivf.h"
#include "simd8float32.h"
#include "hnswlib/hnswlib/hnswlib.h"

using namespace std;
using namespace hnswlib;

// ==================== IP 距离辅助函数 ====================
// 使用 SIMD 计算 inner product distance: 1.0 - dot_product(a, b)
// 与 hnswlib InnerProductSpace 保持一致
inline float ip_dist_f(const float* a, const float* b, int dim) {
    int n_chunks = dim / 8;
    simd8float32 acc;  // 初始化为全 0
    for (int i = 0; i < n_chunks; ++i) {
        simd8float32 va(a + i * 8);
        simd8float32 vb(b + i * 8);
        acc += va * vb;  // 逐元素乘法后累加
    }
    return 1.0f - acc.sum8();
}

// ==================== IVF+HNSW 索引结构体 ====================
struct IVF_HNSW {
    int nlist;              // 簇数量
    int M;                  // HNSW 参数 M
    int ef_construction;   // 构建时的 ef 参数
    int ef_search;          // 搜索时的 ef 参数
    size_t vecdim;          // 向量维度
    vector<InnerProductSpace*> spaces;      // 每个簇的 inner product 空间
    vector<HierarchicalNSW<float>*> indices; // 每个簇的 HNSW 索引

    IVF_HNSW() : nlist(0), M(16), ef_construction(150), ef_search(50), vecdim(0) {}
};

// ==================== 构建 IVF+HNSW 索引 ====================
// 为每个 IVF 簇构建独立的 HNSW 索引
inline void build_ivf_hnsw(
    IVF_HNSW& ivf_hnsw,
    const InvLists& inv,
    const float* base,
    size_t base_number,
    size_t vecdim,
    int M = 16,
    int ef_construction = 150,
    int ef_search = 50)
{
    ivf_hnsw.nlist = inv.nlist;
    ivf_hnsw.M = M;
    ivf_hnsw.ef_construction = ef_construction;
    ivf_hnsw.ef_search = ef_search;
    ivf_hnsw.vecdim = vecdim;

    ivf_hnsw.spaces.resize(inv.nlist, nullptr);
    ivf_hnsw.indices.resize(inv.nlist, nullptr);

    #pragma omp parallel for schedule(dynamic)
    for (int c = 0; c < inv.nlist; ++c) {
        int start = inv.offsets[c];
        int end   = inv.offsets[c + 1];
        int cluster_size = end - start;

        if (cluster_size == 0) continue;

        // 为每个簇创建独立的空间和 HNSW 索引
        InnerProductSpace* space = new InnerProductSpace(vecdim);
        HierarchicalNSW<float>* hnsw = new HierarchicalNSW<float>(
            space, cluster_size, M, ef_construction);
        hnsw->setEf(ef_search);

        // 将簇内所有向量添加到 HNSW 索引中
        for (int pos = start; pos < end; ++pos) {
            int vid = inv.ids[pos];
            const float* vec = base + vid * vecdim;
            hnsw->addPoint(vec, vid);
        }

        ivf_hnsw.spaces[c] = space;
        ivf_hnsw.indices[c] = hnsw;
    }
}

// ==================== 保存 IVF+HNSW 索引 ====================
inline void save_ivf_hnsw(const IVF_HNSW& ivf_hnsw,
                          const string& base_path = "../files/ivf_hnsw") {
    // 首先检查是否已经存在，避免重复保存
    {
        ifstream test(base_path + "_meta.bin", ios::binary);
        if (test.good()) {
            test.close();
            return;
        }
        test.close();
    }

    // 写入元数据文件
    ofstream meta(base_path + "_meta.bin", ios::binary);
    if (!meta) return;

    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.nlist), sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.M), sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.ef_construction), sizeof(int));
    meta.write(reinterpret_cast<const char*>(&ivf_hnsw.ef_search), sizeof(int));
    size_t vd = ivf_hnsw.vecdim;
    meta.write(reinterpret_cast<const char*>(&vd), sizeof(size_t));

    // 写入每个簇是否有索引的标志
    for (int i = 0; i < ivf_hnsw.nlist; ++i) {
        int has_index = (ivf_hnsw.indices[i] != nullptr) ? 1 : 0;
        meta.write(reinterpret_cast<const char*>(&has_index), sizeof(int));
    }
    meta.close();

    // 保存每个簇的 HNSW 索引
    for (int i = 0; i < ivf_hnsw.nlist; ++i) {
        if (ivf_hnsw.indices[i] != nullptr) {
            string path = base_path + "_" + to_string(i) + ".hnsw";
            ivf_hnsw.indices[i]->saveIndex(path);
        }
    }
}

// ==================== 加载 IVF+HNSW 索引 ====================
inline void load_ivf_hnsw(IVF_HNSW& ivf_hnsw,
                          const string& base_path = "../files/ivf_hnsw") {
    ifstream meta(base_path + "_meta.bin", ios::binary);
    if (!meta) return;  // 文件不存在，加载失败

    meta.read(reinterpret_cast<char*>(&ivf_hnsw.nlist), sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.M), sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.ef_construction), sizeof(int));
    meta.read(reinterpret_cast<char*>(&ivf_hnsw.ef_search), sizeof(int));
    size_t vd;
    meta.read(reinterpret_cast<char*>(&vd), sizeof(size_t));
    ivf_hnsw.vecdim = vd;

    ivf_hnsw.spaces.resize(ivf_hnsw.nlist, nullptr);
    ivf_hnsw.indices.resize(ivf_hnsw.nlist, nullptr);

    // 读取每个簇是否有索引的标志
    vector<int> has_index(ivf_hnsw.nlist);
    for (int i = 0; i < ivf_hnsw.nlist; ++i) {
        meta.read(reinterpret_cast<char*>(&has_index[i]), sizeof(int));
    }
    meta.close();

    // 加载每个簇的 HNSW 索引
    for (int i = 0; i < ivf_hnsw.nlist; ++i) {
        if (has_index[i]) {
            string path = base_path + "_" + to_string(i) + ".hnsw";
            InnerProductSpace* space = new InnerProductSpace(ivf_hnsw.vecdim);
            HierarchicalNSW<float>* hnsw = new HierarchicalNSW<float>(
                space, path, false, 0, false);
            hnsw->setEf(ivf_hnsw.ef_search);
            ivf_hnsw.spaces[i] = space;
            ivf_hnsw.indices[i] = hnsw;
        }
    }
}

// ==================== 释放 IVF+HNSW 索引 ====================
inline void free_ivf_hnsw(IVF_HNSW& ivf_hnsw) {
    for (int i = 0; i < ivf_hnsw.nlist; ++i) {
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
    ivf_hnsw.nlist = 0;
}

// ==================== IVF+HNSW 搜索 ====================
// 1. 计算 query 到所有质心的 IP 距离，选出 nprobe 个最近簇
// 2. 在每个选中簇的 HNSW 索引中搜索 k 个最近邻
// 3. 合并结果，返回 top-k (最大堆)
inline priority_queue<pair<float, uint32_t>>
ivf_hnsw_search(const float* query,
                const vector<vector<float>>& centroids,
                const IVF_HNSW& ivf_hnsw,
                int k,
                int nprobe,
                int ef_search = -1)
{
    int nlist = static_cast<int>(centroids.size());
    int dim = static_cast<int>(ivf_hnsw.vecdim);

    // 如果指定了 ef_search，临时设置 ef 参数
    if (ef_search > 0) {
        for (int c = 0; c < nlist; ++c) {
            if (ivf_hnsw.indices[c] != nullptr) {
                ivf_hnsw.indices[c]->setEf(ef_search);
            }
        }
    }

    // 1. 计算 query 到所有质心的 IP 距离
    vector<pair<float, int>> cent_dists;
    cent_dists.reserve(nlist);
    for (int c = 0; c < nlist; ++c) {
        float dist = ip_dist_f(query, centroids[c].data(), dim);
        cent_dists.emplace_back(dist, c);
    }

    // 2. 选出距离最小的 nprobe 个质心
    nprobe = min(nprobe, nlist);
    nth_element(cent_dists.begin(), cent_dists.begin() + nprobe, cent_dists.end());

    // 3. 在每个选中簇的 HNSW 索引中搜索，合并结果
    // 使用最大堆存储 (距离, id)，堆顶为当前最大距离
    priority_queue<pair<float, uint32_t>> result;

    for (int i = 0; i < nprobe; ++i) {
        int cid = cent_dists[i].second;
        if (ivf_hnsw.indices[cid] == nullptr) continue;

        // 搜索该簇的 HNSW 索引，获取 k 个最近邻
        auto knn_result = ivf_hnsw.indices[cid]->searchKnn(query, k);

        // 合并到全局结果中
        while (!knn_result.empty()) {
            auto item = knn_result.top();
            knn_result.pop();
            if (result.size() < static_cast<size_t>(k)) {
                result.push(item);
            } else if (item.first < result.top().first) {
                result.pop();
                result.push(item);
            }
        }
    }

    // 恢复默认 ef_search
    if (ef_search > 0) {
        for (int c = 0; c < nlist; ++c) {
            if (ivf_hnsw.indices[c] != nullptr) {
                ivf_hnsw.indices[c]->setEf(ivf_hnsw.ef_search);
            }
        }
    }

    return result;
}
