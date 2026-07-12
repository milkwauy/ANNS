#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include <algorithm>
#include "kmeans.h"
#include <omp.h>
using namespace std;

struct InvLists {
    int nlist;          // 簇的数量
    size_t total_vecs;  // 基础数据集向量总数
    int* offsets;       // 长度为 nlist+1，存储每个簇的起始偏移
    int* ids;           // 长度为 offsets[nlist]，连续存储所有向量的 id
};

//对base数据集进行kmeans聚类，簇中心数量为256，维度为96，得到centroids
inline vector<vector<float>> get_centroids(float* base,size_t base_number=100000, size_t vecdim=96, int k=256, int max_iters=20){
    vector<vector<float>> centroids_set(k, vector<float>(vecdim));

    // 将base数据集转换为vector<vector<float>>格式，便于kmeans处理
    vector<vector<float>> base_vec(base_number, vector<float>(vecdim));

    for(size_t i = 0; i < base_number; ++i){
        for(size_t j = 0; j < vecdim; ++j){
            base_vec[i][j] = base[i*vecdim + j];
        }
    }

    centroids_set = kmeans(base_vec, k, max_iters);
    return centroids_set;
}

// save_centroids: 如果文件已存在则直接返回，否则保存 centroids 到固定路径
inline void save_centroids(const std::vector<std::vector<float>>& centroids) {
    const char* filepath = "../files/centroids.bin";
    // 检查文件是否已存在
    std::ifstream test(filepath, std::ios::binary);
    if (test.good()) {
        test.close();
        return;
    }
    test.close();

    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        throw std::runtime_error("无法创建文件: ./files/centroids.bin");
    }

    int nlist = static_cast<int>(centroids.size());
    int dim = (nlist > 0) ? static_cast<int>(centroids[0].size()) : 0;
    ofs.write(reinterpret_cast<const char*>(&nlist), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&dim), sizeof(int));

    for (const auto& c : centroids) {
        ofs.write(reinterpret_cast<const char*>(c.data()), dim * sizeof(float));
    }
    ofs.close();
}

// load_centroids: 从固定路径加载 centroids
inline void load_centroids(std::vector<std::vector<float>>& centroids) {
    const char* filepath = "../files/centroids.bin";
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs) return;

    int nlist, dim;
    ifs.read(reinterpret_cast<char*>(&nlist), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&dim), sizeof(int));
    if (nlist <= 0 || dim <= 0) return;

    centroids.resize(nlist, std::vector<float>(dim));
    for (int i = 0; i < nlist; ++i) {
        ifs.read(reinterpret_cast<char*>(centroids[i].data()), dim * sizeof(float));
        if (!ifs) return;
    }
}

// 构建倒排索引，结果存入 InvLists 结构
inline void build_invlists(InvLists& inv,
                           const std::vector<std::vector<float>>& centroids,
                           const float* base,
                           size_t base_number=100000,
                           size_t vecdim=96) {
    inv.nlist = static_cast<int>(centroids.size());
    inv.total_vecs = base_number;

    // 1. 为每个向量找到最近的质心，记录每个簇的元素个数
    std::vector<size_t> cluster_counts(inv.nlist, 0);
    std::vector<int> labels(inv.total_vecs);

    for (size_t id = 0; id < inv.total_vecs; ++id) {
        // 临时构造 vector<float> 视图（会拷贝数据，离线可接受）
        std::vector<float> vec(base + id * vecdim, base + (id + 1) * vecdim);
        int best_c = 0;
        float best_dist = get_dis(vec, centroids[0]);   // 全维度 SIMD
        for (int c = 1; c < inv.nlist; ++c) {
            float dist = get_dis(vec, centroids[c]);
            if (dist < best_dist) {
                best_dist = dist;
                best_c = c;
            }
        }
        labels[id] = best_c;
        cluster_counts[best_c]++;
    }

    // 2. 构建偏移数组 offsets（前缀和）
    inv.offsets = new int[inv.nlist + 1];
    inv.offsets[0] = 0;
    for (int c = 0; c < inv.nlist; ++c) {
        inv.offsets[c + 1] = inv.offsets[c] + static_cast<int>(cluster_counts[c]);
    }

    // 3. 填充 ids 数组
    int total_ids = inv.offsets[inv.nlist];
    inv.ids = new int[total_ids];
    // 临时位置指针
    std::vector<int> current_pos(inv.nlist, 0);
    for (size_t id = 0; id < inv.total_vecs; ++id) {
        int c = labels[id];
        int pos = inv.offsets[c] + current_pos[c];
        inv.ids[pos] = static_cast<int>(id);
        current_pos[c]++;
    }
}

//保存倒排索引表
inline void save_invlists(const InvLists& inv) {
    const char* filepath = "../files/invlists.bin";
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) return;

    // 写入头部：nlist, total_vecs
    ofs.write(reinterpret_cast<const char*>(&inv.nlist), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&inv.total_vecs), sizeof(size_t));

    // 写入 offsets 数组 (nlist+1 个 int)
    int offsets_len = inv.nlist + 1;
    ofs.write(reinterpret_cast<const char*>(inv.offsets), offsets_len * sizeof(int));

    // 写入 ids 数组 (offsets[nlist] 个 int)
    int ids_len = inv.offsets[inv.nlist];
    ofs.write(reinterpret_cast<const char*>(inv.ids), ids_len * sizeof(int));
}

//加载倒排索引表
inline void load_invlists(InvLists& inv) {
    const char* filepath = "../files/invlists.bin";
    std::ifstream ifs(filepath, std::ios::binary);
    if (!ifs) return;

    // 读取头部
    ifs.read(reinterpret_cast<char*>(&inv.nlist), sizeof(int));
    ifs.read(reinterpret_cast<char*>(&inv.total_vecs), sizeof(size_t));

    // 读取 offsets 数组
    int offsets_len = inv.nlist + 1;
    inv.offsets = new int[offsets_len];
    ifs.read(reinterpret_cast<char*>(inv.offsets), offsets_len * sizeof(int));

    // 读取 ids 数组
    int ids_len = inv.offsets[inv.nlist];
    inv.ids = new int[ids_len];
    ifs.read(reinterpret_cast<char*>(inv.ids), ids_len * sizeof(int));
}

// 辅助函数：释放倒排索引的动态内存
inline void free_invlists(InvLists& inv) {
    delete[] inv.offsets;
    delete[] inv.ids;
    inv.offsets = nullptr;
    inv.ids = nullptr;
    inv.nlist = 0;
    inv.total_vecs = 0;
}

// 粗排：使用 IVF 的近似距离（查询到所属簇质心的距离），返回 top-P 个候选
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search_rough(const float* query,
                 const std::vector<std::vector<float>>& centroids,
                 const InvLists& inv,
                 size_t vecdim,
                 size_t P,
                 int nprobe) {
    int nlist = centroids.size();
    // 1. 计算查询向量到所有质心的距离（全维度 SIMD）
    std::vector<float> dist_to_cent(nlist);
    std::vector<float> query_vec(query, query + vecdim);   // 转为 vector 供 get_dis 使用
    for (int c = 0; c < nlist; ++c) {
        dist_to_cent[c] = get_dis(query_vec, centroids[c]);
    }

    // 2. 选出距离最小的 nprobe 个质心索引
    std::vector<int> probe_ids(nprobe);
    // 使用 nth_element 获取最小的 nprobe 个索引
    std::vector<std::pair<float, int>> cent_pairs;
    for (int i = 0; i < nlist; ++i) cent_pairs.emplace_back(dist_to_cent[i], i);
    std::nth_element(cent_pairs.begin(), cent_pairs.begin() + nprobe, cent_pairs.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = cent_pairs[i].second;

    // 3. 遍历这些簇内的所有向量，用质心距离作为近似距离，维护大小为 P 的最大堆
    // 堆中元素：pair<float, uint32_t>，存储 (近似距离, id)，最大堆按第一元素降序
    std::priority_queue<std::pair<float, uint32_t>> rough_result;
    for (int cid : probe_ids) {
        float approx_dist = dist_to_cent[cid];   // 该簇内所有向量共享此近似距离
        int start = inv.offsets[cid];
        int end = inv.offsets[cid + 1];
        for (int pos = start; pos < end; ++pos) {
            uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
            if (rough_result.size() < P) {
                rough_result.emplace(approx_dist, vid);
            } else if (approx_dist < rough_result.top().first) {
                rough_result.pop();
                rough_result.emplace(approx_dist, vid);
            }
        }
    }
    return rough_result;
}

// 精排：对粗排候选集进行精确距离计算，返回 top-k 个结果
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search_refine(const std::priority_queue<std::pair<float, uint32_t>>& rough_candidates,
                  const float* query,
                  const float* base,
                  size_t vecdim,
                  size_t k) {
    // 提取所有候选 id（不破坏原堆）
    std::vector<uint32_t> ids;
    auto temp = rough_candidates;
    while (!temp.empty()) {
        ids.push_back(temp.top().second);
        temp.pop();
    }

    // 精确计算每个候选向量的欧氏距离（全维度 SIMD）
    std::vector<std::pair<float, uint32_t>> exact;
    exact.reserve(ids.size());
    std::vector<float> query_vec(query, query + vecdim);
    for (uint32_t id : ids) {
        const float* vec = base + id * vecdim;
        std::vector<float> vec_vec(vec, vec + vecdim);  // 转为 vector，离线可接受
        float dist = get_dis(query_vec, vec_vec);
        exact.emplace_back(dist, id);
    }

    // 用最大堆选出 top-k 个最小距离
    std::priority_queue<std::pair<float, uint32_t>> refine_result;
    for (const auto& item : exact) {
        if (refine_result.size() < k) {
            refine_result.push(item);
        } else if (item.first < refine_result.top().first) {
            refine_result.pop();
            refine_result.push(item);
        }
    }
    return refine_result;
}





// 单阶段 IVF 精确搜索：返回 top-k 个 (距离, id) 的最大堆（堆顶最大距离）
inline std::priority_queue<std::pair<float, uint32_t>>
ivf_search_exact(const float* query,
                 const std::vector<std::vector<float>>& centroids,
                 const InvLists& inv,
                 const float* base,
                 size_t vecdim,
                 int k,
                 int nprobe) {
    int nlist = centroids.size();
    // 1. 计算 query 到所有质心的距离（全维度）
    std::vector<float> dist_to_cent(nlist);
    for (int c = 0; c < nlist; ++c) {
        dist_to_cent[c] = get_dis_f96(query, centroids[c].data(), vecdim);
    }

    // 2. 选出距离最小的 nprobe 个质心的索引
    std::vector<int> probe_ids(nprobe);
    std::vector<std::pair<float, int>> tmp;
    tmp.reserve(nlist);
    for (int i = 0; i < nlist; ++i) tmp.emplace_back(dist_to_cent[i], i);
    std::nth_element(tmp.begin(), tmp.begin() + nprobe, tmp.end());
    for (int i = 0; i < nprobe; ++i) probe_ids[i] = tmp[i].second;

    // 3. 遍历这些簇内的所有向量，精确计算距离，维护大小为 k 的最大堆
    std::priority_queue<std::pair<float, uint32_t>> pq;   // 存储 (距离, id)，最大堆（栈顶距离最大）
    for (int cid : probe_ids) {
        int start = inv.offsets[cid];
        int end = inv.offsets[cid + 1];
        for (int pos = start; pos < end; ++pos) {
            uint32_t vid = static_cast<uint32_t>(inv.ids[pos]);
            const float* vec = base + vid * vecdim;
            float dist = get_dis_f96(query, vec, vecdim);
            if (pq.size() < k) {
                pq.emplace(dist, vid);
            } else if (dist < pq.top().first) {
                pq.pop();
                pq.emplace(dist, vid);
            }
        }
    }
    return pq;
}