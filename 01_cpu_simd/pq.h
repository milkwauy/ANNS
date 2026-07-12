#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include "kmeans.h"
#include <omp.h>
using namespace std;

// get_dis_f is provided by simd8float32.h (from IVF) with signature:
//   float get_dis_f(const float* a, const float* b, int dim = 96)
// PQ always uses 8-dim subvectors, so we call get_dis_f(a, b, 8)

//划分base数据集的函数，输入base数据集，划分成12个子空间，每个子空间的维度为8,每个子空间有base_number条数据
inline vector<vector<vector<float>>> partition_base(float* base, size_t base_number=100000, size_t vecdim=96){
    //所有子空间的集合，12个子空间，每个子空间有base_number条数据，每条数据的维度为8，初始化为0
    vector<vector<vector<float>>> subspaces(12, vector<vector<float>>(100000, vector<float>(8, 0.0f)));

    for(int i = 0; i < 12; ++i){
        for(int j = 0; j < base_number; ++j){
            for(int k = 0; k < 8; ++k){
                subspaces[i][j][k] = base[j*vecdim + i*8 + k];
            }
        }
    }
    return subspaces;
}

//对subspaces中的每个子空间进行kmeans聚类，得到每个子空间的256个中心点，每个中心点的维度为8
inline void get_centroids(const vector<vector<vector<float>>>& subspaces, float* codebook,int k=256, int max_iters=20){
    vector<vector<vector<float>>> centroids_set(12, vector<vector<float>>(256, vector<float>(8)));

    for(int i = 0; i < 12; ++i){
        centroids_set[i] = kmeans(subspaces[i], k, max_iters);
    }

    for(int i = 0; i < 12; ++i){
        for(int j = 0; j < 256; ++j){
            for(int h = 0; h < 8; ++h){
                codebook[i*256*8 + j*8 + h] = centroids_set[i][j][h];
            }
        }
    }

}

inline void create_and_save_codebooks(const vector<vector<vector<float>>>& subspaces,int k = 256,int max_iters = 20) {
    const int M = 12;
    const int d_sub = 8;
    const char* filepath = "../files/codebooks.fbin";
    
    // 检查文件是否已经存在
    std::ifstream test(filepath, std::ios::binary);
    if (test.good()) {
        // 文件已存在，跳过创建
        test.close();
        return;
    }
    test.close();
    
    // 分配连续内存
    float* codebook = new float[M * k * d_sub];
    
    // 填充码本（由 get_centroids 完成）
    get_centroids(subspaces, codebook, k, max_iters);
    
    // 写入文件（二进制格式，带文件头）
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        delete[] codebook;
        throw std::runtime_error("无法创建文件: ./files/codebooks.fbin");
    }
    
    // 写入头部：n = M * k（中心总数），d = d_sub（每个中心的维度）
    int n = M * k;   // 12 * 256 = 3072
    int d = d_sub;   // 8
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&d), sizeof(int));
    
    // 写入码本数据
    size_t num_floats = M * k * d_sub;
    ofs.write(reinterpret_cast<const char*>(codebook), num_floats * sizeof(float));
    ofs.close();
    
    delete[] codebook;
}

/*--------------------------------------------------------------------------------------------------*/
inline uint8_t* encode_base(const float* base, const float* codebooks, size_t base_number=100000, size_t vecdim=96){
    const int M = 12;
    const int k = 256;
    const int d_sub = 8;

    uint8_t* encoded_base = new uint8_t[base_number * M];
   

    for(size_t i = 0; i < base_number; ++i){
        const float* vec = base + i * vecdim;
        uint8_t* code = encoded_base + i * M;
        for(int m = 0; m < M; ++m){
            const float* subvec = vec + m * d_sub;
            const float* centers = codebooks + (m * k) * d_sub;
            int best_idx = 0;
            float best_dist = get_dis_f(subvec, centers, 8); // 使用指针版本的距离函数
            for(int j = 1; j < k; ++j){
                float dist = get_dis_f(subvec, centers + j * d_sub, 8);
                if(dist < best_dist){
                    best_dist = dist;
                    best_idx = j;
                }
            }
            code[m] = static_cast<uint8_t>(best_idx);
        }
    }

   

    return encoded_base;
}

inline void create_and_save_encoded_base(const float* base, const float* codebooks, size_t base_number=100000, size_t vecdim=96) {
    const char* filepath = "../files/DEEP100k.base.100k.pq_codes.bin";
    
    // 检查文件是否已经存在
    std::ifstream test(filepath, std::ios::binary);
    if (test.good()) {
        // 文件已存在，跳过创建
        test.close();
        return;
    }
    test.close();
    
    uint8_t* encoded_base = encode_base(base, codebooks, base_number, vecdim);
    
    // 写入文件（二进制格式，带文件头）
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        delete[] encoded_base;
        throw std::runtime_error("无法创建文件: ./files/encoded_base.bin");
    }
    
    // 写入头部：n = base_number（数据总数），d = M（每条数据的编码维度）
    int n = base_number; // 100000
    int d = 12;          // M
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&d), sizeof(int));
    
    // 写入编码后的数据
    size_t num_bytes = base_number * d; // 每条数据12个uint8_t
    ofs.write(reinterpret_cast<const char*>(encoded_base), num_bytes * sizeof(uint8_t));
    ofs.close();
    
    delete[] encoded_base;
}

/*--------------------------------------------------------------------------------------------------*/
//为每个query向量构建LUT，LUT的维度为M*k，每个元素是query向量与codebooks中对应中心点的距离
inline float* build_lut(const float* query, const float* codebooks){
    const int M = 12; // 子空间数量
    const int k = 256; // 每个子空间的中心点数量
    const int d_sub = 8; // 每个子空间的维度

    float* lut = new float[M * k]; // LUT的大小为M*k

   // #pragma omp parallel for
    for(int m = 0; m < M; ++m){
        const float* q_sub = query + m * d_sub;
        const float* centers = codebooks + (m * k) * d_sub;
        //#pragma omp parallel for
        for(int j = 0; j < k; ++j){
            const float* c_sub = centers + j * d_sub;
            lut[m*k + j] = get_dis_f(q_sub, c_sub, 8);
        }
    }
    return lut;
}

// 粗排：使用 PQ 近似距离，返回 top-P 个候选 (近似距离, id)
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_rough(const uint8_t* encoded_base, const float* query, const float* codebooks,
                size_t base_number, size_t P) {
    const int M = 12, k = 256;
    float* lut = build_lut(query, codebooks);

    // 最大堆：存储 (距离, id)，堆顶为当前最大距离，用于淘汰
    std::priority_queue<std::pair<float, uint32_t>> pq;

    for (size_t i = 0; i < base_number; ++i) {
        float dist = 0.0f;
        for (int m = 0; m < M; ++m) {
            uint8_t code = encoded_base[i * M + m];
            dist += lut[m * k + code];
        }
        if (pq.size() < P) {
            pq.emplace(dist, i);
        } else if (dist < pq.top().first) {
            pq.pop();
            pq.emplace(dist, i);
        }
    }
    delete[] lut;
    return pq;
}

// 精排：对粗排候选集进行精确距离计算，返回 top-k 个结果
// 返回值类型与原来 pq_search 完全相同（最大堆）
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_refine(const std::priority_queue<std::pair<float, uint32_t>>& rough_candidates,
                 const float* query, const float* base, size_t k) {
    // 提取所有候选 id
    std::vector<uint32_t> ids;
    auto temp = rough_candidates;   // 拷贝，不破坏原堆
    while (!temp.empty()) {
        ids.push_back(temp.top().second);
        temp.pop();
    }

    // 精确计算每个候选的距离（平方欧氏距离），使用 SIMD 加速
    std::vector<std::pair<float, uint32_t>> exact;
    exact.reserve(ids.size());
    const int M = 12;       // 子空间数
    const int d_sub = 8;    // 子空间维度
    for (uint32_t id : ids) {
        const float* vec = base + id * 96;
        float dist = 0.0f;
        // 将96维分成12个8维块，每个块用 get_dis_f 计算平方欧氏距离并累加
        for (int m = 0; m < M; ++m) {
            const float* q_sub = query + m * d_sub;
            const float* v_sub = vec + m * d_sub;
            dist += get_dis_f(q_sub, v_sub, 8);
        }
        exact.emplace_back(dist, id);
    }

    // 用最大堆选出 top-k 个最小距离
    std::priority_queue<std::pair<float, uint32_t>> pq;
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