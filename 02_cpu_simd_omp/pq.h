#pragma once
#include <vector>
#include <queue>
#include <fstream>
#include <string>
#include <chrono>
#include <atomic>
#include <iostream>
#include "kmeans.h"
#include <omp.h>

using namespace std;

// ========== 全局统计变量（线程安全） ==========
inline std::atomic<int64_t>& get_lut_total_us() {
    static std::atomic<int64_t> total(0);
    return total;
}
inline std::atomic<int>& get_lut_call_count() {
    static std::atomic<int> count(0);
    return count;
}

// 自动输出平均时间的辅助类（程序正常退出时调用）
struct LutStatsPrinter {
    ~LutStatsPrinter() {
        int64_t total = get_lut_total_us().load();
        int count = get_lut_call_count().load();
        if (count > 0) {
            double avg = static_cast<double>(total) / count;
            std::cout << "[PQ] Average build_lut time: " << avg << " us over " << count << " calls" << std::endl;
        }
    }
};
static LutStatsPrinter lut_stats_printer;

// 显式打印函数（可在 main 中调用，推荐）
inline void print_lut_stats() {
    int64_t total = get_lut_total_us().load();
    int count = get_lut_call_count().load();
    if (count > 0) {
        double avg = static_cast<double>(total) / count;
        std::cout << "[PQ] Average build_lut time: " << avg << " us over " << count << " calls" << std::endl;
    } else {
        std::cout << "[PQ] No build_lut calls recorded." << std::endl;
    }
}

// ========== 距离函数（8维专用） ==========
inline float get_dis_f(const float* a, const float* b) {
    simd8float32 va(a), vb(b);
    return distance(va, vb);
}

// ========== 划分数据集 ==========
inline vector<vector<vector<float>>> partition_base(float* base, size_t base_number = 100000, size_t vecdim = 96) {
    vector<vector<vector<float>>> subspaces(12, vector<vector<float>>(100000, vector<float>(8, 0.0f)));
    for (int i = 0; i < 12; ++i) {
        for (size_t j = 0; j < base_number; ++j) {
            for (int k = 0; k < 8; ++k) {
                subspaces[i][j][k] = base[j * vecdim + i * 8 + k];
            }
        }
    }
    return subspaces;
}

// ========== 训练码本 ==========
inline void get_centroids(const vector<vector<vector<float>>>& subspaces, float* codebook, int k = 256, int max_iters = 20) {
    vector<vector<vector<float>>> centroids_set(12, vector<vector<float>>(256, vector<float>(8)));
    for (int i = 0; i < 12; ++i) {
        centroids_set[i] = kmeans(subspaces[i], k, max_iters);
    }
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 256; ++j) {
            for (int h = 0; h < 8; ++h) {
                codebook[i * 256 * 8 + j * 8 + h] = centroids_set[i][j][h];
            }
        }
    }
}

inline void create_and_save_codebooks(const vector<vector<vector<float>>>& subspaces, int k = 256, int max_iters = 20) {
    const int M = 12, d_sub = 8;
    const char* filepath = "../files/codebooks.fbin";
    std::ifstream test(filepath, std::ios::binary);
    if (test.good()) {
        test.close();
        return;
    }
    test.close();
    float* codebook = new float[M * k * d_sub];
    get_centroids(subspaces, codebook, k, max_iters);
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        delete[] codebook;
        throw std::runtime_error("无法创建文件: ./files/codebooks.fbin");
    }
    int n = M * k;
    int d = d_sub;
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&d), sizeof(int));
    size_t num_floats = M * k * d_sub;
    ofs.write(reinterpret_cast<const char*>(codebook), num_floats * sizeof(float));
    ofs.close();
    delete[] codebook;
}

// ========== 编码 base 向量 ==========
inline uint8_t* encode_base(const float* base, const float* codebooks, size_t base_number = 100000, size_t vecdim = 96) {
    const int M = 12, k = 256, d_sub = 8;
    uint8_t* encoded_base = new uint8_t[base_number * M];
    for (size_t i = 0; i < base_number; ++i) {
        const float* vec = base + i * vecdim;
        uint8_t* code = encoded_base + i * M;
        for (int m = 0; m < M; ++m) {
            const float* subvec = vec + m * d_sub;
            const float* centers = codebooks + (m * k) * d_sub;
            int best_idx = 0;
            float best_dist = get_dis_f(subvec, centers);
            for (int j = 1; j < k; ++j) {
                float dist = get_dis_f(subvec, centers + j * d_sub);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_idx = j;
                }
            }
            code[m] = static_cast<uint8_t>(best_idx);
        }
    }
    return encoded_base;
}

inline void create_and_save_encoded_base(const float* base, const float* codebooks, size_t base_number = 100000, size_t vecdim = 96) {
    const char* filepath = "../files/DEEP100k.base.100k.pq_codes.bin";
    std::ifstream test(filepath, std::ios::binary);
    if (test.good()) {
        test.close();
        return;
    }
    test.close();
    uint8_t* encoded_base = encode_base(base, codebooks, base_number, vecdim);
    std::ofstream ofs(filepath, std::ios::binary);
    if (!ofs) {
        delete[] encoded_base;
        throw std::runtime_error("无法创建文件: ./files/encoded_base.bin");
    }
    int n = static_cast<int>(base_number);
    int d = 12;
    ofs.write(reinterpret_cast<const char*>(&n), sizeof(int));
    ofs.write(reinterpret_cast<const char*>(&d), sizeof(int));
    size_t num_bytes = base_number * d;
    ofs.write(reinterpret_cast<const char*>(encoded_base), num_bytes * sizeof(uint8_t));
    ofs.close();
    delete[] encoded_base;
}

// ========== 构建 LUT（内部计时） ==========
inline float* build_lut(const float* query, const float* codebooks) {
    const int M = 12, k = 256, d_sub = 8;
    float* lut = new float[M * k];
    //#pragma omp parallel for
    for (int m = 0; m < M; ++m) {
        const float* q_sub = query + m * d_sub;
        const float* centers = codebooks + (m * k) * d_sub;
        //#pragma omp parallel for
        for (int j = 0; j < k; ++j) {
            const float* c_sub = centers + j * d_sub;
            lut[m * k + j] = get_dis_f(q_sub, c_sub);
        }
    }
    return lut;
}

// ========== 粗排：PQ 近似距离，返回 top-P 候选，同时统计 LUT 构建时间 ==========
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_rough(const uint8_t* encoded_base, const float* query, const float* codebooks,
                size_t base_number, size_t P) {
    const int M = 12, k = 256;

    // 计时 build_lut
    auto start = std::chrono::high_resolution_clock::now();
    float* lut = build_lut(query, codebooks);
    auto end = std::chrono::high_resolution_clock::now();
    auto elapsed_us = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    get_lut_total_us() += elapsed_us;
    get_lut_call_count()++;

    // 粗排扫描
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

// ========== 精排：精确距离计算 ==========
inline std::priority_queue<std::pair<float, uint32_t>>
pq_search_refine(const std::priority_queue<std::pair<float, uint32_t>>& rough_candidates,
                 const float* query, const float* base, size_t k) {
    std::vector<uint32_t> ids;
    auto temp = rough_candidates;
    while (!temp.empty()) {
        ids.push_back(temp.top().second);
        temp.pop();
    }
    const int M = 12, d_sub = 8;
    std::vector<std::pair<float, uint32_t>> exact;
    exact.reserve(ids.size());
    for (uint32_t id : ids) {
        const float* vec = base + id * 96;
        float dist = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* q_sub = query + m * d_sub;
            const float* v_sub = vec + m * d_sub;
            dist += get_dis_f(q_sub, v_sub);
        }
        exact.emplace_back(dist, id);
    }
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