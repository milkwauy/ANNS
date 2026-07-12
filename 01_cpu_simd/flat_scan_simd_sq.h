#pragma once
#include "simd32uint8.h"
#include <queue>
#include <cassert>
#include <cstdint>

// 计算两个 uint8 向量之间的 L2 平方和（非对称距离）
// 使用 simd32uint8 加速，每次处理 32 个字节
inline uint32_t l2_squared_u8(const uint8_t* a, const uint8_t* b, size_t dim) {
    size_t i = 0;
    uint32_t sum = 0;
    // 一次处理 32 个字节（对齐或非对齐均可）
    for (; i + 32 <= dim; i += 32) {
        simd32uint8 va(a + i);
        simd32uint8 vb(b + i);
        sum += va.l2_squared(vb);
    }
    // 处理剩余不足 32 字节的部分（标量）
    for (; i < dim; ++i) {
        int32_t diff = static_cast<int32_t>(a[i]) - static_cast<int32_t>(b[i]);
        sum += diff * diff;
    }
    return sum;
}

// 针对 uint8 底库的 flat 扫描搜索，返回前 k 个最小距离的索引及其距离
// base     : 底库向量数据，布局为 [N][dim] 的 uint8 数组
// query    : 单个查询向量，dim 维 uint8 数组
// base_num : 底库中向量的数量
// dim      : 向量维度
// k        : 需要返回的近邻数量
// 返回值   : 最大堆（队首是第 k 近的距离），元素为 <距离, 索引>，距离为 float 类型
inline std::priority_queue<std::pair<float, uint32_t>>
flat_search_simd_sq(const uint8_t* base, const uint8_t* query,
                  size_t base_num, size_t dim, size_t k) {
    // 可选：断言维度是 32 的倍数以获得最佳性能，但不是必须
    assert(dim % 32 == 0);

    // 使用最大堆存储最小的 k 个距离，堆顶是当前第 k 大的元素
    std::priority_queue<std::pair<float, uint32_t>> pq;

    for (uint32_t i = 0; i < base_num; ++i) {
        const uint8_t* base_vec = base + i * dim;
        uint32_t dist_sq = l2_squared_u8(base_vec, query, dim);
        float dist = static_cast<float>(dist_sq); // 转为 float 与接口兼容

        if (pq.size() < k) {
            pq.emplace(dist, i);
        } else {
            // 如果当前距离小于堆顶（最大距离），则替换
            if (dist < pq.top().first) {
                pq.pop();
                pq.emplace(dist, i);
            }
        }
    }

    return pq;
}