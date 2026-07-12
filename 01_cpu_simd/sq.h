#pragma once
#include "simd8float32.h"
#include "simd32uint8.h"
#include "sq_f32_to_u8.h"
#include <queue>
#include <cassert>
#include <cstdint>
#include <queue>
#include <vector>

//计算两个uint8_t向量欧式距离的函数，使用simd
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

//粗排函数，先在uint8的数据集中找到p个满足要求的候选点，p一般设置为k的10~50倍，p越大性能越差但召回率越高
inline std::priority_queue<std::pair<float, uint32_t>> sq_search_rough(
    const uint8_t* base_u8, 
    const uint8_t* query_8,
    size_t base_u8_num, 
    size_t dim, 
    size_t p)
    {
        assert(dim % 32 == 0);
        std::priority_queue<std::pair<float, uint32_t>> rough_result;

        for(int i=0; i<base_u8_num; ++i) {
            const uint8_t* base_vec = base_u8 + i * dim;
            uint32_t dist_sq = l2_squared_u8(base_vec, query_8, dim);
            float dist = static_cast<float>(dist_sq); // 转为 float 与接口兼容

            if (rough_result.size() < p) {
                rough_result.emplace(dist, i);
            } else {
                if (dist < rough_result.top().first) {
                    rough_result.pop();
                    rough_result.emplace(dist, i);
                }
            }
        }
        return rough_result;
    };

//精排函数，输入粗排得到的p个候选点，在原始float数据集中计算这p个候选点与查询点的欧式距离，返回前k个最小距离的索引及其距离
inline std::priority_queue<std::pair<float, uint32_t>> sq_search_refine(
    const float* base_f32, 
    const float* query_f32,
    const std::priority_queue<std::pair<float, uint32_t>>& rough_result,
    size_t dim, 
    size_t k)
    {
        assert(dim % 8 == 0);

        std::priority_queue<std::pair<float, uint32_t>> refine_result;

        auto temp = rough_result;
        while (!temp.empty()) { 
            auto current = temp.top();
            temp.pop();
            uint32_t idx = current.second;
            const float* base_vec = base_f32 + idx * dim;

            //使用simd32float32计算内积距离
            simd8float32 sum;
            for(int d = 0; d < dim; d += 8) {
                simd8float32 s1(base_vec + d);          // 底库向量段
                simd8float32 s2(query_f32 + d);         // 查询向量段
                simd8float32 m = s1 * s2;               // 并行乘法
                sum += m;                               // 累积乘积
            }
            float dis = 1.0f - sum.sum8(); // 水平累加得到距离标量

            //维护 refine_result 队列，保持前 k 个最小距离
            if (refine_result.size() < k) { 
                refine_result.emplace(dis, idx);
            } else {
                if (dis < refine_result.top().first) {
                    refine_result.pop();
                    refine_result.emplace(dis, idx);
                }
            }
        }
        return refine_result;
    };