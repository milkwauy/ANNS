#pragma once
#include "simd8float32.h"
#include <queue>
#include <cassert>
#include <cstdint>

std::priority_queue<std::pair<float, uint32_t> > flat_search_simd(float* base, float* query, size_t base_number, size_t vecdim, size_t k) {
    assert(vecdim % 8 == 0); //假设维度能被8整除
    
    std::priority_queue<std::pair<float, uint32_t> > q;

    //simd计算distance外层循环
    for(int i = 0; i < base_number; ++i) {
        simd8float32 sum;//累加器，8个float默认为0
        //simd计算distance内层循环
        for(int d = 0; d < vecdim; d += 8) {
            simd8float32 s1(base + i * vecdim + d); // 底库向量段
            simd8float32 s2(query + d);             // 查询向量段
            simd8float32 m = s1 * s2;               // 并行乘法
            sum += m;                               // 累积乘积
        }
        float dis = sum.sum8(); // 水平累加得到距离标量

         dis = 1.0f - dis; // 内积转换为距离

        q.push({dis, i}); // 距离和索引入队
        if(q.size() > k) {
            q.pop(); // 保持队列大小不超过k
        }else if(q.size() == k) {
            //当队列满了，且当前距离比队尾距离更小时，才入队
            if(dis < q.top().first) {
                q.push({dis, i});
                q.pop();
            }
        }
    } 
   
    return q;
}