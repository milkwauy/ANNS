#pragma once
#include <immintrin.h>  // AVX / AVX2 指令集
#include <vector>

// 封装 8 个 float32 的 SIMD 向量
struct simd8float32 {
    __m256 data;  // 256 位寄存器，存储 8 个 float

     // 默认构造函数 -> 全部初始化为 0
    simd8float32() {
        data = _mm256_setzero_ps();
    }

    // 从普通数组加载 8 个 float
    explicit simd8float32(const float* x) {
        data = _mm256_loadu_ps(x);  // 非对齐安全加载
    }
    //从vector加载8个float
    explicit simd8float32(const std::vector<float>& vec, size_t offset) {
        data = _mm256_loadu_ps(vec.data() + offset);  // 非对齐安全加载
    }

    // 乘法运算
    inline simd8float32 operator*(const simd8float32& other) const {
        simd8float32 result;
        result.data = _mm256_mul_ps(this->data, other.data);
        return result;
    }

    // 加法运算
    inline simd8float32 operator+(const simd8float32& other) const {
        simd8float32 result;
        result.data = _mm256_add_ps(this->data, other.data);
        return result;
    }

    // 加法赋值
    inline simd8float32& operator+=(const simd8float32& other) {
        data = _mm256_add_ps(data, other.data);
        return *this;
    }

    // 乘法赋值
    inline simd8float32& operator*=(const simd8float32& other) {
        data = _mm256_mul_ps(data, other.data);
        return *this;
    }

    // 减法运算
    inline simd8float32 operator-(const simd8float32& other) const {
        simd8float32 result;
        result.data = _mm256_sub_ps(this->data, other.data);
        return result;
    }

    // 减法赋值
    inline simd8float32& operator-=(const simd8float32& other) {
        data = _mm256_sub_ps(data, other.data);
        return *this;
    }
    
    // 水平累加 8 个 float 得到标量
    inline float sum8() const {
        // 拆成两个 128 位寄存器
        __m128 low  = _mm256_castps256_ps128(data);       // 前 4 个 float
        __m128 high = _mm256_extractf128_ps(data, 1);    // 后 4 个 float
        __m128 sum128 = _mm_add_ps(low, high);           // 低 + 高
        // 水平累加 4 个元素
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        return _mm_cvtss_f32(sum128);
    }

   
};

//计算8维欧式距离dis=sum((a[i]-b[i])^2)
inline float distance(const simd8float32& a, const simd8float32& b) {
    simd8float32 diff = a - b;  // 计算差值
    simd8float32 sq = diff * diff;  // 计算平方
    return sq.sum8();  // 平方后返回
}

// ========== 高层距离函数（全维度，要求维度是 8 的倍数） ==========

// 指针版本
inline float simd_distance(const float* a, const float* b, int dim) {
    int n_chunks = dim / 8;
    simd8float32 sum;
    for (int i = 0; i < n_chunks; ++i) {
        simd8float32 va(a + i * 8);
        simd8float32 vb(b + i * 8);
        simd8float32 diff = va - vb;
        sum += diff * diff;
    }
    return sum.sum8();
}

// vector 版本（自动获取维度）
inline float simd_distance(const std::vector<float>& a, const std::vector<float>& b) {
    // 假定 a.size() == b.size() 且为 8 的倍数
    return simd_distance(a.data(), b.data(), static_cast<int>(a.size()));
}

// 可选：保留旧名称 get_dis / get_dis_f96 作为别名，方便过渡
inline float get_dis(const std::vector<float>& a, const std::vector<float>& b) {
    return simd_distance(a, b);
}
inline float get_dis_f96(const float* a, const float* b, int dim = 96) {
    return simd_distance(a, b, dim);
}

