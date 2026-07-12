#pragma once
#include <immintrin.h>  // AVX2 指令集
#include <cstdint>

// 封装 32 个 uint8_t 的 SIMD 向量
struct simd32uint8 {
    __m256i data;  // 256 位寄存器，存储 32 个 uint8

    // 默认构造函数 -> 全部初始化为 0
    simd32uint8() {
        data = _mm256_setzero_si256();
    }

    // 从普通数组加载 32 个 uint8（非对齐）
    explicit simd32uint8(const uint8_t* x) {
        data = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    }

    // 从 __m256i 构造
    explicit simd32uint8(__m256i v) : data(v) {}

    // ========== 逐元素运算（注意溢出，通常用于差值） ==========
    // 减法 (a - b) -> 结果可能为负，建议使用时扩展成 16 位
    inline simd32uint8 operator-(const simd32uint8& other) const {
        // uint8 减法使用 _mm256_subs_epu8（无符号饱和减法）或普通减法
        // 普通减法: _mm256_sub_epi8，但结果会回绕。这里提供普通版本
        return simd32uint8(_mm256_sub_epi8(data, other.data));
    }

    // 加法 (a + b) -> 可能饱和
    inline simd32uint8 operator+(const simd32uint8& other) const {
        // 无符号饱和加法
        return simd32uint8(_mm256_adds_epu8(data, other.data));
    }

    // 乘法 (a * b) -> uint8 乘法容易溢出，提供两种选择：
    // 方法1：先扩展到 16 位，乘完再收缩（推荐用于距离平方）
    // 因此不直接提供 operator*，而是提供专门的平方累加函数

    // ========== L2 距离计算相关（核心） ==========
    // 计算差值并扩展为 16 位有符号整数，返回两个 __m256i（低16位和高16位）
    // 用于后续平方累加
    inline void diff_to_i16(const simd32uint8& other, __m256i& diff_low, __m256i& diff_high) const {
        // 扩展为 16 位有符号整数: _mm256_cvtepu8_epi16 需要 128 位输入
        // 因为 32 个 uint8 需要分成两个 128 位块
        __m128i a_low = _mm256_castsi256_si128(data);           // 低16个
        __m128i a_high = _mm256_extractf128_si256(data, 1);    // 高16个
        __m128i b_low = _mm256_castsi256_si128(other.data);
        __m128i b_high = _mm256_extractf128_si256(other.data, 1);

        __m256i a_low16 = _mm256_cvtepu8_epi16(a_low);    // 低16个扩展为16位
        __m256i a_high16 = _mm256_cvtepu8_epi16(a_high);  // 高16个扩展为16位
        __m256i b_low16 = _mm256_cvtepu8_epi16(b_low);
        __m256i b_high16 = _mm256_cvtepu8_epi16(b_high);

        diff_low = _mm256_sub_epi16(a_low16, b_low16);
        diff_high = _mm256_sub_epi16(a_high16, b_high16);
    }

    // 计算与另一个向量的 L2 平方和（非对称，用于 uint8 与 uint8）
    // 返回 32 位整数（平方和不会太大）
    inline uint32_t l2_squared(const simd32uint8& other) const {
        __m256i diff_low, diff_high;
        diff_to_i16(other, diff_low, diff_high);

        // 平方: diff * diff -> 16位乘法得到32位
        __m256i sq_low = _mm256_madd_epi16(diff_low, diff_low);   // 每对16位相乘并累加为32位
        __m256i sq_high = _mm256_madd_epi16(diff_high, diff_high);

        // 累加两个256位向量中的8个32位值
        __m256i sum = _mm256_add_epi32(sq_low, sq_high);
        // 水平求和（先交叉相加，再提取）
        __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extractf128_si256(sum, 1));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
        sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));
        return static_cast<uint32_t>(_mm_cvtsi128_si32(sum128));
    }

    // 水平累加所有 uint8 值（返回 32 位整数，避免溢出）
    inline uint32_t sum32() const {
        // 使用两次 _mm256_sad_epu8 (对16个字节求和) 效率更高
        __m256i sum64 = _mm256_sad_epu8(data, _mm256_setzero_si256());  // 得到4个64位和
        // 水平加
        __m128i sum128 = _mm_add_epi64(_mm256_castsi256_si128(sum64), _mm256_extractf128_si256(sum64, 1));
        sum128 = _mm_add_epi64(sum128, _mm_srli_si128(sum128, 8));
        return static_cast<uint32_t>(_mm_cvtsi128_si64(sum128));
    }

};