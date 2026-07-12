#pragma once

#include <fstream>
#include <vector>
#include <cstdint>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <algorithm>


namespace sq {

// 检查文件是否存在
inline bool file_exists(const std::string& path) {
    return std::filesystem::exists(path);
}

// 将单个 float32 向量（范围 [-1,1]）量化为 uint8 向量
inline void quantize_vector(const float* src, uint8_t* dst, int dim) {
    const float scale = 127.5f;      // (255 - 0) / (1 - (-1)) = 127.5
    const float offset = 1.0f;       // 将 [-1,1] 移到 [0,2]
    for (int i = 0; i < dim; ++i) {
        float val = (src[i] + offset) * scale;  // 映射到 [0, 255]
        int int_val = static_cast<int>(std::round(val));
        dst[i] = static_cast<uint8_t>(std::clamp(int_val, 0, 255));
    }
}

// 读取 .fbin 文件（格式：int32 N, int32 D, 然后 N*D 个 float32）
inline bool read_fbin(const std::string& path, std::vector<float>& data, int& N, int& D) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "[SQ] Error: cannot open " << path << std::endl;
        return false;
    }
    in.read(reinterpret_cast<char*>(&N), sizeof(int));
    in.read(reinterpret_cast<char*>(&D), sizeof(int));
    data.resize(N * D);
    in.read(reinterpret_cast<char*>(data.data()), N * D * sizeof(float));
    return in.good();
}

// 保存 uint8 数据为自定义二进制文件（格式：int32 N, int32 D, 然后 N*D 个 uint8）
inline bool save_u8(const std::string& path, const std::vector<uint8_t>& data, int N, int D) {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(&N), sizeof(int));
    out.write(reinterpret_cast<const char*>(&D), sizeof(int));
    out.write(reinterpret_cast<const char*>(data.data()), N * D * sizeof(uint8_t));
    return out.good();
}

// 核心函数：将原始 .fbin 文件转换为 uint8 量化文件，保存在 files/ 文件夹下
// 如果输出文件已存在，则自动跳过处理（避免重复）
// 返回 true 表示成功或已存在，false 表示失败
inline bool process_sq_quantization(const std::string& input_fbin_path, 
                                    const std::string& output_folder = "files") {
    // 1. 确保输出文件夹存在
    std::filesystem::create_directories(output_folder);
    
    // 2. 生成输出文件名
    std::filesystem::path in_path(input_fbin_path);
    std::string basename = in_path.stem().string();          // 例如 "DEEP100K.base.100k"
    std::string out_filename = basename + "_sq_u8.bin";
    std::string out_path = (std::filesystem::path(output_folder) / out_filename).string();
    
    // 3. 如果输出文件已经存在，直接跳过
    if (file_exists(out_path)) {
        std::cout << "[SQ] Output already exists: " << out_path << ", skipping." << std::endl;
        return true;
    }
    
    // 4. 读取原始 .fbin 数据
    std::vector<float> float_data;
    int N, D;
    if (!read_fbin(input_fbin_path, float_data, N, D)) {
        std::cerr << "[SQ] Failed to read " << input_fbin_path << std::endl;
        return false;
    }
    
    std::cout << "[SQ] Loaded " << N << " vectors, dim = " << D << " from " << input_fbin_path << std::endl;
    
    // 5. 量化全部数据
    std::vector<uint8_t> uint8_data(N * D);
    for (int i = 0; i < N; ++i) {
        quantize_vector(&float_data[i * D], &uint8_data[i * D], D);
    }
    
    // 6. 保存量化结果
    if (!save_u8(out_path, uint8_data, N, D)) {
        std::cerr << "[SQ] Failed to save to " << out_path << std::endl;
        return false;
    }
    
    std::cout << "[SQ] Saved quantized data (" << N * D << " uint8) to " << out_path << std::endl;
    return true;
}

} // namespace sq