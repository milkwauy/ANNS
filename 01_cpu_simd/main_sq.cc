/// SIMD + SQ (Scalar Quantization)
/// Pure uint8 flat scan using SIMD — direct uint8 search, no two-stage refine
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include "sq_f32_to_u8.h"
#include "flat_scan_simd_sq.h"

template<typename T>
T *LoadData(std::string data_path, size_t& n, size_t& d) {
    std::ifstream fin;
    fin.open(data_path, std::ios::in | std::ios::binary);
    fin.read((char*)&n, 4);
    fin.read((char*)&d, 4);
    T* data = new T[n * d];
    int sz = sizeof(T);
    for (int i = 0; i < n; ++i) {
        fin.read(((char*)data + i * d * sz), d * sz);
    }
    fin.close();
    std::cerr << "load data " << data_path << "\n";
    std::cerr << "dimension: " << d << "  number:" << n << "  size_per_element:" << sizeof(T) << "\n";
    return data;
}

struct SearchResult { float recall; int64_t latency; };

int main(int argc, char *argv[]) {
    // Process SQ quantization (skips if already exists)
    sq::process_sq_quantization("../anndata/DEEP100K.base.100k.fbin", "../files");
    sq::process_sq_quantization("../anndata/DEEP100K.query.fbin", "../files");

    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "../anndata/";
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    vecdim = 96; base_number = 100000;

    // Load quantized uint8 data
    size_t base_u8_n = 0, base_u8_d = 0;
    size_t query_u8_n = 0, query_u8_d = 0;
    auto base_u8 = LoadData<uint8_t>("../files/DEEP100K.base.100k_sq_u8.bin", base_u8_n, base_u8_d);
    auto query_u8 = LoadData<uint8_t>("../files/DEEP100K.query_sq_u8.bin", query_u8_n, query_u8_d);

    test_number = 2000;
    const size_t k = 10;
    std::vector<SearchResult> results(test_number);

    for (int i = 0; i < test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        // Pure uint8 SIMD flat scan — no two-stage
        const uint8_t* query_ptr = query_u8 + i * vecdim;
        auto res = flat_search_simd_sq(base_u8, query_ptr, base_number, vecdim, k);

        struct timeval newVal;
        gettimeofday(&newVal, NULL);
        int64_t diff = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

        std::set<uint32_t> gtset;
        for (int j = 0; j < k; ++j) gtset.insert(test_gt[j + i * test_gt_d]);
        size_t acc = 0;
        while (res.size()) {
            if (gtset.find(res.top().second) != gtset.end()) ++acc;
            res.pop();
        }
        results[i] = {(float)acc / k, diff};
    }

    float avg_recall = 0, avg_latency = 0;
    for (int i = 0; i < test_number; ++i) {
        avg_recall += results[i].recall;
        avg_latency += results[i].latency;
    }
    std::cout << "[SIMD+SQ] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[SIMD+SQ] average latency (us): " << avg_latency / test_number << "\n";
    delete[] test_gt; delete[] base_u8; delete[] query_u8;
    return 0;
}
