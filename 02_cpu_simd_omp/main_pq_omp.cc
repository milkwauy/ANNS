/// PQ + SIMD + OpenMP
/// Product Quantization with SIMD lookup + OpenMP parallel queries
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <omp.h>
#include "pq.h"
#include "simd8float32.h"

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
    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "../anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);

    // Build/load PQ codebooks and encoded base
    auto subspaces = partition_base(base, base_number, vecdim);
    create_and_save_codebooks(subspaces);
    size_t codebook_size = 0, codebook_dim = 0;
    auto codebooks = LoadData<float>("../files/codebooks.fbin", codebook_size, codebook_dim);
    create_and_save_encoded_base(base, codebooks);
    size_t encoded_base_number = 0, encoded_base_dim = 0;
    auto encoded_base = LoadData<uint8_t>("../files/DEEP100k.base.100k.pq_codes.bin", encoded_base_number, encoded_base_dim);

    test_number = 2000;
    const size_t k = 10;
    const int num_threads = 4;
    omp_set_num_threads(num_threads);

    std::vector<SearchResult> results(test_number);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        auto rough = pq_search_rough(encoded_base, test_query + i * vecdim, codebooks, base_number, 1000 * k);
        auto res = pq_search_refine(rough, test_query + i * vecdim, base, k);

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
    std::cout << "[PQ+SIMD+OMP] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[PQ+SIMD+OMP] average latency (us): " << avg_latency / test_number << "\n";
    delete[] test_query; delete[] test_gt; delete[] base;
    delete[] codebooks; delete[] encoded_base;
    return 0;
}
