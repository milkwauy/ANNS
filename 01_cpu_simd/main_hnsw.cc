/// SIMD + HNSW (Hierarchical Navigable Small World)
/// HNSW graph-based index with hnswlib
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include "hnswlib/hnswlib/hnswlib.h"

using namespace hnswlib;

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
    test_number = 2000;
    const size_t k = 10;

    // Build or load HNSW index
    const int M = 16;
    const int ef_construction = 150;
    const int ef_search = 100;
    std::string index_path = "../files/hnsw.index";

    InnerProductSpace ipspace(vecdim);
    HierarchicalNSW<float> *appr_alg = nullptr;
    std::ifstream test_idx(index_path);
    if (test_idx.good()) {
        test_idx.close();
        appr_alg = new HierarchicalNSW<float>(&ipspace, index_path, false, 0, false);
    } else {
        test_idx.close();
        appr_alg = new HierarchicalNSW<float>(&ipspace, base_number, M, ef_construction);
        appr_alg->addPoint(base, 0);
        #pragma omp parallel for
        for (int i = 1; i < base_number; ++i) {
            appr_alg->addPoint(base + 1ll * vecdim * i, i);
        }
        appr_alg->saveIndex(index_path);
    }
    appr_alg->setEf(ef_search);
    std::cout << "HNSW index ready: M=" << M << ", ef_search=" << ef_search << std::endl;

    std::vector<SearchResult> results(test_number);

    for (int i = 0; i < test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        auto res = appr_alg->searchKnn(test_query + i * vecdim, k);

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
    std::cout << "[SIMD+HNSW] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[SIMD+HNSW] average latency (us): " << avg_latency / test_number << "\n";
    delete appr_alg;
    delete[] test_query; delete[] test_gt; delete[] base;
    return 0;
}
