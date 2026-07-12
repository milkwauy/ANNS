/// IVF + PQ + SIMD + OpenMP
/// IVF clustering + PQ rough (OpenMP inner) + SIMD refine + OpenMP outer queries
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <omp.h>
#include "ivf.h"
#include "ivf_pq.h"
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

    // PQ
    auto subspaces = partition_base(base, base_number, vecdim);
    create_and_save_codebooks(subspaces);
    size_t codebook_size = 0, codebook_dim = 0;
    auto codebooks = LoadData<float>("../files/codebooks.fbin", codebook_size, codebook_dim);
    create_and_save_encoded_base(base, codebooks);
    size_t encoded_base_number = 0, encoded_base_dim = 0;
    auto encoded_base = LoadData<uint8_t>("../files/DEEP100k.base.100k.pq_codes.bin", encoded_base_number, encoded_base_dim);

    // IVF
    std::vector<std::vector<float>> centroids;
    load_centroids(centroids);
    if (centroids.empty()) {
        centroids = get_centroids(base, base_number, vecdim, 100, 30);
        save_centroids(centroids);
    }
    InvLists inv;
    load_invlists(inv);
    if (inv.ids == nullptr) {
        build_invlists(inv, centroids, base, base_number, vecdim);
        save_invlists(inv);
    }

    test_number = 2000;
    const size_t k = 10;
    const int nprobe = 5;
    const int M = 12, k_sub = 256, d_sub = 8;
    const int num_threads = 4;
    const int inner_threads = 1;
    omp_set_num_threads(num_threads);

    std::vector<SearchResult> results(test_number);

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < (int)test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        const float* query = test_query + i * vecdim;
        auto rough = ivf_pq_search_rough_omp(query, centroids, inv,
            encoded_base, codebooks, M, k_sub, d_sub, nprobe, 10 * k, inner_threads);
        auto res = ivf_pq_search_refine(rough, query, base, vecdim, k);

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
    std::cout << "[IVF+PQ+SIMD+OMP] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[IVF+PQ+SIMD+OMP] average latency (us): " << avg_latency / test_number << "\n";
    free_invlists(inv);
    delete[] test_query; delete[] test_gt; delete[] base;
    delete[] codebooks; delete[] encoded_base;
    return 0;
}
