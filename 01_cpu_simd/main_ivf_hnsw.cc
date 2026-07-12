/// SIMD + IVF + HNSW
/// IVF coarse clustering + per-cluster HNSW fine index
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include "ivf.h"
#include "ivf_hnsw.h"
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
    test_number = 2000;
    const size_t k = 10;

    // IVF centroids
    std::vector<std::vector<float>> centroids;
    load_centroids(centroids);
    if (centroids.empty()) {
        centroids = get_centroids(base, base_number, vecdim, 100, 30);
        save_centroids(centroids);
    }
    std::cout << "centroids loaded: " << centroids.size() << " x " << centroids[0].size() << std::endl;

    // IVF inverted lists
    InvLists inv;
    load_invlists(inv);
    if (inv.ids == nullptr) {
        build_invlists(inv, centroids, base, base_number, vecdim);
        save_invlists(inv);
    }
    std::cout << "invlists built: nlist=" << inv.nlist << ", total ids=" << inv.offsets[inv.nlist] << std::endl;

    // IVF+HNSW index
    IVF_HNSW ivf_hnsw;
    load_ivf_hnsw(ivf_hnsw, "../files/ivf_hnsw");
    if (ivf_hnsw.indices.empty()) {
        build_ivf_hnsw(ivf_hnsw, inv, base, base_number, vecdim, 16, 150, 50);
        save_ivf_hnsw(ivf_hnsw, "../files/ivf_hnsw");
    }
    std::cout << "ivf_hnsw loaded: nlist=" << ivf_hnsw.nlist << ", M=" << ivf_hnsw.M << std::endl;

    const int nprobe = 20;
    const int ef_search = 50;
    std::vector<SearchResult> results(test_number);

    for (int i = 0; i < test_number; ++i) {
        const unsigned long Converter = 1000 * 1000;
        struct timeval val;
        gettimeofday(&val, NULL);

        auto res = ivf_hnsw_search(test_query + i * vecdim, centroids, ivf_hnsw, k, nprobe, ef_search);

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
    std::cout << "[SIMD+IVF+HNSW] average recall: " << avg_recall / test_number << "\n";
    std::cout << "[SIMD+IVF+HNSW] average latency (us): " << avg_latency / test_number << "\n";
    free_ivf_hnsw(ivf_hnsw);
    free_invlists(inv);
    delete[] test_query; delete[] test_gt; delete[] base;
    return 0;
}
