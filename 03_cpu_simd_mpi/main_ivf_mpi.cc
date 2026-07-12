/// IVF + SIMD + MPI
/// MPI-parallel IVF: distributed query processing
/// Compile: mpicxx -O3 -mavx2 -fopenmp -o main_ivf_mpi main_ivf_mpi.cc
/// Run: mpirun -np 4 ./main_ivf_mpi
#include <vector>
#include <cstring>
#include <string>
#include <iostream>
#include <fstream>
#include <set>
#include <sys/time.h>
#include <mpi.h>
#include "ivf.h"
#include "ivf_mpi.h"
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

struct SearchResult { float recall; long long latency; };

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    size_t test_number = 0, base_number = 0, test_gt_d = 0, vecdim = 0;
    std::string data_path = "../anndata/";
    auto test_query = LoadData<float>(data_path + "DEEP100K.query.fbin", test_number, vecdim);
    auto test_gt = LoadData<int>(data_path + "DEEP100K.gt.query.100k.top100.bin", test_number, test_gt_d);
    auto base = LoadData<float>(data_path + "DEEP100K.base.100k.fbin", base_number, vecdim);
    test_number = 2000;
    const size_t k = 10;
    const int nprobe = 20;

    // Load/broadcast centroids
    std::vector<std::vector<float>> centroids;
    if (rank == 0) load_centroids(centroids);
    int centroids_loaded = (int)(!centroids.empty());
    MPI_Bcast(&centroids_loaded, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!centroids_loaded) {
        if (rank == 0) std::cout << "Building centroids with MPI..." << std::endl;
        centroids = get_centroids_mpi(base, base_number, vecdim, 100, 30, MPI_COMM_WORLD);
        if (rank == 0) save_centroids(centroids);
    } else {
        int nlist, dim;
        if (rank == 0) { nlist = (int)centroids.size(); dim = (int)centroids[0].size(); }
        MPI_Bcast(&nlist, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&dim, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank != 0) centroids.resize(nlist, std::vector<float>(dim));
        for (int c = 0; c < nlist; ++c)
            MPI_Bcast(centroids[c].data(), dim, MPI_FLOAT, 0, MPI_COMM_WORLD);
    }

    // Load/broadcast inverted lists
    InvLists inv; inv.ids = nullptr;
    if (rank == 0) load_invlists(inv);
    int inv_loaded = (int)(inv.ids != nullptr);
    MPI_Bcast(&inv_loaded, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (!inv_loaded) {
        if (rank == 0) std::cout << "Building invlists with MPI..." << std::endl;
        build_invlists_mpi(inv, centroids, base, base_number, vecdim, MPI_COMM_WORLD);
        if (rank == 0) save_invlists(inv);
    } else {
        int nlist; unsigned long long total_vecs;
        if (rank == 0) { nlist = inv.nlist; total_vecs = (unsigned long long)inv.total_vecs; }
        MPI_Bcast(&nlist, 1, MPI_INT, 0, MPI_COMM_WORLD);
        MPI_Bcast(&total_vecs, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        if (rank != 0) { inv.nlist = nlist; inv.total_vecs = (size_t)total_vecs; inv.offsets = new int[nlist + 1]; }
        MPI_Bcast(inv.offsets, nlist + 1, MPI_INT, 0, MPI_COMM_WORLD);
        int ids_len = inv.offsets[nlist];
        if (rank != 0) inv.ids = new int[ids_len];
        MPI_Bcast(inv.ids, ids_len, MPI_INT, 0, MPI_COMM_WORLD);
    }

    // Distributed query processing
    size_t local_start = test_number * rank / world_size;
    size_t local_end = test_number * (rank + 1) / world_size;
    size_t local_n = local_end - local_start;

    std::vector<SearchResult> local_results(local_n);
    const unsigned long Converter = 1000 * 1000;

    for (size_t i = 0; i < local_n; ++i) {
        size_t global_i = local_start + i;
        struct timeval val;
        gettimeofday(&val, NULL);

        auto res = ivf_search_exact(test_query + global_i * vecdim, centroids, inv, base, vecdim, k, nprobe);

        struct timeval newVal;
        gettimeofday(&newVal, NULL);
        long long diff = (newVal.tv_sec * Converter + newVal.tv_usec) - (val.tv_sec * Converter + val.tv_usec);

        std::set<uint32_t> gtset;
        for (int j = 0; j < k; ++j) gtset.insert(test_gt[j + global_i * test_gt_d]);
        size_t acc = 0;
        while (res.size()) { if (gtset.find(res.top().second) != gtset.end()) ++acc; res.pop(); }
        local_results[i] = {(float)acc / k, diff};
    }

    // Gather results to rank 0
    std::vector<float> local_recalls(local_n), all_recalls;
    std::vector<long long> local_latencies(local_n), all_latencies;
    for (size_t i = 0; i < local_n; ++i) {
        local_recalls[i] = local_results[i].recall;
        local_latencies[i] = local_results[i].latency;
    }
    int my_n = (int)local_n;
    std::vector<int> all_n(world_size), displs(world_size, 0);
    MPI_Gather(&my_n, 1, MPI_INT, all_n.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        for (int i = 1; i < world_size; ++i) displs[i] = displs[i-1] + all_n[i-1];
        all_recalls.resize(test_number);
        all_latencies.resize(test_number);
    }
    MPI_Gatherv(local_recalls.data(), my_n, MPI_FLOAT, all_recalls.data(), all_n.data(), displs.data(), MPI_FLOAT, 0, MPI_COMM_WORLD);
    MPI_Gatherv(local_latencies.data(), my_n, MPI_LONG_LONG, all_latencies.data(), all_n.data(), displs.data(), MPI_LONG_LONG, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        float avg_recall = 0, avg_latency = 0;
        for (int i = 0; i < (int)test_number; ++i) {
            avg_recall += all_recalls[i];
            avg_latency += all_latencies[i];
        }
        std::cout << "[IVF+SIMD+MPI] average recall: " << avg_recall / test_number << "\n";
        std::cout << "[IVF+SIMD+MPI] average latency (us): " << avg_latency / test_number << "\n";
    }

    free_invlists(inv);
    delete[] test_query; delete[] test_gt; delete[] base;
    MPI_Finalize();
    return 0;
}
