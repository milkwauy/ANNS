#pragma once
#include <vector>
#include <string>
#include <chrono>
#include <random>
#include "simd8float32.h"
#include <numeric>
using namespace std;




// ==================== k-means++ 初始化 ====================
inline vector<vector<float>> initialize_centroids_kmeanspp(const vector<vector<float>>& data, int k) {
    int n = data.size();
    vector<vector<float>> centroids;
    centroids.reserve(k);

    unsigned seed = chrono::system_clock::now().time_since_epoch().count();
    mt19937 rng(seed);
    uniform_int_distribution<int> dist(0, n-1);

    // 1. 随机选第一个中心
    centroids.push_back(data[dist(rng)]);
    vector<float> min_dist_sq(n, 0.0f);

    for(int c = 1; c < k; ++c) {
        // 更新每个点到最近中心的最小距离平方
        for(int i = 0; i < n; ++i) {
            float d2 = get_dis(data[i], centroids.back());
            if(c == 1) min_dist_sq[i] = d2;
            else if(d2 < min_dist_sq[i]) min_dist_sq[i] = d2;
        }
        double sum = 0.0;
        for(float v : min_dist_sq) sum += v;
        if(sum == 0.0) break;

        uniform_real_distribution<double> rdist(0.0, sum);
        double target = rdist(rng);
        double accum = 0.0;
        int idx = 0;
        for(idx = 0; idx < n; ++idx) {
            accum += min_dist_sq[idx];
            if(accum >= target) break;
        }
        centroids.push_back(data[idx]);
    }
    return centroids;
}

// ==================== 分配每个点到最近的簇 ====================
inline void assign_clusters(const vector<vector<float>>& data,
                            const vector<vector<float>>& centroids,
                            vector<int>& labels) {
    int n = data.size();
    int k = centroids.size();

    for(int i = 0; i < n; ++i) {
        const vector<float>& point = data[i];
        int closest_centroid = 0;
        float min_dis = get_dis(point, centroids[0]);
        for(int j = 1; j < k; ++j) {
            float dis = get_dis(point, centroids[j]);
            if(dis < min_dis) {
                min_dis = dis;
                closest_centroid = j;
            }
        }
        labels[i] = closest_centroid;
    }
}

// ==================== 更新中心点（均值） ====================
inline void update_centroids(const vector<vector<float>>& data,
                             const vector<int>& labels,
                             vector<vector<float>>& centroids) {
    int n = data.size();
    int k = centroids.size();
    int d = data[0].size();

    vector<vector<float>> new_centroids(k, vector<float>(d, 0.0f));
    vector<int> count(k, 0);

    // 累加每个簇内的向量
    for(int i = 0; i < n; ++i) {
        int cluster_id = labels[i];
        for(int j = 0; j < d; ++j) {
            new_centroids[cluster_id][j] += data[i][j];
        }
        count[cluster_id]++;
    }

    // 计算均值，处理空簇
    for(int i = 0; i < k; ++i) {
        if(count[i] > 0) {
            for(int j = 0; j < d; ++j) {
                centroids[i][j] = new_centroids[i][j] / count[i];
            }
        } else {
            // 空簇：随机选择一个数据点作为新中心
            centroids[i] = data[rand() % n];
        }
    }
}

// ==================== k-means 主函数 ====================
inline vector<vector<float>> kmeans(const vector<vector<float>>& data,
                                    int k = 256,
                                    int max_iters = 30) {
    int n = data.size();
    int d = data[0].size();
    
    // k-means++ 初始化
    vector<vector<float>> centroids = initialize_centroids_kmeanspp(data, k);
    vector<int> labels(n, 0);

    for(int iter = 0; iter < max_iters; ++iter) {
        assign_clusters(data, centroids, labels);
        update_centroids(data, labels, centroids);
    }
    return centroids;
}