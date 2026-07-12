// pthread_parallel.h
#pragma once
#include <pthread.h>
#include <vector>
#include <queue>
#include <cstdint>

// 并行执行器：将 [0, total) 划分为 num_threads 个连续区间，
// 每个线程调用 func(thread_id, start, end)
template<typename Func>
inline void parallel_for(int total, int num_threads, Func&& func) {
    if (num_threads <= 1 || total <= 0) {
        func(0, 0, total);
        return;
    }

    std::vector<pthread_t> threads(num_threads);
    struct ThreadParam {
        int tid;
        int start;
        int end;
        Func* func;
    };
    std::vector<ThreadParam> params(num_threads);

    int chunk = total / num_threads;
    int remainder = total % num_threads;
    int start = 0;

    for (int t = 0; t < num_threads; ++t) {
        int end = start + chunk + (t < remainder ? 1 : 0);
        params[t] = {t, start, end, &func};
        start = end;
        pthread_create(&threads[t], nullptr,
            [](void* arg) -> void* {
                auto* p = static_cast<ThreadParam*>(arg);
                (*p->func)(p->tid, p->start, p->end);
                return nullptr;
            },
            &params[t]);
    }

    for (int t = 0; t < num_threads; ++t) {
        pthread_join(threads[t], nullptr);
    }
}
