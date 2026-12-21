#include "hybrid.hpp"

#include <omp.h>

#include <algorithm>

HybridLists build_hybrid_lists(const CscGraph& g, uint32_t T) {
    HybridLists h;
    h.threshold = T;
    const double t0 = omp_get_wtime();
    const int64_t n = (int64_t)g.n;
    const int nthreads = omp_get_max_threads();
    // fixed contiguous chunks so that the result does not depend on scheduling
    std::vector<int64_t> lo_cnt((size_t)nthreads, 0), hi_cnt((size_t)nthreads, 0), hi_edges((size_t)nthreads, 0);
    std::vector<int64_t> begin((size_t)nthreads + 1, 0);
    for (int t = 0; t <= nthreads; ++t) begin[(size_t)t] = n * t / nthreads;

#pragma omp parallel num_threads(nthreads)
    {
        const int t = omp_get_thread_num();
        int64_t lo = 0, hi = 0, he = 0;
        for (int64_t v = begin[(size_t)t]; v < begin[(size_t)t + 1]; ++v) {
            uint32_t d = g.in_degree((uint64_t)v);
            if (d >= T) { ++hi; he += d; } else ++lo;
        }
        lo_cnt[(size_t)t] = lo; hi_cnt[(size_t)t] = hi; hi_edges[(size_t)t] = he;
    }
    std::vector<int64_t> lo_off((size_t)nthreads + 1, 0), hi_off((size_t)nthreads + 1, 0);
    for (int t = 0; t < nthreads; ++t) {
        lo_off[(size_t)t + 1] = lo_off[(size_t)t] + lo_cnt[(size_t)t];
        hi_off[(size_t)t + 1] = hi_off[(size_t)t] + hi_cnt[(size_t)t];
        h.high_edges += (uint64_t)hi_edges[(size_t)t];
    }
    h.low.resize((size_t)lo_off[(size_t)nthreads]);
    h.high.resize((size_t)hi_off[(size_t)nthreads]);
#pragma omp parallel num_threads(nthreads)
    {
        const int t = omp_get_thread_num();
        int64_t pl = lo_off[(size_t)t], ph = hi_off[(size_t)t];
        for (int64_t v = begin[(size_t)t]; v < begin[(size_t)t + 1]; ++v) {
            if (g.in_degree((uint64_t)v) >= T) h.high[(size_t)ph++] = (uint32_t)v;
            else h.low[(size_t)pl++] = (uint32_t)v;
        }
    }
    h.build_ms = (omp_get_wtime() - t0) * 1e3;
    return h;
}
