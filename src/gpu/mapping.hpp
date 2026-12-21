// mapping.hpp -- the per-vertex work of the three GPU mappings, written once as plain inline
// functions so that BOTH the CUDA kernels (pr_gpu.cu) and the host-side emulation test
// (tests/kernel_emul.cpp) execute exactly the same index arithmetic.
//
//   G1 thread-per-vertex : one thread walks all in-edges of v            -> sum_thread
//   G2 warp-per-vertex   : lane l walks edges l, l+32, l+64, ...          -> sum_lane, then a
//                          warp reduction over the 32 partial sums (shuffle on the GPU)
//   G3 hybrid            : vertices with in-degree <  T use G1, >= T use G2
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define PR_HD __host__ __device__ __forceinline__
#else
#define PR_HD inline
#endif

constexpr uint32_t kWarpSize = 32;

// ptr: n+1 row pointers (uint32: m must be < 2^32), idx: source vertex of each in-edge.
template <class T>
PR_HD T sum_thread(const uint32_t* ptr, const uint32_t* idx, const T* contrib, uint32_t v) {
    T sum = 0;
    for (uint32_t e = ptr[v]; e < ptr[v + 1]; ++e) sum += contrib[idx[e]];
    return sum;
}

template <class T>
PR_HD T sum_lane(const uint32_t* ptr, const uint32_t* idx, const T* contrib, uint32_t v, uint32_t lane) {
    T sum = 0;
    for (uint32_t e = ptr[v] + lane; e < ptr[v + 1]; e += kWarpSize) sum += contrib[idx[e]];
    return sum;
}

// value written for vertex v:  base + d * sum
template <class T>
PR_HD T finish(T base, T d, T sum) { return base + d * sum; }
