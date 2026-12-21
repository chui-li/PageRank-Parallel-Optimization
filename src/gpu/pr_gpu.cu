// pr_gpu: pull-style PageRank on one CUDA GPU, FP32, three work mappings.
//
//   --version thread  : G1  one thread per vertex
//   --version warp    : G2  one warp (32 lanes) per vertex, stride-32 edge scan + shuffle reduction
//   --version hybrid  : G3  in-degree <  T -> thread kernel, in-degree >= T -> warp kernel
//                           (two launches per iteration, vertex lists built on the CPU by P3)
//
// Per iteration (identical numerics to pr_serial / pr_omp up to summation order):
//   k_contrib : contrib[u] = r[u]/outdeg[u];  dangling += r[u] for outdeg[u]==0
//               (own reduction: warp shuffle + one double atomicAdd per warp; no Thrust/CUB)
//   k_pull_*  : rn[v] = base + d * sum_{u->v} contrib[u],  base = (1-d)/n + d*dangling/n
//
// Timing (CUDA events, on the default stream):
//   kernel_ms  : whole iterations (memset + k_contrib + pull), warm-up excluded, median of repeats
//   pull_ms    : pull kernels only
//   prep_ms    : CPU grouping time of P3 (hybrid only)
//   h2d_ms     : graph (+ hybrid lists) host->device copy; d2h_ms: rank vector copy back
//   e2e_*      : with and without preprocessing, so the GPU is not shown only in its best light
//
// NOT compiled or run by the author (no nvcc/GPU was available) -- see docs/ARCHITECTURE.md.
#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../graph.hpp"
#include "../hybrid.hpp"
#include "mapping.hpp"

#define CK(call)                                                                                    \
    do {                                                                                            \
        cudaError_t e__ = (call);                                                                   \
        if (e__ != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(e__), __FILE__, __LINE__); \
            exit(2);                                                                                \
        }                                                                                           \
    } while (0)

// ------------------------------------------------------------------ device helpers
__device__ __forceinline__ double warp_sum_d(double v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_sum_f(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float base_value(uint32_t n, double d, const double* dangling) {
    return (float)((1.0 - d) / (double)n + d * (*dangling) / (double)n);
}

// ------------------------------------------------------------------ kernels
__global__ void k_fill(uint32_t n, float value, float* x) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) x[i] = value;
}

// blockDim.x must be a multiple of 32 (full-warp shuffles after the grid-stride loop)
__global__ void k_contrib(uint32_t n, const float* r, const uint32_t* outdeg, float* contrib, double* dangling) {
    double local = 0.0;
    for (uint32_t u = blockIdx.x * blockDim.x + threadIdx.x; u < n; u += gridDim.x * blockDim.x) {
        uint32_t od = outdeg[u];
        if (od) contrib[u] = r[u] / (float)od;
        else { contrib[u] = 0.f; local += (double)r[u]; }
    }
    local = warp_sum_d(local);
    if ((threadIdx.x & 31u) == 0 && local != 0.0) atomicAdd(dangling, local);
}

// G1: thread i handles vertex (LIST ? list[i] : i)
template <bool LIST>
__global__ void k_pull_thread(const uint32_t* list, uint32_t count, uint32_t n, const uint32_t* ptr,
                              const uint32_t* idx, const float* contrib, const double* dangling, double d,
                              float* rn) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t v = LIST ? list[i] : i;
    float base = base_value(n, d, dangling);
    rn[v] = finish<float>(base, (float)d, sum_thread<float>(ptr, idx, contrib, v));
}

// G2: warp i handles vertex (LIST ? list[i] : i); whole warps exit together, so shuffles are safe
template <bool LIST>
__global__ void k_pull_warp(const uint32_t* list, uint32_t count, uint32_t n, const uint32_t* ptr,
                            const uint32_t* idx, const float* contrib, const double* dangling, double d,
                            float* rn) {
    uint64_t gtid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t i = (uint32_t)(gtid >> 5), lane = (uint32_t)(gtid & 31u);
    if (i >= count) return;
    uint32_t v = LIST ? list[i] : i;
    float s = warp_sum_f(sum_lane<float>(ptr, idx, contrib, v, lane));
    if (lane == 0) rn[v] = finish<float>(base_value(n, d, dangling), (float)d, s);
}

__global__ void k_l1(uint32_t n, const float* a, const float* b, double* out) {
    double local = 0.0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        local += fabs((double)a[i] - (double)b[i]);
    local = warp_sum_d(local);
    if ((threadIdx.x & 31u) == 0) atomicAdd(out, local);
}

// ------------------------------------------------------------------ host side
enum class Version { Thread, Warp, Hybrid };

struct Options {
    std::string name, version = "thread", dump, csv, thresholds = "32";
    int iters = 20, repeat = 5, warmup = 1, block = 256, device = 0, max_iters = 200;
    double d = 0.85, tol = 0;
};

struct Device {
    uint32_t n = 0;
    uint32_t *ptr = nullptr, *idx = nullptr, *outdeg = nullptr;
    float *r = nullptr, *rn = nullptr, *contrib = nullptr;
    double* scal = nullptr;       // [0] = dangling sum, [1] = L1
    uint32_t *lo = nullptr, *hi = nullptr;
    uint32_t n_lo = 0, n_hi = 0;
};

static uint32_t blocks_for(uint64_t threads, int block) { return (uint32_t)((threads + block - 1) / block); }
static uint32_t grid_stride_blocks(uint32_t n, int block) {  // enough blocks to be occupancy-bound, not n-bound
    return std::min<uint32_t>(blocks_for(n, block), 65535u);
}

struct RunTimes { float kernel_ms = 0, pull_ms = 0; int iters = 0; double l1 = -1; };

// One full PageRank run (fixed iterations, or until the L1 difference drops below tol).
static RunTimes run_pr(Device& D, Version ver, const Options& o, bool converge) {
    const int B = o.block;
    const int max_it = converge ? o.max_iters : o.iters;
    std::vector<cudaEvent_t> e_start((size_t)max_it), e_p0((size_t)max_it), e_p1((size_t)max_it);
    for (int i = 0; i < max_it; ++i) { CK(cudaEventCreate(&e_start[(size_t)i])); CK(cudaEventCreate(&e_p0[(size_t)i])); CK(cudaEventCreate(&e_p1[(size_t)i])); }

    k_fill<<<grid_stride_blocks(D.n, B), B>>>(D.n, 1.0f / (float)D.n, D.r);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    RunTimes t;
    for (int it = 0; it < max_it; ++it) {
        CK(cudaEventRecord(e_start[(size_t)it]));
        CK(cudaMemsetAsync(D.scal, 0, 2 * sizeof(double)));
        k_contrib<<<grid_stride_blocks(D.n, B), B>>>(D.n, D.r, D.outdeg, D.contrib, D.scal);
        CK(cudaEventRecord(e_p0[(size_t)it]));
        if (ver == Version::Thread) {
            k_pull_thread<false><<<blocks_for(D.n, B), B>>>(nullptr, D.n, D.n, D.ptr, D.idx, D.contrib, D.scal, o.d, D.rn);
        } else if (ver == Version::Warp) {
            k_pull_warp<false><<<blocks_for((uint64_t)D.n * 32, B), B>>>(nullptr, D.n, D.n, D.ptr, D.idx, D.contrib, D.scal, o.d, D.rn);
        } else {
            if (D.n_lo) k_pull_thread<true><<<blocks_for(D.n_lo, B), B>>>(D.lo, D.n_lo, D.n, D.ptr, D.idx, D.contrib, D.scal, o.d, D.rn);
            if (D.n_hi) k_pull_warp<true><<<blocks_for((uint64_t)D.n_hi * 32, B), B>>>(D.hi, D.n_hi, D.n, D.ptr, D.idx, D.contrib, D.scal, o.d, D.rn);
        }
        CK(cudaEventRecord(e_p1[(size_t)it]));
        CK(cudaGetLastError());
        t.iters = it + 1;
        const bool last = (it == max_it - 1);
        if (converge || last) {  // L1 of this iteration (outside the event window of the pull kernels)
            CK(cudaMemsetAsync(D.scal + 1, 0, sizeof(double)));
            k_l1<<<grid_stride_blocks(D.n, B), B>>>(D.n, D.rn, D.r, D.scal + 1);
            double l1 = 0;
            CK(cudaMemcpy(&l1, D.scal + 1, sizeof(double), cudaMemcpyDeviceToHost));  // syncs
            t.l1 = l1;
            std::swap(D.r, D.rn);
            if (converge && l1 < o.tol) break;
        } else {
            std::swap(D.r, D.rn);
        }
    }
    CK(cudaDeviceSynchronize());
    for (int i = 0; i < t.iters; ++i) {
        float a = 0, b = 0;
        CK(cudaEventElapsedTime(&a, e_start[(size_t)i], e_p1[(size_t)i]));
        CK(cudaEventElapsedTime(&b, e_p0[(size_t)i], e_p1[(size_t)i]));
        t.kernel_ms += a; t.pull_ms += b;
    }
    for (int i = 0; i < max_it; ++i) { cudaEventDestroy(e_start[(size_t)i]); cudaEventDestroy(e_p0[(size_t)i]); cudaEventDestroy(e_p1[(size_t)i]); }
    return t;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

static void upload_lists(Device& D, const HybridLists& h) {
    if (D.lo) { cudaFree(D.lo); D.lo = nullptr; }
    if (D.hi) { cudaFree(D.hi); D.hi = nullptr; }
    D.n_lo = (uint32_t)h.low.size(); D.n_hi = (uint32_t)h.high.size();
    if (D.n_lo) { CK(cudaMalloc(&D.lo, h.low.size() * 4)); CK(cudaMemcpy(D.lo, h.low.data(), h.low.size() * 4, cudaMemcpyHostToDevice)); }
    if (D.n_hi) { CK(cudaMalloc(&D.hi, h.high.size() * 4)); CK(cudaMemcpy(D.hi, h.high.data(), h.high.size() * 4, cudaMemcpyHostToDevice)); }
}

static std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        long x = atol(s.substr(p, q - p).c_str());
        if (x > 0) out.push_back((uint32_t)x);
        p = q + 1;
    }
    return out;
}

static void csv_row(const Options& o, const char* vname, uint32_t T, const CscGraph& g, double kernel, double pull,
                    double prep, double h2d, double d2h) {
    if (o.csv.empty()) return;
    bool exists = false;
    if (FILE* t = fopen(o.csv.c_str(), "r")) { exists = true; fclose(t); }
    FILE* f = fopen(o.csv.c_str(), "a");
    if (!f) return;
    if (!exists)
        fprintf(f, "graph,version,threshold,block,precision,n,m,iters,repeats,kernel_ms,kernel_iter_ms,pull_iter_ms,"
                   "prep_ms,h2d_ms,d2h_ms,e2e_with_prep_ms,e2e_no_prep_ms,teps\n");
    fprintf(f, "%s,%s,%u,%d,fp32,%llu,%llu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", o.name.c_str(), vname, T,
            o.block, (unsigned long long)g.n, (unsigned long long)g.m, o.iters, o.repeat, kernel, kernel / o.iters,
            pull / o.iters, prep, h2d, d2h, prep + h2d + kernel + d2h, h2d + kernel + d2h,
            (double)g.m * o.iters / (kernel / 1e3));
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s graph.bin --version thread|warp|hybrid [--thresholds 8,16,32,64] [--block 256]\n"
                "          [--iters 20] [--repeat 5] [--warmup 1] [--tol 1e-4 --max-iters 200]\n"
                "          [--device 0] [--name NAME] [--csv out.csv] [--dump ranks.f64]\n", argv[0]);
        return 1;
    }
    Options o;
    o.name = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--version") o.version = v;
        else if (k == "--thresholds") o.thresholds = v;
        else if (k == "--block") o.block = atoi(v.c_str());
        else if (k == "--iters") o.iters = atoi(v.c_str());
        else if (k == "--repeat") o.repeat = atoi(v.c_str());
        else if (k == "--warmup") o.warmup = atoi(v.c_str());
        else if (k == "--tol") o.tol = atof(v.c_str());
        else if (k == "--max-iters") o.max_iters = atoi(v.c_str());
        else if (k == "--device") o.device = atoi(v.c_str());
        else if (k == "--damping") o.d = atof(v.c_str());
        else if (k == "--name") o.name = v;
        else if (k == "--csv") o.csv = v;
        else if (k == "--dump") o.dump = v;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    Version ver;
    if (o.version == "thread") ver = Version::Thread;
    else if (o.version == "warp") ver = Version::Warp;
    else if (o.version == "hybrid") ver = Version::Hybrid;
    else { fprintf(stderr, "--version must be thread, warp or hybrid\n"); return 1; }
    if (o.block % 32 != 0 || o.block <= 0 || o.block > 1024) { fprintf(stderr, "--block must be a multiple of 32 (<=1024)\n"); return 1; }
    if (o.iters < 1 || o.repeat < 1) { fprintf(stderr, "--iters and --repeat must be >= 1\n"); return 1; }

    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    if (g.m >= 0xFFFFFFFFull || g.n >= 0xFFFFFFFFull) { fprintf(stderr, "graph too large for 32-bit device indices\n"); return 1; }

    CK(cudaSetDevice(o.device));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, o.device));
    printf("device %d: %s (sm_%d%d, %d SMs, %.1f GB) | graph %s n=%llu m=%llu | version=%s block=%d\n", o.device, prop.name,
           prop.major, prop.minor, prop.multiProcessorCount, prop.totalGlobalMem / 1073741824.0, o.name.c_str(),
           (unsigned long long)g.n, (unsigned long long)g.m, o.version.c_str(), o.block);

    // ---- upload the graph once; time the copy
    Device D;
    D.n = (uint32_t)g.n;
    std::vector<uint32_t> ptr32(g.in_ptr.size());
    for (size_t i = 0; i < ptr32.size(); ++i) ptr32[i] = (uint32_t)g.in_ptr[i];
    cudaEvent_t c0, c1;
    CK(cudaEventCreate(&c0)); CK(cudaEventCreate(&c1));
    CK(cudaMalloc(&D.ptr, ptr32.size() * 4)); CK(cudaMalloc(&D.idx, g.in_idx.size() * 4)); CK(cudaMalloc(&D.outdeg, g.out_deg.size() * 4));
    CK(cudaMalloc(&D.r, g.n * 4)); CK(cudaMalloc(&D.rn, g.n * 4)); CK(cudaMalloc(&D.contrib, g.n * 4)); CK(cudaMalloc(&D.scal, 2 * sizeof(double)));
    CK(cudaEventRecord(c0));
    CK(cudaMemcpy(D.ptr, ptr32.data(), ptr32.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.idx, g.in_idx.data(), g.in_idx.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(D.outdeg, g.out_deg.data(), g.out_deg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(c1));
    CK(cudaEventSynchronize(c1));
    float h2d_graph = 0;
    CK(cudaEventElapsedTime(&h2d_graph, c0, c1));

    std::vector<uint32_t> Ts = (ver == Version::Hybrid) ? parse_list(o.thresholds) : std::vector<uint32_t>{0};
    if (Ts.empty()) { fprintf(stderr, "--thresholds needs a list such as 8,16,32,64\n"); return 1; }

    int rc = 0;
    for (uint32_t T : Ts) {
        double prep_ms = 0, h2d_ms = h2d_graph;
        if (ver == Version::Hybrid) {
            HybridLists h = build_hybrid_lists(g, T);
            prep_ms = h.build_ms;
            CK(cudaEventRecord(c0));
            upload_lists(D, h);
            CK(cudaEventRecord(c1));
            CK(cudaEventSynchronize(c1));
            float tl = 0;
            CK(cudaEventElapsedTime(&tl, c0, c1));
            h2d_ms += tl;
            printf("hybrid T=%u: low list %zu vertices, high list %zu vertices (%.1f%% of edges), grouping %.3f ms\n", T,
                   h.low.size(), h.high.size(), g.m ? 100.0 * (double)h.high_edges / (double)g.m : 0.0, prep_ms);
        }
        RunTimes last;
        if (o.tol > 0) {
            last = run_pr(D, ver, o, true);
            printf("converged mode: %d iterations, final L1 diff %.3e (tol %.1e)%s\n", last.iters, last.l1, o.tol,
                   last.l1 < o.tol ? "" : "  [NOT converged: raise --max-iters]");
        } else {
            for (int w = 0; w < o.warmup; ++w) run_pr(D, ver, o, false);
            std::vector<double> kt, pt;
            for (int k = 0; k < o.repeat; ++k) {
                last = run_pr(D, ver, o, false);
                kt.push_back(last.kernel_ms); pt.push_back(last.pull_ms);
            }
            const double mk = median(kt), mp = median(pt);

            // d2h of the final ranks (timed once)
            std::vector<float> host(g.n);
            CK(cudaEventRecord(c0));
            CK(cudaMemcpy(host.data(), D.r, g.n * 4, cudaMemcpyDeviceToHost));
            CK(cudaEventRecord(c1));
            CK(cudaEventSynchronize(c1));
            float d2h = 0;
            CK(cudaEventElapsedTime(&d2h, c0, c1));

            printf("kernel (all iterations) : %.3f ms  = %.3f ms/iter  (pull only %.3f ms/iter)\n", mk, mk / o.iters, mp / o.iters);
            printf("TEPS                    : %.1f MTEPS (kernel)\n", (double)g.m * o.iters / (mk / 1e3) / 1e6);
            printf("prep %.3f | h2d %.3f | d2h %.3f ms | end-to-end: %.3f ms with prep, %.3f ms without\n", prep_ms, h2d_ms,
                   (double)d2h, prep_ms + h2d_ms + mk + d2h, h2d_ms + mk + d2h);
            printf("final L1 diff between last two iterates: %.3e\n", last.l1);
            csv_row(o, o.version.c_str(), T, g, mk, mp, prep_ms, h2d_ms, d2h);
            if (!o.dump.empty() && T == Ts.back()) {
                FILE* f = fopen(o.dump.c_str(), "wb");
                if (!f) { fprintf(stderr, "cannot write %s\n", o.dump.c_str()); rc = 1; }
                else {
                    std::vector<double> out(host.begin(), host.end());
                    fwrite(out.data(), sizeof(double), out.size(), f);
                    fclose(f);
                    printf("ranks written to %s (raw float64)\n", o.dump.c_str());
                }
            }
        }
    }
    return rc;
}
