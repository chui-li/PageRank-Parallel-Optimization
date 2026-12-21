// kernel_emul: host-side emulation of the three GPU work mappings (G1/G2/G3).
//
// It runs the SAME index arithmetic as the CUDA kernels (src/gpu/mapping.hpp), visiting
// "threads" and "warps" in the same way (global thread id -> vertex, lane -> edge stride 32,
// 32-lane tree reduction like __shfl_down), including the hybrid low/high lists from
// src/hybrid.cpp. It checks:
//   1. every vertex is written exactly once by each mapping (no gaps, no double writes)
//   2. the result of 20 PageRank iterations matches a plain serial pull implementation
//   3. the hybrid lists partition the vertex set for several thresholds
// It cannot show that CUDA scheduling, memory behaviour or shuffles work on a real GPU.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "../src/gpu/mapping.hpp"
#include "../src/graph.hpp"
#include "../src/hybrid.hpp"

static int failures = 0;
#define CHECK(cond, msg)                                         \
    do {                                                         \
        if (!(cond)) { printf("  FAIL %s\n", msg); ++failures; } \
    } while (0)

static float warp_reduce(const float lane[32]) {  // mirrors the __shfl_down_sync tree; lane 0 holds the total
    float v[32];
    for (int i = 0; i < 32; ++i) v[i] = lane[i];
    for (int o = 16; o > 0; o >>= 1) {
        float nv[32];
        for (int i = 0; i < 32; ++i) nv[i] = v[i] + (i + o < 32 ? v[i + o] : v[i]);  // out-of-range lanes read their own value
        for (int i = 0; i < 32; ++i) v[i] = nv[i];
    }
    return v[0];
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: kernel_emul graph.bin\n"); return 1; }
    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    const uint32_t n = (uint32_t)g.n;
    std::vector<uint32_t> ptr(g.in_ptr.begin(), g.in_ptr.end());
    const double d = 0.85;

    auto contrib_of = [&](const std::vector<float>& r, std::vector<float>& c) {
        double dang = 0;
        for (uint32_t u = 0; u < n; ++u) {
            if (g.out_deg[u]) c[u] = r[u] / (float)g.out_deg[u];
            else { c[u] = 0.f; dang += r[u]; }
        }
        return (float)((1.0 - d) / n + d * dang / n);
    };

    std::vector<float> ref(n, 1.0f / n), cur, c(n), rn(n);
    for (int it = 0; it < 20; ++it) {
        float base = contrib_of(ref, c);
        for (uint32_t v = 0; v < n; ++v) rn[v] = finish<float>(base, (float)d, sum_thread<float>(ptr.data(), g.in_idx.data(), c.data(), v));
        ref.swap(rn);
    }

    auto run = [&](const char* name, uint32_t T, int mode) {  // mode 0 thread, 1 warp, 2 hybrid
        std::vector<float> r(n, 1.0f / n), out(n);
        std::vector<int> writes;
        HybridLists h;
        if (mode == 2) h = build_hybrid_lists(g, T);
        for (int it = 0; it < 20; ++it) {
            float base = contrib_of(r, c);
            writes.assign(n, 0);
            auto thread_kernel = [&](const std::vector<uint32_t>* list, uint32_t count) {
                for (uint32_t i = 0; i < count; ++i) {  // i = global thread id
                    uint32_t v = list ? (*list)[i] : i;
                    out[v] = finish<float>(base, (float)d, sum_thread<float>(ptr.data(), g.in_idx.data(), c.data(), v));
                    ++writes[v];
                }
            };
            auto warp_kernel = [&](const std::vector<uint32_t>* list, uint32_t count) {
                for (uint64_t gtid = 0; gtid < (uint64_t)count * 32; ++gtid) {  // all lanes of all warps
                    uint32_t i = (uint32_t)(gtid >> 5), lane = (uint32_t)(gtid & 31u);
                    static float lanes[32];
                    uint32_t v = list ? (*list)[i] : i;
                    lanes[lane] = sum_lane<float>(ptr.data(), g.in_idx.data(), c.data(), v, lane);
                    if (lane == 31) {  // the warp is complete: reduce, lane 0 writes
                        out[v] = finish<float>(base, (float)d, warp_reduce(lanes));
                        ++writes[v];
                    }
                }
            };
            if (mode == 0) thread_kernel(nullptr, n);
            else if (mode == 1) warp_kernel(nullptr, n);
            else { thread_kernel(&h.low, (uint32_t)h.low.size()); warp_kernel(&h.high, (uint32_t)h.high.size()); }
            if (it == 0) {
                bool once = true;
                for (uint32_t v = 0; v < n; ++v) once = once && writes[v] == 1;
                char msg[160];
                snprintf(msg, sizeof msg, "%s T=%u: every vertex written exactly once", name, T);
                CHECK(once, msg);
            }
            r.swap(out);
        }
        double l1 = 0;
        for (uint32_t v = 0; v < n; ++v) l1 += std::fabs((double)r[v] - (double)ref[v]);
        printf("  %-8s T=%-4u L1 vs serial = %.3e  %s\n", name, T, l1, l1 < 1e-5 ? "ok" : "BAD");
        CHECK(l1 < 1e-5, "result matches serial pull");
    };

    run("thread", 0, 0);
    run("warp", 0, 1);
    for (uint32_t T : {1u, 8u, 16u, 32u, 64u, 1000000u}) run("hybrid", T, 2);

    // partition property of the lists
    for (uint32_t T : {1u, 8u, 32u, 64u}) {
        HybridLists h = build_hybrid_lists(g, T);
        std::vector<int> seen(n, 0);
        bool ok = h.low.size() + h.high.size() == n;
        uint64_t he = 0;
        for (uint32_t v : h.low) { ok = ok && g.in_degree(v) < T; ++seen[v]; }
        for (uint32_t v : h.high) { ok = ok && g.in_degree(v) >= T; ++seen[v]; he += g.in_degree(v); }
        for (uint32_t v = 0; v < n; ++v) ok = ok && seen[v] == 1;
        ok = ok && std::is_sorted(h.low.begin(), h.low.end()) && std::is_sorted(h.high.begin(), h.high.end()) && he == h.high_edges;
        char msg[96];
        snprintf(msg, sizeof msg, "hybrid lists partition vertices (T=%u)", T);
        CHECK(ok, msg);
    }
    printf(failures ? "kernel_emul: %d FAILURES\n" : "kernel_emul: all checks passed\n", failures);
    return failures ? 1 : 0;
}
