// graphreorder: renumber the vertices of a .bin graph (proposal "threats to validity": the
// original numbering decides which 32 vertices share a warp and how local the gathers are).
//   --by indeg   : descending in-degree, ties by original id (the order u_thread_sorted assumes)
//   --by random  : uniform random permutation (control: destroys the original locality)
// --perm writes new->old ids as raw uint32 so rankcmp --perm can map ranks back to the original order.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include "graph.hpp"

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s in.bin out.bin --by indeg|random [--seed 1] [--perm new2old.u32]\n", argv[0]);
        return 1;
    }
    std::string by, perm_path;
    unsigned seed = 1;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--by") by = v;
        else if (k == "--seed") seed = (unsigned)atol(v.c_str());
        else if (k == "--perm") perm_path = v;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if (by != "indeg" && by != "random") { fprintf(stderr, "--by must be indeg or random\n"); return 1; }

    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    const uint64_t n = g.n;

    std::vector<uint32_t> new2old(n);
    std::iota(new2old.begin(), new2old.end(), 0u);
    if (by == "indeg") {
        std::stable_sort(new2old.begin(), new2old.end(),
                         [&](uint32_t a, uint32_t b) { return g.in_degree(a) > g.in_degree(b); });
    } else {
        std::mt19937_64 rng(seed);
        std::shuffle(new2old.begin(), new2old.end(), rng);
    }
    std::vector<uint32_t> old2new(n);
    for (uint64_t v = 0; v < n; ++v) old2new[new2old[v]] = (uint32_t)v;

    CscGraph r;
    r.n = n;
    r.m = g.m;
    r.in_ptr.assign(n + 1, 0);
    for (uint64_t v = 0; v < n; ++v) r.in_ptr[v + 1] = r.in_ptr[v] + g.in_degree(new2old[v]);
    r.in_idx.resize(g.m);
    r.out_deg.resize(n);
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t v = 0; v < (int64_t)n; ++v) {
        uint32_t u = new2old[v];
        auto dst = r.in_idx.begin() + (int64_t)r.in_ptr[v];
        for (uint64_t e = g.in_ptr[u]; e < g.in_ptr[u + 1]; ++e) *dst++ = old2new[g.in_idx[e]];
        std::sort(r.in_idx.begin() + (int64_t)r.in_ptr[v], dst);  // keep the "sorted in-list" invariant
        r.out_deg[v] = g.out_deg[u];
    }

    if (!save_binary(r, argv[2])) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    if (!perm_path.empty()) {
        FILE* f = fopen(perm_path.c_str(), "wb");
        if (!f || fwrite(new2old.data(), 4, n, f) != n) { fprintf(stderr, "cannot write %s\n", perm_path.c_str()); return 1; }
        fclose(f);
    }
    printf("reordered %llu vertices, %llu edges by %s -> %s%s%s\n", (unsigned long long)n,
           (unsigned long long)r.m, by.c_str(), argv[2], perm_path.empty() ? "" : ", perm ", perm_path.c_str());
    return 0;
}
