#include "graph.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static bool parse_u64(const char*& p, uint64_t& out) {
    while (*p == ' ' || *p == '\t' || *p == ',') ++p;
    if (*p < '0' || *p > '9') return false;
    uint64_t x = 0;
    while (*p >= '0' && *p <= '9') { x = x * 10 + (uint64_t)(*p - '0'); ++p; }
    out = x;
    return true;
}

static void read_edges(const std::string& path, std::vector<uint32_t>& src, std::vector<uint32_t>& dst,
                       uint64_t& max_id, LoadReport& rep) {
    FILE* f = nullptr;
    bool piped = false;
    if (ends_with(path, ".gz")) {
        std::string cmd = "gzip -dc '" + path + "'";
        f = popen(cmd.c_str(), "r");
        piped = true;
    } else {
        f = fopen(path.c_str(), "r");
    }
    if (!f) throw std::runtime_error("cannot open " + path);
    char* line = nullptr;
    size_t cap = 0;
    ssize_t len;
    while ((len = getline(&line, &cap, f)) != -1) {
        const char* p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '#' || *p == '%' || *p == '\n' || *p == '\r' || *p == 0) continue;
        uint64_t a, b;
        if (!parse_u64(p, a) || !parse_u64(p, b)) { rep.bad_lines++; continue; }
        if (a >= 0xFFFFFFFFull || b >= 0xFFFFFFFFull) throw std::runtime_error("vertex id exceeds 32 bits");
        src.push_back((uint32_t)a);
        dst.push_back((uint32_t)b);
        if (a > max_id) max_id = a;
        if (b > max_id) max_id = b;
    }
    free(line);
    if (piped) pclose(f); else fclose(f);
}

CscGraph build_from_edge_file(const std::string& path, const LoadOptions& opt, LoadReport* rep_out) {
    LoadReport local;
    LoadReport& rep = rep_out ? *rep_out : local;
    double t0 = now_s();

    std::vector<uint32_t> src, dst;
    uint64_t max_id = 0;
    read_edges(path, src, dst, max_id, rep);
    rep.raw_edges = src.size();
    rep.original_max_id = max_id;
    if (src.empty()) throw std::runtime_error("no edges read from " + path);
    double t1 = now_s();
    rep.read_s = t1 - t0;

    // 1) order-preserving id compaction
    std::vector<uint8_t> present(max_id + 1, 0);
    for (size_t i = 0; i < src.size(); ++i) { present[src[i]] = 1; present[dst[i]] = 1; }
    std::vector<uint32_t> newid(max_id + 1, UINT32_MAX);
    uint64_t n = 0;
    for (uint64_t id = 0; id <= max_id; ++id)
        if (present[id]) newid[id] = (uint32_t)n++;
    std::vector<uint8_t>().swap(present);

    // 2) remap, drop self loops, optionally symmetrize
    size_t w = 0;
    for (size_t i = 0; i < src.size(); ++i) {
        uint32_t a = newid[src[i]], b = newid[dst[i]];
        if (a == b) { rep.self_loops++; continue; }
        src[w] = a; dst[w] = b; ++w;
    }
    src.resize(w); dst.resize(w);
    std::vector<uint32_t>().swap(newid);
    if (opt.undirected) {
        size_t k = w;
        src.resize(2 * k); dst.resize(2 * k);
        for (size_t i = 0; i < k; ++i) { src[k + i] = dst[i]; dst[k + i] = src[i]; }
        w = 2 * k;
    }

    // 3) counting sort by destination -> CSC
    CscGraph g;
    g.n = n;
    g.in_ptr.assign(n + 1, 0);
    for (size_t e = 0; e < w; ++e) g.in_ptr[dst[e] + 1]++;
    for (uint64_t v = 0; v < n; ++v) g.in_ptr[v + 1] += g.in_ptr[v];
    {
        std::vector<uint64_t> pos(g.in_ptr.begin(), g.in_ptr.end() - 1);
        g.in_idx.resize(w);
        for (size_t e = 0; e < w; ++e) g.in_idx[pos[dst[e]]++] = src[e];
    }
    std::vector<uint32_t>().swap(src);
    std::vector<uint32_t>().swap(dst);

    // 4) sort + unique inside each in-list, then compact
    std::vector<uint32_t> newlen(n);
#pragma omp parallel for schedule(dynamic, 4096)
    for (int64_t v = 0; v < (int64_t)n; ++v) {
        auto b = g.in_idx.begin() + (int64_t)g.in_ptr[v];
        auto e = g.in_idx.begin() + (int64_t)g.in_ptr[v + 1];
        std::sort(b, e);
        newlen[v] = (uint32_t)(std::unique(b, e) - b);
    }
    std::vector<uint64_t> newptr(n + 1, 0);
    for (uint64_t v = 0; v < n; ++v) newptr[v + 1] = newptr[v] + newlen[v];
    for (uint64_t v = 0; v < n; ++v) {
        if (newptr[v] != g.in_ptr[v] && newlen[v] > 0)
            std::copy(g.in_idx.begin() + (int64_t)g.in_ptr[v],
                      g.in_idx.begin() + (int64_t)(g.in_ptr[v] + newlen[v]),
                      g.in_idx.begin() + (int64_t)newptr[v]);
    }
    rep.duplicates = w - newptr[n];
    g.in_idx.resize(newptr[n]);
    g.in_idx.shrink_to_fit();
    g.in_ptr.swap(newptr);
    g.m = g.in_idx.size();

    // 5) out-degrees
    g.out_deg.assign(n, 0);
    for (uint64_t e = 0; e < g.m; ++e) g.out_deg[g.in_idx[e]]++;

    rep.n = g.n;
    rep.m = g.m;
    rep.build_s = now_s() - t1;
    return g;
}

static const char MAGIC[8] = {'P', 'R', 'C', 'S', 'C', '0', '0', '1'};

bool save_binary(const CscGraph& g, const std::string& path) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    uint64_t hdr[2] = {g.n, g.m};
    bool ok = fwrite(MAGIC, 1, 8, f) == 8 && fwrite(hdr, 8, 2, f) == 2 &&
              fwrite(g.in_ptr.data(), 8, g.n + 1, f) == g.n + 1 &&
              fwrite(g.in_idx.data(), 4, g.m, f) == g.m &&
              fwrite(g.out_deg.data(), 4, g.n, f) == g.n;
    fclose(f);
    return ok;
}

bool load_binary(CscGraph& g, const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char magic[8];
    uint64_t hdr[2];
    bool ok = fread(magic, 1, 8, f) == 8 && memcmp(magic, MAGIC, 8) == 0 && fread(hdr, 8, 2, f) == 2;
    if (ok) {
        g.n = hdr[0]; g.m = hdr[1];
        g.in_ptr.resize(g.n + 1);
        g.in_idx.resize(g.m);
        g.out_deg.resize(g.n);
        ok = fread(g.in_ptr.data(), 8, g.n + 1, f) == g.n + 1 &&
             fread(g.in_idx.data(), 4, g.m, f) == g.m &&
             fread(g.out_deg.data(), 4, g.n, f) == g.n;
    }
    fclose(f);
    return ok;
}
