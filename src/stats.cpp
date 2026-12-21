#include "stats.hpp"

#include <algorithm>
#include <cmath>
#include <functional>

std::vector<uint32_t> in_degrees(const CscGraph& g) {
    std::vector<uint32_t> d(g.n);
    for (uint64_t v = 0; v < g.n; ++v) d[v] = g.in_degree(v);
    return d;
}

uint32_t percentile_sorted(const std::vector<uint32_t>& s, double p) {
    if (s.empty()) return 0;
    uint64_t rank = (uint64_t)std::ceil(p / 100.0 * (double)s.size());
    if (rank < 1) rank = 1;
    if (rank > s.size()) rank = s.size();
    return s[rank - 1];
}

double u_thread(const std::vector<uint32_t>& deg, int ws) {
    uint64_t num = 0, den = 0;
    const size_t n = deg.size();
    for (size_t base = 0; base < n; base += (size_t)ws) {
        size_t end = std::min(n, base + (size_t)ws);
        uint32_t mx = 0;
        for (size_t v = base; v < end; ++v) { num += deg[v]; mx = std::max(mx, deg[v]); }
        den += (uint64_t)ws * mx;   // last partial warp still occupies ws lanes
    }
    return den ? (double)num / (double)den : 0.0;
}

double u_warp(const std::vector<uint32_t>& deg, int ws) {
    uint64_t num = 0, den = 0;
    for (uint32_t d : deg) {
        num += d;
        den += (uint64_t)ws * (((uint64_t)d + (uint64_t)ws - 1) / (uint64_t)ws);
    }
    return den ? (double)num / (double)den : 0.0;
}

double u_thread_sorted(const std::vector<uint32_t>& deg, int ws) {
    std::vector<uint32_t> s(deg);
    std::sort(s.begin(), s.end(), std::greater<uint32_t>());
    return u_thread(s, ws);
}

ThresholdSplit split_at(const std::vector<uint32_t>& deg, uint32_t T) {
    ThresholdSplit r{};
    r.T = T;
    uint64_t total_edges = 0;
    for (uint32_t d : deg) {
        total_edges += d;
        if (d >= T) { r.high_vertices++; r.high_edges += d; }
    }
    r.low_vertices = deg.size() - r.high_vertices;
    r.high_vertex_frac = deg.empty() ? 0 : (double)r.high_vertices / (double)deg.size();
    r.high_edge_frac = total_edges ? (double)r.high_edges / (double)total_edges : 0;
    return r;
}

DegreeStats compute_stats(const CscGraph& g, const std::vector<uint32_t>& deg) {
    DegreeStats s;
    s.n = g.n;
    s.m = g.m;
    s.avg_in = g.n ? (double)g.m / (double)g.n : 0;
    std::vector<uint32_t> sorted(deg);
    std::sort(sorted.begin(), sorted.end());
    s.max_in = sorted.empty() ? 0 : sorted.back();
    s.p50 = percentile_sorted(sorted, 50);
    s.p95 = percentile_sorted(sorted, 95);
    s.p99 = percentile_sorted(sorted, 99);
    s.dskew = (double)s.p99 / (double)std::max<uint32_t>(s.p50, 1);
    uint64_t zero_in = 0, dangling = 0;
    for (uint32_t d : deg) zero_in += (d == 0);
    for (uint32_t o : g.out_deg) { dangling += (o == 0); s.max_out = std::max(s.max_out, o); }
    s.zero_in_frac = g.n ? (double)zero_in / (double)g.n : 0;
    s.dangling_frac = g.n ? (double)dangling / (double)g.n : 0;
    return s;
}
