// stats.hpp -- in-degree statistics and the lane-utilisation indicators U_thread / U_warp.
#pragma once
#include <cstdint>
#include <vector>
#include "graph.hpp"

std::vector<uint32_t> in_degrees(const CscGraph& g);

// Nearest-rank percentile of an ascending-sorted vector: element at index ceil(p/100*n)-1.
uint32_t percentile_sorted(const std::vector<uint32_t>& sorted, double p);

// U_thread = sum_v d_v / sum_{warps w} (ws * max_{v in w} d_v), warps = ws consecutive vertex ids.
// Warps whose vertices all have d_v = 0 contribute nothing (denominator 0 skipped).
double u_thread(const std::vector<uint32_t>& deg, int ws = 32);

// U_warp = sum_v d_v / sum_v ws * ceil(d_v / ws)   (vertices with d_v = 0 contribute 0 to both).
double u_warp(const std::vector<uint32_t>& deg, int ws = 32);

// U_thread if vertices were renumbered by descending in-degree (degrees only; no graph needed).
double u_thread_sorted(const std::vector<uint32_t>& deg, int ws = 32);

struct ThresholdSplit {
    uint32_t T;
    uint64_t high_vertices;   // d_v >= T  -> warp path in the hybrid kernel
    uint64_t low_vertices;    // d_v <  T  -> thread path
    uint64_t high_edges;      // sum of in-degrees of high vertices
    double high_vertex_frac;
    double high_edge_frac;
};
ThresholdSplit split_at(const std::vector<uint32_t>& deg, uint32_t T);

struct DegreeStats {
    uint64_t n = 0, m = 0;
    double avg_in = 0;
    uint32_t max_in = 0, p50 = 0, p95 = 0, p99 = 0;
    double dskew = 0;           // p99 / max(p50, 1)
    double zero_in_frac = 0;    // vertices with no in-edges
    double dangling_frac = 0;   // vertices with out-degree 0
    uint32_t max_out = 0;
};
DegreeStats compute_stats(const CscGraph& g, const std::vector<uint32_t>& deg);
