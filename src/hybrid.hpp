// hybrid.hpp -- P3: CPU-side grouping of vertices by in-degree for the degree-aware hybrid (G3).
//
// low  = vertices with in-degree <  T  -> processed by the thread-per-vertex kernel
// high = vertices with in-degree >= T  -> processed by the warp-per-vertex kernel
// Both lists keep ascending vertex id (stable), so memory access order stays close to the
// original numbering. Every vertex appears in exactly one list (vertices with in-degree 0 are
// in `low` and simply receive the base value).
#pragma once
#include <cstdint>
#include <vector>

#include "graph.hpp"

struct HybridLists {
    uint32_t threshold = 0;
    std::vector<uint32_t> low, high;
    uint64_t high_edges = 0;   // sum of in-degrees of the high list
    double build_ms = 0;       // wall time of the grouping (reported as preprocessing cost)
};

// OpenMP two-pass (count, then fill) grouping; deterministic output independent of thread count.
HybridLists build_hybrid_lists(const CscGraph& g, uint32_t threshold);
