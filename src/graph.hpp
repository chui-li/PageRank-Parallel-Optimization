// graph.hpp -- CSC graph (in-edges) used by pull-style PageRank.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

struct CscGraph {
    uint64_t n = 0;                 // number of vertices (ids compacted to 0..n-1)
    uint64_t m = 0;                 // number of directed edges after cleaning
    std::vector<uint64_t> in_ptr;   // size n+1; in-edges of v: in_idx[in_ptr[v] .. in_ptr[v+1])
    std::vector<uint32_t> in_idx;   // size m; source vertex of each in-edge (sorted within a vertex)
    std::vector<uint32_t> out_deg;  // size n; out-degree of each vertex

    uint32_t in_degree(uint64_t v) const { return (uint32_t)(in_ptr[v + 1] - in_ptr[v]); }
};

struct LoadOptions {
    bool undirected = false;  // treat every input edge as two directed edges
    bool verbose = true;
};

struct LoadReport {
    uint64_t raw_edges = 0;          // edges read from the file
    uint64_t bad_lines = 0;          // non-comment lines that could not be parsed
    uint64_t self_loops = 0;         // removed
    uint64_t duplicates = 0;         // removed (after symmetrization if undirected)
    uint64_t original_max_id = 0;
    uint64_t n = 0, m = 0;
    double read_s = 0, build_s = 0;
};

// Reads a SNAP-style edge list ("src dst" per line, '#' or '%' comment lines; ".gz" via gzip -dc).
// Vertex ids are compacted in ascending order of the original id, so the original relative
// numbering (which determines which vertices share a warp) is preserved.
CscGraph build_from_edge_file(const std::string& path, const LoadOptions& opt, LoadReport* rep = nullptr);

bool save_binary(const CscGraph& g, const std::string& path);
bool load_binary(CscGraph& g, const std::string& path);
