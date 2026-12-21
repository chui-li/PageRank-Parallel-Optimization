// graphconv: edge list (.txt / .txt.gz) -> binary CSC cache.
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include "graph.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s input.txt[.gz] output.bin [--undirected]\n", argv[0]);
        return 1;
    }
    LoadOptions opt;
    for (int i = 3; i < argc; ++i)
        if (!strcmp(argv[i], "--undirected")) opt.undirected = true;
    try {
        LoadReport r;
        CscGraph g = build_from_edge_file(argv[1], opt, &r);
        if (!save_binary(g, argv[2])) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
        printf("input            : %s%s\n", argv[1], opt.undirected ? " (undirected -> 2 directed edges each)" : "");
        printf("raw edges        : %llu (unparsable lines: %llu)\n", (unsigned long long)r.raw_edges, (unsigned long long)r.bad_lines);
        printf("self loops       : %llu removed\n", (unsigned long long)r.self_loops);
        printf("duplicate edges  : %llu removed\n", (unsigned long long)r.duplicates);
        printf("original max id  : %llu\n", (unsigned long long)r.original_max_id);
        printf("vertices (n)     : %llu\n", (unsigned long long)r.n);
        printf("edges (m)        : %llu\n", (unsigned long long)r.m);
        printf("time             : read %.2fs, build %.2fs\n", r.read_s, r.build_s);
        printf("wrote            : %s\n", argv[2]);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
