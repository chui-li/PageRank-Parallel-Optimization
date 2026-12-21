// graphexport: write the cleaned, id-compacted graph of a .bin file back as a plain edge list
// ("src dst" per line, no comments). Used to feed exactly the same graph to GAP.
#include <cstdio>
#include "graph.hpp"

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s in.bin out.el\n", argv[0]); return 1; }
    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    FILE* f = fopen(argv[2], "w");
    if (!f) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    for (uint64_t v = 0; v < g.n; ++v)
        for (uint64_t e = g.in_ptr[v]; e < g.in_ptr[v + 1]; ++e) fprintf(f, "%u %llu\n", g.in_idx[e], (unsigned long long)v);
    fclose(f);
    printf("wrote %llu vertices, %llu edges to %s\n", (unsigned long long)g.n, (unsigned long long)g.m, argv[2]);
    return 0;
}
