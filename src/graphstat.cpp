// graphstat: in-degree statistics, U_thread / U_warp and hybrid-threshold splits for a .bin graph.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>
#include "graph.hpp"
#include "stats.hpp"

static std::vector<uint32_t> parse_list(const std::string& s) {
    std::vector<uint32_t> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) v.push_back((uint32_t)std::strtoul(tok.c_str(), nullptr, 10));
    return v;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s graph.bin [--name NAME] [--csv out.csv] [--thresholds 8,16,32,64,128] [--warp 32]\n", argv[0]);
        return 1;
    }
    std::string name = argv[1], csv;
    std::vector<uint32_t> ths = {8, 16, 32, 64, 128};
    int ws = 32;
    for (int i = 2; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--name")) name = argv[i + 1];
        else if (!strcmp(argv[i], "--csv")) csv = argv[i + 1];
        else if (!strcmp(argv[i], "--thresholds")) ths = parse_list(argv[i + 1]);
        else if (!strcmp(argv[i], "--warp")) ws = atoi(argv[i + 1]);
        else { fprintf(stderr, "unknown option %s\n", argv[i]); return 1; }
    }
    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    std::vector<uint32_t> deg = in_degrees(g);
    DegreeStats s = compute_stats(g, deg);
    double ut = u_thread(deg, ws), uw = u_warp(deg, ws), uts = u_thread_sorted(deg, ws);

    printf("graph            : %s\n", name.c_str());
    printf("n, m             : %llu, %llu\n", (unsigned long long)s.n, (unsigned long long)s.m);
    printf("in-degree        : avg %.2f  max %u  P50 %u  P95 %u  P99 %u\n", s.avg_in, s.max_in, s.p50, s.p95, s.p99);
    printf("D_skew           : %.2f   (P99 / max(P50,1))\n", s.dskew);
    printf("zero in-degree   : %.2f%%   dangling (out=0): %.2f%%   max out-degree: %u\n", 100 * s.zero_in_frac, 100 * s.dangling_frac, s.max_out);
    printf("U_thread         : %.4f   (warp size %d, original numbering)\n", ut, ws);
    printf("U_thread (sorted): %.4f   (if vertices were renumbered by in-degree)\n", uts);
    printf("U_warp           : %.4f\n", uw);
    std::vector<ThresholdSplit> splits;
    for (uint32_t T : ths) {
        ThresholdSplit sp = split_at(deg, T);
        splits.push_back(sp);
        printf("T=%-4u high(d>=T) : %.2f%% of vertices, %.2f%% of edges\n", T, 100 * sp.high_vertex_frac, 100 * sp.high_edge_frac);
    }

    if (!csv.empty()) {
        bool exists = false;
        if (FILE* t = fopen(csv.c_str(), "r")) { exists = true; fclose(t); }
        FILE* f = fopen(csv.c_str(), "a");
        if (!f) { fprintf(stderr, "cannot write %s\n", csv.c_str()); return 1; }
        if (!exists) {
            fprintf(f, "name,n,m,avg_in,max_in,p50,p95,p99,dskew,zero_in_frac,dangling_frac,max_out,u_thread,u_thread_sorted,u_warp");
            for (auto& sp : splits) fprintf(f, ",T%u_high_vertex_frac,T%u_high_edge_frac", sp.T, sp.T);
            fprintf(f, "\n");
        }
        fprintf(f, "%s,%llu,%llu,%.6f,%u,%u,%u,%u,%.6f,%.6f,%.6f,%u,%.9f,%.9f,%.9f", name.c_str(),
                (unsigned long long)s.n, (unsigned long long)s.m, s.avg_in, s.max_in, s.p50, s.p95, s.p99,
                s.dskew, s.zero_in_frac, s.dangling_frac, s.max_out, ut, uts, uw);
        for (auto& sp : splits) fprintf(f, ",%.9f,%.9f", sp.high_vertex_frac, sp.high_edge_frac);
        fprintf(f, "\n");
        fclose(f);
    }
    return 0;
}
