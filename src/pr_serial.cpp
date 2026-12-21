// pr_serial: serial pull-style PageRank (FP32 or FP64) on a .bin CSC graph.
//
// Per iteration:  contrib[u] = r[u]/outdeg[u];  S = sum of r[u] over dangling u;
//                 r'[v] = (1-d)/n + d * ( sum_{u->v} contrib[u] + S/n ).
// Per-vertex edge sums use the working type T (float for fp32). Global reductions (dangling
// sum, L1 difference) accumulate in double. Whole-iteration time and pull-loop-only time are
// recorded separately.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "graph.hpp"

// --dangling ignore: drop the rank mass of vertices without out-edges (what GAP's pr.cc does).
// Default (uniform): redistribute it evenly, as in the proposal's formula.
static bool g_ignore_dangling = false;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

template <class T>
struct Result {
    std::vector<T> r;
    int iters = 0;
    double l1_last = -1;          // L1 difference between the last two iterates
    double total_ms = 0;          // all iterations, whole-iteration timing
    double pull_ms = 0;           // pull loop only
};

template <class T>
Result<T> run(const CscGraph& g, double d, int iters, bool until_converged, double tol) {
    const uint64_t n = g.n;
    Result<T> res;
    std::vector<T> r(n, (T)(1.0 / (double)n)), rn(n), contrib(n);
    const T dd = (T)d;
    for (int it = 0; it < iters; ++it) {
        double t0 = now_ms();
        double dangling = 0;
        for (uint64_t u = 0; u < n; ++u) {
            uint32_t od = g.out_deg[u];
            if (od) contrib[u] = r[u] / (T)od;
            else { contrib[u] = 0; dangling += (double)r[u]; }
        }
        const T base = (T)((1.0 - d) / (double)n + (g_ignore_dangling ? 0.0 : d * dangling / (double)n));
        double t1 = now_ms();
        for (uint64_t v = 0; v < n; ++v) {
            T sum = 0;
            for (uint64_t e = g.in_ptr[v]; e < g.in_ptr[v + 1]; ++e) sum += contrib[g.in_idx[e]];
            rn[v] = base + dd * sum;
        }
        double t2 = now_ms();
        res.total_ms += t2 - t0;
        res.pull_ms += t2 - t1;
        bool last = (it == iters - 1);
        if (until_converged || last) {   // not timed
            double l1 = 0;
            for (uint64_t v = 0; v < n; ++v) l1 += std::fabs((double)rn[v] - (double)r[v]);
            res.l1_last = l1;
            r.swap(rn);
            res.iters = it + 1;
            if (until_converged && l1 < tol) break;
        } else {
            r.swap(rn);
            res.iters = it + 1;
        }
    }
    res.r = std::move(r);
    return res;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class T>
int drive(const CscGraph& g, const std::string& prec, const std::string& name, double d, int iters,
          int repeat, int warmup, bool converge, double tol, const std::string& dump, const std::string& csv) {
    Result<T> last;
    std::vector<double> tot, pull;
    if (converge) {
        last = run<T>(g, d, iters, true, tol);
        printf("converged mode: %d iterations, final L1 diff %.3e (tol %.1e)%s\n", last.iters, last.l1_last, tol,
               last.l1_last < tol ? "" : "  [NOT converged: raise --max-iters]");
    } else {
        for (int w = 0; w < warmup; ++w) run<T>(g, d, iters, false, 0);
        for (int k = 0; k < repeat; ++k) {
            last = run<T>(g, d, iters, false, 0);
            tot.push_back(last.total_ms);
            pull.push_back(last.pull_ms);
        }
        double mt = median(tot), mp = median(pull);
        double teps = (double)g.m * iters / (mt / 1e3);
        printf("graph %s | %s | n=%llu m=%llu | %d iterations x %d repeats (median)\n", name.c_str(), prec.c_str(),
               (unsigned long long)g.n, (unsigned long long)g.m, iters, repeat);
        printf("whole iteration : %.3f ms/iter  (total %.2f ms)\n", mt / iters, mt);
        printf("pull loop only  : %.3f ms/iter\n", mp / iters);
        printf("TEPS            : %.3f MTEPS (whole)  %.3f MTEPS (pull only)\n", teps / 1e6,
               (double)g.m * iters / (mp / 1e3) / 1e6);
        printf("final L1 diff between last two iterates: %.3e\n", last.l1_last);
        if (!csv.empty()) {
            bool exists = false;
            if (FILE* t = fopen(csv.c_str(), "r")) { exists = true; fclose(t); }
            FILE* f = fopen(csv.c_str(), "a");
            if (f) {
                if (!exists) fprintf(f, "graph,version,precision,n,m,iters,repeats,total_ms,iter_ms,pull_iter_ms,teps\n");
                fprintf(f, "%s,serial,%s,%llu,%llu,%d,%d,%.6f,%.6f,%.6f,%.6f\n", name.c_str(), prec.c_str(),
                        (unsigned long long)g.n, (unsigned long long)g.m, iters, repeat, mt, mt / iters, mp / iters, teps);
                fclose(f);
            }
        }
    }
    double sum = 0;
    for (T x : last.r) sum += (double)x;
    printf("sum of ranks    : %.9f (should be ~1)\n", sum);
    if (!dump.empty()) {
        FILE* f = fopen(dump.c_str(), "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", dump.c_str()); return 1; }
        std::vector<double> out(last.r.begin(), last.r.end());
        fwrite(out.data(), sizeof(double), out.size(), f);
        fclose(f);
        printf("ranks written to %s (raw float64)\n", dump.c_str());
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s graph.bin [--precision fp32|fp64] [--iters 20] [--repeat 5] [--warmup 1]\n"
                "          [--tol 1e-4 --max-iters 200] (convergence mode) [--damping 0.85]\n"
                "          [--name NAME] [--csv out.csv] [--dump ranks.f64]\n"
                "          [--dangling uniform|ignore]  (ignore = GAP semantics, for comparison only)\n", argv[0]);
        return 1;
    }
    std::string prec = "fp32", name = argv[1], dump, csv;
    int iters = 20, repeat = 5, warmup = 1, max_iters = 200;
    double d = 0.85, tol = 0;
    bool converge = false;
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--precision") prec = v;
        else if (k == "--iters") iters = atoi(v.c_str());
        else if (k == "--repeat") repeat = atoi(v.c_str());
        else if (k == "--warmup") warmup = atoi(v.c_str());
        else if (k == "--tol") { tol = atof(v.c_str()); converge = true; }
        else if (k == "--max-iters") max_iters = atoi(v.c_str());
        else if (k == "--damping") d = atof(v.c_str());
        else if (k == "--dangling") {
            if (v == "ignore") g_ignore_dangling = true;
            else if (v != "uniform") { fprintf(stderr, "--dangling must be uniform or ignore\n"); return 1; }
        }
        else if (k == "--name") name = v;
        else if (k == "--csv") csv = v;
        else if (k == "--dump") dump = v;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if (converge) iters = max_iters;
    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    if (prec == "fp32") return drive<float>(g, prec, name, d, iters, repeat, warmup, converge, tol, dump, csv);
    if (prec == "fp64") return drive<double>(g, prec, name, d, iters, repeat, warmup, converge, tol, dump, csv);
    fprintf(stderr, "--precision must be fp32 or fp64\n");
    return 1;
}
