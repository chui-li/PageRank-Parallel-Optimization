// pr_omp: OpenMP pull-style PageRank (FP32 / FP64) with a built-in serial baseline.
//
// Same algorithm and numerics as pr_serial:
//   contrib[u] = r[u]/outdeg[u];  S = sum of r[u] over dangling u;
//   r'[v] = (1-d)/n + d * ( sum_{u->v} contrib[u] + S/n ).
// Parallelisation (proposal C2/C3): the outer loop over destination vertices v is split among
// threads. Each v writes only rn[v], so the pull loop needs no atomics, and the per-vertex edge
// sum is accumulated sequentially in edge order -> bit-identical to the serial per-vertex sums.
// Only the global reductions (dangling sum, L1 difference, accumulated in double) can differ in
// the last bits when the thread count changes.
//
// What is measured per (schedule, threads) configuration:
//   * whole-iteration time and pull-loop-only time (median over repeats)
//   * speedup / parallel efficiency against the serial baseline run inside this same binary
//   * load imbalance of the pull loop: sum over iterations of (slowest thread's busy time) divided
//     by sum over iterations of (mean thread busy time).  1.0 = perfectly balanced.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "graph.hpp"

namespace {

constexpr int kPad = 8;  // doubles per cache line, to avoid false sharing in the per-thread timers

template <class T>
struct Result {
    std::vector<T> r;
    int iters = 0;
    double l1_last = -1;    // L1 difference between the last two iterates
    double total_ms = 0;    // all iterations, whole-iteration timing
    double pull_ms = 0;     // pull loop only
    double sum_max = 0;     // sum over iterations of the slowest thread's pull time (ms)
    double sum_mean = 0;    // sum over iterations of the mean thread pull time (ms)
    int threads_used = 1;
};

// ---------------------------------------------------------------- serial baseline
template <class T>
Result<T> run_serial(const CscGraph& g, double d, int iters, bool until_converged, double tol) {
    const int64_t n = (int64_t)g.n;
    const uint64_t* ip = g.in_ptr.data();
    const uint32_t* ix = g.in_idx.data();
    const uint32_t* od = g.out_deg.data();
    Result<T> res;
    std::vector<T> r((size_t)n, (T)(1.0 / (double)n)), rn((size_t)n), contrib((size_t)n);
    const T dd = (T)d;
    for (int it = 0; it < iters; ++it) {
        double t0 = omp_get_wtime();
        double dangling = 0;
        for (int64_t u = 0; u < n; ++u) {
            if (od[u]) contrib[u] = r[u] / (T)od[u];
            else { contrib[u] = 0; dangling += (double)r[u]; }
        }
        const T base = (T)((1.0 - d) / (double)n + d * dangling / (double)n);
        double t1 = omp_get_wtime();
        for (int64_t v = 0; v < n; ++v) {
            T sum = 0;
            for (uint64_t e = ip[v]; e < ip[v + 1]; ++e) sum += contrib[ix[e]];
            rn[v] = base + dd * sum;
        }
        double t2 = omp_get_wtime();
        res.total_ms += (t2 - t0) * 1e3;
        res.pull_ms += (t2 - t1) * 1e3;
        res.sum_max += (t2 - t1) * 1e3;
        res.sum_mean += (t2 - t1) * 1e3;
        res.iters = it + 1;
        if (until_converged || it == iters - 1) {  // not timed
            double l1 = 0;
            for (int64_t v = 0; v < n; ++v) l1 += std::fabs((double)rn[v] - (double)r[v]);
            res.l1_last = l1;
            r.swap(rn);
            if (until_converged && l1 < tol) break;
        } else {
            r.swap(rn);
        }
    }
    res.r = std::move(r);
    return res;
}

// ---------------------------------------------------------------- OpenMP version
// The pull loop uses schedule(runtime); the caller sets the policy with omp_set_schedule().
// The contribution loop has uniform work per vertex and always uses a plain static schedule.
template <class T>
Result<T> run_omp(const CscGraph& g, double d, int iters, bool until_converged, double tol, int threads) {
    const int64_t n = (int64_t)g.n;
    const uint64_t* ip = g.in_ptr.data();
    const uint32_t* ix = g.in_idx.data();
    const uint32_t* od = g.out_deg.data();
    Result<T> res;
    std::vector<T> r((size_t)n, (T)(1.0 / (double)n)), rn((size_t)n), contrib((size_t)n);
    T* contrib_p = contrib.data();
    const T dd = (T)d;
    omp_set_num_threads(threads);
    std::vector<double> tt((size_t)threads * kPad, 0.0);  // per-thread busy time of the pull loop
    int actual = threads;

    for (int it = 0; it < iters; ++it) {
        const T* rp = r.data();
        T* rnp = rn.data();
        double t0 = omp_get_wtime();
        double dangling = 0;
#pragma omp parallel for schedule(static) reduction(+ : dangling)
        for (int64_t u = 0; u < n; ++u) {
            if (od[u]) contrib_p[u] = rp[u] / (T)od[u];
            else { contrib_p[u] = 0; dangling += (double)rp[u]; }
        }
        const T base = (T)((1.0 - d) / (double)n + d * dangling / (double)n);
        std::fill(tt.begin(), tt.end(), 0.0);
        double t1 = omp_get_wtime();
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            if (tid == 0) actual = omp_get_num_threads();
            const double s = omp_get_wtime();
#pragma omp for schedule(runtime) nowait
            for (int64_t v = 0; v < n; ++v) {
                T sum = 0;
                for (uint64_t e = ip[v]; e < ip[v + 1]; ++e) sum += contrib_p[ix[e]];
                rnp[v] = base + dd * sum;
            }
            tt[(size_t)tid * kPad] = (omp_get_wtime() - s) * 1e3;
        }  // implicit barrier
        double t2 = omp_get_wtime();
        res.total_ms += (t2 - t0) * 1e3;
        res.pull_ms += (t2 - t1) * 1e3;
        double mx = 0, sm = 0;
        for (int k = 0; k < actual; ++k) { mx = std::max(mx, tt[(size_t)k * kPad]); sm += tt[(size_t)k * kPad]; }
        res.sum_max += mx;
        res.sum_mean += sm / actual;
        res.threads_used = actual;
        res.iters = it + 1;
        if (until_converged || it == iters - 1) {  // not timed
            double l1 = 0;
#pragma omp parallel for schedule(static) reduction(+ : l1)
            for (int64_t v = 0; v < n; ++v) l1 += std::fabs((double)rnp[v] - (double)rp[v]);
            res.l1_last = l1;
            r.swap(rn);
            if (until_converged && l1 < tol) break;
        } else {
            r.swap(rn);
        }
    }
    res.r = std::move(r);
    return res;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

std::vector<int> parse_int_list(const std::string& s) {
    std::vector<int> out;
    size_t p = 0;
    while (p < s.size()) {
        size_t q = s.find(',', p);
        if (q == std::string::npos) q = s.size();
        int x = atoi(s.substr(p, q - p).c_str());
        if (x > 0) out.push_back(x);
        p = q + 1;
    }
    return out;
}

struct Options {
    std::string name, sched = "static", prec = "fp32", dump, csv, threads = "1,2,4,8";
    int chunk = 0, iters = 20, repeat = 5, warmup = 1, max_iters = 200;
    double d = 0.85, tol = 0;
    bool converge = false;
};

void set_schedule(const std::string& s, int chunk) {
    if (s == "static") omp_set_schedule(omp_sched_static, chunk);
    else if (s == "dynamic") omp_set_schedule(omp_sched_dynamic, chunk > 0 ? chunk : 1);
    else if (s == "guided") omp_set_schedule(omp_sched_guided, chunk > 0 ? chunk : 1);
}

template <class T>
int drive(const CscGraph& g, const Options& o) {
    const std::vector<int> tl = parse_int_list(o.threads);
    if (tl.empty()) { fprintf(stderr, "--threads needs a list such as 1,2,4,8\n"); return 1; }
    set_schedule(o.sched, o.chunk);
    omp_sched_t kind; int chunk_eff;
    omp_get_schedule(&kind, &chunk_eff);
    printf("graph %s | %s | n=%llu m=%llu | schedule=%s chunk=%d | OMP_PROC_BIND=%s | logical cpus=%d\n",
           o.name.c_str(), o.prec.c_str(), (unsigned long long)g.n, (unsigned long long)g.m, o.sched.c_str(),
           chunk_eff, getenv("OMP_PROC_BIND") ? getenv("OMP_PROC_BIND") : "(unset)", omp_get_num_procs());

    Result<T> last;
    if (o.converge) {
        for (int th : tl) {
            last = run_omp<T>(g, o.d, o.max_iters, true, o.tol, th);
            printf("threads=%d converged mode: %d iterations, final L1 diff %.3e (tol %.1e)%s\n", th, last.iters,
                   last.l1_last, o.tol, last.l1_last < o.tol ? "" : "  [NOT converged: raise --max-iters]");
        }
    } else {
        // serial baseline, measured in this binary with the same warm-up / repeat policy
        for (int w = 0; w < o.warmup; ++w) run_serial<T>(g, o.d, o.iters, false, 0);
        std::vector<double> st, sp;
        for (int k = 0; k < o.repeat; ++k) {
            auto s = run_serial<T>(g, o.d, o.iters, false, 0);
            st.push_back(s.total_ms); sp.push_back(s.pull_ms);
        }
        const double s_tot = median(st), s_pull = median(sp);
        printf("serial baseline : %.3f ms/iter whole, %.3f ms/iter pull-only\n", s_tot / o.iters, s_pull / o.iters);
        printf("%-7s %-12s %-12s %-9s %-9s %-9s %-9s %-10s\n", "threads", "whole ms/it", "pull ms/it", "speedup",
               "pull spd", "effic.", "imbalance", "MTEPS");

        bool exists = false;
        if (!o.csv.empty()) {
            if (FILE* t = fopen(o.csv.c_str(), "r")) { exists = true; fclose(t); }
        }
        FILE* f = o.csv.empty() ? nullptr : fopen(o.csv.c_str(), "a");
        if (f && !exists)
            fprintf(f, "graph,version,schedule,chunk,threads,precision,n,m,iters,repeats,total_ms,iter_ms,pull_iter_ms,"
                       "teps,serial_iter_ms,speedup,pull_speedup,efficiency,imbalance\n");
        if (f)  // the serial row, so one CSV is self-contained
            fprintf(f, "%s,serial,-,0,1,%s,%llu,%llu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,1,1,1,1\n", o.name.c_str(),
                    o.prec.c_str(), (unsigned long long)g.n, (unsigned long long)g.m, o.iters, o.repeat, s_tot,
                    s_tot / o.iters, s_pull / o.iters, (double)g.m * o.iters / (s_tot / 1e3), s_tot / o.iters);

        for (int th : tl) {
            for (int w = 0; w < o.warmup; ++w) run_omp<T>(g, o.d, o.iters, false, 0, th);
            std::vector<double> tot, pull, imb;
            for (int k = 0; k < o.repeat; ++k) {
                last = run_omp<T>(g, o.d, o.iters, false, 0, th);
                tot.push_back(last.total_ms);
                pull.push_back(last.pull_ms);
                imb.push_back(last.sum_mean > 0 ? last.sum_max / last.sum_mean : 1.0);
            }
            const double mt = median(tot), mp = median(pull), mi = median(imb);
            const double speedup = s_tot / mt, pspeed = s_pull / mp, eff = speedup / last.threads_used;
            const double teps = (double)g.m * o.iters / (mt / 1e3);
            printf("%-7d %-12.3f %-12.3f %-9.2f %-9.2f %-9.2f %-9.3f %-10.1f%s\n", last.threads_used, mt / o.iters,
                   mp / o.iters, speedup, pspeed, eff, mi, teps / 1e6,
                   last.threads_used != th ? "  [WARNING: fewer threads granted than requested]" : "");
            if (f)
                fprintf(f, "%s,omp,%s,%d,%d,%s,%llu,%llu,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%.4f\n",
                        o.name.c_str(), o.sched.c_str(), chunk_eff, last.threads_used, o.prec.c_str(),
                        (unsigned long long)g.n, (unsigned long long)g.m, o.iters, o.repeat, mt, mt / o.iters,
                        mp / o.iters, teps, s_tot / o.iters, speedup, pspeed, eff, mi);
        }
        if (f) fclose(f);
        printf("final L1 diff between last two iterates: %.3e\n", last.l1_last);
    }
    double sum = 0;
    for (T x : last.r) sum += (double)x;
    printf("sum of ranks    : %.9f (should be ~1)\n", sum);
    if (!o.dump.empty()) {
        FILE* f = fopen(o.dump.c_str(), "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", o.dump.c_str()); return 1; }
        std::vector<double> out(last.r.begin(), last.r.end());
        fwrite(out.data(), sizeof(double), out.size(), f);
        fclose(f);
        printf("ranks of the last thread count written to %s (raw float64)\n", o.dump.c_str());
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr,
                "usage: %s graph.bin [--threads 1,2,4,8] [--schedule static|dynamic|guided] [--chunk N]\n"
                "          [--precision fp32|fp64] [--iters 20] [--repeat 5] [--warmup 1]\n"
                "          [--tol 1e-4 --max-iters 200] (convergence mode) [--damping 0.85]\n"
                "          [--name NAME] [--csv out.csv] [--dump ranks.f64]\n"
                "  static: --chunk 0 = one contiguous block per thread; dynamic/guided: default chunk 1\n"
                "  tip: OMP_PROC_BIND=close OMP_PLACES=cores for stable scalability numbers\n",
                argv[0]);
        return 1;
    }
    Options o;
    o.name = argv[1];
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string k = argv[i], v = argv[i + 1];
        if (k == "--threads") o.threads = v;
        else if (k == "--schedule") o.sched = v;
        else if (k == "--chunk") o.chunk = atoi(v.c_str());
        else if (k == "--precision") o.prec = v;
        else if (k == "--iters") o.iters = atoi(v.c_str());
        else if (k == "--repeat") o.repeat = atoi(v.c_str());
        else if (k == "--warmup") o.warmup = atoi(v.c_str());
        else if (k == "--tol") { o.tol = atof(v.c_str()); o.converge = true; }
        else if (k == "--max-iters") o.max_iters = atoi(v.c_str());
        else if (k == "--damping") o.d = atof(v.c_str());
        else if (k == "--name") o.name = v;
        else if (k == "--csv") o.csv = v;
        else if (k == "--dump") o.dump = v;
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    if (o.sched != "static" && o.sched != "dynamic" && o.sched != "guided") {
        fprintf(stderr, "--schedule must be static, dynamic or guided\n");
        return 1;
    }
    if (o.repeat < 1 || o.iters < 1) { fprintf(stderr, "--repeat and --iters must be >= 1\n"); return 1; }
    CscGraph g;
    if (!load_binary(g, argv[1])) { fprintf(stderr, "cannot read %s\n", argv[1]); return 1; }
    if (o.prec == "fp32") return drive<float>(g, o);
    if (o.prec == "fp64") return drive<double>(g, o);
    fprintf(stderr, "--precision must be fp32 or fp64\n");
    return 1;
}
