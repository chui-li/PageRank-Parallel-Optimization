// rankcmp: compare two rank vectors (raw float64): L1 error, max abs error, top-K overlap.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <vector>

static bool read_all(const char* path, std::vector<double>& v) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    v.resize((size_t)sz / sizeof(double));
    bool ok = fread(v.data(), sizeof(double), v.size(), f) == v.size();
    fclose(f);
    return ok;
}

static std::vector<uint32_t> topk(const std::vector<double>& r, size_t k) {
    std::vector<uint32_t> idx(r.size());
    std::iota(idx.begin(), idx.end(), 0);
    k = std::min(k, r.size());
    std::partial_sort(idx.begin(), idx.begin() + (long)k, idx.end(), [&](uint32_t a, uint32_t b) {
        return r[a] != r[b] ? r[a] > r[b] : a < b;
    });
    idx.resize(k);
    std::sort(idx.begin(), idx.end());
    return idx;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s a.f64 b.f64 [--k 100] [--perm new2old.u32]\n", argv[0]); return 1; }
    size_t K = 100;
    const char* perm_path = nullptr;  // a is from a graphreorder'ed graph: map it back to b's numbering
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--k")) K = (size_t)atol(argv[i + 1]);
        else if (!strcmp(argv[i], "--perm")) perm_path = argv[i + 1];
    }
    std::vector<double> a, b;
    if (!read_all(argv[1], a) || !read_all(argv[2], b)) { fprintf(stderr, "cannot read inputs\n"); return 1; }
    if (a.size() != b.size()) { fprintf(stderr, "size mismatch: %zu vs %zu\n", a.size(), b.size()); return 1; }
    if (perm_path) {
        FILE* f = fopen(perm_path, "rb");
        std::vector<uint32_t> new2old(a.size());
        bool ok = f && fread(new2old.data(), 4, a.size(), f) == a.size() && fgetc(f) == EOF;
        if (f) fclose(f);
        if (!ok) { fprintf(stderr, "cannot read %s (or its size is not n)\n", perm_path); return 1; }
        std::vector<double> orig(a.size());
        for (size_t i = 0; i < a.size(); ++i) orig[new2old[i]] = a[i];
        a.swap(orig);
    }
    double l1 = 0, mx = 0;
    for (size_t i = 0; i < a.size(); ++i) { double e = std::fabs(a[i] - b[i]); l1 += e; mx = std::max(mx, e); }
    auto ta = topk(a, K), tb = topk(b, K);
    std::vector<uint32_t> inter;
    std::set_intersection(ta.begin(), ta.end(), tb.begin(), tb.end(), std::back_inserter(inter));
    printf("l1=%.12e max_abs=%.12e top%zu_overlap=%.4f\n", l1, mx, ta.size(), ta.empty() ? 1.0 : (double)inter.size() / (double)ta.size());
    return 0;
}
