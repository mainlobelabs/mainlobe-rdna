/* spec_card.cpp -- MAINLOBE sampled drafts on a card: libr4d's draft_sample and sample_pick_spec
 * (libr4d/r4d_spec_sample_f32.hip) launched on gfx1201 through the built libr4d.so, held to the
 * host reference core/sample/spec_ref.cpp (compiled in).
 *
 *   1. draft_sample at the engine's shape (64 pairs a row, kq 16) and the edges: proposals and
 *      q-cache rows against the reference. The device's expf may differ from libref's by an ulp,
 *      so q is compared to 2e-6 relative and a proposal may differ only where its draw sits that
 *      close to a CDF boundary (counted, must be < 0.5 %).
 *   2. sample_pick_spec against the reference, same rule (block sums vs sequential sums).
 *   3. Losslessness on the card: 200k rows a case of drafts drawn by the device and verified by
 *      the device over sample_pick's draw, chi-square of the emitted tokens against p, for a
 *      production-like plane (top_k 20 of a 1024-wide plane, top_p 0.95) and synthetic shapes.
 *   4. Launch cost at 8 sequences x 4 verify rows and 8 drafting rows: microseconds a launch.
 *
 * Build (in the radiance-mainlobe build image; see mainlobe/gpu-tests.sh):
 *   g++-14 -std=c++20 -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I/src/abi -I/src/core \
 *     /src/mainlobe/gpu/spec_card.cpp -L/opt/rocm/lib -lamdhip64 -ldl -o /tmp/spec_card
 * Run: /tmp/spec_card [path/to/libr4d.so]   (exit 0 = pass)
 */
#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include "rad_abi.h"
#include "rad_sample.h"

#include "sample/spec_ref.cpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

typedef int (*LaunchFn)(const RadArgs*, RadStream);
LaunchFn g_draft = nullptr, g_pick = nullptr;
hipStream_t g_stream = nullptr;
int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}
#define HIPCHK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::printf("HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

uint64_t mix(uint64_t a, uint64_t b) { return rad_sample_splitmix64(a * 0x9E3779B97F4A7C15ull ^ b); }
float hv(uint64_t h, float lo, float hi) {
    return lo + (hi - lo) * (float)(uint32_t)(rad_sample_splitmix64(h) >> 40) * (1.0f / 16777216.0f);
}
RadTensor t2(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }

template <class T> struct Dev {
    T* p = nullptr; size_t n = 0;
    explicit Dev(const std::vector<T>& h) : n(h.size()) {
        if (hipMalloc(&p, n * sizeof(T)) != hipSuccess) p = nullptr;
        else (void)hipMemcpy(p, h.data(), n * sizeof(T), hipMemcpyHostToDevice);
    }
    ~Dev() { if (p) (void)hipFree(p); }
    void get(std::vector<T>& h) const { (void)hipMemcpy(h.data(), p, n * sizeof(T), hipMemcpyDeviceToHost); }
};

int draft(Dev<float>& pairs, Dev<RadDraftRow>& rows, Dev<int32_t>& prop, Dev<uint32_t>& cache,
          int M, int n, int kq) {
    RadTensor t[4] = { t2(pairs.p, RAD_F32, M, 2 * n), t2(rows.p, RAD_U32, M, sizeof(RadDraftRow) / 4),
                       t2(prop.p, RAD_I32, M, 1),
                       t2(cache.p, RAD_U32, (int64_t)cache.n / rad_qcache_words(kq), rad_qcache_words(kq)) };
    RadParam p[3] = { pint("M", M), pint("n", n), pint("kq", kq) };
    RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 3;
    return g_draft(&a, (RadStream)g_stream);
}
int pick(Dev<int32_t>& ci, Dev<float>& cv, Dev<RadSampleParams>& sp, Dev<RadSpecRow>& spec,
         Dev<uint32_t>& cache, Dev<int32_t>& tok, int M, int nc, int kq) {
    RadTensor t[6] = { t2(ci.p, RAD_I32, M, nc), t2(cv.p, RAD_F32, M, nc),
                       t2(sp.p, RAD_U32, M, sizeof(RadSampleParams) / 4),
                       t2(spec.p, RAD_U32, M, sizeof(RadSpecRow) / 4),
                       t2(cache.p, RAD_U32, (int64_t)cache.n / rad_qcache_words(kq), rad_qcache_words(kq)),
                       t2(tok.p, RAD_I32, M, 1) };
    RadParam p[3] = { pint("M", M), pint("n_cand", nc), pint("kq", kq) };
    RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 3;
    return g_pick(&a, (RadStream)g_stream);
}

int32_t host_pick(const int32_t* ci, const float* cv, int nc, uint64_t seed, uint64_t pos) {
    float mx = -INFINITY;
    for (int i = 0; i < nc; ++i) if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
    float sum = 0.0f;
    for (int i = 0; i < nc; ++i) if (ci[i] >= 0) sum += (float)std::exp((double)(cv[i] - mx));
    const float inv = 1.0f / sum, u = rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_PICK, pos);
    float cum = 0.0f; int32_t last = -1;
    for (int i = 0; i < nc; ++i) {
        if (ci[i] < 0) continue;
        if (cv[i] > -INFINITY) last = ci[i];
        cum += (float)std::exp((double)(cv[i] - mx)) * inv;
        if (u < cum) return ci[i];
    }
    return last;
}

/* A target plane like the engine's: `width` slots, the top_k largest of `V` logits descending,
 * top_p's prefix, holes after. */
void plane(const std::vector<float>& lg, int top_k, float top_p, int width, int32_t* ci, float* cv) {
    const int V = (int)lg.size();
    std::vector<int> ord(V);
    for (int i = 0; i < V; ++i) ord[i] = i;
    for (int i = 0; i < V; ++i)
        for (int j = i + 1; j < V; ++j)
            if (lg[ord[j]] > lg[ord[i]] || (lg[ord[j]] == lg[ord[i]] && ord[j] < ord[i])) std::swap(ord[i], ord[j]);
    int keep = top_k > 0 && top_k < V ? top_k : V;
    if (keep > width) keep = width;
    for (int i = 0; i < width; ++i) { ci[i] = -1; cv[i] = -INFINITY; }
    float mx = lg[ord[0]], s = 0;
    for (int i = 0; i < keep; ++i) s += (float)std::exp((double)(lg[ord[i]] - mx));
    float cum = 0;
    for (int i = 0; i < keep; ++i) {
        ci[i] = ord[i]; cv[i] = lg[ord[i]];
        cum += (float)std::exp((double)(lg[ord[i]] - mx)) / s;
        if (top_p < 1.0f && cum >= top_p) break;
    }
}

double chi2_crit(int df, double z = 5.0) {
    const double k = df, a = 2.0 / (9.0 * k), t = 1.0 - a + z * std::sqrt(a);
    return k * t * t * t;
}

}  /* namespace */

int main(int argc, char** argv) {
    const char* so = argc > 1 ? argv[1] : "/build/radiance_home/kernels/libr4d.so";
    void* h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::printf("cannot load %s: %s\n", so, dlerror()); return 2; }
    g_draft = (LaunchFn)dlsym(h, "r4d_rad_draft_sample");
    g_pick = (LaunchFn)dlsym(h, "r4d_rad_sample_pick_spec");
    if (!g_draft || !g_pick) { std::printf("%s lacks the sampled-draft launches\n", so); return 2; }
    HIPCHK(hipSetDevice(0));
    HIPCHK(hipStreamCreate(&g_stream));
    hipDeviceProp_t prop{};
    HIPCHK(hipGetDeviceProperties(&prop, 0));
    std::printf("device 0: %s (%s)\n", prop.name, prop.gcnArchName);

    /* ---- 1. draft_sample against the reference */
    {
        const int M = 4096, n = 64, kq = 16;
        std::vector<float> pairs((size_t)M * n * 2);
        std::vector<RadDraftRow> rows(M);
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < n; ++j) {
                int32_t id = (int32_t)((mix(m, j) % 3800) * 32 + (j % 32)) + (j >= 32 ? 124160 / 2 : 0);
                float v = hv(mix(m, 500 + j), -8.0f, 12.0f);
                if (j % 11 == 10 && m % 5 == 0) { id = -1; v = -INFINITY; }
                std::memcpy(&pairs[((size_t)m * n + j) * 2], &id, 4);
                pairs[((size_t)m * n + j) * 2 + 1] = v;
            }
            RadDraftRow& r = rows[m];
            const float temps[4] = { 1.0f, 0.7f, 0.0f, 1.3f };
            r.seed = mix(3, m); r.pos = (uint64_t)(m << 7) | 1;
            r.temp = temps[m % 4]; r.top_k = m % 3 ? 20 : 0; r.top_p = m % 2 ? 0.95f : 1.0f;
            r.cache_row = m; r.stamp_id = 1; r.stamp_pos = (uint32_t)r.pos;
        }
        const int64_t W = rad_qcache_words(kq);
        std::vector<uint32_t> c_ref((size_t)M * W, 0), c_dev((size_t)M * W, 0);
        std::vector<int32_t> p_ref(M, -7), p_dev(M, -7);
        for (int m = 0; m < M; ++m)
            rad::draft_sample_row(&pairs[(size_t)m * n * 2], n, rows[m], kq, &p_ref[m], &c_ref[(size_t)m * W]);
        Dev<float> dp(pairs); Dev<RadDraftRow> dr(rows); Dev<int32_t> dprop(p_dev); Dev<uint32_t> dc(c_dev);
        check(draft(dp, dr, dprop, dc, M, n, kq) == RAD_OK, "draft_sample launches");
        HIPCHK(hipStreamSynchronize(g_stream));
        dprop.get(p_dev); dc.get(c_dev);
        int pd = 0, qd = 0; double worst = 0;
        for (int m = 0; m < M; ++m) {
            pd += p_dev[m] != p_ref[m];
            for (int64_t w = 0; w < W; ++w) {
                const uint32_t a = c_ref[(size_t)m * W + w], b = c_dev[(size_t)m * W + w];
                if (w >= RAD_QCACHE_HDR && (w - RAD_QCACHE_HDR) % 2 == 1) {
                    float fa, fb; std::memcpy(&fa, &a, 4); std::memcpy(&fb, &b, 4);
                    const double rel = fa != 0 ? std::fabs((double)fa - fb) / std::fabs((double)fa) : std::fabs((double)fb);
                    worst = std::max(worst, rel);
                } else if (w != 0) {
                    qd += a != b;
                }
            }
        }
        std::printf("     draft_sample: %d/%d proposals differ, %d id/count/stamp words differ, worst q rel %.2e\n",
                    pd, M, qd, worst);
        check(pd * 200 < M, "draft_sample proposals match the reference (< 0.5 %)");
        check(worst < 2e-6, "draft_sample q matches to 2e-6");
    }

    /* ---- 3 (and 2). losslessness on the card */
    struct Case { const char* name; int V, top_k, n_q, width; float top_p, tq; };
    const Case cases[] = {
        { "production-like: 20 of 1024, p .95; q 64 pairs, kq 16", 200, 20, 64, 1024, 0.95f, 1.0f },
        { "small: 8 tokens, q sharper", 8, 0, 8, 16, 1.0f, 0.6f },
        { "small: 8 tokens, q flatter", 8, 0, 8, 16, 1.0f, 1.8f },
    };
    for (const Case& c : cases) {
        const int M = 200000, kq = 16;
        std::vector<float> lp(c.V), lq(c.V);
        for (int t = 0; t < c.V; ++t) {
            lp[t] = hv(mix(77, t), -4.0f, 4.0f) + (t < 5 ? 2.0f : 0.0f);
            lq[t] = lp[t] + hv(mix(78, t), -1.5f, 1.5f);
        }
        std::vector<int32_t> ci1(c.width); std::vector<float> cv1(c.width);
        plane(lp, c.top_k, c.top_p, c.width, ci1.data(), cv1.data());
        /* p in token space, for the expectation */
        std::vector<double> p(c.V, 0.0);
        { double mx = -1e30, s = 0; for (int i = 0; i < c.width; ++i) if (ci1[i] >= 0) mx = std::max(mx, (double)cv1[i]);
          for (int i = 0; i < c.width; ++i) if (ci1[i] >= 0) s += std::exp(cv1[i] - mx);
          for (int i = 0; i < c.width; ++i) if (ci1[i] >= 0) p[ci1[i]] = std::exp(cv1[i] - mx) / s; }
        /* the draft's candidates: the first n_q tokens of q's order */
        std::vector<int> qo(c.V); for (int t = 0; t < c.V; ++t) qo[t] = t;
        for (int i = 0; i < c.V; ++i) for (int j = i + 1; j < c.V; ++j) if (lq[qo[j]] > lq[qo[i]]) std::swap(qo[i], qo[j]);
        const int nq = std::min(c.n_q, c.V);
        std::vector<float> pairs((size_t)M * nq * 2);
        std::vector<RadDraftRow> rows(M);
        std::vector<int32_t> ci((size_t)M * c.width);
        std::vector<float> cv((size_t)M * c.width);
        std::vector<RadSampleParams> sp(M);
        std::vector<RadSpecRow> spec(M);
        std::vector<int32_t> tok(M), prop(M, -1);
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < nq; ++j) {
                const int32_t id = qo[j];
                std::memcpy(&pairs[((size_t)m * nq + j) * 2], &id, 4);
                pairs[((size_t)m * nq + j) * 2 + 1] = lq[qo[j]];
            }
            rows[m] = RadDraftRow{}; rows[m].seed = mix(900, m); rows[m].pos = 7; rows[m].temp = c.tq;
            rows[m].top_p = c.top_p; rows[m].top_k = c.top_k; rows[m].cache_row = m;
            rows[m].stamp_id = 3; rows[m].stamp_pos = 7;
            std::memcpy(&ci[(size_t)m * c.width], ci1.data(), c.width * 4);
            std::memcpy(&cv[(size_t)m * c.width], cv1.data(), c.width * 4);
            sp[m] = RadSampleParams{}; sp[m].seed = rows[m].seed; sp[m].pos = 30; sp[m].temp = 1.0f;
        }
        const int64_t W = rad_qcache_words(kq);
        std::vector<uint32_t> cache((size_t)M * W, 0);
        Dev<float> dp(pairs); Dev<RadDraftRow> dr(rows); Dev<int32_t> dprop(prop); Dev<uint32_t> dc(cache);
        check(draft(dp, dr, dprop, dc, M, nq, kq) == RAD_OK, "draft_sample launches (chi-square)");
        HIPCHK(hipStreamSynchronize(g_stream));
        dprop.get(prop); dc.get(cache);
        for (int m = 0; m < M; ++m) {
            spec[m] = RadSpecRow{ prop[m], m, 3, 7 };
            tok[m] = host_pick(&ci[(size_t)m * c.width], &cv[(size_t)m * c.width], c.width, sp[m].seed, sp[m].pos);
        }
        std::vector<int32_t> want(M);
        int q_rows = 0;
        for (int m = 0; m < M && m < 20000; ++m) {
            bool qa = false, acc = false;
            want[m] = rad::pick_spec_row(&ci[(size_t)m * c.width], &cv[(size_t)m * c.width], c.width, sp[m], spec[m],
                                         cache.data(), M, kq, tok[m], &qa, &acc);
            q_rows += qa;
        }
        Dev<int32_t> dci(ci); Dev<float> dcv(cv); Dev<RadSampleParams> dsp(sp); Dev<RadSpecRow> dspec(spec);
        Dev<int32_t> dtok(tok);
        check(pick(dci, dcv, dsp, dspec, dc, dtok, M, c.width, kq) == RAD_OK, "sample_pick_spec launches");
        HIPCHK(hipStreamSynchronize(g_stream));
        dtok.get(tok);
        int diff = 0;
        for (int m = 0; m < 20000; ++m) diff += tok[m] != want[m];
        std::printf("     %s: %d q-aware rows of 20000 checked, %d differ from the reference\n", c.name, q_rows, diff);
        check(diff * 200 < 20000, "sample_pick_spec matches the reference (< 0.5 %)");
        std::vector<long> hist(c.V, 0);
        long acc = 0;
        for (int m = 0; m < M; ++m) { if (tok[m] >= 0 && tok[m] < c.V) ++hist[tok[m]]; acc += tok[m] == prop[m]; }
        double chi = 0, pool_e = 0, pool_o = 0; int bins = 0;
        for (int t = 0; t < c.V; ++t) {
            const double e = p[t] * M;
            if (e < 5) { pool_e += e; pool_o += hist[t]; continue; }
            chi += (hist[t] - e) * (hist[t] - e) / e; ++bins;
        }
        if (pool_e >= 5) { chi += (pool_o - pool_e) * (pool_o - pool_e) / pool_e; ++bins; }
        else if (pool_o > 10 + 3 * pool_e) chi += 1e9;
        const int df = std::max(1, bins - 1);
        std::printf("     %s: chi2 %.1f on %d df (crit %.1f), draft emitted %.3f\n", c.name, chi, df, chi2_crit(df),
                    (double)acc / M);
        check(chi < chi2_crit(df), "the card's output is distributed as p");
    }

    /* ---- 4. launch cost at the serving shape: 8 drafting rows; 32 verify rows */
    {
        const int Md = 8, n = 64, kq = 16, Mv = 32, nc = 1024;
        std::vector<float> pairs((size_t)Md * n * 2, 0.0f);
        for (int m = 0; m < Md; ++m) for (int j = 0; j < n; ++j) {
            const int32_t id = m * 1000 + j; std::memcpy(&pairs[((size_t)m * n + j) * 2], &id, 4);
            pairs[((size_t)m * n + j) * 2 + 1] = hv(mix(m, j), -3, 3);
        }
        std::vector<RadDraftRow> rows(Md);
        for (int m = 0; m < Md; ++m) { rows[m] = RadDraftRow{}; rows[m].temp = 1; rows[m].top_k = 20; rows[m].top_p = 0.95f;
                                       rows[m].cache_row = m; rows[m].seed = m; rows[m].pos = 1; rows[m].stamp_pos = 1; }
        std::vector<uint32_t> cache((size_t)Mv * rad_qcache_words(kq), 0);
        std::vector<int32_t> prop(Md);
        Dev<float> dp(pairs); Dev<RadDraftRow> dr(rows); Dev<int32_t> dprop(prop); Dev<uint32_t> dc(cache);
        std::vector<int32_t> ci((size_t)Mv * nc, -1); std::vector<float> cv((size_t)Mv * nc, -INFINITY);
        std::vector<RadSampleParams> sp(Mv); std::vector<RadSpecRow> spec(Mv); std::vector<int32_t> tok(Mv, 0);
        for (int m = 0; m < Mv; ++m) {
            for (int i = 0; i < 20; ++i) { ci[(size_t)m * nc + i] = (m % 8) * 1000 + i; cv[(size_t)m * nc + i] = hv(mix(m, i), -3, 3); }
            sp[m] = RadSampleParams{}; sp[m].seed = m % 8; sp[m].pos = 5;
            spec[m] = RadSpecRow{ -1, -1, 0, 0 };
        }
        (void)draft(dp, dr, dprop, dc, Md, n, kq);
        HIPCHK(hipStreamSynchronize(g_stream));
        dprop.get(prop);
        std::vector<uint32_t> c2((size_t)Mv * rad_qcache_words(kq)); dc.get(c2);
        for (int m = 0; m < Mv; ++m) if (m % 4 != 3) spec[m] = RadSpecRow{ prop[m % 8], m % 8, 0, 1 };
        Dev<int32_t> dci(ci); Dev<float> dcv(cv); Dev<RadSampleParams> dsp(sp); Dev<RadSpecRow> dspec(spec); Dev<int32_t> dtok(tok);
        auto time_it = [&](auto&& fn) {
            for (int i = 0; i < 20; ++i) fn();
            (void)hipStreamSynchronize(g_stream);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 2000; ++i) fn();
            (void)hipStreamSynchronize(g_stream);
            return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 2000;
        };
        const double td = time_it([&] { (void)draft(dp, dr, dprop, dc, Md, n, kq); });
        const double tp = time_it([&] { (void)pick(dci, dcv, dsp, dspec, dc, dtok, Mv, nc, kq); });
        std::printf("     launch cost (back to back, stream-bound): draft_sample %.1f us at 8 rows, "
                    "sample_pick_spec %.1f us at 32 rows\n", td, tp);
    }

    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail != 0;
}
