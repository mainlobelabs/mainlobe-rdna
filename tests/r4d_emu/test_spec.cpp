/* draft_sample and sample_pick_spec (r4d_spec_sample_f32.hip, MAINLOBE): the device source run by
 * the emulator, against core/sample/spec_ref.cpp (compiled in) --
 *
 *   draft_sample      proposal and q-cache rows equal to the reference's, row for row (its f32
 *                     arithmetic is the reference's sequence on lane 0; only expf can differ, by an
 *                     ulp, and the cases are checked to be clear of that);
 *   sample_pick_spec  the same token as the reference wherever the row is not at a CDF boundary
 *                     (its normalisers are block sums), untouched rows left as they came;
 *   end to end        drafts drawn by the emulated draft_sample, verified by the emulated
 *                     sample_pick_spec over sample_pick's own draw: the emitted histogram against
 *                     p by chi-square. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"
#include "r4d_plugin.h"

#include "../../core/sample/spec_ref.cpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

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

int fails = 0;
void check(bool ok, const char* what) { if (!ok) { ++fails; std::printf("FAIL %s\n", what); } }

int run_draft(std::vector<float>& pairs, std::vector<RadDraftRow>& rows, std::vector<int32_t>& prop,
              std::vector<uint32_t>& cache, int M, int n, int kq, int prop_pitch) {
    RadTensor t[4] = { t2(pairs.data(), RAD_F32, M, 2 * n),
                       t2(rows.data(), RAD_U32, M, sizeof(RadDraftRow) / 4),
                       t2(prop.data(), RAD_I32, M, 1),
                       t2(cache.data(), RAD_U32, (int64_t)cache.size() / rad_qcache_words(kq),
                          rad_qcache_words(kq)) };
    t[2].stride[0] = prop_pitch;
    RadParam p[3] = { pint("M", M), pint("n", n), pint("kq", kq) };
    RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 3;
    return r4d_rad_draft_sample(&a, nullptr);
}

int run_pick(std::vector<int32_t>& ci, std::vector<float>& cv, std::vector<RadSampleParams>& sp,
             std::vector<RadSpecRow>& spec, std::vector<uint32_t>& cache, std::vector<int32_t>& tok,
             int M, int nc, int kq) {
    RadTensor t[6] = { t2(ci.data(), RAD_I32, M, nc), t2(cv.data(), RAD_F32, M, nc),
                       t2(sp.data(), RAD_U32, M, sizeof(RadSampleParams) / 4),
                       t2(spec.data(), RAD_U32, M, sizeof(RadSpecRow) / 4),
                       t2(cache.data(), RAD_U32, (int64_t)cache.size() / rad_qcache_words(kq),
                          rad_qcache_words(kq)),
                       t2(tok.data(), RAD_I32, M, 1) };
    RadParam p[3] = { pint("M", M), pint("n_cand", nc), pint("kq", kq) };
    RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 3;
    return r4d_rad_sample_pick_spec(&a, nullptr);
}

/* sample_pick's arithmetic (ref_sample_pick), the target's own draw that sample_pick_spec sits behind. */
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

}  /* namespace */

int main() {
    /* ---- draft_sample, row for row, at the shapes the engine declares (n = world * R = 64,
     * kq 16) and the edges (n 1, kq 64, n 128) */
    struct Shape { int M, n, kq, pitch; };
    const Shape shapes[] = { { 40, 64, 16, 8 }, { 9, 1, 4, 1 }, { 33, 16, 64, 1 }, { 17, 128, 32, 8 } };
    int drawn = 0;
    for (const Shape& sh : shapes) {
        const int M = sh.M, n = sh.n, kq = sh.kq;
        std::vector<float> pairs((size_t)M * n * 2);
        std::vector<RadDraftRow> rows(M);
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < n; ++j) {
                int32_t id = (int32_t)(mix(m, j) % 5000) * 128 + j;   /* distinct within a row */
                float v = hv(mix(m, 1000 + j), -6.0f, 6.0f);
                if (j % 9 == 4) v = hv(mix(m, 7), -6.0f, 6.0f);         /* exact ties */
                if (j % 13 == 12) { id = -1; v = -INFINITY; }
                std::memcpy(&pairs[((size_t)m * n + j) * 2], &id, 4);
                pairs[((size_t)m * n + j) * 2 + 1] = v;
            }
            RadDraftRow& r = rows[m];
            const float temps[5] = { 1.0f, 0.0f, 0.6f, 1.0f, 1.7f };
            const int ks[4] = { 20, 0, 1, 7 };
            const float ps[3] = { 0.95f, 1.0f, 0.4f };
            r.seed = mix(31, m); r.pos = (uint64_t)m * 977 + 1;
            r.temp = temps[m % 5]; r.top_k = ks[(m / 5) % 4]; r.top_p = ps[(m / 3) % 3];
            r.cache_row = m % 7 == 6 ? -1 : M - 1 - m;
            r.stamp_id = 5000u + (uint32_t)m; r.stamp_pos = (uint32_t)r.pos;
        }
        const int64_t W = rad_qcache_words(kq);
        std::vector<uint32_t> c_dev((size_t)M * W, 0x77777777u), c_ref = c_dev;
        std::vector<int32_t> p_dev((size_t)M * sh.pitch, -9), p_ref((size_t)M, -9);
        check(run_draft(pairs, rows, p_dev, c_dev, M, n, kq, sh.pitch) == RAD_OK, "draft_sample launch");
        for (int m = 0; m < M; ++m)
            rad::draft_sample_row(&pairs[(size_t)m * n * 2], n, rows[m], kq, &p_ref[m],
                                  rows[m].cache_row >= 0 ? &c_ref[(size_t)rows[m].cache_row * W] : nullptr);
        bool ok = true;
        for (int m = 0; m < M; ++m) {
            ok &= p_dev[(size_t)m * sh.pitch] == p_ref[m];
            for (int k = 1; k < sh.pitch; ++k) ok &= p_dev[(size_t)m * sh.pitch + k] == -9;
            drawn += rows[m].temp > 0.0f;
        }
        ok &= c_dev == c_ref;
        char what[96];
        std::snprintf(what, sizeof what, "draft_sample == reference, M %d n %d kq %d", M, n, kq);
        check(ok, what);
    }

    /* ---- sample_pick_spec, row for row */
    {
        const int M = 64, nc = 24, kq = 16, n = 20;
        std::vector<float> pairs((size_t)M * n * 2);
        std::vector<RadDraftRow> rows(M);
        for (int m = 0; m < M; ++m) {
            for (int j = 0; j < n; ++j) {
                const int32_t id = 100 + j * 3 + (m % 2);
                std::memcpy(&pairs[((size_t)m * n + j) * 2], &id, 4);
                pairs[((size_t)m * n + j) * 2 + 1] = hv(mix(m, 50 + j), -3.0f, 3.0f);
            }
            rows[m] = RadDraftRow{}; rows[m].seed = mix(8, m); rows[m].pos = 3 + m;
            rows[m].temp = 1.0f; rows[m].top_p = m % 3 ? 1.0f : 0.9f; rows[m].top_k = m % 4 ? 0 : 5;
            rows[m].cache_row = m; rows[m].stamp_id = 1; rows[m].stamp_pos = (uint32_t)rows[m].pos;
        }
        const int64_t W = rad_qcache_words(kq);
        std::vector<uint32_t> cache((size_t)M * W, 0);
        std::vector<int32_t> prop(M, -1);
        check(run_draft(pairs, rows, prop, cache, M, n, kq, 1) == RAD_OK, "draft_sample launch 2");
        std::vector<int32_t> ci((size_t)M * nc);
        std::vector<float> cv((size_t)M * nc);
        std::vector<RadSampleParams> sp(M);
        std::vector<RadSpecRow> spec(M);
        std::vector<int32_t> tok(M), want(M);
        int qa_rows = 0;
        for (int m = 0; m < M; ++m) {
            for (int i = 0; i < nc; ++i) {
                const bool hole = i >= nc - 3;
                ci[(size_t)m * nc + i] = hole ? -1 : 100 + i * 2 + (m % 3 == 0);
                cv[(size_t)m * nc + i] = hole ? -INFINITY : hv(mix(m, 900 + i), -2.5f, 2.5f);
            }
            sp[m] = RadSampleParams{}; sp[m].seed = mix(77, m); sp[m].pos = 11 + m; sp[m].temp = 1.0f;
            if (m % 19 == 18) sp[m].flags = RAD_SP_GREEDY;
            spec[m] = RadSpecRow{ prop[m], m, 1, rows[m].stamp_pos };
            if (m % 10 == 9) spec[m].stamp_id = 2;       /* a foreign row */
            if (m % 13 == 12) spec[m].draft = -1;        /* the bonus position */
            tok[m] = 4242 + m;
            bool qa = false, acc = false;
            want[m] = rad::pick_spec_row(&ci[(size_t)m * nc], &cv[(size_t)m * nc], nc, sp[m], spec[m],
                                         cache.data(), M, kq, tok[m], &qa, &acc);
            qa_rows += qa;
        }
        check(run_pick(ci, cv, sp, spec, cache, tok, M, nc, kq) == RAD_OK, "sample_pick_spec launch");
        int diff = 0;
        for (int m = 0; m < M; ++m) diff += tok[m] != want[m];
        check(diff == 0, "sample_pick_spec == reference");
        check(qa_rows > 30, "enough q-aware rows");
    }

    /* ---- end to end: the emulated kernels' output is distributed as p */
    {
        const int V = 8, nc = 8, kq = 8, M = 6000;
        const float lp[V] = { 1.5f, 1.2f, 0.7f, 0.0f, -0.3f, -1.0f, -1.5f, -2.5f };
        const float lq[V] = { 0.2f, 1.9f, 0.4f, 0.9f, -1.5f, 0.3f, -2.0f, -0.5f };
        std::vector<float> pairs((size_t)M * V * 2);
        std::vector<RadDraftRow> rows(M);
        std::vector<int32_t> ci((size_t)M * nc);
        std::vector<float> cv((size_t)M * nc);
        std::vector<RadSampleParams> sp(M);
        for (int m = 0; m < M; ++m) {
            for (int t = 0; t < V; ++t) {
                const int32_t id = t;
                std::memcpy(&pairs[((size_t)m * V + t) * 2], &id, 4);
                pairs[((size_t)m * V + t) * 2 + 1] = lq[t];
                ci[(size_t)m * nc + t] = t;
                cv[(size_t)m * nc + t] = lp[t];
            }
            rows[m] = RadDraftRow{}; rows[m].seed = mix(123, m); rows[m].pos = 5;
            rows[m].temp = 1.0f; rows[m].top_p = 1.0f; rows[m].cache_row = m;
            rows[m].stamp_id = 9; rows[m].stamp_pos = 5;
            sp[m] = RadSampleParams{}; sp[m].seed = rows[m].seed; sp[m].pos = 40; sp[m].temp = 1.0f;
        }
        std::vector<uint32_t> cache((size_t)M * rad_qcache_words(kq), 0);
        std::vector<int32_t> prop(M, -1);
        check(run_draft(pairs, rows, prop, cache, M, V, kq, 1) == RAD_OK, "e2e draft launch");
        std::vector<RadSpecRow> spec(M);
        std::vector<int32_t> tok(M);
        for (int m = 0; m < M; ++m) {
            spec[m] = RadSpecRow{ prop[m], m, 9, 5 };
            tok[m] = host_pick(&ci[(size_t)m * nc], &cv[(size_t)m * nc], nc, sp[m].seed, sp[m].pos);
        }
        check(run_pick(ci, cv, sp, spec, cache, tok, M, nc, kq) == RAD_OK, "e2e pick launch");
        double z = 0; for (int t = 0; t < V; ++t) z += std::exp((double)lp[t]);
        std::vector<long> h(V, 0);
        long acc = 0;
        for (int m = 0; m < M; ++m) { if (tok[m] >= 0 && tok[m] < V) ++h[tok[m]]; acc += tok[m] == prop[m]; }
        double chi = 0;
        for (int t = 0; t < V; ++t) {
            const double e = (double)M * std::exp((double)lp[t]) / z;
            chi += ((double)h[t] - e) * ((double)h[t] - e) / e;
        }
        /* 7 degrees of freedom: 5 sigma (Wilson-Hilferty) is about 36. */
        std::printf("end to end: chi2 %.2f on 7 df, %ld of %d drafts emitted\n", chi, acc, M);
        check(chi < 36.0, "end-to-end chi-square");
    }

    std::printf("draft_sample / sample_pick_spec: %d rows drawn, %d failure(s)\n", drawn, fails);
    return fails != 0;
}
