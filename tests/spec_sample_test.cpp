/* spec_sample_test.cpp -- sampled drafts and q-aware verification (MAINLOBE, core/sample/spec_ref.h).
 *
 * The claim under test is losslessness: with drafts drawn from q and verified by
 * min(1, p(d)/q(d)) plus the residual draw, every emitted token is distributed exactly as the
 * target's p. It is checked statistically, with fixed seeds so a run is reproducible:
 *
 *   one position   many synthetic (p, q) pairs -- q equal to p, sharper, flatter, shifted, with
 *                  support p lacks and lacking support p has -- each drawn many times; the
 *                  emitted token's histogram against p by Pearson's chi-square, and the acceptance
 *                  rate against sum min(p, q).
 *   whole decode   a toy context-dependent target and drafter decoded speculatively at depth 3
 *                  through the op rows the engine runs (draft_sample_row with its cache and
 *                  stamps, pick_spec_row over the target's own pick, accept_greedy), the joint
 *                  histogram of the first three tokens against the product of the target's
 *                  conditionals.
 *   power          the same chi-square rejects a plausible wrong rule (resampling p instead of the
 *                  residual), so a pass means something.
 *
 * plus the rules' edges: greedy rows, stale or foreign cache rows, a rejection never re-emitting
 * its draft, and the degenerate residual.
 */
#include "rad_test.h"

#include "sample/accept.h"
#include "sample/spec_ref.h"
#include "rad_sample.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

using namespace rad;

namespace {

/* ------------------------------------------------------------------ helpers */

uint64_t mix(uint64_t a, uint64_t b) { return rad_sample_splitmix64(a * 0x9E3779B97F4A7C15ull ^ b); }

/* A value in [lo, hi) from a hash, for synthetic logits. */
float hval(uint64_t h, float lo, float hi) {
    return lo + (hi - lo) * (float)(uint32_t)(rad_sample_splitmix64(h) >> 40) * (1.0f / 16777216.0f);
}

/* The target's candidate plane as the engine's chain leaves it for `sample_pick`: logits * 1/temp,
 * the top_k largest descending (ties to the lower id), then top_p's prefix; dropped slots are
 * id -1, value -inf, and the plane keeps its width `width`. */
void target_plane(const std::vector<float>& logits, float temp, int top_k, float top_p, int width,
                  std::vector<int32_t>* ci, std::vector<float>* cv) {
    const int V = (int)logits.size();
    std::vector<int> ord(V);
    for (int i = 0; i < V; ++i) ord[i] = i;
    const float it = 1.0f / temp;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
        return logits[a] * it > logits[b] * it || (logits[a] * it == logits[b] * it && a < b);
    });
    int keep = std::min(V, width);
    if (top_k > 0 && top_k < keep) keep = top_k;
    ci->assign(width, -1);
    cv->assign(width, -INFINITY);
    for (int i = 0; i < keep; ++i) { (*ci)[i] = ord[i]; (*cv)[i] = logits[ord[i]] * it; }
    if (top_p > 0.0f && top_p < 1.0f) {
        const float mx = (*cv)[0];
        float sum = 0.0f;
        for (int i = 0; i < keep; ++i) sum += std::exp((*cv)[i] - mx);
        const float inv = 1.0f / sum;
        float cum = 0.0f;
        bool done = false;
        for (int i = 0; i < keep; ++i) {
            if (done) { (*ci)[i] = -1; (*cv)[i] = -INFINITY; continue; }
            cum += std::exp((*cv)[i] - mx) * inv;
            if (cum >= top_p) done = true;
        }
    }
}

/* p over a plane, in token space (double, for expectations). */
std::vector<double> plane_p(const std::vector<int32_t>& ci, const std::vector<float>& cv, int V) {
    std::vector<double> p(V, 0.0);
    float mx = -INFINITY;
    for (size_t i = 0; i < ci.size(); ++i) if (ci[i] >= 0) mx = std::max(mx, cv[i]);
    double s = 0.0;
    for (size_t i = 0; i < ci.size(); ++i) if (ci[i] >= 0) s += std::exp((double)cv[i] - mx);
    for (size_t i = 0; i < ci.size(); ++i)
        if (ci[i] >= 0) p[ci[i]] += std::exp((double)cv[i] - mx) / s;
    return p;
}

/* sample_pick (ref_sample_pick's arithmetic): the target's own draw at the row's coordinate. */
float dexp(float x) { return (float)std::exp((double)x); }   /* libref's ref_exp */
int32_t ref_pick(const std::vector<int32_t>& ci, const std::vector<float>& cv, uint64_t seed,
                 uint64_t pos) {
    float mx = -INFINITY;
    for (size_t i = 0; i < ci.size(); ++i) if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
    if (mx == -INFINITY) return -1;
    float sum = 0.0f;
    for (size_t i = 0; i < ci.size(); ++i) if (ci[i] >= 0) sum += dexp(cv[i] - mx);
    const float inv = 1.0f / sum;
    const float u = rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_PICK, pos);
    float cum = 0.0f;
    int32_t last = -1;
    for (size_t i = 0; i < ci.size(); ++i) {
        if (ci[i] < 0) continue;
        if (cv[i] > -INFINITY) last = ci[i];
        cum += dexp(cv[i] - mx) * inv;
        if (u < cum) return ci[i];
    }
    return last;
}

/* Pearson's chi-square of `obs` against expectation `n * p`, bins with an expectation under 5
 * pooled into one. Returns the statistic and its degrees of freedom. */
struct Chi2 { double stat = 0; int df = 0; };
Chi2 chi2(const std::vector<long>& obs, const std::vector<double>& p, long n) {
    Chi2 c;
    double pool_e = 0, pool_o = 0;
    int bins = 0;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = p[i] * (double)n;
        if (e < 5.0) { pool_e += e; pool_o += (double)obs[i]; continue; }
        c.stat += ((double)obs[i] - e) * ((double)obs[i] - e) / e;
        ++bins;
    }
    if (pool_e >= 5.0) { c.stat += (pool_o - pool_e) * (pool_o - pool_e) / pool_e; ++bins; }
    else if (pool_o > 0 && pool_e <= 0) c.stat += 1e9;   /* mass where p has none */
    else if (pool_o > 3.0 * pool_e + 10.0) c.stat += (pool_o - pool_e) * (pool_o - pool_e) / std::max(pool_e, 1e-9);
    c.df = std::max(1, bins - 1);
    return c;
}

/* The chi-square quantile by Wilson-Hilferty, at z standard deviations (z = 5: a tail of about
 * 3e-7, so the deterministic runs below are far from the line unless the rule is wrong). */
double chi2_crit(int df, double z = 5.0) {
    const double k = (double)df, a = 2.0 / (9.0 * k);
    const double t = 1.0 - a + z * std::sqrt(a);
    return k * t * t * t;
}

/* ------------------------------------------------------------------ one position */

struct PQ { const char* name; std::vector<float> lp; float tp; int kp; float pp;
            std::vector<float> lq; float tq; int kq_req; float pq; };

std::vector<PQ> cases_pq() {
    const std::vector<float> base = { 2.0f, 1.4f, 1.1f, 0.3f, 0.0f, -0.5f, -1.2f, -2.0f };
    std::vector<PQ> v;
    v.push_back({ "q equals p", base, 1.0f, 0, 1.0f, base, 1.0f, 0, 1.0f });
    v.push_back({ "q sharper", base, 1.0f, 0, 1.0f, base, 0.5f, 0, 1.0f });
    v.push_back({ "q flatter", base, 1.0f, 0, 1.0f, base, 2.0f, 0, 1.0f });
    std::vector<float> sh = base; std::reverse(sh.begin(), sh.end());
    v.push_back({ "q reversed", base, 1.0f, 0, 1.0f, sh, 1.0f, 0, 1.0f });
    v.push_back({ "p top_k 3, q all", base, 1.0f, 3, 1.0f, base, 1.0f, 0, 1.0f });
    v.push_back({ "p all, q top_k 2", base, 1.0f, 0, 1.0f, base, 1.0f, 2, 1.0f });
    v.push_back({ "production-like (T1 k20 p.95 / q k16)", base, 1.0f, 20, 0.95f, base, 1.0f, 16, 0.95f });
    v.push_back({ "p top_p .6, q top_p .9", base, 0.8f, 0, 0.6f, base, 1.3f, 0, 0.9f });
    std::vector<float> pert = base;
    for (size_t i = 0; i < pert.size(); ++i) pert[i] += hval(i * 7 + 3, -1.0f, 1.0f);
    v.push_back({ "q perturbed", base, 1.0f, 0, 1.0f, pert, 1.0f, 0, 1.0f });
    v.push_back({ "q one-hot-ish", base, 1.0f, 0, 1.0f, base, 0.05f, 0, 1.0f });
    std::vector<float> peak = base; peak[0] = 9.0f;
    v.push_back({ "p peaked, q flat", peak, 1.0f, 0, 1.0f, base, 3.0f, 0, 1.0f });
    v.push_back({ "p flat, q peaked", base, 3.0f, 0, 1.0f, peak, 1.0f, 0, 1.0f });
    return v;
}

/* Runs `n` single-position trials of one case and returns the emitted histogram; `wrong` swaps in
 * the negative control (on a rejection, the target's own pick instead of the residual). */
std::vector<long> run_pq(const PQ& c, long n, uint64_t salt, bool wrong, double* acc_rate,
                         std::vector<double>* p_out, double* tv_accept) {
    const int V = (int)c.lp.size();
    std::vector<int32_t> ci; std::vector<float> cv;
    target_plane(c.lp, c.tp, c.kp, c.pp, 16, &ci, &cv);
    const std::vector<double> p = plane_p(ci, cv, V);
    /* The draft's candidates: every token, at its exact logit. */
    std::vector<int32_t> ids(V); for (int i = 0; i < V; ++i) ids[i] = i;
    std::vector<int32_t> qid(V); std::vector<float> q(V);
    const int nq = draft_q_build(ids.data(), c.lq.data(), V, c.tq, c.kq_req, c.pq, V, qid.data(), q.data());
    std::vector<double> qq(V, 0.0);
    for (int j = 0; j < nq; ++j) qq[qid[j]] = q[j];
    double s = 0; for (int t = 0; t < V; ++t) s += std::min(p[t], qq[t]);
    *tv_accept = s;
    *p_out = p;

    std::vector<long> hist(V, 0);
    long acc = 0;
    for (long i = 0; i < n; ++i) {
        const uint64_t seed = mix(salt, (uint64_t)i);
        const uint64_t pos = 17;
        const int32_t d = draft_q_draw(qid.data(), q.data(), nq,
                                       rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_DRAFT, pos));
        bool a = false;
        int32_t t;
        if (!wrong) {
            t = spec_verify(ci.data(), cv.data(), (int64_t)ci.size(), d, qid.data(), q.data(), nq,
                            rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_ACCEPT, pos),
                            rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_RESID, pos), &a);
        } else {
            const double pd = p[d], qd = qq[d];
            a = rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_ACCEPT, pos) * qd < pd;
            t = a ? d : ref_pick(ci, cv, seed, pos);
        }
        if (a) ++acc;
        CHECK(t >= 0 && t < V);
        if (t >= 0 && t < V) ++hist[t];
    }
    *acc_rate = (double)acc / (double)n;
    return hist;
}

}  /* namespace */

/* ------------------------------------------------------------------ q */

TEST(draft_q_matches_the_chain_on_a_small_row) {
    const int32_t ids[6] = { 10, 11, 12, 13, -1, 15 };
    const float v[6] = { 1.0f, 3.0f, 2.0f, 2.0f, 9.0f, -INFINITY };
    int32_t oi[8]; float oq[8];
    /* T 1, no cut: four live, sorted 11, 12, 13 (tie to the lower id), 10. */
    int n = draft_q_build(ids, v, 6, 1.0f, 0, 1.0f, 8, oi, oq);
    CHECK_EQ(n, 4);
    CHECK_EQ(oi[0], 11); CHECK_EQ(oi[1], 12); CHECK_EQ(oi[2], 13); CHECK_EQ(oi[3], 10);
    const double z = std::exp(0.0) + 2 * std::exp(-1.0) + std::exp(-2.0);
    CHECK_NEAR(oq[0], 1.0 / z, 1e-6);
    CHECK_NEAR(oq[1], std::exp(-1.0) / z, 1e-6);
    CHECK_NEAR(oq[3], std::exp(-2.0) / z, 1e-6);
    float s = 0; for (int i = 0; i < n; ++i) s += oq[i];
    CHECK_NEAR(s, 1.0, 1e-6);
    /* top_k 2 and the cache width both cap it. */
    CHECK_EQ(draft_q_build(ids, v, 6, 1.0f, 2, 1.0f, 8, oi, oq), 2);
    CHECK_EQ(draft_q_build(ids, v, 6, 1.0f, 0, 1.0f, 3, oi, oq), 3);
    /* top_p keeps the shortest prefix reaching it: 11 alone has 1/z = 0.534, 11 and 12 0.731. */
    n = draft_q_build(ids, v, 6, 1.0f, 0, 0.5f, 8, oi, oq);
    CHECK_EQ(n, 1);
    CHECK_NEAR(oq[0], 1.0, 1e-6);
    n = draft_q_build(ids, v, 6, 1.0f, 0, 0.6f, 8, oi, oq);
    CHECK_EQ(n, 2);
    CHECK_NEAR(oq[0] + oq[1], 1.0, 1e-6);
    CHECK_NEAR(oq[0], 1.0 / (1.0 + std::exp(-1.0)), 1e-6);
    /* Temperature divides the logits before the softmax. */
    n = draft_q_build(ids, v, 6, 0.5f, 0, 1.0f, 8, oi, oq);
    CHECK_NEAR(oq[0], 1.0 / (1 + 2 * std::exp(-2.0) + std::exp(-4.0)), 1e-6);
    /* Greedy (temp 0) and empty rows build nothing. */
    CHECK_EQ(draft_q_build(ids, v, 6, 0.0f, 0, 1.0f, 8, oi, oq), 0);
    const int32_t none[2] = { -1, -1 };
    CHECK_EQ(draft_q_build(none, v, 2, 1.0f, 0, 1.0f, 8, oi, oq), 0);
}

TEST(draft_q_draw_is_the_inverse_cdf) {
    const int32_t ids[3] = { 5, 6, 7 };
    const float q[3] = { 0.5f, 0.25f, 0.25f };
    CHECK_EQ(draft_q_draw(ids, q, 3, 0.0f), 5);
    CHECK_EQ(draft_q_draw(ids, q, 3, 0.49f), 5);
    CHECK_EQ(draft_q_draw(ids, q, 3, 0.5f), 6);
    CHECK_EQ(draft_q_draw(ids, q, 3, 0.9999f), 7);
    const float short_q[2] = { 0.3f, 0.3f };   /* falls through: the last entry */
    CHECK_EQ(draft_q_draw(ids, short_q, 2, 0.99f), 6);
    CHECK_EQ(draft_q_draw(ids, q, 0, 0.1f), -1);
}

/* ------------------------------------------------------------------ the verify, one position */

TEST(spec_verify_emits_p_at_one_position) {
    const long n = radtest::scaled(60000L, 600000L);
    uint64_t salt = 1;
    for (const PQ& c : cases_pq()) {
        double acc = 0, expect_acc = 0;
        std::vector<double> p;
        const std::vector<long> h = run_pq(c, n, salt++, false, &acc, &p, &expect_acc);
        const Chi2 x = chi2(h, p, n);
        const double crit = chi2_crit(x.df);
        if (!(x.stat < crit))
            fprintf(stderr, "    %s: chi2 %.1f on %d df, critical %.1f\n", c.name, x.stat, x.df, crit);
        CHECK(x.stat < crit);
        /* The acceptance rate is sum min(p, q); its standard error at n draws is below 0.5/sqrt(n). */
        const double se = 0.5 / std::sqrt((double)n);
        if (!(std::fabs(acc - expect_acc) < 6 * se))
            fprintf(stderr, "    %s: accepted %.4f, sum min(p,q) %.4f\n", c.name, acc, expect_acc);
        CHECK(std::fabs(acc - expect_acc) < 6 * se);
    }
}

TEST(spec_verify_q_equal_to_p_accepts_everything) {
    for (const PQ& c : cases_pq()) {
        if (std::strcmp(c.name, "q equals p")) continue;
        double acc = 0, ea = 0;
        std::vector<double> p;
        run_pq(c, 20000, 99, false, &acc, &p, &ea);
        CHECK(acc > 0.999);   /* p and q agree to rounding */
    }
}

/* The negative control: accepting by min(1, p/q) but redrawing from p on a rejection emits
 * w = min(p, q) + (1 - sum min(p, q)) p, which is p only where min(p, q) is proportional to p (q
 * at or above p on all of p's support). Wherever w is measurably off p, the same statistic must
 * see it, or a pass above proves nothing. */
TEST(the_chi_square_rejects_a_wrong_residual) {
    const long n = 60000;
    int rejected = 0, tried = 0;
    uint64_t salt = 1000;
    for (const PQ& c : cases_pq()) {
        double acc = 0, ea = 0;
        std::vector<double> p;
        const std::vector<long> h = run_pq(c, n, salt++, true, &acc, &p, &ea);
        /* w from the case's own q, read back through a plain run's acceptance law. */
        const int V = (int)c.lp.size();
        std::vector<int32_t> ids(V), qid(V); std::vector<float> q(V);
        for (int i = 0; i < V; ++i) ids[i] = i;
        const int nq = draft_q_build(ids.data(), c.lq.data(), V, c.tq, c.kq_req, c.pq, V,
                                     qid.data(), q.data());
        std::vector<double> qq(V, 0.0);
        for (int j = 0; j < nq; ++j) qq[qid[j]] = q[j];
        double tv = 0;
        for (int t = 0; t < V; ++t) tv += std::fabs(std::min(p[t], qq[t]) + (1 - ea) * p[t] - p[t]);
        tv *= 0.5;
        if (tv < 0.02) continue;   /* the wrong rule is (nearly) right here: nothing to see */
        ++tried;
        const Chi2 x = chi2(h, p, n);
        if (x.stat > chi2_crit(x.df)) ++rejected;
        else fprintf(stderr, "    %s: wrong rule not seen (TV %.3f, chi2 %.1f)\n", c.name, tv, x.stat);
    }
    CHECK(tried >= 6);
    CHECK_EQ(rejected, tried);
}

TEST(a_rejection_never_re_emits_its_draft) {
    /* Random planes and q, many coins: whenever the rule rejects, the residual draw differs from
     * the draft. That is what lets agreement (accept_greedy, ADV_ACCEPT) end the run there. */
    long rejections = 0;
    for (int c = 0; c < 2000; ++c) {
        const int V = 3 + c % 9;
        std::vector<float> lp(V), lq(V);
        for (int i = 0; i < V; ++i) {
            lp[i] = hval(mix(c, i), -3.0f, 3.0f);
            lq[i] = hval(mix(c + 77777, i), -3.0f, 3.0f);
        }
        std::vector<int32_t> ci; std::vector<float> cv;
        target_plane(lp, 1.0f, c % 3 == 0 ? 2 : 0, c % 5 == 0 ? 0.7f : 1.0f, 12, &ci, &cv);
        std::vector<int32_t> ids(V); for (int i = 0; i < V; ++i) ids[i] = i;
        std::vector<int32_t> qid(V); std::vector<float> q(V);
        const int nq = draft_q_build(ids.data(), lq.data(), V, 1.0f, c % 4 == 1 ? 2 : 0, 1.0f, V,
                                     qid.data(), q.data());
        for (int j = 0; j < 40; ++j) {
            const uint64_t seed = mix(c, 1000 + j);
            const int32_t d = draft_q_draw(qid.data(), q.data(), nq,
                                           rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_DRAFT, 3));
            bool a = true;
            const int32_t t = spec_verify(ci.data(), cv.data(), (int64_t)ci.size(), d, qid.data(),
                                          q.data(), nq,
                                          rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_ACCEPT, 3),
                                          rad_sample_uniform01(seed ^ RAD_SAMPLE_KEY_RESID, 3), &a);
            CHECK(t >= 0);
            if (!a) { ++rejections; CHECK(t != d); }
            else CHECK_EQ(t, d);
            /* The emitted token is always in the target's plane. */
            bool in = false;
            for (int32_t x : ci) in |= x == t;
            CHECK(in);
        }
    }
    CHECK(rejections > 1000);
}

TEST(a_degenerate_residual_draws_p_without_the_draft) {
    /* p uniform over {0,1}; q puts all its mass on 0 and a sliver more than p: the coin can reject
     * 0 while every max(p - q, 0) is 0 or below the last bit. The draw must then be 1. */
    const std::vector<int32_t> ci = { 0, 1, -1 };
    const std::vector<float> cv = { 0.0f, 0.0f, -INFINITY };
    const int32_t qid[2] = { 0, 1 };
    const float q[2] = { 0.5f, 0.5f };
    bool a = true;
    /* u_acc * 0.5 < 0.5 always holds for u < 1, so force a rejection with a q above p. */
    const float qbig[2] = { 0.75f, 0.25f };
    const int32_t t = spec_verify(ci.data(), cv.data(), 3, 0, qid, qbig, 2, 0.9f, 0.1f, &a);
    CHECK(!a);
    CHECK_EQ(t, 1);
    /* q equal to p accepts every coin below 1. */
    CHECK_EQ(spec_verify(ci.data(), cv.data(), 3, 1, qid, q, 2, 0.99999f, 0.5f, &a), 1);
    CHECK(a);
}

/* ------------------------------------------------------------------ the op rows */

TEST(draft_sample_row_writes_the_proposal_and_the_cache) {
    const int n = 5, kq = 4;
    float pairs[2 * n];
    const int32_t ids[n] = { 40, 41, 42, -1, 44 };
    const float v[n] = { 0.5f, 2.5f, 1.5f, 7.0f, -0.5f };
    for (int i = 0; i < n; ++i) { std::memcpy(&pairs[2 * i], &ids[i], 4); pairs[2 * i + 1] = v[i]; }
    RadDraftRow r{};
    r.seed = 1234; r.pos = (5ull << 7) | 2; r.temp = 1.0f; r.top_p = 1.0f; r.top_k = 3;
    r.cache_row = 0; r.stamp_id = 77; r.stamp_pos = (uint32_t)r.pos;
    std::vector<uint32_t> cache(rad_qcache_words(kq), 0xABABABABu);
    int32_t prop = -5;
    draft_sample_row(pairs, n, r, kq, &prop, cache.data());
    CHECK((int32_t)cache[0] == prop);
    CHECK_EQ((int)cache[1], 3);
    CHECK_EQ(cache[2], 77u);
    CHECK_EQ(cache[3], (uint32_t)r.pos);
    CHECK_EQ((int32_t)cache[RAD_QCACHE_HDR + 0], 41);
    CHECK_EQ((int32_t)cache[RAD_QCACHE_HDR + 2], 42);
    CHECK_EQ((int32_t)cache[RAD_QCACHE_HDR + 4], 40);
    CHECK_EQ((int32_t)cache[RAD_QCACHE_HDR + 6], -1);
    float q3; std::memcpy(&q3, &cache[RAD_QCACHE_HDR + 7], 4);
    CHECK_EQ(q3, 0.0f);
    CHECK(prop == 40 || prop == 41 || prop == 42);
    /* The same row and coordinate draw the same token: the stream is the request's own. */
    int32_t again = -5;
    std::vector<uint32_t> c2(rad_qcache_words(kq));
    draft_sample_row(pairs, n, r, kq, &again, c2.data());
    CHECK_EQ(again, prop);
    CHECK(c2 == cache);
    /* A greedy row keeps the head's proposal and writes no cache. */
    RadDraftRow g = r; g.temp = 0.0f;
    int32_t keep = 999;
    std::vector<uint32_t> c3(rad_qcache_words(kq), 0x5Au);
    draft_sample_row(pairs, n, g, kq, &keep, c3.data());
    CHECK_EQ(keep, 999);
    CHECK(c3 == std::vector<uint32_t>(rad_qcache_words(kq), 0x5Au));
}

TEST(pick_spec_row_falls_back_to_agreement_without_a_valid_q) {
    const int kq = 4;
    std::vector<int32_t> ci = { 3, 1, 2, -1 };
    std::vector<float> cv = { 1.0f, 0.5f, 0.0f, -INFINITY };
    RadSampleParams sp{}; sp.seed = 9; sp.pos = 4; sp.temp = 1.0f;
    std::vector<uint32_t> cache(2 * rad_qcache_words(kq), 0);
    RadDraftRow r{}; r.seed = 9; r.pos = 1; r.temp = 1.0f; r.top_p = 1.0f; r.cache_row = 1;
    r.stamp_id = 5; r.stamp_pos = 1;
    float pairs[6];
    const int32_t ids[3] = { 3, 1, 2 };
    for (int i = 0; i < 3; ++i) { std::memcpy(&pairs[2 * i], &ids[i], 4); pairs[2 * i + 1] = cv[i]; }
    int32_t d = -1;
    draft_sample_row(pairs, 3, r, kq, &d, cache.data() + rad_qcache_words(kq));
    CHECK(d >= 0);
    bool qa = true, a = true;
    const int32_t tin = 1234;
    RadSpecRow s{ d, 1, 5, 1 };
    /* The valid row is q-aware. */
    (void)pick_spec_row(ci.data(), cv.data(), 4, sp, s, cache.data(), 2, kq, tin, &qa, &a);
    CHECK(qa);
    /* A wrong stamp, a wrong draft, no row, the bonus position, an out-of-range row, a greedy
     * row: the pick's own token stays, which is agreement and exact for any draft. */
    RadSpecRow bad[6] = { { d, 1, 6, 1 }, { d, 1, 5, 2 }, { d == 3 ? 1 : 3, 1, 5, 1 },
                          { d, -1, 5, 1 }, { -1, 1, 5, 1 }, { d, 2, 5, 1 } };
    for (const RadSpecRow& b : bad) {
        CHECK_EQ(pick_spec_row(ci.data(), cv.data(), 4, sp, b, cache.data(), 2, kq, tin, &qa, &a), tin);
        CHECK(!qa);
    }
    RadSampleParams g = sp; g.flags = RAD_SP_GREEDY;
    CHECK_EQ(pick_spec_row(ci.data(), cv.data(), 4, g, s, cache.data(), 2, kq, tin, &qa, &a), tin);
    CHECK(!qa);
}

/* ------------------------------------------------------------------ a whole speculative decode */

namespace {

constexpr int kV = 6;          /* vocabulary */
constexpr int kDepth = 3;      /* drafts a step */
constexpr int kLen = 3;        /* tokens scored */

uint64_t prefix_hash(const std::vector<int32_t>& t) {
    uint64_t h = 0x1234;
    for (int32_t x : t) h = mix(h, (uint64_t)x + 1);
    return h;
}

/* The target's logits after a prefix, and the drafter's: the target's plus a context-dependent
 * error, with one token missing from the drafter's candidates now and then (a coarse head that
 * did not propose it). */
std::vector<float> target_logits(const std::vector<int32_t>& pre) {
    const uint64_t h = prefix_hash(pre);
    std::vector<float> l(kV);
    for (int t = 0; t < kV; ++t) l[t] = hval(mix(h, t), -2.0f, 2.0f);
    return l;
}
void draft_pairs(const std::vector<int32_t>& pre, std::vector<float>* pairs) {
    const std::vector<float> l = target_logits(pre);
    const uint64_t h = mix(prefix_hash(pre), 0xD4AF7);
    const int missing = (int)(rad_sample_splitmix64(h) % 9);   /* 6..8: none missing */
    pairs->assign(2 * kV, 0.0f);
    for (int t = 0; t < kV; ++t) {
        const int32_t id = t == missing ? -1 : t;
        std::memcpy(&(*pairs)[2 * t], &id, 4);
        (*pairs)[2 * t + 1] = t == missing ? -INFINITY : l[t] + hval(mix(h, t), -1.2f, 1.2f);
    }
}

struct Sampling { float temp; int top_k; float top_p; };

/* One request decoded to kLen tokens: drafts through draft_sample_row into a cache, the verify's
 * rows through the target's pick then pick_spec_row, acceptance by accept_greedy -- the engine's
 * order (core/engine_draft.cpp, Sampler::run, core/engine.cpp collect_step). `wrong` drops the
 * residual (negative control). Counts drafted and accepted. */
std::vector<int32_t> decode(uint64_t seed, uint32_t req, const Sampling& tg, const Sampling& dr,
                            int kq, bool sampled, long* drafted, long* accepted) {
    std::vector<int32_t> out;
    std::vector<uint32_t> cache((size_t)kDepth * rad_qcache_words(kq), 0);
    std::vector<int32_t> draft;
    while ((int)out.size() < kLen) {
        const uint64_t n_out = out.size();
        /* Draft rounds (issued, in the engine, before the step that verifies them; the coordinate
         * is the committed length then, which grows every step). */
        draft.clear();
        std::vector<int32_t> pre = out;
        for (int r = 1; r <= kDepth; ++r) {
            std::vector<float> pairs;
            draft_pairs(pre, &pairs);
            RadDraftRow row{};
            row.seed = seed; row.pos = (n_out << 7) | (uint64_t)r;
            row.temp = sampled ? dr.temp : 0.0f; row.top_k = dr.top_k; row.top_p = dr.top_p;
            row.cache_row = r - 1; row.stamp_id = req; row.stamp_pos = (uint32_t)row.pos;
            /* The greedy proposal the head writes first: the argmax of its candidates. */
            int32_t prop = -1; float best = -INFINITY;
            for (int t = 0; t < kV; ++t) {
                int32_t id; std::memcpy(&id, &pairs[2 * t], 4);
                if (id >= 0 && pairs[2 * t + 1] > best) { best = pairs[2 * t + 1]; prop = id; }
            }
            draft_sample_row(pairs.data(), kV, row, kq, &prop,
                             cache.data() + (size_t)(r - 1) * rad_qcache_words(kq));
            draft.push_back(prop);
            pre.push_back(prop);
        }
        /* The verify: kDepth + 1 rows, each the target's own pick at n_out + k, then the q-aware
         * pass over the rows with a cached q. */
        int32_t y[kDepth + 1];
        pre = out;
        for (int k = 0; k <= kDepth; ++k) {
            std::vector<int32_t> ci; std::vector<float> cv;
            target_plane(target_logits(pre), tg.temp, tg.top_k, tg.top_p, 8, &ci, &cv);
            RadSampleParams sp{}; sp.seed = seed; sp.pos = n_out + (uint64_t)k; sp.temp = tg.temp;
            const int32_t tin = ref_pick(ci, cv, seed, sp.pos);
            RadSpecRow s{ -1, -1, 0, 0 };
            if (k < kDepth && sampled)
                s = RadSpecRow{ draft[k], k, req, (uint32_t)((n_out << 7) | (uint64_t)(k + 1)) };
            bool qa = false, a = false;
            y[k] = pick_spec_row(ci.data(), cv.data(), (int64_t)ci.size(), sp, s, cache.data(),
                                 kDepth, kq, tin, &qa, &a);
            if (k < kDepth) pre.push_back(draft[k]);
        }
        int32_t emit[kDepth + 1], acc = 0;
        accept_greedy(draft.data(), kDepth, y, emit, &acc);
        *drafted += kDepth;
        *accepted += acc;
        for (int j = 0; j <= acc; ++j) out.push_back(emit[j]);
    }
    out.resize(kLen);
    return out;
}

/* The exact joint law of the first kLen tokens under the target. */
std::vector<double> joint_p(const Sampling& tg) {
    int bins = 1; for (int i = 0; i < kLen; ++i) bins *= kV;
    std::vector<double> p(bins, 0.0);
    for (int b = 0; b < bins; ++b) {
        std::vector<int32_t> seq;
        int x = b;
        for (int i = 0; i < kLen; ++i) { seq.push_back(x % kV); x /= kV; }
        double pr = 1.0;
        std::vector<int32_t> pre;
        for (int i = 0; i < kLen; ++i) {
            std::vector<int32_t> ci; std::vector<float> cv;
            target_plane(target_logits(pre), tg.temp, tg.top_k, tg.top_p, 8, &ci, &cv);
            pr *= plane_p(ci, cv, kV)[seq[i]];
            pre.push_back(seq[i]);
        }
        p[b] = pr;
    }
    return p;
}

int bin_of(const std::vector<int32_t>& s) {
    int b = 0, m = 1;
    for (int i = 0; i < kLen; ++i) { b += s[i] * m; m *= kV; }
    return b;
}

}  /* namespace */

TEST(a_speculative_decode_with_sampled_drafts_is_distributed_as_the_target) {
    const long n = radtest::scaled(120000L, 1200000L);
    struct Cfg { Sampling tg, dr; int kq; };
    const Cfg cfgs[] = {
        { { 1.0f, 0, 1.0f }, { 1.0f, 0, 1.0f }, 6 },        /* plain T 1 */
        { { 1.0f, 4, 0.95f }, { 1.0f, 3, 0.95f }, 4 },      /* production-like truncation */
        { { 0.7f, 0, 0.9f }, { 1.4f, 0, 1.0f }, 6 },        /* q flatter than p */
    };
    uint32_t req = 1;
    for (const Cfg& c : cfgs) {
        const std::vector<double> p = joint_p(c.tg);
        std::vector<long> h(p.size(), 0), hg(p.size(), 0);
        long dr = 0, ac = 0, drg = 0, acg = 0;
        for (long i = 0; i < n; ++i) {
            const uint64_t seed = mix(0xC0FFEE + req, (uint64_t)i);
            ++h[bin_of(decode(seed, req, c.tg, c.dr, c.kq, true, &dr, &ac))];
            if (i < n / 4) ++hg[bin_of(decode(seed, req, c.tg, c.dr, c.kq, false, &drg, &acg))];
        }
        const Chi2 x = chi2(h, p, n);
        const Chi2 xg = chi2(hg, p, n / 4);
        fprintf(stderr, "    T %.1f k %d p %.2f: sampled chi2 %.1f/%d df (crit %.1f), accepted %.3f "
                        "a draft; greedy drafts chi2 %.1f/%d df, accepted %.3f\n",
                c.tg.temp, c.tg.top_k, c.tg.top_p, x.stat, x.df, chi2_crit(x.df),
                (double)ac / (double)dr, xg.stat, xg.df, (double)acg / (double)drg);
        CHECK(x.stat < chi2_crit(x.df));
        CHECK(xg.stat < chi2_crit(xg.df));
        /* The point of the change: at T > 0 sampled drafts accept more than greedy ones. */
        CHECK((double)ac / (double)dr > (double)acg / (double)drg);
        ++req;
    }
}

/* MAINLOBE, mainlobe/DRAFT.md: the accept rule with a two-stage head's q. A draft round's
 * candidates come from a coarse pass (each of two ranks takes the top R of a perturbed, coarsely
 * rounded copy of the head's logits over its half of the vocabulary), are scored exactly (the
 * head's own logits, which are not the target's), and laid out as draft_select's runs (each
 * rank's best of its first eight first, the rest in coarse order, run after run). q over those
 * candidates differs from p twice over: its support misses every column the coarse pass ranked
 * low, and its values are the head's. The emitted token is still distributed as p, through the
 * op rows the engine runs: draft_sample_row draws the draft and writes the cache from the
 * gathered runs, the target's own pick, pick_spec_row. Checked at production's settings (T 1,
 * top_k 20, top_p 0.95, q's top-16 of 64 candidates), with a support of 16 that misses most of p's
 * mass, and at T 0.7 with q's top-21; the acceptance rate is sum min(p, q) each time. */
TEST(a_two_stage_heads_approximate_q_still_emits_p) {
    const int V = 256, half = V / 2, G = 8;
    struct Setting { const char* name; int R; float temp; int top_k; float top_p; int kq; };
    const Setting set[] = {
        { "production (T 1, k 20, p .95; 32 a rank, q top-16)", 32, 1.0f, 20, 0.95f, 16 },
        { "a narrow support (8 a rank)", 8, 1.0f, 20, 0.95f, 16 },
        { "T .7, k 40, p .9, q top-21", 32, 0.7f, 40, 0.9f, 21 },
    };
    const long n = radtest::scaled(40000L, 400000L);
    uint64_t salt = 7000;
    for (const Setting& st : set)
        for (int ctx = 0; ctx < 3; ++ctx) {
            /* The target's logits (a long tail), the head's (correlated, not equal) and the coarse
             * copy (the head's plus noise, rounded to a coarse grid: many ties). */
            std::vector<float> lp(V), le(V), lc(V);
            for (int t = 0; t < V; ++t) {
                const float rank = (float)((t * 37 + ctx * 11) % V) / (float)V;
                const float base = 3.0f - 6.0f * std::sqrt(rank);
                lp[t] = base + hval(mix(ctx, t), -0.4f, 0.4f);
                le[t] = base + hval(mix(ctx + 100, t), -1.2f, 1.2f);
                lc[t] = std::round((le[t] + hval(mix(ctx + 200, t), -1.0f, 1.0f)) * 2.0f) / 2.0f;
            }
            /* Each rank's run: its coarse top-R, the exact scores, the best of the first G first. */
            std::vector<float> gath;
            for (int r = 0; r < 2; ++r) {
                std::vector<int> ord(half);
                for (int i = 0; i < half; ++i) ord[i] = r * half + i;
                std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                    return lc[a] > lc[b] || (lc[a] == lc[b] && a < b);
                });
                ord.resize((size_t)st.R);
                int g = 0;
                for (int c = 1; c < G && c < st.R; ++c)
                    if (le[ord[c]] > le[ord[g]] || (le[ord[c]] == le[ord[g]] && ord[c] < ord[g]))
                        g = c;
                std::rotate(ord.begin(), ord.begin() + g, ord.begin() + g + 1);
                for (int c : ord) {
                    float w;
                    const int32_t id = c;
                    std::memcpy(&w, &id, 4);
                    gath.push_back(w);
                    gath.push_back(le[c]);
                }
            }
            const int64_t nc = 2 * st.R;
            std::vector<int32_t> ci; std::vector<float> cv;
            target_plane(lp, st.temp, st.top_k, st.top_p, 64, &ci, &cv);
            const std::vector<double> p = plane_p(ci, cv, V);
            std::vector<uint32_t> cache((size_t)rad_qcache_words(st.kq), 0);
            std::vector<long> hist(V, 0);
            long acc = 0, qa_rows = 0;
            std::vector<double> qq(V, 0.0);
            for (long i = 0; i < n; ++i) {
                const uint64_t seed = mix(salt, (uint64_t)i);
                RadDraftRow r{};
                r.seed = seed; r.pos = ((uint64_t)i << 7) | 1u;
                r.temp = st.temp; r.top_k = st.top_k; r.top_p = st.top_p;
                r.cache_row = 0; r.stamp_id = 11u; r.stamp_pos = (uint32_t)r.pos;
                int32_t d = -1;
                draft_sample_row(gath.data(), nc, r, st.kq, &d, cache.data());
                if (i == 0) {
                    const int nq = (int)cache[1];
                    for (int j = 0; j < nq; ++j) {
                        float q; std::memcpy(&q, &cache[(size_t)(RAD_QCACHE_HDR + 2 * j + 1)], 4);
                        qq[cache[(size_t)(RAD_QCACHE_HDR + 2 * j)]] = q;
                    }
                }
                RadSampleParams sp{};
                sp.seed = seed; sp.pos = 4242; sp.temp = st.temp;
                const RadSpecRow spec{ d, 0, 11u, r.stamp_pos };
                bool qa = false, a = false;
                const int32_t own = ref_pick(ci, cv, seed, sp.pos);
                const int32_t t = pick_spec_row(ci.data(), cv.data(), (int64_t)ci.size(), sp, spec,
                                                cache.data(), 1, st.kq, own, &qa, &a);
                qa_rows += qa;
                acc += a;
                if (t >= 0 && t < V) ++hist[t];
            }
            CHECK_EQ(qa_rows, n);
            const Chi2 x = chi2(hist, p, n);
            const double crit = chi2_crit(x.df);
            double expect = 0;
            for (int t = 0; t < V; ++t) expect += std::min(p[t], qq[t]);
            const double rate = (double)acc / (double)n, se = 0.5 / std::sqrt((double)n);
            if (!(x.stat < crit) || !(std::fabs(rate - expect) < 6 * se))
                fprintf(stderr, "    %s, context %d: chi2 %.1f on %d df (critical %.1f), accepted "
                                "%.4f against sum min(p, q) %.4f\n", st.name, ctx, x.stat, x.df,
                        crit, rate, expect);
            CHECK(x.stat < crit);
            CHECK(std::fabs(rate - expect) < 6 * se);
            ++salt;
        }
}

TEST(greedy_requests_keep_exact_match) {
    /* T 0: the target is its argmax (a top-1 plane), the draft row is greedy, so the verify rows
     * carry no q and the pick's token stands; decoding is deterministic and equals the argmax
     * chain. */
    const Sampling tg{ 1.0f, 1, 1.0f }, dr{ 0.0f, 0, 1.0f };
    long d = 0, a = 0;
    const std::vector<int32_t> s1 = decode(42, 7, tg, dr, 4, true, &d, &a);
    const std::vector<int32_t> s2 = decode(43, 8, tg, dr, 4, true, &d, &a);
    CHECK(s1 == s2);
    std::vector<int32_t> pre, want;
    for (int i = 0; i < kLen; ++i) {
        const std::vector<float> l = target_logits(pre);
        const int32_t t = (int32_t)(std::max_element(l.begin(), l.end()) - l.begin());
        want.push_back(t);
        pre.push_back(t);
    }
    CHECK(s1 == want);
}

/* ------------------------------------------------------------------ libref, bit for bit */
#ifdef RAD_SPEC_WITH_LIBREF
#include "rad_abi.h"
extern "C" int ref_draft_sample(const RadArgs*, RadStream);
extern "C" int ref_sample_pick_spec(const RadArgs*, RadStream);

namespace {
RadTensor t2(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
    return t;
}
}  /* namespace */

TEST(libref_draft_sample_and_pick_spec_match_the_reference) {
    const int M = 64, n = 16, kq = 8, nc = 12;
    std::vector<float> pairs((size_t)M * n * 2);
    std::vector<RadDraftRow> rows(M);
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < n; ++j) {
            int32_t id = (int32_t)(rad_sample_splitmix64(mix(m, j)) % 40);
            float v = hval(mix(m, 100 + j), -4.0f, 4.0f);
            if (j % 7 == 3 && m % 3 == 0) { id = -1; v = -INFINITY; }
            /* distinct ids within a row, as a candidate set has */
            if (id >= 0) id = id * 16 + j;
            std::memcpy(&pairs[((size_t)m * n + j) * 2], &id, 4);
            pairs[((size_t)m * n + j) * 2 + 1] = v;
        }
        RadDraftRow& r = rows[m];
        const float temps[4] = { 0.0f, 0.7f, 1.0f, 1.5f };
        const int ks[4] = { 0, 3, 8, 20 };
        const float ps[3] = { 1.0f, 0.9f, 0.5f };
        r.seed = mix(7, m); r.pos = (uint64_t)(m * 131 + 5);
        r.temp = temps[m % 4]; r.top_k = ks[(m / 4) % 4]; r.top_p = ps[(m / 16) % 3];
        r.cache_row = m % 9 == 8 ? -1 : m; r.stamp_id = 1000u + (uint32_t)m; r.stamp_pos = (uint32_t)r.pos;
    }
    const int64_t W = rad_qcache_words(kq);
    std::vector<uint32_t> cache_ref((size_t)M * W, 0x11111111u), cache_lib = cache_ref;
    std::vector<int32_t> prop_ref(M), prop_lib(M);
    for (int m = 0; m < M; ++m) prop_ref[m] = prop_lib[m] = -100 - m;
    for (int m = 0; m < M; ++m)
        draft_sample_row(&pairs[(size_t)m * n * 2], n, rows[m], kq, &prop_ref[m],
                         rows[m].cache_row >= 0 ? &cache_ref[(size_t)rows[m].cache_row * W] : nullptr);
    {
        RadTensor t[4] = { t2(pairs.data(), RAD_F32, M, 2 * n),
                           t2(rows.data(), RAD_U32, M, sizeof(RadDraftRow) / 4),
                           t2(prop_lib.data(), RAD_I32, M, 1),
                           t2(cache_lib.data(), RAD_U32, M, W) };
        RadParam p[3] = { { "M", RAD_P_INT, M, 0, nullptr, 0 }, { "n", RAD_P_INT, n, 0, nullptr, 0 },
                          { "kq", RAD_P_INT, kq, 0, nullptr, 0 } };
        RadArgs a{}; a.t = t; a.n_t = 4; a.p = p; a.n_p = 3;
        CHECK_OK(ref_draft_sample(&a, nullptr));
    }
    CHECK(prop_ref == prop_lib);
    CHECK(cache_ref == cache_lib);

    /* The verify, over planes whose ids overlap the cached q: rows pointing at valid, stale and
     * absent cache rows. */
    std::vector<int32_t> ci((size_t)M * nc);
    std::vector<float> cv((size_t)M * nc);
    std::vector<RadSampleParams> sp(M);
    std::vector<RadSpecRow> spec(M);
    std::vector<int32_t> tok_ref(M), tok_lib(M);
    int qaware = 0;
    for (int m = 0; m < M; ++m) {
        const uint32_t* c = &cache_ref[(size_t)m * W];
        for (int i = 0; i < nc; ++i) {
            int32_t id;
            if (i < kq && (int32_t)c[RAD_QCACHE_HDR + 2 * i] >= 0 && i % 2 == 0) id = (int32_t)c[RAD_QCACHE_HDR + 2 * i];
            else id = 2000 + m * 16 + i;
            ci[(size_t)m * nc + i] = (i == nc - 1) ? -1 : id;
            cv[(size_t)m * nc + i] = (i == nc - 1) ? -INFINITY : hval(mix(m, 300 + i), -3.0f, 3.0f);
        }
        sp[m] = RadSampleParams{}; sp[m].seed = mix(9, m); sp[m].pos = (uint64_t)(40 + m);
        sp[m].temp = 1.0f; sp[m].flags = m % 17 == 16 ? RAD_SP_GREEDY : 0;
        const int32_t d = (int32_t)c[0];
        spec[m] = RadSpecRow{ d, rows[m].cache_row, rows[m].stamp_id, rows[m].stamp_pos };
        if (m % 11 == 10) spec[m].stamp_pos ^= 1;   /* stale */
        tok_ref[m] = tok_lib[m] = 777 + m;
        bool qa = false, acc = false;
        tok_ref[m] = pick_spec_row(&ci[(size_t)m * nc], &cv[(size_t)m * nc], nc, sp[m], spec[m],
                                   cache_ref.data(), M, kq, tok_ref[m], &qa, &acc);
        qaware += qa;
    }
    {
        RadTensor t[6] = { t2(ci.data(), RAD_I32, M, nc), t2(cv.data(), RAD_F32, M, nc),
                           t2(sp.data(), RAD_U32, M, sizeof(RadSampleParams) / 4),
                           t2(spec.data(), RAD_U32, M, sizeof(RadSpecRow) / 4),
                           t2(cache_ref.data(), RAD_U32, M, W), t2(tok_lib.data(), RAD_I32, M, 1) };
        RadParam p[3] = { { "M", RAD_P_INT, M, 0, nullptr, 0 }, { "n_cand", RAD_P_INT, nc, 0, nullptr, 0 },
                          { "kq", RAD_P_INT, kq, 0, nullptr, 0 } };
        RadArgs a{}; a.t = t; a.n_t = 6; a.p = p; a.n_p = 3;
        CHECK_OK(ref_sample_pick_spec(&a, nullptr));
    }
    CHECK(tok_ref == tok_lib);
    CHECK(qaware > 20);
}
#endif

RAD_TEST_MAIN()
