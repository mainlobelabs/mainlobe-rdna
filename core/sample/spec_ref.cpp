/* spec_ref.cpp -- sampled drafts and q-aware verification, the host reference. See spec_ref.h. */
#include "spec_ref.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace rad {

namespace {

inline bool before(float a, int32_t ia, float b, int32_t ib) {
    return a > b || (a == b && ia < ib);
}

/* Transcendentals in double, rounded once, as libref's ref_exp: the same float on every host, so
 * libref's restatement (ref_spec.cpp) agrees with this file bit for bit. */
inline float fexp(float x) { return (float)std::exp((double)x); }

inline float word_f(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }
inline uint32_t f_word(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }

}  /* namespace */

int draft_q_build(const int32_t* ids, const float* vals, int64_t n, float temp, int32_t top_k,
                  float top_p, int64_t kq, int32_t* out_ids, float* out_q) {
    if (!ids || !vals || n <= 0 || kq <= 0 || !(temp > 0.0f)) return 0;
    const float inv_t = 1.0f / temp;

    /* The live candidates, scaled as sample_temp scales the target's logits. */
    std::vector<int32_t> id;
    std::vector<float> l;
    id.reserve((size_t)n);
    l.reserve((size_t)n);
    for (int64_t i = 0; i < n; ++i) {
        if (ids[i] < 0 || !(vals[i] > -INFINITY)) continue;
        id.push_back(ids[i]);
        l.push_back(vals[i] * inv_t);
    }
    const int64_t live = (int64_t)id.size();
    if (live == 0) return 0;

    int64_t keep = live < kq ? live : kq;
    if (top_k > 0 && top_k < keep) keep = top_k;

    /* Selection of the `keep` largest, descending, ties to the lower id. */
    std::vector<unsigned char> used((size_t)live, 0);
    std::vector<int32_t> sid((size_t)keep);
    std::vector<float> sl((size_t)keep);
    for (int64_t o = 0; o < keep; ++o) {
        int64_t b = -1;
        for (int64_t i = 0; i < live; ++i)
            if (!used[(size_t)i] && (b < 0 || before(l[(size_t)i], id[(size_t)i], l[(size_t)b],
                                                      id[(size_t)b])))
                b = i;
        used[(size_t)b] = 1;
        sid[(size_t)o] = id[(size_t)b];
        sl[(size_t)o] = l[(size_t)b];
    }

    /* Softmax over the kept, f32, in order. */
    const float mx = sl[0];
    std::vector<float> e((size_t)keep);
    float sum = 0.0f;
    for (int64_t o = 0; o < keep; ++o) {
        e[(size_t)o] = fexp(sl[(size_t)o] - mx);
        sum += e[(size_t)o];
    }
    /* top_p: the shortest prefix whose cumulative probability reaches top_p, at least one. */
    if (top_p > 0.0f && top_p < 1.0f) {
        const float inv = 1.0f / sum;
        float cum = 0.0f;
        for (int64_t o = 0; o < keep; ++o) {
            cum += e[(size_t)o] * inv;
            if (cum >= top_p) { keep = o + 1; break; }
        }
        sum = 0.0f;
        for (int64_t o = 0; o < keep; ++o) sum += e[(size_t)o];
    }
    const float inv = 1.0f / sum;
    for (int64_t o = 0; o < keep; ++o) {
        out_ids[o] = sid[(size_t)o];
        out_q[o] = e[(size_t)o] * inv;
    }
    return (int)keep;
}

int32_t draft_q_draw(const int32_t* ids, const float* q, int n, float u) {
    if (n <= 0) return -1;
    float cum = 0.0f;
    for (int i = 0; i < n; ++i) {
        cum += q[i];
        if (u < cum) return ids[i];
    }
    return ids[n - 1];
}

int32_t spec_verify(const int32_t* ci, const float* cv, int64_t n_cand, int32_t draft,
                    const int32_t* q_ids, const float* q, int n_q, float u_acc, float u_res,
                    bool* accepted) {
    if (accepted) *accepted = false;
    auto qof = [&](int32_t t) {
        for (int j = 0; j < n_q; ++j) if (q_ids[j] == t) return q[j];
        return 0.0f;
    };

    /* p over the live candidates, as sample_pick forms it. */
    float mx = -INFINITY;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ci[i] >= 0 && cv[i] > mx) mx = cv[i];
    if (mx == -INFINITY) return -1;
    float sum = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ci[i] >= 0) sum += fexp(cv[i] - mx);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
    auto pof = [&](int64_t i) { return fexp(cv[i] - mx) * inv; };

    float pd = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ci[i] == draft) { pd = pof(i); break; }
    const float qd = qof(draft);

    /* Accept with probability min(1, pd / qd), without the division. */
    if (qd > 0.0f && u_acc * qd < pd) {
        if (accepted) *accepted = true;
        return draft;
    }

    /* The residual. A rejection implies pd <= u_acc * qd <= qd, so r(draft) is 0 and the draw
     * never returns the draft, which is what lets agreement (accept.h, ADV_ACCEPT) stop there. */
    /* The draft itself is skipped outright: its residual is 0 by the inequality above, and
     * skipping it makes that independent of how the two sides round. */
    float z = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i) {
        if (ci[i] < 0 || ci[i] == draft) continue;
        const float r = pof(i) - qof(ci[i]);
        if (r > 0.0f) z += r;
    }
    if (z > 0.0f) {
        const float iz = 1.0f / z;
        float cum = 0.0f;
        int32_t last = -1;
        for (int64_t i = 0; i < n_cand; ++i) {
            if (ci[i] < 0 || ci[i] == draft) continue;
            const float r = pof(i) - qof(ci[i]);
            if (!(r > 0.0f)) continue;
            last = ci[i];
            cum += r * iz;
            if (u_res < cum) return ci[i];
        }
        return last;
    }
    /* Rounding left no residual mass (p and q equal to the last bit off the draft): p without the
     * draft, which is the residual's limit. */
    float zp = 0.0f;
    for (int64_t i = 0; i < n_cand; ++i)
        if (ci[i] >= 0 && ci[i] != draft) zp += pof(i);
    if (!(zp > 0.0f)) return draft;   /* p is one-hot on the draft: unreachable on a rejection */
    const float izp = 1.0f / zp;
    float cum = 0.0f;
    int32_t last = -1;
    for (int64_t i = 0; i < n_cand; ++i) {
        if (ci[i] < 0 || ci[i] == draft) continue;
        if (cv[i] > -INFINITY) last = ci[i];
        cum += pof(i) * izp;
        if (u_res < cum) return ci[i];
    }
    return last >= 0 ? last : draft;
}

void draft_sample_row(const float* pairs, int64_t n, const RadDraftRow& r, int64_t kq,
                      int32_t* proposal, uint32_t* cache_row) {
    if (!(r.temp > 0.0f) || n <= 0 || kq <= 0) return;
    std::vector<int32_t> ids((size_t)n), qid((size_t)kq);
    std::vector<float> vals((size_t)n), q((size_t)kq);
    for (int64_t i = 0; i < n; ++i) {
        std::memcpy(&ids[(size_t)i], pairs + 2 * i, 4);
        vals[(size_t)i] = pairs[2 * i + 1];
    }
    const int k = draft_q_build(ids.data(), vals.data(), n, r.temp, r.top_k, r.top_p, kq,
                                qid.data(), q.data());
    if (k <= 0) return;
    const float u = rad_sample_uniform01(r.seed ^ RAD_SAMPLE_KEY_DRAFT, r.pos);
    const int32_t t = draft_q_draw(qid.data(), q.data(), k, u);
    if (proposal) *proposal = t;
    if (!cache_row) return;
    cache_row[0] = (uint32_t)t;
    cache_row[1] = (uint32_t)k;
    cache_row[2] = r.stamp_id;
    cache_row[3] = r.stamp_pos;
    for (int64_t j = 0; j < kq; ++j) {
        cache_row[RAD_QCACHE_HDR + 2 * j]     = j < k ? (uint32_t)qid[(size_t)j] : 0xFFFFFFFFu;
        cache_row[RAD_QCACHE_HDR + 2 * j + 1] = f_word(j < k ? q[(size_t)j] : 0.0f);
    }
}

int qcache_lookup(const uint32_t* cache_row, int64_t kq, const RadSpecRow& s) {
    if (!cache_row || s.draft < 0) return 0;
    if ((int32_t)cache_row[0] != s.draft || cache_row[2] != s.stamp_id ||
        cache_row[3] != s.stamp_pos)
        return 0;
    const int64_t n = (int32_t)cache_row[1];
    if (n <= 0 || n > kq) return 0;
    return (int)n;
}

int32_t pick_spec_row(const int32_t* ci, const float* cv, int64_t n_cand, const RadSampleParams& sp,
                      const RadSpecRow& s, const uint32_t* cache, int64_t cache_rows, int64_t kq,
                      int32_t token_in, bool* q_aware, bool* accepted) {
    if (q_aware) *q_aware = false;
    if (accepted) *accepted = false;
    if (sp.flags & RAD_SP_GREEDY) return token_in;
    if (s.draft < 0 || s.cache_row < 0 || s.cache_row >= cache_rows) return token_in;
    const uint32_t* row = cache + (int64_t)s.cache_row * rad_qcache_words(kq);
    const int n = qcache_lookup(row, kq, s);
    if (n <= 0) return token_in;
    std::vector<int32_t> qid((size_t)n);
    std::vector<float> q((size_t)n);
    bool has_d = false;
    for (int j = 0; j < n; ++j) {
        qid[(size_t)j] = (int32_t)row[RAD_QCACHE_HDR + 2 * j];
        q[(size_t)j] = word_f(row[RAD_QCACHE_HDR + 2 * j + 1]);
        if (qid[(size_t)j] == s.draft && q[(size_t)j] > 0.0f) has_d = true;
    }
    /* The cached draw always lies in its own support; anything else is not this draft's q. */
    if (!has_d) return token_in;
    if (q_aware) *q_aware = true;
    const float ua = rad_sample_uniform01(sp.seed ^ RAD_SAMPLE_KEY_ACCEPT, sp.pos);
    const float ur = rad_sample_uniform01(sp.seed ^ RAD_SAMPLE_KEY_RESID, sp.pos);
    const int32_t t = spec_verify(ci, cv, n_cand, s.draft, qid.data(), q.data(), n, ua, ur,
                                  accepted);
    return t >= 0 ? t : token_in;
}

}  /* namespace rad */
