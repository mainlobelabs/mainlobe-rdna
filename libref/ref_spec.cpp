/* ref_spec.cpp -- sampled drafts and the q-aware verify (MAINLOBE): `draft_sample` and
 * `sample_pick_spec`, the host oracle for libr4d's r4d_spec_sample_f32.hip.
 *
 * A restatement of core/sample/spec_ref.cpp's arithmetic against the op schemas, which the tests
 * hold to it bit for bit (spec_sample_test). The rule and why it is exact are there; the wire
 * formats (RadDraftRow, RadSpecRow, the q-cache row) are in abi/rad_sample.h.
 *
 *   draft_sample      `pairs` [M, n, 2] f32 (int32 id bits, exact logit), `rows` [M] RadDraftRow
 *                     -> `proposal` [M] i32 (inout, a strided column: the head's greedy pick stays
 *                     for a row with temp <= 0), `cache` [rows, 4 + 2 kq] u32 (inout, written at
 *                     each row's cache_row).
 *   sample_pick_spec  `cand_idx`, `cand_val` (sample_pick's plane), `params` [M] RadSampleParams,
 *                     `spec` [M] RadSpecRow, `cache` -> `token` [M] (inout: sample_pick's draw,
 *                     replaced only on rows whose cache row holds exactly their draft's q).
 */
#include "ref_common.h"
#include "ref_ops.h"

#include "rad_sample.h"

#include <cstring>
#include <vector>

using namespace ref;

namespace {

inline float wf(uint32_t w) { float f; std::memcpy(&f, &w, 4); return f; }
inline uint32_t fw(float f) { uint32_t w; std::memcpy(&w, &f, 4); return w; }

/* A row blob declared as 32-bit words: [rows, sizeof(T)/4]. */
template <class T>
const T* row_blob(const RadTensor* t, int64_t M) {
    if (!t || !t->data) return nullptr;
    if (t->dtype != RAD_U32 && t->dtype != RAD_I32 && t->dtype != RAD_F32) return nullptr;
    if (numel(t) * 4 < M * (int64_t)sizeof(T)) return nullptr;
    return (const T*)t->data;
}

/* q over one row; spec_ref.cpp's draft_q_build. */
int build_q(const std::vector<int32_t>& ids, const std::vector<float>& vals, float temp,
            int32_t top_k, float top_p, int64_t kq, int32_t* oid, float* oq) {
    const float it = 1.0f / temp;
    std::vector<int32_t> id;
    std::vector<float> l;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0 || !(vals[i] > -INFINITY)) continue;
        id.push_back(ids[i]);
        l.push_back(vals[i] * it);
    }
    const int64_t live = (int64_t)id.size();
    if (live == 0) return 0;
    int64_t keep = live < kq ? live : kq;
    if (top_k > 0 && top_k < keep) keep = top_k;
    std::vector<unsigned char> used((size_t)live, 0);
    std::vector<float> e((size_t)keep);
    for (int64_t o = 0; o < keep; ++o) {
        int64_t b = -1;
        for (int64_t i = 0; i < live; ++i) {
            if (used[(size_t)i]) continue;
            if (b < 0 || l[(size_t)i] > l[(size_t)b] ||
                (l[(size_t)i] == l[(size_t)b] && id[(size_t)i] < id[(size_t)b]))
                b = i;
        }
        used[(size_t)b] = 1;
        oid[o] = id[(size_t)b];
        oq[o] = l[(size_t)b];
    }
    const float mx = oq[0];
    float sum = 0.0f;
    for (int64_t o = 0; o < keep; ++o) { e[(size_t)o] = ref_exp(oq[o] - mx); sum += e[(size_t)o]; }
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
    for (int64_t o = 0; o < keep; ++o) oq[o] = e[(size_t)o] * inv;
    return (int)keep;
}

}  /* namespace */

/* ------------------------------------------------------------------ draft_sample */
int ref_draft_sample(const RadArgs* a, RadStream) {
    if (!have(a, 4)) return RAD_E_INVAL;
    const RadTensor *pr = &a->t[0], *rw = &a->t[1], *prop = &a->t[2], *cache = &a->t[3];
    const int64_t n  = p_int(a, "n", 0);
    const int64_t kq = p_int(a, "kq", 0);
    if (n <= 0 || kq <= 0) return RAD_E_SHAPE;
    if (pr->dtype != RAD_F32) return RAD_E_DTYPE;   /* ids travel by bit pattern */
    const int64_t M = numel(pr) / (2 * n);
    if (M <= 0) return RAD_E_SHAPE;
    const RadDraftRow* R = row_blob<RadDraftRow>(rw, M);
    if (!R) return RAD_E_SHAPE;
    if (numel(prop) < M) return RAD_E_SHAPE;
    if (cache->dtype != RAD_U32 && cache->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t W = rad_qcache_words(kq);
    const int64_t crows = numel(cache) / W;
    uint32_t* const cw = (uint32_t*)cache->data;
    const float* const pf = (const float*)pr->data;

    REF_PAR_FOR(M * n * kq)
    for (int64_t m = 0; m < M; ++m) {
        const RadDraftRow& r = R[m];
        if (!(r.temp > 0.0f)) continue;
        std::vector<int32_t> ids((size_t)n);
        std::vector<float> vals((size_t)n);
        for (int64_t j = 0; j < n; ++j) {
            std::memcpy(&ids[(size_t)j], pf + offlin(pr, (m * n + j) * 2), 4);
            vals[(size_t)j] = pf[offlin(pr, (m * n + j) * 2 + 1)];
        }
        std::vector<int32_t> qid((size_t)kq);
        std::vector<float> q((size_t)kq);
        const int k = build_q(ids, vals, r.temp, r.top_k, r.top_p, kq, qid.data(), q.data());
        if (k <= 0) continue;
        const float u = rad_sample_uniform01(r.seed ^ RAD_SAMPLE_KEY_DRAFT, r.pos);
        float cum = 0.0f;
        int32_t t = qid[(size_t)k - 1];
        for (int j = 0; j < k; ++j) {
            cum += q[(size_t)j];
            if (u < cum) { t = qid[(size_t)j]; break; }
        }
        st_int(prop->dtype, prop->data, offlin(prop, m), t);
        if (r.cache_row < 0 || r.cache_row >= crows) continue;
        uint32_t* c = cw + (int64_t)r.cache_row * W;
        c[0] = (uint32_t)t;
        c[1] = (uint32_t)k;
        c[2] = r.stamp_id;
        c[3] = r.stamp_pos;
        for (int64_t j = 0; j < kq; ++j) {
            c[RAD_QCACHE_HDR + 2 * j]     = j < k ? (uint32_t)qid[(size_t)j] : 0xFFFFFFFFu;
            c[RAD_QCACHE_HDR + 2 * j + 1] = fw(j < k ? q[(size_t)j] : 0.0f);
        }
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ sample_pick_spec */
int ref_sample_pick_spec(const RadArgs* a, RadStream) {
    if (!have(a, 6)) return RAD_E_INVAL;
    const RadTensor *ci = &a->t[0], *cv = &a->t[1], *pr = &a->t[2], *sp = &a->t[3];
    const RadTensor *cache = &a->t[4], *tok = &a->t[5];
    const int64_t n_cand = p_int(a, "n_cand", ci->rank >= 2 ? ci->shape[ci->rank - 1] : 0);
    const int64_t kq = p_int(a, "kq", 0);
    if (n_cand <= 0 || kq <= 0) return RAD_E_SHAPE;
    const int64_t M = numel(ci) / n_cand;
    if (M <= 0 || numel(cv) < M * n_cand || numel(tok) < M) return RAD_E_SHAPE;
    const RadSampleParams* P = row_blob<RadSampleParams>(pr, M);
    const RadSpecRow* S = row_blob<RadSpecRow>(sp, M);
    if (!P || !S) return RAD_E_SHAPE;
    if (cache->dtype != RAD_U32 && cache->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t W = rad_qcache_words(kq);
    const int64_t crows = numel(cache) / W;
    const uint32_t* const cw = (const uint32_t*)cache->data;

    REF_PAR_FOR(M * n_cand * 8)
    for (int64_t m = 0; m < M; ++m) {
        const RadSampleParams& p = P[m];
        const RadSpecRow& s = S[m];
        if (p.flags & RAD_SP_GREEDY) continue;
        if (s.draft < 0 || s.cache_row < 0 || s.cache_row >= crows) continue;
        const uint32_t* c = cw + (int64_t)s.cache_row * W;
        if ((int32_t)c[0] != s.draft || c[2] != s.stamp_id || c[3] != s.stamp_pos) continue;
        const int64_t nq = (int32_t)c[1];
        if (nq <= 0 || nq > kq) continue;
        float qd = 0.0f;
        for (int64_t j = 0; j < nq; ++j)
            if ((int32_t)c[RAD_QCACHE_HDR + 2 * j] == s.draft) { qd = wf(c[RAD_QCACHE_HDR + 2 * j + 1]); break; }
        if (!(qd > 0.0f)) continue;
        auto qof = [&](int64_t id) {
            for (int64_t j = 0; j < nq; ++j)
                if ((int64_t)(int32_t)c[RAD_QCACHE_HDR + 2 * j] == id) return wf(c[RAD_QCACHE_HDR + 2 * j + 1]);
            return 0.0f;
        };

        const int64_t ib = rowoff(ci, m, n_cand), is = laststride(ci);
        const int64_t vb = rowoff(cv, m, n_cand), vs = laststride(cv);
        auto idx = [&](int64_t i) { return ld_int(ci->dtype, ci->data, ib + i * is); };
        auto val = [&](int64_t i) { return ldt(cv, vb + i * vs); };

        float mx = -INFINITY;
        for (int64_t i = 0; i < n_cand; ++i)
            if (idx(i) >= 0 && val(i) > mx) mx = val(i);
        if (mx == -INFINITY) continue;
        float sum = 0.0f;
        for (int64_t i = 0; i < n_cand; ++i)
            if (idx(i) >= 0) sum += ref_exp(val(i) - mx);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        auto pof = [&](int64_t i) { return ref_exp(val(i) - mx) * inv; };

        float pd = 0.0f;
        for (int64_t i = 0; i < n_cand; ++i)
            if (idx(i) == s.draft) { pd = pof(i); break; }

        const float ua = rad_sample_uniform01(p.seed ^ RAD_SAMPLE_KEY_ACCEPT, p.pos);
        int64_t out;
        if (ua * qd < pd) {
            out = s.draft;
        } else {
            const float ur = rad_sample_uniform01(p.seed ^ RAD_SAMPLE_KEY_RESID, p.pos);
            float z = 0.0f;
            for (int64_t i = 0; i < n_cand; ++i) {
                if (idx(i) < 0 || idx(i) == s.draft) continue;   /* its residual is 0 */
                const float r = pof(i) - qof(idx(i));
                if (r > 0.0f) z += r;
            }
            out = -1;
            if (z > 0.0f) {
                const float iz = 1.0f / z;
                float cum = 0.0f;
                int64_t last = -1;
                for (int64_t i = 0; i < n_cand; ++i) {
                    if (idx(i) < 0 || idx(i) == s.draft) continue;
                    const float r = pof(i) - qof(idx(i));
                    if (!(r > 0.0f)) continue;
                    last = idx(i);
                    cum += r * iz;
                    if (ur < cum) { out = idx(i); break; }
                }
                if (out < 0) out = last;
            } else {
                float zp = 0.0f;
                for (int64_t i = 0; i < n_cand; ++i)
                    if (idx(i) >= 0 && idx(i) != s.draft) zp += pof(i);
                if (zp > 0.0f) {
                    const float izp = 1.0f / zp;
                    float cum = 0.0f;
                    int64_t last = -1;
                    for (int64_t i = 0; i < n_cand; ++i) {
                        if (idx(i) < 0 || idx(i) == s.draft) continue;
                        if (val(i) > -INFINITY) last = idx(i);
                        cum += pof(i) * izp;
                        if (ur < cum) { out = idx(i); break; }
                    }
                    if (out < 0) out = last;
                }
                if (out < 0) out = s.draft;
            }
        }
        st_int(tok->dtype, tok->data, offlin(tok, m), out);
    }
    return RAD_OK;
}
