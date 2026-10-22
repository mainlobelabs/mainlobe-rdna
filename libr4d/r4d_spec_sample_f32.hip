/* r4d_spec_sample_f32.hip -- sampled drafts and the q-aware verify (MAINLOBE): `draft_sample` and
 * `sample_pick_spec` on the card.
 *
 * The rule, the wire formats and why the output is distributed exactly as the target's p are in
 * core/sample/spec_ref.h and abi/rad_sample.h; libref's ref_spec.cpp is the oracle. Written against
 * r4d_launch.h so tests/r4d_emu runs this source on the host (test_spec.cpp).
 *
 * draft_sample: one wave a row (a 32-thread block). A row is the draft head's exactly-rescored
 * candidates, n <= kMaxN (pairs of int32 id bits and an f32 logit; world_size * R of them after
 * the all-gather, 64 at two ranks). Each lane ranks its candidates against the whole row by
 * (logit / temp descending, id ascending) -- the order the reference's selection produces, as a
 * count rather than a sort -- and the min(top_k, kq) best land in LDS in order. Lane 0 then does
 * the reference's sequential f32 arithmetic: the softmax, top_p's prefix, the renormalisation and
 * the inverse-CDF draw. Those are at most kq (<= 64) terms, and sequential is the contract (a tree
 * sum rounds differently and moves a draw across a boundary). The cache row is written by all
 * lanes.
 *
 * sample_pick_spec: one 256-thread block a row, as sample_pick. Rows without a valid cached q
 * return at once (most rows of a batch: the bonus positions, greedy and unsampled requests), and
 * sample_pick's token stays. Otherwise p is formed as sample_pick forms it (block max, block sum,
 * p_i = exp(v_i - max) / sum), the coin compares u * q(d) with p(d), and a rejection draws from the
 * residual with a block-summed normaliser and a sequential walk on thread 0.
 *
 * expf, not __expf: libref's exp is correctly rounded, and the device's accurate expf is within an
 * ulp of it. A last-bit difference moves a draw only at a CDF boundary; it cannot bias the output,
 * because the verify reads the very q values the draw used (they are stored, not recomputed).
 */
#include <hip/hip_runtime.h>

#include <cstdint>

#include "r4d_plugin.h"
#include "r4d_launch.h"
#include "rad_plugin.h"
#include "rad_sample.h"

namespace r4d_spec {

constexpr int kWave = 32;
constexpr int kMaxN = 128;      /* candidates a draft row: world_size * R, R <= 32 (row_topk) */
constexpr int kMaxQ = 64;       /* the q-cache width */
constexpr int kThreads = 256;   /* sample_pick_spec, as sample_pick */
constexpr int kWaves = kThreads / kWave;

__device__ __forceinline__ uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
/* rad_sample.h's rad_sample_uniform01, restated for the device. */
__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t pos) {
    const uint64_t z = splitmix64(seed * 0x9E3779B97F4A7C15ull + pos);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ int lane_id() { return (int)(threadIdx.x & 31u); }
__device__ __forceinline__ int xor_i(int v, int m) {
    return __builtin_amdgcn_ds_bpermute((lane_id() ^ m) << 2, v);
}
__device__ __forceinline__ float xor_f(float v, int m) {
    return __int_as_float(xor_i(__float_as_int(v), m));
}
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += xor_f(v, m);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v = fmaxf(v, xor_f(v, m));
    return v;
}
__device__ __forceinline__ int wave_sum_i(int v) {
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) v += xor_i(v, m);
    return v;
}
/* Block reductions over kWaves waves, folded in wave order (deterministic for a launch shape). */
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = wave_sum(v);
    const int lane = lane_id(), wave = (int)(threadIdx.x / kWave);
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) s += lds[w];
    __syncthreads();
    return s;
}
__device__ __forceinline__ float block_max(float v, float* lds) {
    v = wave_max(v);
    const int lane = lane_id(), wave = (int)(threadIdx.x / kWave);
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = -__builtin_inff();
#pragma unroll
    for (int w = 0; w < kWaves; ++w) s = fmaxf(s, lds[w]);
    __syncthreads();
    return s;
}

/* (a, ia) ranks before (b, ib): larger value, then lower id. */
__device__ __forceinline__ bool before(float a, int ia, float b, int ib) {
    return a > b || (a == b && ia < ib);
}

/* ---------------------------------------------------------------------------- draft_sample */
struct DraftArgs {
    const float*       pairs;  long long p_rs;   /* [M, n, 2], rows p_rs floats apart */
    const RadDraftRow* rows;
    int*               prop;   long long prop_rs;
    uint32_t*          cache;  long long crows;
    long long          M;
    int                n;
    int                kq;
};

__global__ __launch_bounds__(32) void draft_sample_kernel(DraftArgs A) {
    __shared__ int   s_id[kMaxN];
    __shared__ float s_l[kMaxN];
    __shared__ int   s_sid[kMaxQ];
    __shared__ float s_sl[kMaxQ];
    __shared__ float s_q[kMaxQ];
    __shared__ int   s_keep, s_tok;

    const long long m = blockIdx.x;
    if (m >= A.M) return;
    const RadDraftRow r = A.rows[m];
    if (!(r.temp > 0.0f)) return;                       /* uniform: the head's greedy pick stays */
    const int lane = lane_id();
    const float it = 1.0f / r.temp;
    const float* row = A.pairs + m * A.p_rs;

    int live = 0;
    for (int j = lane; j < A.n; j += kWave) {
        const int id = __float_as_int(row[2 * j]);
        const float v = row[2 * j + 1];
        const bool ok = id >= 0 && v > -__builtin_inff();
        s_id[j] = ok ? id : -1;
        s_l[j] = ok ? v * it : -__builtin_inff();
        live += ok ? 1 : 0;
    }
    live = wave_sum_i(live);
    int cap = A.kq;
    if (r.top_k > 0 && r.top_k < cap) cap = r.top_k;
    const int keep0 = live < cap ? live : cap;
    __syncthreads();
    if (keep0 <= 0) return;

    /* Rank by count: an entry's place is how many live entries come before it. Ids in a row are
     * distinct (candidates of distinct vocabulary rows), so the places are distinct. */
    for (int j = lane; j < A.n; j += kWave) {
        const int id = s_id[j];
        if (id < 0) continue;
        const float l = s_l[j];
        int place = 0;
        for (int i = 0; i < A.n; ++i)
            if (s_id[i] >= 0 && before(s_l[i], s_id[i], l, id)) ++place;
        if (place < keep0) { s_sid[place] = id; s_sl[place] = l; }
    }
    __syncthreads();

    if (lane == 0) {
        int keep = keep0;
        const float mx = s_sl[0];
        float sum = 0.0f;
        for (int o = 0; o < keep; ++o) { s_q[o] = expf(s_sl[o] - mx); sum += s_q[o]; }
        if (r.top_p > 0.0f && r.top_p < 1.0f) {
            const float inv = 1.0f / sum;
            float cum = 0.0f;
            for (int o = 0; o < keep; ++o) {
                cum += s_q[o] * inv;
                if (cum >= r.top_p) { keep = o + 1; break; }
            }
            sum = 0.0f;
            for (int o = 0; o < keep; ++o) sum += s_q[o];
        }
        const float inv = 1.0f / sum;
        for (int o = 0; o < keep; ++o) s_q[o] = s_q[o] * inv;
        const float u = uniform01(r.seed ^ RAD_SAMPLE_KEY_DRAFT, r.pos);
        float cum = 0.0f;
        int t = s_sid[keep - 1];
        for (int o = 0; o < keep; ++o) {
            cum += s_q[o];
            if (u < cum) { t = s_sid[o]; break; }
        }
        s_keep = keep;
        s_tok = t;
        A.prop[m * A.prop_rs] = t;
    }
    __syncthreads();

    if (r.cache_row < 0 || (long long)r.cache_row >= A.crows) return;
    uint32_t* c = A.cache + (long long)r.cache_row * (RAD_QCACHE_HDR + 2 * A.kq);
    const int keep = s_keep;
    if (lane == 0) {
        c[0] = (uint32_t)s_tok;
        c[1] = (uint32_t)keep;
        c[2] = r.stamp_id;
        c[3] = r.stamp_pos;
    }
    for (int j = lane; j < A.kq; j += kWave) {
        c[RAD_QCACHE_HDR + 2 * j]     = j < keep ? (uint32_t)s_sid[j] : 0xFFFFFFFFu;
        c[RAD_QCACHE_HDR + 2 * j + 1] = j < keep ? (uint32_t)__float_as_int(s_q[j]) : 0u;
    }
}

/* ---------------------------------------------------------------------------- sample_pick_spec */
struct PickArgs {
    const int*             ci;  long long ci_ld;
    const float*           cv;  long long cv_ld;
    const RadSampleParams* sp;
    const RadSpecRow*      spec;
    const uint32_t*        cache; long long crows;
    int*                   tok;
    long long              M;
    int                    n_cand;
    int                    kq;
};

__global__ __launch_bounds__(256) void pick_spec_kernel(PickArgs A) {
    __shared__ float red[kWaves];
    __shared__ int   s_qid[kMaxQ];
    __shared__ float s_q[kMaxQ];
    __shared__ float s_qd, s_pd;

    const long long m = blockIdx.x;
    if (m >= A.M) return;
    const RadSampleParams p = A.sp[m];
    const RadSpecRow s = A.spec[m];
    /* Every branch below reads values common to the block, so the block leaves together. */
    if (p.flags & RAD_SP_GREEDY) return;
    if (s.draft < 0 || s.cache_row < 0 || (long long)s.cache_row >= A.crows) return;
    const uint32_t* c = A.cache + (long long)s.cache_row * (RAD_QCACHE_HDR + 2 * A.kq);
    if ((int)c[0] != s.draft || c[2] != s.stamp_id || c[3] != s.stamp_pos) return;
    const int nq = (int)c[1];
    if (nq <= 0 || nq > A.kq) return;

    if (threadIdx.x == 0) { s_qd = 0.0f; s_pd = 0.0f; }
    __syncthreads();
    for (int j = (int)threadIdx.x; j < nq; j += kThreads) {
        s_qid[j] = (int)c[RAD_QCACHE_HDR + 2 * j];
        s_q[j] = __int_as_float((int)c[RAD_QCACHE_HDR + 2 * j + 1]);
        if (s_qid[j] == s.draft) s_qd = s_q[j];
    }
    __syncthreads();
    const float qd = s_qd;
    if (!(qd > 0.0f)) return;

    const int* oi = A.ci + m * A.ci_ld;
    const float* ov = A.cv + m * A.cv_ld;
    float mx = -__builtin_inff();
    for (int i = (int)threadIdx.x; i < A.n_cand; i += kThreads)
        if (oi[i] >= 0) mx = fmaxf(mx, ov[i]);
    mx = block_max(mx, red);
    if (mx == -__builtin_inff()) return;
    float sum = 0.0f;
    for (int i = (int)threadIdx.x; i < A.n_cand; i += kThreads)
        if (oi[i] >= 0) sum += expf(ov[i] - mx);
    sum = block_sum(sum, red);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    /* q at a candidate's id, from the cached pairs (nq <= 64, in LDS). */
    auto qof = [&](int id) {
        for (int j = 0; j < nq; ++j) if (s_qid[j] == id) return s_q[j];
        return 0.0f;
    };

    float z = 0.0f, zp = 0.0f;
    for (int i = (int)threadIdx.x; i < A.n_cand; i += kThreads) {
        const int id = oi[i];
        if (id < 0) continue;
        const float pi = expf(ov[i] - mx) * inv;
        if (id == s.draft) { s_pd = pi; continue; }   /* ids are distinct: one writer */
        const float r = pi - qof(id);                 /* the draft's residual is 0: skipped */
        if (r > 0.0f) z += r;
        zp += pi;
    }
    z = block_sum(z, red);       /* its barriers also publish s_pd */
    zp = block_sum(zp, red);
    if (threadIdx.x != 0) return;

    const float pd = s_pd;
    const float ua = uniform01(p.seed ^ RAD_SAMPLE_KEY_ACCEPT, p.pos);
    if (ua * qd < pd) { A.tok[m] = s.draft; return; }

    /* A rejection: pd <= ua * qd <= qd, so max(p - q, 0) is 0 at the draft and the walk below
     * never returns it, which is where agreement stops the run. */
    const float ur = uniform01(p.seed ^ RAD_SAMPLE_KEY_RESID, p.pos);
    int out = -1;
    if (z > 0.0f) {
        const float iz = 1.0f / z;
        float cum = 0.0f;
        int last = -1;
        for (int i = 0; i < A.n_cand; ++i) {
            const int id = oi[i];
            if (id < 0 || id == s.draft) continue;
            const float r = expf(ov[i] - mx) * inv - qof(id);
            if (!(r > 0.0f)) continue;
            last = id;
            cum += r * iz;
            if (ur < cum) { out = id; break; }
        }
        if (out < 0) out = last;
    } else if (zp > 0.0f) {
        /* No residual mass left by rounding: p without the draft, the residual's limit. */
        const float izp = 1.0f / zp;
        float cum = 0.0f;
        int last = -1;
        for (int i = 0; i < A.n_cand; ++i) {
            const int id = oi[i];
            if (id < 0 || id == s.draft) continue;
            if (ov[i] > -__builtin_inff()) last = id;
            cum += expf(ov[i] - mx) * inv * izp;
            if (ur < cum) { out = id; break; }
        }
        if (out < 0) out = last;
    }
    A.tok[m] = out >= 0 ? out : s.draft;
}

}  /* namespace r4d_spec */

/* draft_sample: pairs [M, n, 2] (rank 3) or [M, 2n] (rank 2), last axes dense; rows a [M, 12] word
 * blob; proposal one i32 a row at its own pitch (the head's [M, R] plane, column 0); cache
 * [rows, 4 + 2 kq] u32, dense. */
extern "C" int r4d_rad_draft_sample(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor* p = rad_arg_in(a, 0);
    const RadTensor* rw = rad_arg_in(a, 1);
    const RadTensor* pr = rad_arg_in(a, 2);
    const RadTensor* c = rad_arg_in(a, 3);
    if (!p || !rw || !pr || !c) return RAD_E_INVAL;
    if (p->dtype != RAD_F32 || pr->dtype != RAD_I32) return RAD_E_DTYPE;
    if (c->dtype != RAD_U32 && c->dtype != RAD_I32) return RAD_E_DTYPE;
    if (rw->dtype != RAD_U32 && rw->dtype != RAD_I32 && rw->dtype != RAD_F32) return RAD_E_DTYPE;
    const long long n = rad_args_geti_or(a, "n", 0);
    const long long kq = rad_args_geti_or(a, "kq", 0);
    if (n < 1 || n > r4d_spec::kMaxN || kq < 1 || kq > r4d_spec::kMaxQ) return RAD_E_SHAPE;
    if (p->rank == 3) {
        if (p->shape[1] < n || p->shape[2] != 2 || p->stride[2] != 1 || p->stride[1] != 2)
            return RAD_E_SHAPE;
    } else if (p->rank == 2) {
        if (p->shape[1] < 2 * n || p->stride[1] != 1) return RAD_E_SHAPE;
    } else {
        return RAD_E_SHAPE;
    }
    const int64_t M = p->shape[0];
    if (M == 0) return RAD_OK;
    /* The row blob is read as an array of structs: dense, and at least M of them. */
    int64_t rw_words = 1;
    for (uint32_t i = 0; i < rw->rank; ++i) rw_words *= rw->shape[i];
    if (rw->rank < 1 || rw->stride[rw->rank - 1] != 1 ||
        rw_words * 4 < M * (int64_t)sizeof(RadDraftRow))
        return RAD_E_SHAPE;
    if (rw->rank >= 2 && rw->stride[0] * 4 != (int64_t)sizeof(RadDraftRow)) return RAD_E_STRIDE;
    if (pr->rank < 1 || pr->shape[0] < M) return RAD_E_SHAPE;
    const int64_t W = 4 + 2 * kq;
    if (c->rank != 2 || c->shape[1] != W || c->stride[1] != 1 || c->stride[0] != W)
        return RAD_E_STRIDE;
    r4d_spec::DraftArgs A{};
    A.pairs = (const float*)p->data;     A.p_rs = p->stride[0];
    A.rows = (const RadDraftRow*)rw->data;
    A.prop = (int*)pr->data;             A.prop_rs = pr->stride[0];
    A.cache = (uint32_t*)c->data;        A.crows = c->shape[0];
    A.M = M;
    A.n = (int)n;
    A.kq = (int)kq;
    R4D_KLAUNCH(R4D_KNAME(r4d_spec::draft_sample_kernel), dim3((unsigned)M), dim3(32),
                (hipStream_t)stream, A);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* sample_pick_spec: cand_idx/cand_val [M, n_cand] at their row pitch (dense rows); params and spec
 * dense word blobs; cache as draft_sample's; token [M] i32, dense. */
extern "C" int r4d_rad_sample_pick_spec(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor* ci = rad_arg_in(a, 0);
    const RadTensor* cv = rad_arg_in(a, 1);
    const RadTensor* sp = rad_arg_in(a, 2);
    const RadTensor* sr = rad_arg_in(a, 3);
    const RadTensor* c = rad_arg_in(a, 4);
    const RadTensor* tk = rad_arg_in(a, 5);
    if (!ci || !cv || !sp || !sr || !c || !tk) return RAD_E_INVAL;
    if (ci->dtype != RAD_I32 || cv->dtype != RAD_F32 || tk->dtype != RAD_I32) return RAD_E_DTYPE;
    if (c->dtype != RAD_U32 && c->dtype != RAD_I32) return RAD_E_DTYPE;
    const long long n_cand = rad_args_geti_or(a, "n_cand", ci->rank >= 1 ? ci->shape[ci->rank - 1] : 0);
    const long long kq = rad_args_geti_or(a, "kq", 0);
    if (n_cand < 1 || n_cand > 4096 || kq < 1 || kq > r4d_spec::kMaxQ) return RAD_E_SHAPE;
    if (ci->rank != 2 || cv->rank != 2 || ci->stride[1] != 1 || cv->stride[1] != 1 ||
        ci->shape[1] < n_cand || cv->shape[1] < n_cand)
        return RAD_E_STRIDE;
    const int64_t M = ci->shape[0];
    if (M == 0) return RAD_OK;
    if (cv->shape[0] < M) return RAD_E_SHAPE;
    auto words = [](const RadTensor* t) {
        int64_t w = 1;
        for (uint32_t i = 0; i < t->rank; ++i) w *= t->shape[i];
        return t->rank ? w : (int64_t)0;
    };
    if (words(sp) * 4 < M * (int64_t)sizeof(RadSampleParams) ||
        words(sr) * 4 < M * (int64_t)sizeof(RadSpecRow))
        return RAD_E_SHAPE;
    if (tk->rank < 1 || tk->shape[0] < M || tk->stride[0] != 1) return RAD_E_STRIDE;
    const int64_t W = 4 + 2 * kq;
    if (c->rank != 2 || c->shape[1] != W || c->stride[1] != 1 || c->stride[0] != W)
        return RAD_E_STRIDE;
    r4d_spec::PickArgs A{};
    A.ci = (const int*)ci->data;    A.ci_ld = ci->stride[0];
    A.cv = (const float*)cv->data;  A.cv_ld = cv->stride[0];
    A.sp = (const RadSampleParams*)sp->data;
    A.spec = (const RadSpecRow*)sr->data;
    A.cache = (const uint32_t*)c->data;  A.crows = c->shape[0];
    A.tok = (int*)tk->data;
    A.M = M;
    A.n_cand = (int)n_cand;
    A.kq = (int)kq;
    R4D_KLAUNCH(R4D_KNAME(r4d_spec::pick_spec_kernel), dim3((unsigned)M), dim3(r4d_spec::kThreads),
                (hipStream_t)stream, A);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
