/* ref_host.cpp -- ref_host.h's functions: the rules and roundings of r4d_pair_argmax_f32.hip,
 * r4d_norm_join_bf16.hip, r4d_expert_scale_bf16.hip and r4d_lora_bf16.hip, one element at a time. */
#include "ref_host.h"
#include "rad_plugin.h"

#include <cmath>
#include <cstring>
#include <vector>

/* pair_argmax: the device kernel's rules in plain C++. */
int host_pair_argmax(const RadArgs* a) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor* p = rad_arg_in(a, 0);
    const RadTensor* t = rad_arg_in(a, 1);
    const RadTensor* v = rad_arg_in(a, 2);
    if (!p || !t) return RAD_E_INVAL;
    if (p->dtype != RAD_F32 || t->dtype != RAD_I32 || (v && v->dtype != RAD_F32)) return RAD_E_DTYPE;
    const long long n = rad_args_geti_or(a, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    if (p->rank == 3) {
        if (p->shape[1] < n || p->shape[2] != 2 || p->stride[2] != 1 || p->stride[1] != 2) return RAD_E_SHAPE;
    } else if (p->rank == 2) {
        if (p->shape[1] < 2 * n || p->stride[1] != 1) return RAD_E_SHAPE;
    } else {
        return RAD_E_SHAPE;
    }
    const int64_t rows = p->shape[0];
    if (t->rank < 1 || t->shape[0] < rows || (v && (v->rank < 1 || v->shape[0] < rows))) return RAD_E_SHAPE;
    /* A row's element is stride[0] apart at any rank, as in the kernel. */
    const int64_t prs = p->stride[0], trs = t->stride[0], vrs = v ? v->stride[0] : 0;
    for (int64_t r = 0; r < rows; ++r) {
        const float* row = (const float*)p->data + r * prs;
        int32_t bid = -1;
        float bv = -INFINITY;
        for (long long j = 0; j < n; ++j) {
            int32_t id;
            std::memcpy(&id, &row[2 * j], 4);
            const float val = row[2 * j + 1];
            if (id < 0) continue;
            if (bid < 0 || val > bv || (val == bv && id < bid)) { bid = id; bv = val; }
        }
        ((int32_t*)t->data)[r * trs] = bid;
        if (v) ((float*)v->data)[r * vrs] = bv;
    }
    return RAD_OK;
}

/* The joins round each value to bf16 where the unfused chain stores it. Sums run in index order,
 * so a result may differ from the device's block order by a ULP. */
static float hnorm(const float* v, int64_t n, double eps) {
    float ss = 0.0f;
    for (int64_t i = 0; i < n; ++i) ss += v[i] * v[i];
    return 1.0f / std::sqrt(ss / (float)n + (float)eps);
}
/* [rows..., n] of `dt` (bf16 unless named), dense last axis */
static bool hrows_as(const RadTensor* t, uint32_t dt, int64_t n, int64_t* rows, int64_t* ld) {
    if (!t || t->dtype != dt || t->rank < 1 || rad_tensor_lastdim(t) != n) return false;
    if (t->stride[t->rank - 1] != 1) return false;
    *rows = rad_tensor_rows(t);
    *ld = rad_tensor_row_pitch(t);
    return true;
}
static bool hrows(const RadTensor* t, int64_t n, int64_t* rows, int64_t* ld) {
    return hrows_as(t, RAD_BF16, n, rows, ld);
}
static bool hgain(const RadTensor* w, int64_t n) {
    return w && w->dtype == RAD_F32 && rad_tensor_numel(w) == n;
}

/* norm_add_norm, and with `route` norm_add_norm_route's three more outputs */
static int nan_host(const RadArgs* a, bool route) {
    if (!a || a->n_t < (route ? 10 : 5)) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const double eps = rad_args_getf_or(a, "eps", 1e-6);
    const float mult = (float)rad_args_getf_or(a, "mult", 1.0);
    const RadTensor *A_ = rad_arg_in(a, 0), *Wa = rad_arg_in(a, 1), *X = rad_arg_in(a, 2),
                    *Wy = rad_arg_in(a, 3), *Y = rad_arg_in(a, 4);
    const RadTensor *Wr = route ? rad_arg_in(a, 5) : nullptr, *R = route ? rad_arg_in(a, 6) : nullptr;
    const RadTensor *We = route ? rad_arg_in(a, 7) : nullptr, *Q = route ? rad_arg_in(a, 8) : nullptr;
    const RadTensor *S = route ? rad_arg_in(a, 9) : nullptr;
    if (n <= 0 || !A_ || !X || !Y || (route && (!R || !Q || !S))) return RAD_E_INVAL;
    if (route && (n % 128 || rad_args_geti_or(a, "group", 0) != 128)) return RAD_E_SHAPE;
    if (!hgain(Wa, n) || !hgain(Wy, n) || (route && (!hgain(Wr, n) || !hgain(We, n))))
        return RAD_E_DTYPE;
    int64_t ra, la, rx, lx, ry, ly, rr = 0, lr = 0, rq = 0, lq = 0, rs = 0, ls = 0;
    if (!hrows(A_, n, &ra, &la) || !hrows(X, n, &rx, &lx) || !hrows(Y, n, &ry, &ly)) return RAD_E_SHAPE;
    if (route && (!hrows(R, n, &rr, &lr) || !hrows_as(Q, RAD_F8E4M3, n, &rq, &lq) ||
                  !hrows_as(S, RAD_F32, n / 128, &rs, &ls)))
        return RAD_E_SHAPE;
    if (ra < rx || ry < rx || (route && (rr < rx || rq < rx || rs < rx))) return RAD_E_SHAPE;
    const float *wa = (const float*)Wa->data, *wy = (const float*)Wy->data;
    std::vector<float> v((size_t)n), xv((size_t)n);
    for (int64_t m = 0; m < rx; ++m) {
        const uint16_t* ar = (const uint16_t*)A_->data + m * la;
        uint16_t* xr = (uint16_t*)X->data + m * lx;
        uint16_t* yr = (uint16_t*)Y->data + m * ly;
        for (int64_t i = 0; i < n; ++i) v[(size_t)i] = b2f(ar[i]);
        const float sa = hnorm(v.data(), n, eps);
        for (int64_t i = 0; i < n; ++i) {
            const float t = rb((v[(size_t)i] * sa) * wa[i]);
            xv[(size_t)i] = rb(b2f(xr[i]) + t);
            xr[i] = f2b(xv[(size_t)i]);
        }
        const float sx = hnorm(xv.data(), n, eps);
        for (int64_t i = 0; i < n; ++i) yr[i] = f2b((xv[(size_t)i] * sx) * wy[i]);
        if (!route) continue;
        /* the router's row, and the experts' as rmsnorm_quant_fp8 writes it (v holds it) */
        const float *wr = (const float*)Wr->data, *we = (const float*)We->data;
        uint16_t* rrow = (uint16_t*)R->data + m * lr;
        uint8_t* qrow = (uint8_t*)Q->data + m * lq;
        float* srow = (float*)S->data + m * ls;
        for (int64_t i = 0; i < n; ++i) {
            rrow[i] = f2b(((xv[(size_t)i] * sx) * wr[i]) * mult);
            v[(size_t)i] = rb((xv[(size_t)i] * sx) * we[i]);
        }
        for (int64_t g = 0; g < n / 128; ++g) {
            float am = 0.0f;
            for (int64_t i = g * 128; i < g * 128 + 128; ++i)
                am = std::fmax(am, std::fabs(v[(size_t)i]));
            const float sc = am > 0.0f ? am * (1.0f / 448.0f) : 1.0f;
            const float inv = 1.0f / sc;
            srow[g] = sc;
            for (int64_t i = g * 128; i < g * 128 + 128; ++i) {
                const float c = std::fmin(std::fmax(v[(size_t)i] * inv, -448.0f), 448.0f);
                qrow[i] = rad_f32_to_fp8e4m3(c);
            }
        }
    }
    return RAD_OK;
}
int host_norm_add_norm(const RadArgs* a) { return nan_host(a, false); }
int host_norm_add_norm_route(const RadArgs* a) { return nan_host(a, true); }

int host_join_add_scale(const RadArgs* a) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor *Wn = a->n_t > 7 ? rad_arg_in(a, 7) : nullptr,
                    *Y  = a->n_t > 8 ? rad_arg_in(a, 8) : nullptr;
    if (!Wn != !Y) return RAD_E_INVAL;
    const int64_t n = rad_args_geti_or(a, "n", 0);
    const double eps = rad_args_getf_or(a, "eps", 1e-6);
    const RadTensor *D = rad_arg_in(a, 0), *Wd = rad_arg_in(a, 1), *R = rad_arg_in(a, 2),
                    *Wr = rad_arg_in(a, 3), *Wj = rad_arg_in(a, 4), *X = rad_arg_in(a, 5),
                    *Sc = rad_arg_in(a, 6);
    if (n <= 0 || !D || !R || !X || !Sc) return RAD_E_INVAL;
    if (!hgain(Wd, n) || !hgain(Wr, n) || !hgain(Wj, n)) return RAD_E_DTYPE;
    if (Sc->dtype != RAD_BF16 || rad_tensor_numel(Sc) != 1) return RAD_E_DTYPE;
    if (Wn && !hgain(Wn, n)) return RAD_E_DTYPE;
    int64_t rd, ld, rr, lr, rx, lx, ry = 0, ly = 0;
    if (!hrows(D, n, &rd, &ld) || !hrows(R, n, &rr, &lr) || !hrows(X, n, &rx, &lx)) return RAD_E_SHAPE;
    if (Y && !hrows(Y, n, &ry, &ly)) return RAD_E_SHAPE;
    if (rd < rx || rr < rx || (Y && ry < rx)) return RAD_E_SHAPE;
    const float *wd = (const float*)Wd->data, *wr = (const float*)Wr->data, *wj = (const float*)Wj->data;
    const float sc = b2f(*(const uint16_t*)Sc->data);
    std::vector<float> dv((size_t)n), rv((size_t)n);
    for (int64_t m = 0; m < rx; ++m) {
        const uint16_t* dr = (const uint16_t*)D->data + m * ld;
        const uint16_t* rrw = (const uint16_t*)R->data + m * lr;
        uint16_t* xr = (uint16_t*)X->data + m * lx;
        for (int64_t i = 0; i < n; ++i) { dv[(size_t)i] = b2f(dr[i]); rv[(size_t)i] = b2f(rrw[i]); }
        const float sd = hnorm(dv.data(), n, eps), sr = hnorm(rv.data(), n, eps);
        for (int64_t i = 0; i < n; ++i)
            dv[(size_t)i] = rb(rb((dv[(size_t)i] * sd) * wd[i]) + rb((rv[(size_t)i] * sr) * wr[i]));
        const float sj = hnorm(dv.data(), n, eps);
        for (int64_t i = 0; i < n; ++i) {
            const float x1 = rb(b2f(xr[i]) + rb((dv[(size_t)i] * sj) * wj[i]));
            xr[i] = f2b(x1 * sc);
            rv[(size_t)i] = b2f(xr[i]);
        }
        if (Y) {
            const float* wn = (const float*)Wn->data;
            uint16_t* yr = (uint16_t*)Y->data + m * ly;
            const float sn = hnorm(rv.data(), n, eps);
            for (int64_t i = 0; i < n; ++i) yr[i] = f2b((rv[(size_t)i] * sn) * wn[i]);
        }
    }
    return RAD_OK;
}

/* expert_scale: the device kernel's one product. */
int host_expert_scale(const RadArgs* a) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const int64_t k = rad_args_geti_or(a, "top_k", 0), ne = rad_args_geti_or(a, "n_expert", 0);
    if (k <= 0 || ne <= 0) return RAD_E_SHAPE;
    const RadTensor *I = rad_arg_in(a, 0), *S = rad_arg_in(a, 1), *W = rad_arg_in(a, 2);
    if (!I || !S || !W) return RAD_E_INVAL;
    if (I->dtype != RAD_I32 || S->dtype != RAD_BF16 || W->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_tensor_numel(S) < ne || rad_tensor_lastdim(I) != k || rad_tensor_lastdim(W) != k)
        return RAD_E_SHAPE;
    if (I->stride[I->rank - 1] != 1 || W->stride[W->rank - 1] != 1) return RAD_E_STRIDE;
    const int64_t rows = rad_tensor_rows(W);
    if (rad_tensor_rows(I) < rows) return RAD_E_SHAPE;
    const int64_t li = rad_tensor_row_pitch(I), lw = rad_tensor_row_pitch(W);
    const uint16_t* sc = (const uint16_t*)S->data;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < k; ++c) {
            const int32_t id = ((const int32_t*)I->data)[r * li + c];
            const float s = (id >= 0 && id < ne) ? b2f(sc[id]) : 0.0f;
            uint16_t* w = (uint16_t*)W->data + r * lw + c;
            *w = f2b(b2f(*w) * s);
        }
    return RAD_OK;
}

/* lora_shrink / lora_expand: libref's arithmetic (libref/ref_lora.cpp) over the dense-last-axis
 * operands the test hands over -- k ascending and j ascending, one f32 accumulator, every product
 * and sum rounded. Expand's kernel sums in the same order, so its bytes are these; shrink's sums
 * k in 32 lane strides and a butterfly, so its are these to a tolerance. A row whose slot is
 * outside [0, S) is not touched. */
static float host_act(uint32_t dt, const void* p, int64_t i) {
    switch (dt) {
        case RAD_BF16:   return rad_bf16_to_f32(((const uint16_t*)p)[i]);
        case RAD_F16:    return rad_f16_to_f32(((const uint16_t*)p)[i]);
        case RAD_F32:    return ((const float*)p)[i];
        case RAD_F8E4M3: return rad_fp8e4m3_to_f32(((const uint8_t*)p)[i]);
        case RAD_F8E5M2: return rad_fp8e5m2_to_f32(((const uint8_t*)p)[i]);
        case RAD_I8:     return (float)((const int8_t*)p)[i];
        default:         return 0.0f;
    }
}

int host_lora_shrink(const RadArgs* a) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *X = rad_arg_in(a, 0), *XS = rad_arg_in(a, 1), *SL = rad_arg_in(a, 2);
    const RadTensor *LA = rad_arg_in(a, 3), *T = rad_arg_in(a, 4);
    if (!X || !SL || !LA || !T || X->rank != 2 || T->rank != 2) return RAD_E_INVAL;
    if (XS && XS->dtype == RAD_DT_INVALID) XS = nullptr;
    const int64_t K = rad_args_geti_or(a, "K", 0), R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    const int64_t M = T->shape[0];
    /* libref's grid_block: the power of two whose ceiling division gives the stream's groups. */
    const int64_t groups = XS ? XS->shape[1] : 1;
    int64_t group = K;
    if (groups > 1) {
        const int64_t lo = (K + groups - 1) / groups;
        int64_t b = 1;
        while (b < lo) b <<= 1;
        group = (K + b - 1) / b == groups ? b : lo;
    }
    for (int64_t m = 0; m < M; ++m) {
        const int32_t s = ((const int32_t*)SL->data)[m * SL->stride[0]];
        if (s < 0 || s >= S) continue;
        for (int64_t j = 0; j < R; ++j) {
            const uint16_t* ar = (const uint16_t*)LA->data + (s * R + j) * K;
            float acc = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                float x = host_act(X->dtype, X->data, m * X->stride[0] + k);
                if (XS) x = x * ((const float*)XS->data)[m * XS->stride[0] + k / group];
                acc += x * rad_bf16_to_f32(ar[k]);
            }
            ((float*)T->data)[m * T->stride[0] + j] = acc;
        }
    }
    return RAD_OK;
}

int host_lora_expand(const RadArgs* a) {
    if (!a || a->n_t < 5 || !rad_args_have(a, 5)) return RAD_E_INVAL;
    const RadTensor *T = rad_arg_in(a, 0), *SL = rad_arg_in(a, 1), *LB = rad_arg_in(a, 2);
    const RadTensor *SC = rad_arg_in(a, 3), *Y = rad_arg_in(a, 4);
    if (T->rank != 2 || Y->rank != 2) return RAD_E_INVAL;
    const int64_t N = rad_args_geti_or(a, "N", 0), R = rad_args_geti_or(a, "R", 0);
    const int64_t S = rad_args_geti_or(a, "S", 0);
    const int64_t M = Y->shape[0];
    for (int64_t m = 0; m < M; ++m) {
        const int32_t s = ((const int32_t*)SL->data)[m * SL->stride[0]];
        if (s < 0 || s >= S) continue;
        const float* tr = (const float*)T->data + m * T->stride[0];
        for (int64_t n = 0; n < N; ++n) {
            const uint16_t* br = (const uint16_t*)LB->data + (s * N + n) * R;
            float acc = 0.0f;
            for (int64_t j = 0; j < R; ++j) acc += tr[j] * rad_bf16_to_f32(br[j]);
            const float d = ((const float*)SC->data)[s * N + n] * acc;
            const int64_t o = m * Y->stride[0] + n;
            if (Y->dtype == RAD_BF16) {
                uint16_t* y = (uint16_t*)Y->data + o;
                *y = rad_f32_to_bf16(rad_bf16_to_f32(*y) + d);
            } else if (Y->dtype == RAD_F16) {
                uint16_t* y = (uint16_t*)Y->data + o;
                *y = rad_f32_to_f16(rad_f16_to_f32(*y) + d);
            } else {
                float* y = (float*)Y->data + o;
                *y = *y + d;
            }
        }
    }
    return RAD_OK;
}

/* ---- three host pieces of libr4d the emulated units call and r4d_emu does not build: the row
 * table's tuned-point readers (r4d_rows.cpp), the copy-engine row copy (r4d_ar_entry.hip) and the
 * all-reduce's block capacity (r4d_ar_oneshot_2rank_wht6.hip).
 *
 * r4d_cfg_gemm answers the skinny GEMM's axis defaults (tGemmSkinny), what an untuned install runs:
 * r4d_moe.hip's fused router reads it through cfg_for. r4d_p2p_copy2d is `cast`'s copy
 * (r4d_model_bf16.hip): every launch here has finished before it returns, so a row-by-row memcpy is
 * the same copy. r4d_ar_max_blocks is linked for r4d_fused_quant_fp8.hip's fused all-reduce, which
 * MAINLOBE builds here for its gated quantisers (test_moedec) and no test runs. */
#include "r4d_args.h"
extern "C" void r4d_cfg_gemm(const RadArgs*, R4dGemmCfg* out) {
    out->wv = 1;
    out->sk = 0;
    out->mb = 0;
    out->npw = 1;
    out->nt = 1;
}
/* MAINLOBE: row_topk's tuned point (r4d_rowtopk_bf16.hip, tTopk), the axis defaults: chunks of
 * 2048 columns, eight candidates a lane in stage 1, a chunk keeping R. */
extern "C" void r4d_cfg_topk(const RadArgs*, R4dTopkCfg* out) {
    out->rc  = 0;
    out->nch = 0;
    out->pt1 = 8;
}
extern "C" int r4d_p2p_copy2d(long dst, long src, long dpitch, long spitch, long width,
                              long height, long) {
    for (long r = 0; r < height; ++r)
        std::memcpy((char*)dst + r * dpitch, (const char*)src + r * spitch, (size_t)width);
    return 0;
}
extern "C" int r4d_ar_max_blocks(void) { return 512; }   /* R4D_AR_MAX_BLOCKS */
