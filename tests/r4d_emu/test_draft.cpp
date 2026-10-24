/* tests/r4d_emu: MAINLOBE's cheaper drafting and verify (mainlobe/DRAFT.md) on the host SIMT
 * emulator, each new kernel held to the kernels it replaces, byte for byte:
 *
 *   draft_select       its run against row_topk at R and logit_rerank at R (the same pairs, every
 *                      score to the bit, the rest in row_topk's order) and its first pair against
 *                      row_topk and logit_rerank at 8 (the greedy chain's first entry). int8 and
 *                      E4M3 heads, R 8, 32 and 64, rank 1's shard, bf16 ties, a row narrower than
 *                      R, and a row whose top columns sit in few threads (the exact bisection);
 *   the head's step    two emulated ranks, the greedy chain and the wide chain against
 *                      draft_select + all_gather + row_topk_merge at R = 1 with `run`: the
 *                      proposal column and, through draft_sample, every draft and q-cache row;
 *   row_topk_merge     `run` against a host model of the merge over the runs' first R pairs, at
 *                      a wider output pitch, and the plain form left as it was;
 *   sample_topk sel 1  against sel 0 (the radix select), every output byte, over k 1 to n_cand,
 *                      greedy rows, -inf, ties and NaN, pairs with vocab_off, a pitched row (the
 *                      scalar loops), and a row whose top overflows the fast path. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "rad_sample.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "r4d_fp8_lm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

extern const char* emu_last_kernel;

namespace {

std::mt19937 rng(20261025);
int fails = 0, checks = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        if (fails <= 40) std::printf("FAIL %s\n", what.c_str());
    }
}

RadTensor ten(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[(size_t)i];
        t.stride[i] = st;
        st *= shape[(size_t)i];
    }
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

int call(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor>& t, std::vector<RadParam>& p,
         void* scratch = nullptr, int64_t scratch_bytes = 0) {
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    a.scratch = scratch;
    a.scratch_bytes = scratch_bytes;
    return fn(&a, nullptr);
}

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);   /* a quiet NaN */
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
float bf2f(uint16_t h) { const uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
int32_t pid(const float* pr) { int32_t i; std::memcpy(&i, pr, 4); return i; }

/* A head of NV rows as libr4d stores it (r4d_fp8_lm.h): K codes, K/128 bf16 scales, padding. The
 * rows are scaled so that scores stay well inside f32 and some coincide. */
struct Head {
    int64_t K = 0, NV = 0, ld = 0;
    bool i8 = true;
    std::vector<uint8_t> w;
};
Head make_head(int64_t NV, int64_t K, bool i8) {
    Head h;
    h.K = K; h.NV = NV; h.i8 = i8; h.ld = r4d_fp8::lm_row_bytes(K);
    h.w.assign((size_t)(NV * h.ld), 0);
    std::uniform_int_distribution<int> code(-127, 127), e4(0, 0x7d), sgn(0, 1), sc(0, 7);
    for (int64_t r = 0; r < NV; ++r) {
        uint8_t* row = h.w.data() + r * h.ld;
        for (int64_t k = 0; k < K; ++k)
            row[k] = i8 ? (uint8_t)(int8_t)code(rng) : (uint8_t)(e4(rng) | (sgn(rng) << 7));
        uint16_t* s = (uint16_t*)(row + K);
        for (int64_t g = 0; g < K / 128; ++g)
            s[g] = f2bf(std::ldexp(1.0f + 0.125f * (float)sc(rng), i8 ? -9 : -4));
    }
    return h;
}

/* row_topk's key: the bf16's order (r4d_rowtopk_bf16.hip, tk_key), ties to the lower column. */
uint64_t tkey(uint16_t bf, uint32_t idx) {
    uint32_t u = (uint32_t)bf << 16;
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t)u << 32) | (uint32_t)(0xFFFFFFFFu - idx);
}

/* ---- the libr4d calls */
std::vector<int32_t> run_row_topk(const std::vector<uint16_t>& y, int64_t M, int64_t N, int64_t R,
                                  int64_t voff, std::vector<float>* val, std::vector<float>* pairs) {
    std::vector<int32_t> idx((size_t)(M * R), -7);
    val->assign((size_t)(M * R), -7.0f);
    if (pairs) pairs->assign((size_t)(M * R * 2), -7.0f);
    std::vector<RadTensor> t = { ten((void*)y.data(), RAD_BF16, { M, N }),
                                 ten(idx.data(), RAD_I32, { M, R }),
                                 ten(val->data(), RAD_F32, { M, R }) };
    if (pairs) t.push_back(ten(pairs->data(), RAD_F32, { M, R, 2 }));
    std::vector<RadParam> p = { pint("M", M), pint("N", N), pint("R", R), pint("vocab_off", voff),
                                pstr("dtype", "bf16") };
    RadArgs a{};
    a.t = t.data(); a.n_t = (int)t.size(); a.p = p.data(); a.n_p = (int)p.size();
    const int64_t sb = r4d_rad_rowtopk_scratch(&a);
    std::vector<uint8_t> scr((size_t)std::max<int64_t>(sb, 8));
    check(call(r4d_rad_rowtopk, t, p, scr.data(), sb) == RAD_OK, "row_topk launch");
    return idx;
}

/* logit_rerank over `in` ([M, R] global ids), into fresh planes. */
void run_rerank(const Head& h, const std::vector<uint16_t>& x, int64_t M, int64_t R, int64_t voff,
                const std::vector<int32_t>& in, std::vector<int32_t>* idx, std::vector<float>* val,
                std::vector<float>* pairs) {
    idx->assign((size_t)(M * R), -7);
    val->assign((size_t)(M * R), -7.0f);
    pairs->assign((size_t)(M * R * 2), -7.0f);
    std::vector<RadTensor> t = { ten((void*)x.data(), RAD_BF16, { M, h.K }),
                                 ten((void*)h.w.data(), h.i8 ? RAD_I8 : RAD_F8E4M3, { h.NV, h.ld }),
                                 ten((void*)in.data(), RAD_I32, { M, R }),
                                 ten(idx->data(), RAD_I32, { M, R }),
                                 ten(val->data(), RAD_F32, { M, R }),
                                 ten(pairs->data(), RAD_F32, { M, R, 2 }) };
    std::vector<RadParam> p = { pint("M", M), pint("R", R), pint("n_vocab", h.NV),
                                pint("n_embd", h.K), pint("vocab_off", voff), pstr("dtype", "bf16") };
    check(call(h.i8 ? r4d_rad_logit_rerank_i8 : r4d_rad_logit_rerank, t, p) == RAD_OK,
          "logit_rerank launch");
}

std::vector<float> run_select(const Head& h, const std::vector<uint16_t>& x,
                              const std::vector<uint16_t>& y, int64_t M, int64_t N, int64_t R,
                              int64_t G, int64_t voff) {
    std::vector<float> pairs((size_t)(M * R * 2), -7.0f);
    std::vector<RadTensor> t = { ten((void*)x.data(), RAD_BF16, { M, h.K }),
                                 ten((void*)h.w.data(), h.i8 ? RAD_I8 : RAD_F8E4M3, { h.NV, h.ld }),
                                 ten((void*)y.data(), RAD_BF16, { M, N }),
                                 ten(pairs.data(), RAD_F32, { M, R, 2 }) };
    std::vector<RadParam> p = { pint("M", M), pint("N", N), pint("R", R), pint("G", G),
                                pint("n_vocab", h.NV), pint("n_embd", h.K),
                                pint("vocab_off", voff), pstr("dtype", "bf16") };
    check(call(h.i8 ? r4d_rad_draft_select_i8 : r4d_rad_draft_select, t, p) == RAD_OK,
          "draft_select launch");
    return pairs;
}

/* The coarse plane: an approximation of the exact scores, as a 2-bit head's is, rounded to bf16
 * (which makes many exact ties). */
std::vector<uint16_t> coarse_of(const Head& h, const std::vector<uint16_t>& x, int64_t M,
                                int64_t N) {
    std::vector<uint16_t> y((size_t)(M * N));
    std::normal_distribution<float> nz(0.0f, 1.5f);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t c = 0; c < N; ++c) {
            double s = 0.0;
            if (c < h.NV) {
                const uint8_t* row = h.w.data() + c * h.ld;
                for (int64_t k = 0; k < h.K; k += 4)
                    s += (h.i8 ? (double)(int8_t)row[k] : (double)((row[k] & 0x7f) - 64)) *
                         (double)bf2f(x[(size_t)(m * h.K + k)]);
            }
            y[(size_t)(m * N + c)] = f2bf((float)(s * 0.02) + nz(rng));
        }
    return y;
}

std::vector<uint16_t> rand_x(int64_t M, int64_t K) {
    std::vector<uint16_t> x((size_t)(M * K));
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (auto& v : x) v = f2bf(d(rng));
    return x;
}

/* ---- 1. draft_select against row_topk + logit_rerank */
void select_case(bool i8, int64_t M, int64_t N, int64_t K, int64_t R, int64_t voff, int special) {
    const int64_t G = 8;
    Head h = make_head(N, K, i8);
    std::vector<uint16_t> x = rand_x(M, K);
    std::vector<uint16_t> y = coarse_of(h, x, M, N);
    if (special == 1) {
        /* Row 0 a plateau: every column equal, so the top-R is the lowest R columns. */
        for (int64_t c = 0; c < N; ++c) y[(size_t)c] = f2bf(3.0f);
    } else if (special == 2) {
        /* Row 0's top in 31 threads' slices (eight bf16 a load, a thread every 1024th load): a
         * plateau of 64 columns each above every other, so step 2 collects ~2000 keys and the
         * exact bisection runs. */
        for (int64_t c = 0; c < N; ++c) {
            const int64_t t = (c / 8) % 1024;
            y[(size_t)c] = t < 31 ? f2bf(100.0f - (float)t) : f2bf(-1.0f - (float)(c % 97) * 0.01f);
        }
    }
    char tag[128];
    std::snprintf(tag, sizeof tag, "%s M %lld N %lld K %lld R %lld voff %lld%s", i8 ? "i8" : "e4m3",
                  (long long)M, (long long)N, (long long)K, (long long)R, (long long)voff,
                  special == 1 ? " plateau" : special == 2 ? " bisection" : "");
    const std::vector<float> got = run_select(h, x, y, M, N, R, G, voff);
    check(std::string(emu_last_kernel).find("draft_select") != std::string::npos,
          std::string("draft_select ran: ") + tag);

    /* The coarse top-R, in row_topk's order (the host's sort of its key for R above 32). */
    std::vector<int32_t> coarse((size_t)(M * R));
    if (R <= 32) {
        std::vector<float> v;
        const std::vector<int32_t> ix = run_row_topk(y, M, N, R, voff, &v, nullptr);
        for (int64_t i = 0; i < M * R; ++i) coarse[(size_t)i] = ix[(size_t)i];
    }
    std::vector<int32_t> host((size_t)(M * R), -1);
    for (int64_t m = 0; m < M; ++m) {
        std::vector<std::pair<uint64_t, int32_t>> k;
        for (int64_t c = 0; c < N; ++c)
            k.push_back({ tkey(y[(size_t)(m * N + c)], (uint32_t)c), (int32_t)(c + voff) });
        std::sort(k.begin(), k.end(), [](auto& a, auto& b) { return a.first > b.first; });
        for (int64_t r = 0; r < R && r < N; ++r) host[(size_t)(m * R + r)] = k[(size_t)r].second;
    }
    if (R <= 32) {
        bool same = true;
        for (int64_t m = 0; m < M; ++m)
            for (int64_t r = 0; r < std::min(R, N); ++r)
                same &= coarse[(size_t)(m * R + r)] == host[(size_t)(m * R + r)];
        check(same, std::string("row_topk == the host's key order: ") + tag);
    }
    /* Exact scores, logit_rerank's, 32 candidates a call. */
    std::map<std::pair<int64_t, int32_t>, uint32_t> score;
    for (int64_t r0 = 0; r0 < R; r0 += 32) {
        const int64_t rr = std::min<int64_t>(32, R - r0);
        std::vector<int32_t> in((size_t)(M * rr));
        for (int64_t m = 0; m < M; ++m)
            for (int64_t r = 0; r < rr; ++r) in[(size_t)(m * rr + r)] = host[(size_t)(m * R + r0 + r)];
        std::vector<int32_t> ri; std::vector<float> rv, rp;
        run_rerank(h, x, M, rr, voff, in, &ri, &rv, &rp);
        for (int64_t m = 0; m < M; ++m)
            for (int64_t r = 0; r < rr; ++r)
                if (ri[(size_t)(m * rr + r)] >= 0)
                    score[{ m, ri[(size_t)(m * rr + r)] }] = fbits(rv[(size_t)(m * rr + r)]);
    }
    /* The greedy chain's first entry: row_topk at 8, logit_rerank at 8. */
    std::vector<float> v8;
    const std::vector<int32_t> c8 = run_row_topk(y, M, N, G, voff, &v8, nullptr);
    std::vector<int32_t> gi; std::vector<float> gv, gp;
    run_rerank(h, x, M, G, voff, c8, &gi, &gv, &gp);

    for (int64_t m = 0; m < M; ++m) {
        const float* row = got.data() + m * R * 2;
        const int64_t n_c = std::min(R, N);
        bool first = pid(row) == gi[(size_t)(m * G)] && fbits(row[1]) == fbits(gv[(size_t)(m * G)]);
        const std::string at = std::string(tag) + " row " + std::to_string(m);
        check(first, "pair 0 == the greedy chain's first: " + at);
        /* Every candidate once, scored to the bit; the rest in the coarse order. */
        std::vector<int32_t> rest;
        bool scores = true;
        for (int64_t c = 0; c < n_c; ++c) {
            const int32_t id = pid(row + c * 2);
            auto it = score.find({ m, id });
            scores &= it != score.end() && it->second == fbits(row[c * 2 + 1]);
            if (c > 0) rest.push_back(id);
        }
        std::vector<int32_t> want;
        for (int64_t c = 0; c < n_c; ++c)
            if (host[(size_t)(m * R + c)] != pid(row)) want.push_back(host[(size_t)(m * R + c)]);
        check(scores, "every score logit_rerank's: " + at);
        check(rest == want, "pairs 1.. in row_topk's order: " + at);
        bool pads = true;
        for (int64_t c = n_c; c < R; ++c)
            pads &= pid(row + c * 2) == -1 && std::isinf(row[c * 2 + 1]) && row[c * 2 + 1] < 0;
        check(pads, std::string("pads past the row: ") + tag);
    }
}

/* ---- 2. the head's step on two ranks, old chains against the run */
std::vector<float> gather2(const std::vector<float>& a, const std::vector<float>& b, int64_t M,
                           int64_t R) {
    std::vector<float> g((size_t)(M * 2 * R * 2));
    for (int64_t m = 0; m < M; ++m) {
        std::memcpy(&g[(size_t)(m * 4 * R)], &a[(size_t)(m * 2 * R)], (size_t)(2 * R) * 4);
        std::memcpy(&g[(size_t)(m * 4 * R + 2 * R)], &b[(size_t)(m * 2 * R)], (size_t)(2 * R) * 4);
    }
    return g;
}

void merge_call(const std::vector<float>& g, int64_t M, int64_t R, int64_t W, int64_t run,
                std::vector<int32_t>* idx, std::vector<float>* val, int64_t pitch) {
    std::vector<RadTensor> t = { ten((void*)g.data(), RAD_F32, { M, W * (run ? run : R), 2 }),
                                 ten(idx->data(), RAD_I32, { M, pitch }),
                                 ten(val->data(), RAD_F32, { M, pitch }) };
    std::vector<RadParam> p = { pint("M", M), pint("R", R), pint("world_size", W),
                                pstr("dtype", "bf16") };
    if (run) p.push_back(pint("run", run));
    check(call(r4d_rad_rowtopk_merge, t, p) == RAD_OK, "row_topk_merge launch");
}

int run_draft(std::vector<float>& pairs, std::vector<RadDraftRow>& rows, std::vector<int32_t>& prop,
              std::vector<uint32_t>& cache, int64_t M, int64_t n, int64_t kq, int64_t pitch) {
    std::vector<RadTensor> t = { ten(pairs.data(), RAD_F32, { M, 2 * n }),
                                 ten(rows.data(), RAD_U32, { M, (int64_t)(sizeof(RadDraftRow) / 4) }),
                                 ten(prop.data(), RAD_I32, { M, 1 }),
                                 ten(cache.data(), RAD_U32, { (int64_t)cache.size() / rad_qcache_words(kq),
                                                              rad_qcache_words(kq) }) };
    t[2].stride[0] = pitch;
    std::vector<RadParam> p = { pint("M", M), pint("n", n), pint("kq", kq) };
    return call(r4d_rad_draft_sample, t, p);
}

void step_case(bool i8, int64_t M, int64_t N, int64_t K) {
    const int64_t R8 = 8, SR = 32, KQ = 16;
    Head h[2] = { make_head(N, K, i8), make_head(N, K, i8) };
    std::vector<uint16_t> x = rand_x(M, K);
    std::vector<uint16_t> y[2] = { coarse_of(h[0], x, M, N), coarse_of(h[1], x, M, N) };
    /* A tie across the ranks: rank 1's best coarse column equal to rank 0's. */
    y[1][0] = y[0][0];

    /* Old: the greedy chain and the wide chain on each rank. */
    std::vector<float> p8[2], p32[2];
    for (int r = 0; r < 2; ++r) {
        std::vector<float> v, pv;
        const std::vector<int32_t> c8 = run_row_topk(y[r], M, N, R8, r * N, &v, &pv);
        std::vector<int32_t> ri; std::vector<float> rv;
        run_rerank(h[r], x, M, R8, r * N, c8, &ri, &rv, &p8[r]);
        const std::vector<int32_t> c32 = run_row_topk(y[r], M, N, SR, r * N, &v, nullptr);
        run_rerank(h[r], x, M, SR, r * N, c32, &ri, &rv, &p32[r]);
    }
    std::vector<int32_t> didx_old((size_t)(M * R8), -9);
    std::vector<float> dval_old((size_t)(M * R8), -9.0f);
    merge_call(gather2(p8[0], p8[1], M, R8), M, R8, 2, 0, &didx_old, &dval_old, R8);
    std::vector<float> sgath_old = gather2(p32[0], p32[1], M, SR);

    /* New: draft_select, the gather, row_topk_merge at R = 1 with `run`. */
    std::vector<float> run_[2] = { run_select(h[0], x, y[0], M, N, SR, R8, 0),
                                   run_select(h[1], x, y[1], M, N, SR, R8, N) };
    std::vector<float> sgath_new = gather2(run_[0], run_[1], M, SR);
    std::vector<int32_t> didx_new((size_t)(M * R8), -9);
    std::vector<float> dval_new((size_t)(M * R8), -9.0f);
    merge_call(sgath_new, M, 1, 2, SR, &didx_new, &dval_new, R8);

    char tag[96];
    std::snprintf(tag, sizeof tag, "%s M %lld N %lld K %lld", i8 ? "i8" : "e4m3", (long long)M,
                  (long long)N, (long long)K);
    bool col0 = true, rest = true;
    for (int64_t m = 0; m < M; ++m) {
        col0 &= didx_new[(size_t)(m * R8)] == didx_old[(size_t)(m * R8)] &&
                fbits(dval_new[(size_t)(m * R8)]) == fbits(dval_old[(size_t)(m * R8)]);
        for (int64_t c = 1; c < R8; ++c)
            rest &= didx_new[(size_t)(m * R8 + c)] == -9 && dval_new[(size_t)(m * R8 + c)] == -9.0f;
    }
    check(col0, std::string("the greedy proposal, old chain == run: ") + tag);
    check(rest, std::string("the run's merge writes column 0 only: ") + tag);
    /* The candidate plane: the same (id, score) pairs a row. */
    bool sets = true;
    for (int64_t m = 0; m < M; ++m) {
        std::vector<std::pair<int32_t, uint32_t>> a, b;
        for (int64_t c = 0; c < 2 * SR; ++c) {
            const size_t at = (size_t)(m * 4 * SR + c * 2);
            a.push_back({ pid(&sgath_old[at]), fbits(sgath_old[at + 1]) });
            b.push_back({ pid(&sgath_new[at]), fbits(sgath_new[at + 1]) });
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        sets &= a == b;
    }
    check(sets, std::string("the candidate plane, the same pairs: ") + tag);

    /* draft_sample over both: every draft and q-cache row the same. */
    std::vector<RadDraftRow> rows((size_t)M);
    const float temps[4] = { 0.0f, 0.7f, 1.0f, 1.3f };
    const int ks[3] = { 20, 0, 5 };
    const float ps[3] = { 0.95f, 1.0f, 0.5f };
    for (int64_t m = 0; m < M; ++m) {
        RadDraftRow& r = rows[(size_t)m];
        r = RadDraftRow{};
        r.seed = 0x1234567ull * (uint64_t)(m + 3); r.pos = (uint64_t)(m * 977 + 5);
        r.temp = temps[m % 4]; r.top_k = ks[m % 3]; r.top_p = ps[(m / 2) % 3];
        r.cache_row = r.temp > 0.0f ? (int32_t)m : -1;
        r.stamp_id = 77u + (uint32_t)m; r.stamp_pos = (uint32_t)r.pos;
    }
    const int64_t W = rad_qcache_words(KQ);
    std::vector<uint32_t> c_old((size_t)(M * W), 0x55555555u), c_new = c_old;
    std::vector<int32_t> prop_old = didx_old, prop_new = didx_new;
    check(run_draft(sgath_old, rows, prop_old, c_old, M, 2 * SR, KQ, R8) == RAD_OK, "draft_sample old");
    check(run_draft(sgath_new, rows, prop_new, c_new, M, 2 * SR, KQ, R8) == RAD_OK, "draft_sample new");
    bool drafts = true;
    for (int64_t m = 0; m < M; ++m) drafts &= prop_old[(size_t)(m * R8)] == prop_new[(size_t)(m * R8)];
    check(drafts, std::string("every draft, old chains == run: ") + tag);
    check(c_old == c_new, std::string("every q-cache row, old chains == run: ") + tag);
}

/* ---- 3. row_topk_merge `run` against a host model */
void merge_case() {
    const int64_t M = 5, R = 2, W = 3, run = 5, pitch = 4;
    std::vector<float> g((size_t)(M * W * run * 2));
    std::uniform_real_distribution<float> u(-3.0f, 3.0f);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t j = 0; j < W * run; ++j) {
            int32_t id = (int32_t)(100 * m + j);
            if (j % 7 == 3) id = -1;                              /* a pad */
            float v = std::round(u(rng) * 4.0f) / 4.0f + 0.0f;    /* ties; no -0 */
            std::memcpy(&g[(size_t)((m * W * run + j) * 2)], &id, 4);
            g[(size_t)((m * W * run + j) * 2 + 1)] = v;
        }
    std::vector<int32_t> idx((size_t)(M * pitch), -9);
    std::vector<float> val((size_t)(M * pitch), -9.0f);
    merge_call(g, M, R, W, run, &idx, &val, pitch);
    bool ok = true;
    for (int64_t m = 0; m < M; ++m) {
        std::vector<std::pair<float, int32_t>> c;
        for (int64_t w = 0; w < W; ++w)
            for (int64_t r = 0; r < R; ++r) {
                const float* e = &g[(size_t)((m * W * run + w * run + r) * 2)];
                if (pid(e) >= 0) c.push_back({ e[1], pid(e) });
            }
        std::sort(c.begin(), c.end(), [](auto& a, auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int64_t r = 0; r < R; ++r) {
            const int32_t wi = r < (int64_t)c.size() ? c[(size_t)r].second : -1;
            ok &= idx[(size_t)(m * pitch + r)] == wi;
            if (wi >= 0) ok &= val[(size_t)(m * pitch + r)] == c[(size_t)r].first;
        }
        for (int64_t r = R; r < pitch; ++r)
            ok &= idx[(size_t)(m * pitch + r)] == -9 && val[(size_t)(m * pitch + r)] == -9.0f;
    }
    check(ok, "row_topk_merge run == host model, at the output's pitch");
    check(std::string(emu_last_kernel).find("merge_run") != std::string::npos, "the run kernel ran");
}

/* ---- 4. sample_topk sel 1 against sel 0 */
void topk_call(const std::vector<float>& lg, int64_t M, int64_t nv, int64_t ld,
               std::vector<RadSampleParams>& sp, int64_t nc, int64_t voff, int sel,
               std::vector<int32_t>* ci, std::vector<float>* cv, std::vector<uint32_t>* pr) {
    ci->assign((size_t)(M * nc), -9);
    cv->assign((size_t)(M * nc), -9.0f);
    pr->assign((size_t)(M * nc * 2), 0x99999999u);
    RadTensor tl = ten((void*)lg.data(), RAD_F32, { M, nv });
    tl.stride[0] = ld;
    std::vector<RadTensor> t = { tl,
                                 ten(sp.data(), RAD_U32, { M, (int64_t)(sizeof(RadSampleParams) / 4) }),
                                 ten(ci->data(), RAD_I32, { M, nc }), ten(cv->data(), RAD_F32, { M, nc }),
                                 ten(pr->data(), RAD_U32, { M, 2 * nc }) };
    std::vector<RadParam> p = { pint("M", M), pint("n_vocab", nv), pint("vocab_off", voff),
                                pint("sel", sel) };
    check(call(r4d_rad_sample_topk, t, p) == RAD_OK, "sample_topk launch");
}

void topk_case(int64_t nv, int64_t nc, int64_t ld, int special) {
    const int32_t ks[] = { 20, 1, 2, 64, 256, 300, 0, (int32_t)nc, 7, 20, 20, 20 };
    const int64_t M = (int64_t)(sizeof ks / sizeof ks[0]);
    std::vector<float> lg((size_t)(M * ld), 12345.0f);
    std::normal_distribution<float> d(0.0f, 3.0f);
    for (int64_t m = 0; m < M; ++m)
        for (int64_t c = 0; c < nv; ++c) {
            float v = std::round(d(rng) * 16.0f) / 16.0f;        /* many ties */
            if (m == 9 && c % 5 == 0) v = -INFINITY;               /* a masked row */
            if (m == 10 && c % 1000 == 17) v = NAN;                /* NaN: the keys' order */
            if (m == 11) v = 1.5f;                                 /* a plateau */
            lg[(size_t)(m * ld + c)] = v;
        }
    if (special == 1) {
        /* Row 0 (k 20): its top in 19 threads' slices (four logits a load, a thread every 1024th
         * load), a plateau each, so the fast path's step 2 overflows and the radix select runs. */
        for (int64_t c = 0; c < nv; ++c) {
            const int64_t t = (c / 4) % 1024;
            lg[(size_t)c] = t < 19 ? 50.0f - (float)t : -1.0f - (float)(c % 89) * 0.01f;
        }
    }
    std::vector<RadSampleParams> sp((size_t)M);
    for (int64_t m = 0; m < M; ++m) {
        sp[(size_t)m] = RadSampleParams{};
        sp[(size_t)m].top_k = ks[m];
        sp[(size_t)m].temp = 1.0f;
        if (m == 8) sp[(size_t)m].flags = RAD_SP_GREEDY;
    }
    char tag[96];
    std::snprintf(tag, sizeof tag, "n_vocab %lld n_cand %lld pitch %lld%s", (long long)nv,
                  (long long)nc, (long long)ld, special ? " overflow" : "");
    std::vector<int32_t> ci0, ci1; std::vector<float> cv0, cv1; std::vector<uint32_t> p0, p1;
    topk_call(lg, M, nv, ld, sp, nc, 124160, 0, &ci0, &cv0, &p0);
    check(std::string(emu_last_kernel) == "topk_kernel",
          std::string("sel 0 runs topk_kernel: ") + tag);
    topk_call(lg, M, nv, ld, sp, nc, 124160, 1, &ci1, &cv1, &p1);
    check(std::string(emu_last_kernel) == "topk_fast_kernel",
          std::string("sel 1 runs topk_fast_kernel: ") + tag);
    for (int64_t m = 0; m < M; ++m) {
        bool same = true;
        for (int64_t c = 0; c < nc; ++c) {
            same &= ci0[(size_t)(m * nc + c)] == ci1[(size_t)(m * nc + c)];
            same &= fbits(cv0[(size_t)(m * nc + c)]) == fbits(cv1[(size_t)(m * nc + c)]);
            same &= p0[(size_t)(m * nc * 2 + 2 * c)] == p1[(size_t)(m * nc * 2 + 2 * c)];
            same &= p0[(size_t)(m * nc * 2 + 2 * c + 1)] == p1[(size_t)(m * nc * 2 + 2 * c + 1)];
        }
        check(same, std::string("sel 1 == sel 0 byte for byte: ") + tag + " row " + std::to_string(m) +
                    " k " + std::to_string(ks[m]));
    }
}

}  /* namespace */

int main() {
    /* 1. draft_select against the chains it replaces. */
    select_case(true, 3, 4096, 256, 32, 0, 0);
    select_case(true, 2, 4096, 384, 8, 124160, 0);
    select_case(false, 3, 2048, 256, 32, 124160, 0);
    select_case(true, 2, 8192, 2560, 32, 124160, 0);        /* Flash-Next's row length */
    select_case(true, 2, 4096, 256, 64, 0, 0);              /* the widest run */
    select_case(false, 1, 4096, 128, 64, 124160, 0);
    select_case(true, 2, 4096, 256, 32, 0, 1);              /* a plateau */
    select_case(true, 1, 16, 128, 32, 0, 0);                /* a row narrower than R */
    select_case(true, 1, 65536, 128, 32, 0, 2);             /* the exact bisection */

    /* 2. the head's step on two ranks. */
    step_case(true, 6, 4096, 256);
    step_case(false, 4, 2048, 256);
    step_case(true, 3, 8192, 2560);

    /* 3. row_topk_merge `run`. */
    merge_case();

    /* 4. sample_topk sel 1 against sel 0. */
    topk_case(4096, 1024, 4096, 0);
    topk_case(8192, 64, 8192, 0);
    topk_case(6000, 1024, 6001, 0);                         /* pitched: the scalar loops */
    topk_case(65536, 1024, 65536, 1);                       /* the fast path overflows */

    std::printf("draft_select / row_topk_merge run / sample_topk sel: %d checks, %d failure(s)\n",
                checks, fails);
    return fails != 0;
}
