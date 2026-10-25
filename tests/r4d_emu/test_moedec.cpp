/* tests/r4d_emu: MAINLOBE RADIANCE_MOE_FUSED's two launches (r4d_moe_dec.hip, moe_dec_up and
 * moe_dec_down) on the host SIMT emulator, byte for byte against the launches they replace, every
 * one emulated from its own source:
 *
 *   routed    moe_gemm_w4a8 gate_up (a_order token, parts 2) -> gated_had_quant_fp8 ->
 *             moe_gemm_w4a8 down (a_order sorted);
 *   shared    gemm_i8a8_nt_m16 gate_up (split over K as the narrow tile splits it, with its
 *             finisher) -> gated_quant_fp8 into int8 -> gemm_i8a8_nt_m16 down;
 *   combine   moe_gather with the shared arm folded under its sigmoid gate, the arithmetic of
 *             ar_gather_hc_write's word (r4d_ar_hc.h), which the fused combine calls.
 *
 * The routing is router_topk_scatter's over bf16 logits: random, tied (five distinct values, so a
 * token's top-k is decided among ties), or skewed to a few experts (runs longer than a 16-row tile,
 * crossing windows). Protected experts (`protect`) are sorted last; their down rows, which their
 * own GEMMs write between the two launches in the block, are stood in for by random rows that the
 * fused down must sum and leave alone. Both TP2 slices of Qwen3.8-Flash-Next (even class 384 wide
 * and odd 256 with a 384-wide shared slice, and the reverse with 256), at hidden widths that leave
 * the shared gate_up unsplit or split it two, three (a short last slice) and four ways.
 *
 * Compared: gate_up and the routed codes and scales over each row's class width (a narrower class
 * leaves the rest alone, where the separate GEMM writes zeros nothing reads), the shared codes and
 * scales, the routed down rows, the shared down, the block's output. Every output has guard rows
 * and pitch padding that must come back untouched, and the protected rows must come back as
 * written. One instance of each op serves every case in turn, so the arrival counters are shown to
 * reset. Then the refusals: more than 32 tokens, no instance, too little scratch, a shared down the
 * narrow tile would split, a dtype the kernels do not read.
 *
 * `r4d_emu_moedec sweep` runs every row count from 1 to 32 at Flash-Next's 512 experts and top-10
 * (label `slow`).
 *
 * MAINLOBE RADIANCE_MTP_TOPK (the MTP head routed at a top-k below the trunk's ten): every case's
 * routing is also held to a model of the router (softmax, the top-k, renormalised over it), the
 * cases include the head's top-4, 6 and 8 at 512 experts and its rows at 1, 4 and 8 users, and
 * router_gemm_topk_scatter, the decode router, is held to router_topk_scatter over the logits it
 * writes and to the model at top-4 to 10. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "ref_host.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int r4d_gemm_fp8a8_nt_m16_split(int M, int K, int N, int* ck);

namespace {

std::mt19937 rng(20261025);
int fails = 0, checks = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++fails;
        if (fails <= 60) std::printf("FAIL %s\n", what.c_str());
    }
}

RadTensor ten(void* p, uint32_t dt, std::vector<int64_t> shape, std::vector<int64_t> stride) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    for (size_t i = 0; i < shape.size(); ++i) {
        t.shape[i] = shape[i];
        t.stride[i] = stride[i];
    }
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

struct Call {
    std::vector<RadTensor> t;
    std::vector<RadParam> p;
    std::vector<uint8_t> scratch;
    void* instance = nullptr;
    RadArgs args() {
        RadArgs a{};
        a.t = t.data();
        a.n_t = (int)t.size();
        a.p = p.data();
        a.n_p = (int)p.size();
        a.scratch = scratch.empty() ? nullptr : scratch.data();
        a.scratch_bytes = (int64_t)scratch.size();
        a.instance = instance;
        return a;
    }
    int run(int (*fn)(const RadArgs*, RadStream)) {
        RadArgs a = args();
        return fn(&a, nullptr);
    }
    /* Scratch as the engine sizes it: the row's hook at this geometry. */
    void size_scratch(int64_t (*hook)(const RadArgs*)) {
        RadArgs a = args();
        const int64_t s = hook(&a);
        scratch.assign((size_t)(s > 0 ? s : 0), 0);
    }
};

/* Sentinels no kernel here writes. */
constexpr uint16_t kSent16 = 0x7e57;
constexpr uint8_t  kSent8  = 0xa5;
constexpr float    kSentF  = -1234.5f;

/* A plane of `rows` rows at pitch `ld` (elements), `width` of them live, plus `guard` rows. */
template <typename T>
struct Plane {
    std::vector<T> v;
    int rows = 0, width = 0, ld = 0, guard = 0;
    void init(int r, int w, int l, int g, T sent) {
        rows = r; width = w; ld = l; guard = g;
        v.assign((size_t)(r + g) * l, sent);
    }
    T* data() { return v.data(); }
    T& at(int r, int c) { return v[(size_t)r * ld + c]; }
    const T& at(int r, int c) const { return v[(size_t)r * ld + c]; }
};

/* Every element still `sent` but those of the live `rows` x `width` that `written` names: the
 * padding columns, the guard rows, and the live ones a kernel must leave alone. */
template <typename T, typename Written>
bool untouched(const Plane<T>& p, T sent, Written written) {
    for (int r = 0; r < p.rows + p.guard; ++r)
        for (int c = 0; c < p.ld; ++c) {
            if (r < p.rows && c < p.width && written(r, c)) continue;
            if (p.at(r, c) != sent) return false;
        }
    return true;
}
template <typename T>
bool untouched(const Plane<T>& p, T sent) {
    return untouched(p, sent, [](int, int) { return true; });
}

/* One w4nl64a8h class as pointer tables over a few distinct planes, so 512 experts cost little:
 * codes [n, k] (k/2 bytes a row), E4M3 scales [n, k/64]. Entry e reads plane e % 5 and scale plane
 * (3e + q) % 5, so neighbouring experts differ. */
struct W4Class {
    std::vector<std::vector<uint8_t>> wpl, spl;
    std::vector<const void*> wtab, stab;
    int n = 0, k = 0, cnt = 0;
    void make(int q, int cnt_, int n_, int k_) {
        constexpr int kPlanes = 5;
        n = n_; k = k_; cnt = cnt_;
        std::uniform_int_distribution<int> byte(0, 255), sbyte(0x30, 0x40);
        wpl.assign(kPlanes, {});
        spl.assign(kPlanes, {});
        for (int i = 0; i < kPlanes; ++i) {
            wpl[(size_t)i].resize((size_t)n * k / 2);
            for (auto& v : wpl[(size_t)i]) v = (uint8_t)byte(rng);
            spl[(size_t)i].resize((size_t)n * (k / 64));
            for (auto& v : spl[(size_t)i]) v = (uint8_t)sbyte(rng);
        }
        wtab.clear();
        stab.clear();
        for (int e = 0; e < cnt; ++e) {
            wtab.push_back(wpl[(size_t)(e % kPlanes)].data());
            stab.push_back(spl[(size_t)((3 * e + q) % kPlanes)].data());
        }
    }
    RadTensor w() { return ten((void*)wtab.data(), R4D_DT_MOEW4, { cnt, n, k }, { 0, k, 1 }); }
    RadTensor s() { return ten((void*)stab.data(), RAD_F8E4M3, { cnt, n, k / 64 }, { 0, k / 64, 1 }); }
};

/* An int8 linear as gemm_i8a8_nt_m16 reads it: codes [N, K] (any bytes: both kernels read the same
 * stored fragment order) and a bf16 scale per row per 128 of K, tile-major in memory. */
struct I8Lin {
    std::vector<uint8_t> w;
    std::vector<uint16_t> s;
    int N = 0, K = 0;
    void make(int N_, int K_) {
        N = N_; K = K_;
        std::uniform_int_distribution<int> byte(0, 255);
        std::uniform_real_distribution<float> sc(0.0005f, 0.02f);
        w.resize((size_t)N * K);
        for (auto& v : w) v = (uint8_t)byte(rng);
        s.resize((size_t)N * (K / 128));
        for (auto& v : s) v = f2b(sc(rng));
    }
    RadTensor tw() { return ten(w.data(), RAD_I8, { N, K }, { K, 1 }); }
    RadTensor ts() { return ten(s.data(), RAD_BF16, { N, K / 128 }, { K / 128, 1 }); }
};

struct Case {
    int M, n, ne, k;
    int ff0, ff1, nsh;       /* the parity classes' widths and the shared slice, this rank's */
    int mode;                /* router logits: 0 random, 1 tied, 2 skewed */
    const char* protect;     /* protected experts, or null */
};

/* One op instance of each kind, sized for the widest case (top-k 10, 384-wide classes); every case
 * runs on them, as every step runs on a layer's. */
struct Insts {
    void* up = nullptr;
    void* down = nullptr;
    void open(int top_k, int ffmax, int nmax) {
        std::vector<RadParam> pu = { pint("M", 32), pint("N", 2 * ffmax), pint("N_odd", 2 * ffmax),
                                     pint("top_k", top_k), pint("N_sh", 2 * ffmax),
                                     pstr("dtype", "w4nl64a8h") };
        std::vector<RadParam> pd = { pint("M", 32), pint("N", nmax), pint("top_k", top_k),
                                     pint("K_sh", ffmax), pstr("dtype", "w4nl64a8h") };
        check(r4d_rad_moe_dec_init(pu.data(), (int)pu.size(), 0, 1, &up) == RAD_OK && up,
              "moe_dec_up's instance");
        check(r4d_rad_moe_dec_init(pd.data(), (int)pd.size(), 0, 1, &down) == RAD_OK && down,
              "moe_dec_down's instance");
    }
    void close() {
        r4d_rad_moe_dec_fini(up);
        r4d_rad_moe_dec_fini(down);
        up = down = nullptr;
    }
};

std::string tag_of(const Case& c) {
    char b[160];
    std::snprintf(b, sizeof b, "M=%d n=%d experts=%d top_k=%d classes %d/%d shared %d %s%s%s", c.M,
                  c.n, c.ne, c.k, c.ff0, c.ff1, c.nsh,
                  c.mode == 0 ? "random" : c.mode == 1 ? "tied" : "skewed",
                  c.protect ? " protect " : "", c.protect ? c.protect : "");
    return b;
}

/* MAINLOBE RADIANCE_MTP_TOPK: the routing against a model of the router (softmax over every
 * expert, the k largest logits with ties to the lower id, the kept weights renormalised to sum to
 * one), at any top-k: the ids exactly, each weight within a bf16 step (2^-7) of
 * exp(l_i - max) / the kept sum, and the kept weights summing to one within k half-steps. */
void check_routing(const std::string& tag, const uint16_t* lg, int M, int ne, int k,
                   const int32_t* ids, const uint16_t* ew) {
    size_t bad_id = 0, bad_w = 0, bad_sum = 0;
    for (int m = 0; m < M; ++m) {
        std::vector<std::pair<float, int>> ord;   /* (-logit, id): ascending is the router's order */
        for (int e = 0; e < ne; ++e) ord.push_back({ -b2f(lg[(size_t)m * ne + e]), e });
        std::sort(ord.begin(), ord.end());
        double z = 0.0, sum = 0.0;
        for (int r = 0; r < k; ++r) z += std::exp((double)ord[0].first - ord[(size_t)r].first);
        for (int r = 0; r < k; ++r) {
            const double want = std::exp((double)ord[0].first - ord[(size_t)r].first) / z;
            const double got = b2f(ew[(size_t)m * k + r]);
            bad_id += ids[(size_t)m * k + r] != ord[(size_t)r].second;
            bad_w += std::fabs(got - want) > want / 128.0;
            sum += got;
        }
        bad_sum += std::fabs(sum - 1.0) > k / 256.0;
    }
    check(bad_id == 0 && bad_w == 0 && bad_sum == 0,
          tag + ": the routing == softmax, the top-" + std::to_string(k) + ", renormalised (" +
              std::to_string(bad_id) + " ids, " + std::to_string(bad_w) + " weights and " +
              std::to_string(bad_sum) + " row sums differ)");
}

void run_case(const Case& c, Insts& inst) {
    const std::string tag = tag_of(c);
    const int M = c.M, n = c.n, ne = c.ne, k = c.k, T = M * k;
    const int ff = std::max(c.ff0, c.ff1), nsh = c.nsh;
    const int ffc[2] = { c.ff0, c.ff1 };

    /* ---- the routing: router_topk_scatter over bf16 logits */
    std::vector<uint16_t> lg((size_t)M * ne);
    {
        std::uniform_real_distribution<float> u(-4.0f, 4.0f);
        const float tied[5] = { 0.5f, 0.25f, 0.125f, 0.0f, -0.5f };
        std::uniform_int_distribution<int> pick(0, 4);
        std::uniform_real_distribution<float> small(0.0f, 0.01f);
        for (int m = 0; m < M; ++m)
            for (int e = 0; e < ne; ++e) {
                float v = u(rng);
                if (c.mode == 1) v = tied[pick(rng)];
                if (c.mode == 2) v = (e % 37 < 3 ? 6.0f + small(rng) : u(rng) - 2.0f);
                lg[(size_t)m * ne + e] = f2b(v);
            }
    }
    std::vector<int32_t> ids((size_t)T), sorted((size_t)T), off((size_t)ne + 1), cnt((size_t)ne);
    std::vector<uint16_t> ew((size_t)T);
    {
        Call r;
        r.t = { ten(lg.data(), RAD_BF16, { M, ne }, { ne, 1 }),
                ten(ids.data(), RAD_I32, { M, k }, { k, 1 }),
                ten(ew.data(), RAD_BF16, { M, k }, { k, 1 }),
                ten(sorted.data(), RAD_I32, { T }, { 1 }),
                ten(off.data(), RAD_I32, { ne + 1 }, { 1 }),
                ten(cnt.data(), RAD_I32, { ne }, { 1 }) };
        r.p = { pint("n_expert", ne), pint("n_local", ne), pint("top_k", k), pint("norm", 1),
                pint("expert_base", 0) };
        if (c.protect) r.p.push_back(pstr("protect", c.protect));
        const int rc = r.run(r4d_rad_router_topk_scatter);
        check(rc == RAD_OK, tag + ": the router");
        if (rc != RAD_OK) return;
    }
    check_routing(tag, lg.data(), M, ne, k, ids.data(), ew.data());
    int nprot = 0;
    if (c.protect)
        for (const char* q = c.protect; *q; ++q) nprot += *q == ',';
    if (c.protect) ++nprot;
    const int nreg = ne - nprot, live = off[(size_t)nreg];
    check(nreg % 2 == 0 && off[(size_t)ne] == T, tag + ": the sort covers every slot");
    /* The class of each live sorted row. */
    std::vector<int> cls((size_t)T, -1);
    int maxrun = 0, crossing = 0;
    for (int e = 0; e < nreg; ++e) {
        const int a = off[(size_t)e], b = off[(size_t)e + 1];
        maxrun = std::max(maxrun, b - a);
        crossing += b > a && a / 16 != (b - 1) / 16;   /* a run in two 16-row windows */
        for (int r = a; r < b; ++r) cls[(size_t)r] = e & 1;
    }

    /* ---- weights and inputs */
    W4Class gu[2], dn[2];
    for (int q = 0; q < 2; ++q) {
        gu[q].make(q, (nreg + 1 - q) / 2, 2 * ffc[q], n);
        dn[q].make(q, (nreg + 1 - q) / 2, n, ffc[q]);
    }
    I8Lin sgu_w, sdn_w;
    sgu_w.make(2 * nsh, n);
    sdn_w.make(n, nsh);
    std::uniform_int_distribution<int> act(8, 118), byte(0, 255);
    std::uniform_real_distribution<float> asc(0.002f, 0.08f), gate(-4.0f, 4.0f);
    std::vector<uint8_t> aq((size_t)M * n), sa((size_t)M * n);
    for (size_t i = 0; i < aq.size(); ++i) aq[i] = (uint8_t)(act(rng) | ((i * 7) & 0x80u));
    for (auto& v : sa) v = (uint8_t)byte(rng);
    std::vector<float> as((size_t)M * (n / 128)), sas((size_t)M * (n / 128));
    for (auto& v : as) v = asc(rng) * 0.1f;
    for (auto& v : sas) v = asc(rng);
    std::vector<uint16_t> sg((size_t)M);
    for (auto& v : sg) v = f2b(gate(rng));
    /* The protected experts' down rows, which their own GEMM writes. */
    std::vector<uint16_t> prot((size_t)(T - live) * n);
    for (auto& v : prot) v = f2b(gate(rng) * 0.01f);

    const int G = 3;   /* guard rows */
    /* ---- the separate launches */
    Plane<uint16_t> egu_u, edn_u, y_u;
    Plane<uint8_t> effq_u, sq_u;
    Plane<float> effs_u, ss_u;
    egu_u.init(T, 2 * ff, 2 * ff + 16, G, kSent16);
    effq_u.init(T, ff, ff + 32, G, kSent8);
    effs_u.init(T, ff / 128, ff / 128 + 2, G, kSentF);
    edn_u.init(T, n, n + 8, G, kSent16);
    sq_u.init(M, nsh, nsh + 32, G, kSent8);
    ss_u.init(M, nsh / 128, nsh / 128 + 2, G, kSentF);
    y_u.init(M, n, n + 8, G, kSent16);
    std::vector<uint16_t> sgu_u((size_t)M * 2 * nsh, kSent16), sout_u((size_t)M * n, kSent16);
    {
        Call g;
        g.t = { ten(aq.data(), RAD_F8E4M3, { M, n }, { n, 1 }),
                ten(as.data(), RAD_F32, { M, n / 128 }, { n / 128, 1 }), gu[0].w(), gu[0].s(),
                ten(sorted.data(), RAD_I32, { T }, { 1 }),
                ten(off.data(), RAD_I32, { nreg + 1 }, { 1 }), gu[1].w(), gu[1].s(),
                ten(egu_u.data(), RAD_BF16, { T, 2 * ff }, { egu_u.ld, 1 }) };
        g.p = { pint("M", M), pint("N", 2 * c.ff0), pint("K", n), pint("N_odd", 2 * c.ff1),
                pint("K_odd", n), pint("parts", 2), pint("n_expert", nreg), pint("top_k", k),
                pint("group", 128), pstr("a_order", "token"), pstr("dtype", "w4nl64a8h") };
        g.size_scratch(r4d_rad_moe_gemm_w4a8_scratch);
        check(g.run(r4d_rad_moe_gemm_w4a8) == RAD_OK, tag + ": separate: routed gate_up");

        Call q;
        q.t = { ten(egu_u.data(), RAD_BF16, { T, 2 * ff }, { egu_u.ld, 1 }),
                ten(effq_u.data(), RAD_F8E4M3, { T, ff }, { effq_u.ld, 1 }),
                ten(effs_u.data(), RAD_F32, { T, ff / 128 }, { effs_u.ld, 1 }) };
        q.p = { pint("M", T), pint("n", ff), pint("group", 128), pstr("dtype", "bf16"),
                pstr("act", "silu") };
        check(q.run(r4d_rad_gated_had_quant_fp8) == RAD_OK, tag + ": separate: routed quantiser");

        Call d;
        d.t = { ten(effq_u.data(), RAD_F8E4M3, { T, ff }, { effq_u.ld, 1 }),
                ten(effs_u.data(), RAD_F32, { T, ff / 128 }, { effs_u.ld, 1 }), dn[0].w(), dn[0].s(),
                ten(sorted.data(), RAD_I32, { T }, { 1 }),
                ten(off.data(), RAD_I32, { nreg + 1 }, { 1 }), dn[1].w(), dn[1].s(),
                ten(edn_u.data(), RAD_BF16, { T, n }, { edn_u.ld, 1 }) };
        d.p = { pint("M", M), pint("N", n), pint("K", c.ff0), pint("N_odd", n), pint("K_odd", c.ff1),
                pint("parts", 1), pint("n_expert", nreg), pint("top_k", k), pint("group", 128),
                pstr("a_order", "sorted"), pstr("dtype", "w4nl64a8h") };
        d.size_scratch(r4d_rad_moe_gemm_w4a8_scratch);
        check(d.run(r4d_rad_moe_gemm_w4a8) == RAD_OK, tag + ": separate: routed down");
        for (int r = live; r < T; ++r)
            std::memcpy(&edn_u.at(r, 0), &prot[(size_t)(r - live) * n], (size_t)n * 2);

        Call su;
        su.t = { ten(sa.data(), RAD_I8, { M, n }, { n, 1 }),
                 ten(sas.data(), RAD_F32, { M, n / 128 }, { n / 128, 1 }), sgu_w.tw(), sgu_w.ts(),
                 ten(sgu_u.data(), RAD_BF16, { M, 2 * nsh }, { 2 * nsh, 1 }) };
        su.p = { pint("M", M), pint("N", 2 * nsh), pint("K", n), pint("group", 128),
                 pstr("dtype", "i8a8") };
        su.size_scratch(r4d_rad_gemm_i8a8_m16_scratch);
        check(su.run(r4d_rad_gemm_i8a8_m16) == RAD_OK, tag + ": separate: shared gate_up");

        Call sq;
        sq.t = { ten(sgu_u.data(), RAD_BF16, { M, 2 * nsh }, { 2 * nsh, 1 }),
                 ten(sq_u.data(), RAD_I8, { M, nsh }, { sq_u.ld, 1 }),
                 ten(ss_u.data(), RAD_F32, { M, nsh / 128 }, { ss_u.ld, 1 }) };
        sq.p = { pint("M", M), pint("n", nsh), pint("group", 128), pstr("dtype", "bf16"),
                 pstr("act", "silu") };
        check(sq.run(r4d_rad_gated_quant_fp8) == RAD_OK, tag + ": separate: shared quantiser");

        Call sd;
        sd.t = { ten(sq_u.data(), RAD_I8, { M, nsh }, { sq_u.ld, 1 }),
                 ten(ss_u.data(), RAD_F32, { M, nsh / 128 }, { ss_u.ld, 1 }), sdn_w.tw(), sdn_w.ts(),
                 ten(sout_u.data(), RAD_BF16, { M, n }, { n, 1 }) };
        sd.p = { pint("M", M), pint("N", n), pint("K", nsh), pint("group", 128),
                 pstr("dtype", "i8a8") };
        sd.size_scratch(r4d_rad_gemm_i8a8_m16_scratch);
        check(sd.run(r4d_rad_gemm_i8a8_m16) == RAD_OK, tag + ": separate: shared down");

        Call ga;
        ga.t = { ten(edn_u.data(), RAD_BF16, { T, n }, { edn_u.ld, 1 }),
                 ten(ew.data(), RAD_BF16, { M, k }, { k, 1 }),
                 ten(sorted.data(), RAD_I32, { T }, { 1 }),
                 ten(sout_u.data(), RAD_BF16, { M, n }, { n, 1 }),
                 ten(sg.data(), RAD_BF16, { M, 1 }, { 1, 1 }),
                 ten(y_u.data(), RAD_BF16, { M, n }, { y_u.ld, 1 }) };
        ga.p = { pint("M", M), pint("n", n), pint("top_k", k), pstr("dtype", "bf16"),
                 pstr("act", "sigmoid") };
        ga.size_scratch(r4d_rad_moe_gather_scratch);
        check(ga.run(r4d_rad_moe_gather) == RAD_OK, tag + ": separate: the gather");
    }

    /* ---- the two launches */
    Plane<uint16_t> egu_f, edn_f, y_f, sout_f;
    Plane<uint8_t> effq_f, sq_f;
    Plane<float> effs_f, ss_f;
    egu_f.init(T, 2 * ff, 2 * ff + 16, G, kSent16);
    effq_f.init(T, ff, ff + 32, G, kSent8);
    effs_f.init(T, ff / 128, ff / 128 + 2, G, kSentF);
    edn_f.init(T, n, n + 8, G, kSent16);
    sq_f.init(M, nsh, nsh + 32, G, kSent8);
    ss_f.init(M, nsh / 128, nsh / 128 + 2, G, kSentF);
    y_f.init(M, n, n + 8, G, kSent16);
    sout_f.init(M, n, n + 8, G, kSent16);
    int ck = 0;
    const int nz = r4d_gemm_fp8a8_nt_m16_split(M, n, 2 * nsh, &ck);
    {
        Call up;
        up.t = { ten(aq.data(), RAD_F8E4M3, { M, n }, { n, 1 }),
                 ten(as.data(), RAD_F32, { M, n / 128 }, { n / 128, 1 }), gu[0].w(), gu[0].s(),
                 ten(sorted.data(), RAD_I32, { T }, { 1 }),
                 ten(off.data(), RAD_I32, { nreg + 1 }, { 1 }), gu[1].w(), gu[1].s(),
                 ten(egu_f.data(), RAD_BF16, { T, 2 * ff }, { egu_f.ld, 1 }),
                 ten(effq_f.data(), RAD_F8E4M3, { T, ff }, { effq_f.ld, 1 }),
                 ten(effs_f.data(), RAD_F32, { T, ff / 128 }, { effs_f.ld, 1 }),
                 ten(sa.data(), RAD_I8, { M, n }, { n, 1 }),
                 ten(sas.data(), RAD_F32, { M, n / 128 }, { n / 128, 1 }), sgu_w.tw(), sgu_w.ts(),
                 ten(sq_f.data(), RAD_I8, { M, nsh }, { sq_f.ld, 1 }),
                 ten(ss_f.data(), RAD_F32, { M, nsh / 128 }, { ss_f.ld, 1 }) };
        up.p = { pint("M", M), pint("N", 2 * c.ff0), pint("K", n), pint("n_expert", nreg),
                 pint("top_k", k), pint("group", 128), pstr("dtype", "w4nl64a8h"),
                 pint("N_odd", 2 * c.ff1), pint("K_odd", n), pint("parts", 2),
                 pint("N_sh", 2 * nsh), pstr("sh_dtype", "i8a8") };
        up.instance = inst.up;
        up.size_scratch(r4d_rad_moe_dec_up_scratch);
        check(up.run(r4d_rad_moe_dec_up) == RAD_OK, tag + ": moe_dec_up");

        for (int r = live; r < T; ++r)
            std::memcpy(&edn_f.at(r, 0), &prot[(size_t)(r - live) * n], (size_t)n * 2);

        Call dw;
        dw.t = { ten(effq_f.data(), RAD_F8E4M3, { T, ff }, { effq_f.ld, 1 }),
                 ten(effs_f.data(), RAD_F32, { T, ff / 128 }, { effs_f.ld, 1 }), dn[0].w(), dn[0].s(),
                 ten(sorted.data(), RAD_I32, { T }, { 1 }),
                 ten(off.data(), RAD_I32, { nreg + 1 }, { 1 }), dn[1].w(), dn[1].s(),
                 ten(ew.data(), RAD_BF16, { M, k }, { k, 1 }),
                 ten(edn_f.data(), RAD_BF16, { T, n }, { edn_f.ld, 1 }),
                 ten(y_f.data(), RAD_BF16, { M, n }, { y_f.ld, 1 }),
                 ten(sq_f.data(), RAD_I8, { M, nsh }, { sq_f.ld, 1 }),
                 ten(ss_f.data(), RAD_F32, { M, nsh / 128 }, { ss_f.ld, 1 }), sdn_w.tw(), sdn_w.ts(),
                 ten(sg.data(), RAD_BF16, { M, 1 }, { 1, 1 }),
                 ten(sout_f.data(), RAD_BF16, { M, n }, { sout_f.ld, 1 }) };
        dw.p = { pint("M", M), pint("N", n), pint("K", c.ff0), pint("n_expert", nreg),
                 pint("top_k", k), pint("group", 128), pstr("dtype", "w4nl64a8h"),
                 pint("N_odd", n), pint("K_odd", c.ff1), pint("K_sh", nsh),
                 pstr("sh_dtype", "i8a8"), pstr("act", "sigmoid") };
        dw.instance = inst.down;
        check(dw.run(r4d_rad_moe_dec_down) == RAD_OK, tag + ": moe_dec_down");
    }

    /* ---- compare */
    auto in_class = [&](int r, int col, int width, int part) {
        /* column `col` of a part `width` wide lies within row r's class */
        const int q = cls[(size_t)r];
        return q >= 0 && col - part * width < ffc[q] && col >= part * width;
    };
    size_t d_gu = 0, d_q = 0, d_s = 0;
    for (int r = 0; r < live; ++r) {
        const int q = cls[(size_t)r];
        for (int part = 0; part < 2; ++part)
            for (int j = 0; j < ffc[q]; ++j)
                d_gu += egu_f.at(r, part * ff + j) != egu_u.at(r, part * ff + j);
        for (int j = 0; j < ffc[q]; ++j) d_q += effq_f.at(r, j) != effq_u.at(r, j);
        for (int g = 0; g < ffc[q] / 128; ++g) d_s += effs_f.at(r, g) != effs_u.at(r, g);
    }
    check(d_gu == 0, tag + ": gate_up == moe_gemm_w4a8's, " + std::to_string(d_gu) + " differ");
    check(d_q == 0, tag + ": the routed codes == gated_had_quant_fp8's, " + std::to_string(d_q) +
                        " differ");
    check(d_s == 0, tag + ": the routed scales == gated_had_quant_fp8's, " + std::to_string(d_s) +
                        " differ");
    check(untouched(egu_f, kSent16,
                    [&](int r, int col) { return r < live && (in_class(r, col, ff, 0) ||
                                                              in_class(r, col, ff, 1)); }),
          tag + ": gate_up past each row's class, the protected rows, the padding and the guard "
                "rows are left alone");
    check(untouched(effq_f, kSent8, [&](int r, int col) { return r < live && in_class(r, col, ff, 0); }),
          tag + ": the routed codes: only the live rows' class widths written");
    check(untouched(effs_f, kSentF,
                    [&](int r, int g) { return r < live && g < ffc[cls[(size_t)r]] / 128; }),
          tag + ": the routed scales: only the live rows' groups written");

    size_t d_sq = 0, d_ss = 0;
    for (int r = 0; r < M; ++r) {
        for (int j = 0; j < nsh; ++j) d_sq += sq_f.at(r, j) != sq_u.at(r, j);
        for (int g = 0; g < nsh / 128; ++g) d_ss += ss_f.at(r, g) != ss_u.at(r, g);
    }
    check(d_sq == 0 && d_ss == 0,
          tag + ": the shared codes and scales == gemm_i8a8_nt_m16 (" + std::to_string(nz) +
              " K slices) then gated_quant_fp8's, " + std::to_string(d_sq) + " codes and " +
              std::to_string(d_ss) + " scales differ");
    check(untouched(sq_f, kSent8) && untouched(ss_f, kSentF),
          tag + ": the shared codes' padding and guard rows are left alone");

    size_t d_dn = 0, d_pr = 0;
    for (int r = 0; r < live; ++r)
        for (int j = 0; j < n; ++j) d_dn += edn_f.at(r, j) != edn_u.at(r, j);
    for (int r = live; r < T; ++r)
        for (int j = 0; j < n; ++j) d_pr += edn_f.at(r, j) != prot[(size_t)(r - live) * n + j];
    check(d_dn == 0, tag + ": the routed down rows == moe_gemm_w4a8's, " + std::to_string(d_dn) +
                         " differ");
    check(d_pr == 0, tag + ": the protected rows come back as written, " + std::to_string(d_pr) +
                         " differ");
    check(untouched(edn_f, kSent16), tag + ": the down rows' padding and guard rows are left alone");

    size_t d_sh = 0, d_y = 0, nzy = 0;
    for (int r = 0; r < M; ++r)
        for (int j = 0; j < n; ++j) {
            d_sh += sout_f.at(r, j) != sout_u[(size_t)r * n + j];
            d_y += y_f.at(r, j) != y_u.at(r, j);
            nzy += (y_f.at(r, j) & 0x7fffu) != 0;
        }
    check(d_sh == 0, tag + ": the shared down == gemm_i8a8_nt_m16's, " + std::to_string(d_sh) +
                         " differ");
    check(d_y == 0, tag + ": the block's output == moe_gather's, " + std::to_string(d_y) +
                        " differ");
    check(nzy > (size_t)M * n / 2, tag + ": the output is mostly nonzero");
    check(untouched(sout_f, kSent16) && untouched(y_f, kSent16),
          tag + ": the shared down's and the output's padding and guard rows are left alone");
    std::printf("  %-90s live %3d of %3d rows, longest run %2d, %2d runs across windows, shared "
                "K slices %d: %s\n", tag.c_str(), live, T, maxrun, crossing, nz,
                fails ? "(failures so far)" : "ok");
}

/* MAINLOBE RADIANCE_MTP_TOPK: router_gemm_topk_scatter, the router a decode step and the MTP
 * head's draft passes launch, at Flash-Next's K 2560 and 512 experts, with its shared gate: its
 * routing over the logits it writes is router_topk_scatter's over them, byte for byte (ids,
 * weights, the sort, offsets and counts), and the model's (check_routing). One instance serves
 * every call, as one op's does every step. */
void router_gemm_case(int M, int k, int mode, void* inst) {
    const int K = 2560, ne = 512, T = M * k;
    char b[96];
    std::snprintf(b, sizeof b, "router_gemm_topk_scatter M=%d top_k=%d %s", M, k,
                  mode == 0 ? "random" : "skewed");
    const std::string tag = b;
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<uint16_t> x((size_t)M * K), w((size_t)ne * K), wg((size_t)K);
    for (auto& v : x) v = f2b(u(rng));
    for (int e = 0; e < ne; ++e)
        for (int j = 0; j < K; ++j)   /* skewed: a few experts every token prefers */
            w[(size_t)e * K + j] = f2b(u(rng) * 0.05f + (mode == 1 && e % 61 == 5 ? 0.02f : 0.0f));
    for (auto& v : wg) v = f2b(u(rng) * 0.05f);
    std::vector<uint16_t> lg((size_t)M * ne, kSent16), ew((size_t)T, kSent16), gate((size_t)M, kSent16);
    std::vector<int32_t> ids((size_t)T, -7), sorted((size_t)T, -7), off((size_t)ne + 1, -7),
                         cnt((size_t)ne, -7);
    Call g;
    g.t = { ten(x.data(), RAD_BF16, { M, K }, { K, 1 }), ten(w.data(), RAD_BF16, { ne, K }, { K, 1 }),
            ten(wg.data(), RAD_BF16, { 1, K }, { K, 1 }),
            ten(lg.data(), RAD_BF16, { M, ne }, { ne, 1 }),
            ten(ids.data(), RAD_I32, { M, k }, { k, 1 }), ten(ew.data(), RAD_BF16, { M, k }, { k, 1 }),
            ten(sorted.data(), RAD_I32, { T }, { 1 }), ten(off.data(), RAD_I32, { ne + 1 }, { 1 }),
            ten(cnt.data(), RAD_I32, { ne }, { 1 }), ten(gate.data(), RAD_BF16, { M, 1 }, { 1, 1 }) };
    g.p = { pint("M", M), pint("K", K), pint("n_expert", ne), pint("n_local", ne),
            pint("top_k", k), pint("norm", 1), pstr("dtype", "bf16"), pint("expert_base", 0) };
    g.instance = inst;
    const int rc = g.run(r4d_rad_router_gemm_topk_scatter);
    check(rc == RAD_OK, tag + ": launches");
    if (rc != RAD_OK) return;

    std::vector<uint16_t> ew2((size_t)T, kSent16);
    std::vector<int32_t> ids2((size_t)T, -9), sorted2((size_t)T, -9), off2((size_t)ne + 1, -9),
                         cnt2((size_t)ne, -9);
    Call r;
    r.t = { ten(lg.data(), RAD_BF16, { M, ne }, { ne, 1 }),
            ten(ids2.data(), RAD_I32, { M, k }, { k, 1 }), ten(ew2.data(), RAD_BF16, { M, k }, { k, 1 }),
            ten(sorted2.data(), RAD_I32, { T }, { 1 }), ten(off2.data(), RAD_I32, { ne + 1 }, { 1 }),
            ten(cnt2.data(), RAD_I32, { ne }, { 1 }) };
    r.p = { pint("n_expert", ne), pint("n_local", ne), pint("top_k", k), pint("norm", 1),
            pint("expert_base", 0) };
    check(r.run(r4d_rad_router_topk_scatter) == RAD_OK, tag + ": router_topk_scatter launches");
    check(ids == ids2 && ew == ew2 && sorted == sorted2 && off == off2 && cnt == cnt2,
          tag + ": == router_topk_scatter over the logits it wrote");
    check(off[(size_t)ne] == T, tag + ": the sort covers every slot");
    size_t gates = 0;
    for (uint16_t v : gate) gates += v != kSent16;
    check(gates == (size_t)M, tag + ": the shared gate is written for every token");
    check_routing(tag, lg.data(), M, ne, k, ids.data(), ew.data());
    std::printf("  %-90s %s\n", tag.c_str(), fails ? "(failures so far)" : "ok");
}

/* ---- the refusals: each launch is otherwise valid, so the named check is what refuses. */
void refusals(Insts& inst) {
    const int M = 2, n = 256, ne = 8, k = 2, T = M * k, ff = 128, nsh = 128;
    W4Class gu[2], dn[2];
    for (int q = 0; q < 2; ++q) {
        gu[q].make(q, ne / 2, 2 * ff, n);
        dn[q].make(q, ne / 2, n, ff);
    }
    I8Lin sgu_w, sdn_w;
    sgu_w.make(2 * nsh, n);
    sdn_w.make(n, nsh);
    std::vector<uint8_t> aq((size_t)64 * n, 0x38), sa((size_t)64 * n, 1), q8((size_t)1024 * 4096, 0);
    std::vector<float> as((size_t)64 * 8, 0.01f), sc((size_t)1024 * 32, 0.01f);
    std::vector<int32_t> sorted((size_t)64 * k), off((size_t)ne + 1);
    for (int i = 0; i < 64 * k; ++i) sorted[(size_t)i] = i;
    for (int e = 0; e <= ne; ++e) off[(size_t)e] = std::min(e, T);
    std::vector<uint16_t> big((size_t)1024 * 4096, 0), ew((size_t)64 * k, 0x3f80);

    auto up_call = [&](int Mx, const char* dtype) {
        Call c;
        const int Tx = Mx * k;
        c.t = { ten(aq.data(), RAD_F8E4M3, { Mx, n }, { n, 1 }),
                ten(as.data(), RAD_F32, { Mx, n / 128 }, { n / 128, 1 }), gu[0].w(), gu[0].s(),
                ten(sorted.data(), RAD_I32, { Tx }, { 1 }), ten(off.data(), RAD_I32, { ne + 1 }, { 1 }),
                gu[1].w(), gu[1].s(),
                ten(big.data(), RAD_BF16, { Tx, 2 * ff }, { 2 * ff, 1 }),
                ten(q8.data(), RAD_F8E4M3, { Tx, ff }, { ff, 1 }),
                ten(sc.data(), RAD_F32, { Tx, ff / 128 }, { ff / 128, 1 }),
                ten(sa.data(), RAD_I8, { Mx, n }, { n, 1 }),
                ten(as.data(), RAD_F32, { Mx, n / 128 }, { n / 128, 1 }), sgu_w.tw(), sgu_w.ts(),
                ten(q8.data(), RAD_I8, { Mx, nsh }, { nsh, 1 }),
                ten(sc.data(), RAD_F32, { Mx, nsh / 128 }, { nsh / 128, 1 }) };
        c.p = { pint("M", Mx), pint("N", 2 * ff), pint("K", n), pint("n_expert", ne),
                pint("top_k", k), pint("group", 128), pstr("dtype", dtype), pint("parts", 2),
                pint("N_sh", 2 * nsh), pstr("sh_dtype", "i8a8") };
        c.instance = inst.up;
        c.size_scratch(r4d_rad_moe_dec_up_scratch);
        return c;
    };
    {
        Call c = up_call(M, "w4nl64a8h");
        check(c.run(r4d_rad_moe_dec_up) == RAD_OK, "refusals: the valid moe_dec_up launches");
        Call w = up_call(33, "w4nl64a8h");
        check(w.run(r4d_rad_moe_dec_up) == RAD_E_SHAPE, "refusals: moe_dec_up at 33 tokens");
        Call i = up_call(M, "w4nl64a8h");
        i.instance = nullptr;
        check(i.run(r4d_rad_moe_dec_up) == RAD_E_STATE, "refusals: moe_dec_up with no instance");
        Call s = up_call(M, "w4nl64a8h");
        int ck = 0;
        const int nz = r4d_gemm_fp8a8_nt_m16_split(M, n, 2 * nsh, &ck);
        s.scratch.resize((size_t)std::max(nz, 1) * M * 2 * nsh * 4 - 4);
        check(s.run(r4d_rad_moe_dec_up) == RAD_E_NOMEM, "refusals: moe_dec_up with too little scratch");
        Call d = up_call(M, "w4nla8h");
        check(d.run(r4d_rad_moe_dec_up) == RAD_E_DTYPE, "refusals: moe_dec_up at dtype w4nla8h");
    }
    auto down_call = [&](int nn, int ksh, I8Lin& sw) {
        Call c;
        c.t = { ten(q8.data(), RAD_F8E4M3, { T, ff }, { ff, 1 }),
                ten(sc.data(), RAD_F32, { T, ff / 128 }, { ff / 128, 1 }), dn[0].w(), dn[0].s(),
                ten(sorted.data(), RAD_I32, { T }, { 1 }), ten(off.data(), RAD_I32, { ne + 1 }, { 1 }),
                dn[1].w(), dn[1].s(),
                ten(ew.data(), RAD_BF16, { M, k }, { k, 1 }),
                ten(big.data(), RAD_BF16, { T, nn }, { nn, 1 }),
                ten(big.data() + (size_t)T * nn, RAD_BF16, { M, nn }, { nn, 1 }),
                ten(q8.data(), RAD_I8, { M, ksh }, { ksh, 1 }),
                ten(sc.data(), RAD_F32, { M, ksh / 128 }, { ksh / 128, 1 }), sw.tw(), sw.ts(),
                ten(ew.data(), RAD_BF16, { M, 1 }, { 1, 1 }),
                ten(big.data() + (size_t)(T + M) * nn, RAD_BF16, { M, nn }, { nn, 1 }) };
        c.p = { pint("M", M), pint("N", nn), pint("K", ff), pint("n_expert", ne), pint("top_k", k),
                pint("group", 128), pstr("dtype", "w4nl64a8h"), pint("K_sh", ksh),
                pstr("sh_dtype", "i8a8"), pstr("act", "sigmoid") };
        c.instance = inst.down;
        return c;
    };
    {
        Call c = down_call(n, nsh, sdn_w);
        check(c.run(r4d_rad_moe_dec_down) == RAD_OK, "refusals: the valid moe_dec_down launches");
        /* K 1024 at N 512: the narrow tile splits K (16 weight rows a wave, 32 waves, under the
         * 128 its split wants), so the unsplit sum would not be its. */
        for (int q = 0; q < 2; ++q) dn[q].make(q, ne / 2, 512, ff);
        I8Lin wide;
        wide.make(512, 1024);
        int ck = 0;
        check(r4d_gemm_fp8a8_nt_m16_split(M, 1024, 512, &ck) > 1, "refusals: K 1024 at N 512 splits");
        Call s = down_call(512, 1024, wide);
        check(s.run(r4d_rad_moe_dec_down) == RAD_E_SHAPE,
              "refusals: moe_dec_down over a shared down the narrow tile splits");
        I8Lin narrow;
        narrow.make(512, nsh);
        Call i = down_call(512, nsh, narrow);
        i.instance = nullptr;
        check(i.run(r4d_rad_moe_dec_down) == RAD_E_STATE, "refusals: moe_dec_down with no instance");
    }
}

}  // namespace

int main(int argc, char** argv) {
    const bool sweep = argc > 1 && std::strcmp(argv[1], "sweep") == 0;
    Insts inst;
    inst.open(10, 384, 2560);
    if (sweep) {
        /* Every row count of the band at Flash-Next's routing, alternating the two ranks' slices,
         * the three routings, and protected experts every third. */
        for (int M = 1; M <= 32; ++M) {
            const bool r1 = M % 2 == 0;
            const Case c{ M, 256, 512, 10, r1 ? 256 : 384, r1 ? 384 : 256, r1 ? 256 : 384, M % 3,
                          M % 3 == 0 ? "3,90,200,511" : nullptr };
            run_case(c, inst);
        }
    } else {
        const Case cases[] = {
            /* M  n     experts top_k classes   shared mode protect */
            { 1,  256,  512,    10,   384, 256, 384,   0,   nullptr },
            { 2,  512,  512,    10,   256, 384, 256,   1,   nullptr },          /* 2 K slices */
            { 3,  256,  64,     10,   384, 256, 384,   2,   "5,40" },
            { 4,  384,  512,    10,   256, 384, 256,   1,   "3,90,200,511" },
            { 3,  2560, 512,    10,   384, 256, 384,   0,   nullptr },          /* 3, short last */
            { 2,  2560, 512,    10,   256, 384, 256,   1,   "17,300" },         /* 4 K slices */
            { 7,  256,  16,     1,    384, 256, 384,   0,   nullptr },          /* top-1 */
            { 16, 256,  128,    10,   384, 256, 384,   2,   nullptr },          /* long runs */
            { 17, 256,  512,    10,   256, 384, 256,   0,   "1,2" },            /* 2 token tiles */
            { 32, 256,  32,     4,    384, 256, 384,   2,   nullptr },          /* 32-row runs */
            { 31, 256,  512,    10,   256, 384, 256,   1,   nullptr },
            { 32, 256,  512,    10,   384, 256, 384,   2,   "0,7,8,100,101,200,300,511" },
            /* MAINLOBE RADIANCE_MTP_TOPK: the MTP head's lowered top-k, at its rows for 1, 4 and
             * 8 users, Flash-Next's 512 experts, both TP2 slices. */
            { 1,  2560, 512,    6,    384, 256, 384,   0,   nullptr },
            { 4,  256,  512,    6,    256, 384, 256,   1,   "3,90,200,511" },
            { 8,  2560, 512,    6,    384, 256, 384,   2,   nullptr },
            { 1,  256,  512,    8,    256, 384, 256,   2,   "17,300" },
            { 4,  2560, 512,    8,    384, 256, 384,   0,   nullptr },
            { 8,  256,  512,    8,    256, 384, 256,   1,   nullptr },
            { 1,  256,  512,    4,    384, 256, 384,   1,   nullptr },
            { 4,  256,  512,    4,    256, 384, 256,   2,   "5,40" },
            { 8,  2560, 512,    4,    384, 256, 384,   0,   nullptr },
        };
        for (const Case& c : cases) run_case(c, inst);
        refusals(inst);
        /* MAINLOBE RADIANCE_MTP_TOPK: the decode router at the head's rows and top-k. */
        void* rg = nullptr;
        check(r4d_rad_router_gemm_topk_scatter_init(nullptr, 0, 0, 1, &rg) == RAD_OK && rg,
              "router_gemm_topk_scatter's instance");
        for (int k : { 10, 8, 6, 4 })
            for (int M : { 1, 4, 8 }) router_gemm_case(M, k, M == 4 ? 1 : 0, rg);
        r4d_rad_router_gemm_topk_scatter_fini(rg);
    }
    inst.close();
    std::printf("%s: %d of %d checks failed\n", fails ? "FAIL" : "PASS", fails, checks);
    return fails ? 1 : 0;
}
