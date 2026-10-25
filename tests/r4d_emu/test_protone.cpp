// MAINLOBE moe2 round 2 (mainlobe/MOE2.md): moe_prot_one, RADIANCE_MOE_PROT=1's one launch for a
// layer's protected experts, against the three ops it stands in for -- moe_gemm (bf16 gate_up,
// a_order "token"), silu_mul, moe_gemm (bf16 down, a_order "sorted") over the trailing offsets --
// byte for byte, in the SIMT emulator.
//
// Each case lays out a sort whose last rows are the protected experts' runs (some empty, some past
// one 16-row tile, a slot with no token among them), then dropped slots past the live count. The
// reference runs moe_gemm_bf16 under each of its forms (the rule's block map, which the engine
// takes at decode; the decode grid; the uniform prefill grid), which must agree with each other,
// then silu_mul over every row. moe_prot_one runs at the rule's grid and at 1, 3 and 7 workgroups,
// one block at a time and 16 at once with jittered starts (claims racing, a down item drawn while
// its tile's gate_up still runs), on one instance across every case.
//
// Compared: gate_up and the down rows over every row (the protected ones, the dropped slots it
// zeroes, the rest untouched), the silu_mul plane over the protected rows (silu_mul also writes the
// other rows; moe_prot_one leaves them), every guard row and padding column, and every counter word
// back at zero. Then the refusals.
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "ref_host.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" {
int64_t r4d_rad_moe_gemm_bf16_scratch(const RadArgs*);
int r4d_silu_mul_bf16(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream);
void r4d_moe_gemm_pin_prefill(int form);
void r4d_moe_prot_pin(int wgs);
int r4d_moe_prot_counters(void* inst, const unsigned int** ctr, uint32_t* words);
}
extern int emu_resident;
extern int emu_jitter_us;

namespace {

std::mt19937 rng(20261026);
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
    void size_scratch(int64_t (*hook)(const RadArgs*)) {
        RadArgs a = args();
        const int64_t s = hook(&a);
        scratch.assign((size_t)(s > 0 ? s : 0), 0);
    }
};

constexpr uint16_t kSent = 0x7e57;   /* a bf16 no kernel here writes */
constexpr int kGuard = 3;            /* guard rows past each plane */
constexpr int kPad = 8;              /* padding columns a row */

struct Plane {
    std::vector<uint16_t> v;
    int rows = 0, width = 0, ld = 0;
    void init(int r, int w) {
        rows = r; width = w; ld = w + kPad;
        v.assign((size_t)(r + kGuard) * ld, kSent);
    }
    uint16_t* data() { return v.data(); }
    uint16_t at(int r, int c) const { return v[(size_t)r * ld + c]; }
    RadTensor t() { return ten(v.data(), RAD_BF16, { rows, width }, { ld, 1 }); }
};

/* Padding and guard rows untouched, and rows outside [r0, r1) of the live width untouched. */
bool outside_untouched(const Plane& p, int r0, int r1) {
    for (int r = 0; r < p.rows + kGuard; ++r)
        for (int c = 0; c < p.ld; ++c) {
            if (r < p.rows && c < p.width && r >= r0 && r < r1) continue;
            if (p.at(r, c) != kSent) return false;
        }
    return true;
}

struct PCase {
    int M, K, fp, n, top_k;
    std::vector<int> rows;   /* each protected expert's run */
    int dropped;             /* slots past the live count */
    int dead;                /* protected slots with no token (sorted < 0) */
};

std::string tag_of(const PCase& c) {
    std::string r = "M=" + std::to_string(c.M) + " K=" + std::to_string(c.K) + " fp=" +
                    std::to_string(c.fp) + " n=" + std::to_string(c.n) + " runs";
    for (int x : c.rows) r += " " + std::to_string(x);
    if (c.dropped) r += " dropped " + std::to_string(c.dropped);
    if (c.dead) r += " dead " + std::to_string(c.dead);
    return r;
}

struct Form {
    int wgs, resident;
};

void run_case(const PCase& c, void* inst, const std::vector<Form>& forms) {
    const std::string tag = tag_of(c);
    const int M = c.M, K = c.K, fp = c.fp, n = c.n, k = c.top_k, T = M * k;
    const int np = (int)c.rows.size();
    int prot = 0;
    for (int x : c.rows) prot += x;
    const int live = T - c.dropped, p0 = live - prot;
    if (p0 < 0) { check(false, tag + ": the case fits its slots"); return; }

    /* The sort: a permutation of the slots over the live rows, the protected runs last; a few of
     * their slots name no token; the dropped rows past live. */
    std::vector<int32_t> sorted((size_t)T, -1), off((size_t)np + 1);
    {
        std::vector<int32_t> perm((size_t)T);
        for (int i = 0; i < T; ++i) perm[(size_t)i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int i = 0; i < live; ++i) sorted[(size_t)i] = perm[(size_t)i];
        for (int d = 0; d < c.dead && prot > 0; ++d)
            sorted[(size_t)(p0 + (int)(rng() % (unsigned)prot))] = -1;
        off[0] = p0;
        for (int e = 0; e < np; ++e) off[(size_t)e + 1] = off[(size_t)e] + c.rows[(size_t)e];
    }
    /* The block input and the planes, small values (bf16 products well inside range). */
    std::uniform_real_distribution<float> ux(-1.0f, 1.0f), uw(-0.06f, 0.06f);
    std::vector<uint16_t> x((size_t)M * K);
    for (auto& v : x) v = f2b(ux(rng));
    std::vector<std::vector<uint16_t>> wgu((size_t)np), wdn((size_t)np);
    std::vector<const void*> tgu((size_t)np), tdn((size_t)np);
    for (int e = 0; e < np; ++e) {
        wgu[(size_t)e].resize((size_t)2 * fp * K);
        for (auto& v : wgu[(size_t)e]) v = f2b(uw(rng));
        wdn[(size_t)e].resize((size_t)n * fp);
        for (auto& v : wdn[(size_t)e]) v = f2b(uw(rng) * 4.0f);
        tgu[(size_t)e] = wgu[(size_t)e].data();
        tdn[(size_t)e] = wdn[(size_t)e].data();
    }
    const RadTensor tx = ten(x.data(), RAD_BF16, { M, K }, { K, 1 });
    const RadTensor tgut = ten((void*)tgu.data(), RAD_BF16, { np, 2 * fp, K }, { 0, K, 1 });
    const RadTensor tdnt = ten((void*)tdn.data(), RAD_BF16, { np, n, fp }, { 0, fp, 1 });
    const RadTensor ts = ten(sorted.data(), RAD_I32, { T }, { 1 });
    const RadTensor to = ten(off.data(), RAD_I32, { np + 1 }, { 1 });

    /* ---- the reference: moe_gemm_bf16 gate_up, silu_mul over every row, moe_gemm_bf16 down; each
     * GEMM under its three forms, which must agree */
    Plane gu_r, ff_r, y_r;
    for (int form : { 0, 2, 3 }) {
        Plane g, f, y;
        g.init(T, 2 * fp);
        f.init(T, fp);
        y.init(T, n);
        r4d_moe_gemm_pin_prefill(form);
        Call cg;
        cg.t = { tx, tgut, ts, to, g.t() };
        cg.p = { pint("M", M), pint("N", 2 * fp), pint("K", K), pint("n_expert", np),
                 pint("top_k", k), pstr("a_order", "token"), pstr("dtype", "bf16") };
        cg.size_scratch(r4d_rad_moe_gemm_bf16_scratch);
        check(cg.run(r4d_rad_moe_gemm_bf16) == RAD_OK, tag + ": moe_gemm_bf16 gate_up");
        check(r4d_silu_mul_bf16((long)g.data(), (long)f.data(), T, fp, g.ld, f.ld, 0) == 0,
              tag + ": silu_mul");
        Call cd;
        cd.t = { f.t(), tdnt, ts, to, y.t() };
        cd.p = { pint("M", M), pint("N", n), pint("K", fp), pint("n_expert", np), pint("top_k", k),
                 pstr("a_order", "sorted"), pstr("dtype", "bf16") };
        cd.size_scratch(r4d_rad_moe_gemm_bf16_scratch);
        check(cd.run(r4d_rad_moe_gemm_bf16) == RAD_OK, tag + ": moe_gemm_bf16 down");
        if (form == 0) {
            gu_r = g; ff_r = f; y_r = y;
        } else {
            check(g.v == gu_r.v && y.v == y_r.v,
                  tag + ": moe_gemm_bf16's form " + std::to_string(form) + " agrees with the rule's");
        }
    }
    r4d_moe_gemm_pin_prefill(0);

    /* ---- moe_prot_one, each form */
    for (const Form& fm : forms) {
        const std::string at = tag + " [" + (fm.wgs ? std::to_string(fm.wgs) : std::string("rule")) +
                               " workgroups" + (fm.resident > 1 ? ", 16 at once" : "") + "]";
        Plane g, f, y;
        g.init(T, 2 * fp);
        f.init(T, fp);
        y.init(T, n);
        Call cp;
        cp.t = { tx, tgut, ts, to, g.t(), tdnt, f.t(), y.t() };
        cp.p = { pint("M", M), pint("N", 2 * fp), pint("K", K), pint("N_dn", n), pint("K_dn", fp),
                 pint("n_expert", np), pint("top_k", k), pstr("dtype", "bf16") };
        cp.instance = inst;
        r4d_moe_prot_pin(fm.wgs);
        emu_resident = fm.resident;
        emu_jitter_us = fm.resident > 1 ? 40 : 0;
        const int rc = cp.run(r4d_rad_moe_prot_one);
        emu_resident = 0;
        emu_jitter_us = 0;
        r4d_moe_prot_pin(0);
        check(rc == RAD_OK, at + ": the launch");
        if (rc != RAD_OK) continue;
        check(g.v == gu_r.v, at + ": gate_up == moe_gemm_bf16's (every row, padding and guard)");
        int dff = 0;
        for (int r = p0; r < live; ++r)
            for (int j = 0; j < fp; ++j) dff += f.at(r, j) != ff_r.at(r, j);
        check(dff == 0, at + ": silu_mul's rows == silu_mul's, " + std::to_string(dff) + " differ");
        check(outside_untouched(f, p0, live), at + ": the other rows of the silu_mul plane untouched");
        check(y.v == y_r.v, at + ": the down rows == moe_gemm_bf16's (every row, padding and guard)");
        const unsigned int* ctr = nullptr;
        uint32_t words = 0;
        bool zero = r4d_moe_prot_counters(inst, &ctr, &words) == RAD_OK && ctr;
        for (uint32_t i = 0; zero && i < words; ++i) zero = ctr[i] == 0u;
        check(zero, at + ": every counter word back at zero");
    }
}

void refusals(void* inst) {
    const int M = 2, K = 128, fp = 64, n = 128, k = 4, T = M * k, np = 2;
    std::vector<uint16_t> x((size_t)M * K, 0), w1((size_t)2 * fp * K, 0), w2((size_t)n * fp, 0);
    std::vector<const void*> tg = { w1.data(), w1.data() }, td = { w2.data(), w2.data() };
    std::vector<int32_t> sorted((size_t)T, 0), off = { 0, 2, 4 };
    Plane g, f, y;
    g.init(T, 2 * fp);
    f.init(T, fp);
    y.init(T, n);
    auto call = [&](std::vector<RadParam> ps, void* in, uint32_t xdt) {
        Call c;
        c.t = { ten(x.data(), xdt, { M, K }, { K, 1 }),
                ten((void*)tg.data(), RAD_BF16, { np, 2 * fp, K }, { 0, K, 1 }),
                ten(sorted.data(), RAD_I32, { T }, { 1 }), ten(off.data(), RAD_I32, { np + 1 }, { 1 }),
                g.t(), ten((void*)td.data(), RAD_BF16, { np, n, fp }, { 0, fp, 1 }), f.t(), y.t() };
        c.p = std::move(ps);
        c.instance = in;
        return c.run(r4d_rad_moe_prot_one);
    };
    auto base = [&]() {
        return std::vector<RadParam>{ pint("M", M), pint("N", 2 * fp), pint("K", K), pint("N_dn", n),
                                      pint("K_dn", fp), pint("n_expert", np), pint("top_k", k),
                                      pstr("dtype", "bf16") };
    };
    check(call(base(), inst, RAD_BF16) == RAD_OK, "refusals: the base call runs");
    check(call(base(), nullptr, RAD_BF16) != RAD_OK, "refusals: no instance");
    check(call(base(), inst, RAD_F32) != RAD_OK, "refusals: an f32 block input");
    auto p = base();
    p[1] = pint("N", 3 * fp);
    check(call(p, inst, RAD_BF16) != RAD_OK, "refusals: N not twice K_dn");
    p = base();
    p[5] = pint("n_expert", 9);
    check(call(p, inst, RAD_BF16) != RAD_OK, "refusals: nine protected experts");
    p = base();
    p[2] = pint("K", 96);
    check(call(p, inst, RAD_BF16) != RAD_OK, "refusals: K not a multiple of 64");
    p = base();
    p[7] = pstr("dtype", "f32");
    check(call(p, inst, RAD_BF16) != RAD_OK, "refusals: dtype f32");
}

}  // namespace

int main() {
    /* One instance across every case, sized as the engine's (32 tokens of top-10). */
    void* inst = nullptr;
    {
        std::vector<RadParam> ip = { pint("M", 32), pint("N", 640), pint("K", 2560), pint("N_dn", 2560),
                                     pint("K_dn", 320), pint("n_expert", 4), pint("top_k", 10),
                                     pstr("dtype", "bf16") };
        check(r4d_rad_moe_prot_one_init(ip.data(), (int)ip.size(), 0, 1, &inst) == RAD_OK && inst,
              "moe_prot_one's instance");
    }
    if (!inst) {
        std::printf("FAIL: no instance\n");
        return 1;
    }
    const std::vector<Form> forms = { { 0, 0 }, { 1, 0 }, { 3, 0 }, { 7, 16 }, { 0, 16 } };
    const std::vector<Form> some = { { 0, 0 }, { 5, 16 } };
    const PCase cases[] = {
        /*  M   K     fp   n     top_k  runs                 dropped dead */
        { 1,  256,  64,  128,  10,    { 2, 1 },            0, 0 },
        { 4,  256,  128, 256,  10,    { 3, 0 },            0, 0 },
        { 4,  256,  128, 256,  10,    { 0, 0 },            0, 0 },    /* nothing routed */
        { 4,  256,  128, 256,  10,    { 0, 0 },            3, 0 },    /* only dropped slots */
        { 16, 256,  64,  192,  10,    { 17, 5 },           0, 1 },    /* a run of two tiles */
        { 16, 384,  128, 256,  10,    { 9, 0, 33, 2 },     4, 2 },    /* four, one past two tiles */
        { 32, 256,  64,  128,  10,    { 40, 1, 0, 16, 7 }, 0, 0 },    /* five */
        { 8,  2560, 320, 2560, 10,    { 6, 2 },            0, 0 },    /* Flash-Next's shapes */
        { 32, 2560, 320, 2560, 10,    { 21, 14, 3, 0 },    0, 0 },
        /* two long gate_up items and sixteen short down items behind them: with 16 blocks at once
         * the down items are drawn while their tile's gate_up still runs (waits) */
        { 2,  2560, 64,  1024, 10,    { 3 },               0, 0 },
    };
    const int nc = (int)(sizeof cases / sizeof cases[0]);
    const std::vector<Form> waits = { { 0, 16 }, { 9, 16 } };
    for (int i = 0; i < nc; ++i)
        run_case(cases[i], inst, i == nc - 1 ? waits : i >= nc - 3 ? some : forms);
    refusals(inst);
    r4d_rad_moe_prot_one_fini(inst);
    std::printf("%s: %d of %d checks failed\n", fails ? "FAIL" : "PASS", fails, checks);
    return fails ? 1 : 0;
}
