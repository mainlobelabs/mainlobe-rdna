/* tests/r4d_emu: hc_read in one launch (MAINLOBE; r4d_hc_bf16.hip, "hc_read in one launch", the
 * tunable `launch` 1) on the host SIMT emulator, against the split launches (`launch` 0) over the
 * same inputs.
 *
 * Every output byte must agree: the block input x, the gains inj, the codes q and their scales
 * (E4M3 and int8), the rotated codes rq and theirs -- across each row's pitch padding, which both
 * forms must leave as it was. Each form runs over buffers filled with a poison pattern, so a byte
 * one of them does not write shows. The cases cover both forms of the one launch: the per-row form
 * (one to seven rows; A then B, every `upw` width) and the tiled one (8 to 64 rows; S, D, R, U at
 * both row tiles), at Qwen3.8-Flash-Next's shape (n 2560, hc 4, lowrank 320) and smaller widths,
 * hc 2 and 4, with and without the inject gains, the codes and the rotated twin, unpitched and
 * pitched rows, and the scratch sized for the step or for a wider band.
 *
 * So that agreement is not two forms writing the same nothing, the split launches' x and inj are
 * also held to a host model of the read (the stored E4M3 rows decoded, f64 sums, bf16 at the
 * reference's narrowing points): relative L2 under 2e-2 and every value finite. And a request the
 * one launch does not serve (lowrank 256, hc 3) must fall back to the split launches' bytes.
 *
 * Every buffer the launch sees -- the inputs, the outputs, the scratch, and the counter blocks the
 * unit allocates for itself (emu/hip/hip_runtime.h's hipMalloc) -- ends at an inaccessible page,
 * so a read or write past any of them faults; a second pass puts the page before each buffer
 * instead. The card would not fault on most such accesses (the next allocation is usually mapped).
 *
 * The emulator runs blocks one after another in launch order, which is ticket order, so there a
 * role's wait finds the roles before it already done. So each case the one launch serves runs a
 * second time with 16 blocks resident at once on their own threads (emu_resident), each block's
 * start delayed at random so tickets are drawn out of grid order: the roles then really wait on
 * each other, through real atomics, with most of a tiled read's grid not resident, which is the
 * deadlock argument (a wait is only on smaller tickets) under test. What the emulator cannot show
 * is the card's own behaviour under that load: caches, the memory pipeline, the clock.
 *
 * MAINLOBE hcnorm (check_late): the norm off the critical path (RADIANCE_HC_LATE_NORM, through
 * r4d_hc_read_pin_late) is not byte-identical to the default, so it is held to a bound instead: d
 * (read back from the scratch), the gains and x of the late forms and of the default forms against
 * an f64 model of the read (libr4d/r4d_hc_bound.h), on inputs whose streams and rows differ in
 * magnitude, with the largest differences between the two printed. The late forms (split launches,
 * the one launch at each width, RADIANCE_HC_AUTO=1) must agree with one another byte for byte, as
 * the default forms do. With a row range (RADIANCE_HC_LATE_NORM=A-B) a read inside it takes the late
 * bytes in every form and a read outside the plain ones; a malformed value is off. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_hc_fp8.h"
#include "r4d_hc_bound.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

/* The emulator's count of grids run and the last kernel's name (emu/emu.cpp), to tell which form a
 * launch took: the one launch is a single grid of hc_one_*, the split launches two or four. */
extern int emu_grids;
extern const char* emu_last_kernel;
extern const char* emu_kernel_log[16];
extern int emu_kernel_log_n;
extern int emu_resident;
extern int emu_jitter_us;
/* RADIANCE_HC_AUTO's rule, set in place of the environment (r4d_hc_bf16.hip, MAINLOBE hcfast). */
extern "C" void r4d_hc_read_pin_auto(const char* spec);
/* RADIANCE_HC_LATE_NORM, likewise (MAINLOBE hcnorm): 1 on, 0 off, -1 the environment; or a value as
 * the environment gives it ("A-B": the reads of A to B rows). */
extern "C" void r4d_hc_read_pin_late(int on);
extern "C" void r4d_hc_read_pin_late_spec(const char* spec);

namespace {

int fails = 0, cases = 0;

uint64_t rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }

float bf(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t to_bf(float f) { return rad_f32_to_bf16(f); }
/* the kernels' narrowing (r4d_gdn_wmma.h f2bf: round half away), for the host model */
uint16_t to_bf_away(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x8000u) >> 16); }
double rb(double v) { return (double)bf(to_bf_away((float)v)); }

struct Case {
    const char* what;
    long long n, hc, lr, rows;
    int  inject, quant, rotate, i8;
    long long hpad, xpad;    /* extra elements a row of h and of x */
    long long band;          /* the op's M (the scratch is sized for it); 0 = rows */
};

struct Inputs {
    std::vector<uint16_t> h;
    std::vector<float>    w;
    std::vector<uint8_t>  down, up;
    std::vector<uint16_t> injw;
};

struct Outputs {
    std::vector<uint16_t> x, inj;
    std::vector<uint8_t>  q, rq;
    std::vector<float>    qs, rqs;
    std::vector<uint16_t> d;     /* the scratch's d, [rows, lowrank] */
};

/* A buffer flush against an inaccessible page: after its last byte, or (g_guard_before) before
 * its first. Placed after, a buffer whose size is a multiple of 16 starts 16-byte aligned, as the
 * launcher's tiled path requires of h and the mixing matrices. */
bool g_guard_before = false;
struct Guarded {
    char*  map = nullptr;
    size_t len = 0;
    void*  p = nullptr;
    size_t n = 0;
    explicit Guarded(size_t bytes) : n(bytes) {
        const size_t pg = (size_t)sysconf(_SC_PAGESIZE);
        const size_t body = ((bytes ? bytes : 1) + pg - 1) / pg * pg;
        len = body + 2 * pg;
        map = (char*)mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (map == (char*)MAP_FAILED || mprotect(map, pg, PROT_NONE) != 0 ||
            mprotect(map + pg + body, pg, PROT_NONE) != 0) {
            std::perror("guard page");
            std::abort();
        }
        p = g_guard_before ? (void*)(map + pg) : (void*)(map + pg + body - bytes);
    }
    template <class T> explicit Guarded(const std::vector<T>& v) : Guarded(v.size() * sizeof(T)) {
        std::memcpy(p, v.data(), n);
    }
    template <class T> void to(std::vector<T>& v) const { std::memcpy(v.data(), p, n); }
    ~Guarded() { munmap(map, len); }
    Guarded(const Guarded&) = delete;
    Guarded& operator=(const Guarded&) = delete;
};

constexpr uint16_t kPoison16 = 0xA5A5;
constexpr uint8_t  kPoison8  = 0xA5;

std::vector<uint8_t> plane(long long rows, long long K, long long G, long long ld) {
    std::vector<uint8_t> b((size_t)(rows * ld), 0);
    for (long long r = 0; r < rows; ++r) {
        uint8_t* row = b.data() + r * ld;
        /* E4M3 codes 8..118 with a random sign: normal values, never NaN */
        for (long long k = 0; k < K; ++k)
            row[k] = (uint8_t)(8 + rnd() % 111) | ((rnd() & 1) ? 0x80u : 0u);
        float* sc = (float*)(row + K);
        for (long long g = 0; g < K / G; ++g) sc[g] = 0.002f + 0.004f * (float)(rnd() % 1000) / 1000.0f;
    }
    return b;
}

/* `spread`: the streams' magnitudes 1/8, 2, 1/2 and 8 (cycling) and row r's 1 + r/2, so the
 * streams' scales differ 64-fold: a scale applied to the wrong stream, row or element shows. And
 * larger inject weights (below). */
Inputs make_inputs(const Case& c, bool spread = false) {
    const long long HN = c.hc * c.n, hp = HN + c.hpad;
    static const float kMag[4] = { 0.125f, 2.0f, 0.5f, 8.0f };
    Inputs in;
    in.h.assign((size_t)(c.rows * hp), kPoison16);
    for (long long r = 0; r < c.rows; ++r)
        for (long long j = 0; j < HN; ++j) {
            const float m = spread ? kMag[(j / c.n) % 4] * (1.0f + 0.5f * (float)r) : 1.0f;
            in.h[(size_t)(r * hp + j)] = to_bf(m * (float)((int)(rnd() % 2001) - 1000) / 400.0f);
        }
    in.w.resize((size_t)HN);
    for (auto& v : in.w) v = (float)((int)(rnd() % 201) - 100) / 1000.0f;
    in.down = plane(c.lr, HN, r4d_hc8::down_group(HN), r4d_hc8::row_bytes(HN, r4d_hc8::down_group(HN)));
    in.up   = plane(HN, c.lr, r4d_hc8::up_group(c.lr), r4d_hc8::row_bytes(c.lr, r4d_hc8::up_group(c.lr)));
    in.injw.resize((size_t)(c.hc * HN));
    /* Spread, the inject weights 50x as large: the gains then span most of (0, 2) instead of
     * rounding to the same few bf16 values near 1, so their bound is tested too. */
    const float iscale = spread ? 1.0f / 1000.0f : 1.0f / 50000.0f;
    for (auto& v : in.injw) v = to_bf((float)((int)(rnd() % 201) - 100) * iscale);
    return in;
}

RadTensor ten(void* p, uint32_t dt, long long rows, long long cols, long long ld) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = ld;
    t.stride[1] = 1;
    return t;
}
RadTensor vec(void* p, uint32_t dt, long long n) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = 1;
    t.shape[0] = n;
    t.stride[0] = 1;
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pf64(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
RadParam pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

/* One hc_read through the entry point. `stream` non-null, so the counter blocks exist; the
 * emulator's launches are synchronous. Returns the entry point's status; `grids` and `kernel` say
 * how many grids it ran and the last one's name, `kernels` every one's (comma-separated). */
int grids = 0;
std::string kernel, kernels;
int run(const Case& c, Inputs& in, int launch, int upw, Outputs& o, int ugate = 0) {
    const long long n = c.n, hc = c.hc, lr = c.lr, M = c.rows, HN = hc * n;
    const long long hp = HN + c.hpad, xp = n + c.xpad, nkb = n / 128;
    o.x.assign((size_t)(M * xp), kPoison16);
    o.inj.assign((size_t)(M * hc), kPoison16);
    o.q.assign((size_t)(M * n), kPoison8);
    o.rq.assign((size_t)(M * n), kPoison8);
    o.qs.assign((size_t)(M * nkb), -7.0f);
    o.rqs.assign((size_t)(M * nkb), -7.0f);

    const Guarded gh(in.h), gw(in.w), gdn(in.down), gup(in.up), giw(in.injw);
    const Guarded gx(o.x), ginj(o.inj), gq(o.q), gqs(o.qs), grq(o.rq), grqs(o.rqs);
    std::vector<RadTensor> ts = {
        ten(gh.p, RAD_BF16, M, HN, hp),
        vec(gw.p, RAD_F32, HN),
        ten(gdn.p, RAD_F8E4M3, lr, HN, HN),
        ten(gup.p, RAD_F8E4M3, HN, lr, lr),
        c.inject ? ten(giw.p, RAD_BF16, hc, HN, HN) : RadTensor{},
        ten(gx.p, RAD_BF16, M, n, xp),
        c.inject ? ten(ginj.p, RAD_BF16, M, hc, hc) : RadTensor{},
        c.quant ? ten(gq.p, c.i8 ? (uint32_t)RAD_I8 : (uint32_t)RAD_F8E4M3, M, n, n) : RadTensor{},
        c.quant ? ten(gqs.p, RAD_F32, M, nkb, nkb) : RadTensor{},
        c.rotate ? ten(grq.p, RAD_F8E4M3, M, n, n) : RadTensor{},
        c.rotate ? ten(grqs.p, RAD_F32, M, nkb, nkb) : RadTensor{},
    };
    std::vector<RadParam> ps = {
        pint("M", c.band ? c.band : M), pint("n", n), pint("hc", hc), pint("lowrank", lr),
        pf64("eps", 1e-6), pstr("dtype", "bf16"), pf64("wadd", 1.0),
        pint("inject", c.inject), pint("group", c.quant ? 128 : 0), pint("rotate", c.rotate),
        pstr("mix", "e4m3"), pint("launch", launch), pint("upw", upw), pint("ugate", ugate),
    };
    RadArgs a{};
    a.t = ts.data();
    a.n_t = (int)ts.size();
    a.p = ps.data();
    a.n_p = (int)ps.size();
    const int64_t need = r4d_rad_hc_read_scratch(&a);
    if (need <= 0) return RAD_E_SCRATCH;
    const Guarded scratch((size_t)need);
    std::memset(scratch.p, 0x5A, (size_t)need);
    a.scratch = scratch.p;
    a.scratch_bytes = need;
    const int g0 = emu_grids;
    emu_kernel_log_n = 0;
    const int rc = r4d_rad_hc_read(&a, (RadStream)(uintptr_t)0x1000);
    grids = emu_grids - g0;
    kernel = emu_last_kernel ? emu_last_kernel : "";
    kernels.clear();
    for (int i = 0; i < emu_kernel_log_n && i < 16; ++i)
        kernels += std::string(i ? "," : "") + emu_kernel_log[i];
    gx.to(o.x); ginj.to(o.inj); gq.to(o.q); gqs.to(o.qs); grq.to(o.rq); grqs.to(o.rqs);
    /* d is the scratch's first region, [band, lowrank] bf16; this read's rows lead it. */
    o.d.assign((size_t)(M * lr), 0);
    std::memcpy(o.d.data(), scratch.p, o.d.size() * sizeof(uint16_t));
    return rc;
}

/* The read in f64 over the stored rows, narrowed where the kernels narrow (N, d, sigmoid(u), x,
 * inj). Returns relative L2 of x and of inj against the outputs, and whether every value read is
 * finite and written. */
void host_model(const Case& c, const Inputs& in, const Outputs& o, double* ex, double* ei, bool* ok) {
    const long long n = c.n, hc = c.hc, lr = c.lr, HN = hc * n, hp = HN + c.hpad, xp = n + c.xpad;
    const long long dld = r4d_hc8::row_bytes(HN, r4d_hc8::down_group(HN));
    const long long uld = r4d_hc8::row_bytes(lr, r4d_hc8::up_group(lr));
    const long long gu = r4d_hc8::up_group(lr);
    double nx = 0, dx = 0, ni = 0, di = 0;
    *ok = true;
    std::vector<double> N((size_t)HN), d((size_t)lr), u((size_t)HN);
    for (long long r = 0; r < c.rows; ++r) {
        const uint16_t* hr = in.h.data() + r * hp;
        for (long long s = 0; s < hc; ++s) {
            double ss = 0;
            for (long long i = 0; i < n; ++i) { const double v = bf(hr[s * n + i]); ss += v * v; }
            const double sc = 1.0 / std::sqrt(ss / (double)n + 1e-6);
            for (long long i = 0; i < n; ++i) {
                const long long j = s * n + i;
                N[(size_t)j] = rb(bf(hr[j]) * sc * (in.w[(size_t)j] + 1.0));
            }
        }
        for (long long k = 0; k < lr; ++k) {
            const uint8_t* row = in.down.data() + k * dld;
            const float* sc = (const float*)(row + HN);
            double acc = 0;
            for (long long j = 0; j < HN; ++j)
                acc += (double)rad_fp8e4m3_to_f32(row[j]) * sc[j / 128] * N[(size_t)j];
            const double z = acc / (double)hc;
            d[(size_t)k] = rb(z / (1.0 + std::exp(-z)));
        }
        for (long long j = 0; j < HN; ++j) {
            const uint8_t* row = in.up.data() + j * uld;
            const float* sc = (const float*)(row + lr);
            double acc = 0;
            for (long long k = 0; k < lr; ++k)
                acc += (double)rad_fp8e4m3_to_f32(row[k]) * sc[k / gu] * d[(size_t)k];
            u[(size_t)j] = rb(1.0 / (1.0 + std::exp(-acc)));
        }
        for (long long i = 0; i < n; ++i) {
            double acc = 0;
            for (long long s = 0; s < hc; ++s) acc += u[(size_t)(s * n + i)] * N[(size_t)(s * n + i)];
            const double want = acc / (double)hc;
            const uint16_t gotb = o.x[(size_t)(r * xp + i)];
            const double got = bf(gotb);
            if (gotb == kPoison16 || !std::isfinite(got)) *ok = false;
            nx += (got - want) * (got - want);
            dx += want * want;
        }
        if (c.inject)
            for (long long s = 0; s < hc; ++s) {
                double acc = 0;
                for (long long j = 0; j < HN; ++j)
                    acc += (double)bf(in.injw[(size_t)(s * HN + j)]) * N[(size_t)j];
                const double want = 2.0 / (1.0 + std::exp(-acc / (double)hc));
                const double got = bf(o.inj[(size_t)(r * hc + s)]);
                if (!std::isfinite(got)) *ok = false;
                ni += (got - want) * (got - want);
                di += want * want;
            }
    }
    *ex = dx > 0 ? std::sqrt(nx / dx) : 1.0;
    *ei = di > 0 ? std::sqrt(ni / di) : 0.0;
}

std::string diff(const Outputs& a, const Outputs& b) {
    std::string bad;
    if (a.x != b.x)     bad += " x";
    if (a.inj != b.inj) bad += " inj";
    if (a.q != b.q)     bad += " q";
    if (a.qs != b.qs)   bad += " qs";
    if (a.rq != b.rq)   bad += " rq";
    if (a.rqs != b.rqs) bad += " rqs";
    return bad;
}

/* Whether the one launch serves this case, by the launcher's rule (r4d_rad_hc_read). */
bool served(const Case& c) {
    return c.lr == 320 && c.rows <= 64 && 64 % c.hc == 0;
}

/* The fast per-row form's U passes for `upw` (hc_fast_passes: 0 is 2, then 4; 1 is not offered),
 * 0 if none. */
int fast_passes(const Case& c, int upw) {
    const long long ipb = 64 / c.hc;
    for (int p : { 2, 4 }) {
        if (upw > 0 && p != upw) continue;
        if (128 % (p * ipb) == 0 && c.n % (p * ipb) == 0) return p;
    }
    return 0;
}
/* Whether the fast per-row form (`launch` 2) serves this case at `upw`. */
bool served_fast(const Case& c, int upw) {
    return c.lr == 320 && c.rows >= 1 && c.rows <= 7 && (c.hc == 2 || c.hc == 4) &&
           c.hc * c.n <= 20 * 512 && c.n % 256 == 0 && fast_passes(c, upw) > 0;
}

/* The fast per-row form against the split launches' bytes `ref`: each `upw`, then (at the first
 * served one) with the guard pages before every buffer and with 16 blocks at once, jittered. */
void check_fast(const Case& c, Inputs& in, const Outputs& ref) {
    int first = -1;
    /* Each up-product width with the weight gate (`ugate` 0, the rule), then the first without
     * it (`ugate` 1). */
    const int forms[][2] = { { 0, 0 }, { 1, 0 }, { 2, 0 }, { 4, 0 }, { 0, 1 } };
    for (const auto& f : forms) {
        const int upw = f[0], ug = f[1];
        Outputs one;
        const int rc = run(c, in, 2, upw, one, ug);
        ++cases;
        std::string bad = rc == RAD_OK ? diff(ref, one) : std::string(" (refused)");
        const bool fast_ran = grids == 1 && kernel.find("hc_one_fast_kernel") != std::string::npos;
        const bool want = served_fast(c, upw);
        if (want != fast_ran)
            bad += want ? " (ran " + std::to_string(grids) + " grids, last " + kernel + ")"
                        : " (took the fast form for a read it should decline)";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL %s, launch 2 upw %d ugate %d: differs from the split launches in%s\n",
                        c.what, upw, ug, bad.c_str());
        } else {
            std::printf("ok   %s, launch 2 upw %d ugate %d: byte-identical (%s)\n", c.what, upw, ug,
                        fast_ran ? "the fast form" : "declined: the split launches");
        }
        if (want && first < 0) first = upw;
    }
    if (first < 0) return;
    /* The guard pages before every buffer, then 16 blocks at once and jittered, with the gate and
     * without it (the gate is one more wait among the roles). */
    for (int pass = 0; pass < 3; ++pass) {
        Outputs one;
        g_guard_before = pass == 0;
        emu_resident = pass >= 1 ? 16 : 0;
        emu_jitter_us = pass >= 1 ? 50 : 0;
        const int rc = run(c, in, 2, first, one, pass == 2 ? 1 : 0);
        g_guard_before = false;
        emu_resident = 0;
        emu_jitter_us = 0;
        ++cases;
        std::string bad = rc == RAD_OK ? diff(ref, one) : std::string(" (refused)");
        if (grids != 1 || kernel.find("hc_one_fast_kernel") == std::string::npos)
            bad += " (ran " + std::to_string(grids) + " grids, last " + kernel + ")";
        const char* how = pass == 0 ? "guard pages before every buffer"
                        : pass == 1 ? "16 blocks at once, jittered"
                                    : "16 blocks at once, jittered, no gate";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL %s, launch 2 upw %d, %s: differs from the split launches in%s\n",
                        c.what, first, how, bad.c_str());
        } else {
            std::printf("ok   %s, launch 2 upw %d, %s: byte-identical\n", c.what, first, how);
        }
    }
}

void check(const Case& c, std::initializer_list<int> upws, bool model = true) {
    std::printf("case %s: n %lld, hc %lld, lowrank %lld, %lld rows\n", c.what, c.n, c.hc, c.lr, c.rows);
    Inputs in = make_inputs(c);
    Outputs ref;
    const int rc0 = run(c, in, 0, 0, ref);
    ++cases;
    if (rc0 != RAD_OK) {
        ++fails;
        std::printf("FAIL %s: the split launches refused (rc %d)\n", c.what, rc0);
        return;
    }
    if (model) {
        double ex = 0, ei = 0;
        bool ok = true;
        host_model(c, in, ref, &ex, &ei, &ok);
        if (!ok || ex > 2e-2 || ei > 2e-2) {
            ++fails;
            std::printf("FAIL %s: the split launches against the host model: x rel L2 %.3g, inj %.3g%s\n",
                        c.what, ex, ei, ok ? "" : ", unwritten or non-finite values");
        }
    }
    const int ref_grids = grids;
    if (ref_grids != (c.rows < 8 ? 2 : 4) && served(c)) {
        ++fails;
        std::printf("FAIL %s: the split launches ran %d grids, expected %d\n", c.what, ref_grids,
                    c.rows < 8 ? 2 : 4);
    }
    /* Pitch padding of x stays as it was. */
    for (long long r = 0; r < c.rows; ++r)
        for (long long i = c.n; i < c.n + c.xpad; ++i)
            if (ref.x[(size_t)(r * (c.n + c.xpad) + i)] != kPoison16) {
                ++fails;
                std::printf("FAIL %s: x padding written at row %lld\n", c.what, r);
                r = c.rows;
                break;
            }
    /* Non-zero codes, so equal code planes are not two empty ones. */
    if (c.quant) {
        size_t nz = 0;
        for (uint8_t v : ref.q) nz += (v != 0 && v != kPoison8);
        if (nz < ref.q.size() / 2) {
            ++fails;
            std::printf("FAIL %s: only %zu of %zu codes written non-zero\n", c.what, nz, ref.q.size());
        }
    }
    for (int upw : upws) {
        Outputs one;
        const int rc1 = run(c, in, 1, upw, one);
        ++cases;
        std::string bad = rc1 == RAD_OK ? diff(ref, one) : std::string(" (refused)");
        /* The form it took: one grid of the one-launch kernel where it serves the read, the split
         * launches' grids where it does not -- so agreement is never a declined launch agreeing
         * with itself. */
        const bool one_ran = grids == 1 && kernel.find("hc_one_") != std::string::npos;
        if (served(c) != one_ran)
            bad += served(c) ? " (ran " + std::to_string(grids) + " grids, last " + kernel + ")"
                             : " (took the one launch for a read it should decline)";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL %s, launch 1 upw %d: differs from the split launches in%s\n", c.what,
                        upw, bad.c_str());
        } else {
            std::printf("ok   %s, launch 1 upw %d: byte-identical (%s)\n", c.what, upw,
                        one_ran ? "one grid" : "declined: the split launches");
        }
    }
    /* The fast per-row form (`launch` 2) at every row count it serves, and its decline at 8. */
    if (c.rows <= 8) check_fast(c, in, ref);
    if (!served(c)) return;
    /* The one launch again at its first width: with the guard pages before every buffer, then with
     * 16 blocks resident at once and their starts jittered (the guard pages after). */
    const int upw = *upws.begin();
    for (int pass = 0; pass < 2; ++pass) {
        Outputs one;
        g_guard_before = pass == 0;
        emu_resident = pass == 1 ? 16 : 0;
        emu_jitter_us = pass == 1 ? 50 : 0;
        const int rc1 = run(c, in, 1, upw, one);
        g_guard_before = false;
        emu_resident = 0;
        emu_jitter_us = 0;
        ++cases;
        std::string bad = rc1 == RAD_OK ? diff(ref, one) : std::string(" (refused)");
        if (grids != 1 || kernel.find("hc_one_") == std::string::npos)
            bad += " (ran " + std::to_string(grids) + " grids, last " + kernel + ")";
        const char* how = pass == 0 ? "guard pages before every buffer" : "16 blocks at once, jittered";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL %s, launch 1 upw %d, %s: differs from the split launches in%s\n",
                        c.what, upw, how, bad.c_str());
        } else {
            std::printf("ok   %s, launch 1 upw %d, %s: byte-identical\n", c.what, upw, how);
        }
    }
}

/* RADIANCE_HC_AUTO (r4d_hc_read_pin_auto): the form each row count takes, byte-identical to the
 * split launches either way. The built-in rule, the measured table (MAINLOBE hcnorm): the one
 * launch at `upw` 2 at 1-2 rows, the split launches at 3-7, the one launch's tiles at 8-64, the
 * split launches past it. A rule of the caller's, then a malformed one (off). */
void check_auto() {
    struct Want { const char* rule; long long rows; const char* kernel; int grids; };
    const Want ws[] = {
        { "1", 1, "hc_one_row_kernel<2", 1 },  { "1", 2, "hc_one_row_kernel<2", 1 },
        { "1", 3, "", 2 },                      { "1", 4, "", 2 },
        { "1", 7, "", 2 },                      { "1", 8, "hc_one_tile_kernel", 1 },
        { "1", 32, "hc_one_tile_kernel", 1 },   { "1", 65, "", 2 },
        { "1-7:2", 4, "hc_one_fast_kernel", 1 },
        { "1:1/2,2-7:2,8-64:0", 1, "hc_one_row_kernel", 1 },
        { "1:1/2,2-7:2,8-64:0", 3, "hc_one_fast_kernel", 1 },
        { "1:1/2,2-7:2,8-64:0", 8, "", 4 },
        { "4:2/4", 4, "hc_one_fast_kernel", 1 }, { "4:2/4", 2, "", 2 },
        { "1-9:3", 4, "", 2 },
    };
    for (const Want& w : ws) {
        /* The rotated twin to 64 rows; the prefill tile past it as the 65-row case above. */
        const Case c = { "auto", 512, 4, 320, w.rows, 1, 1, w.rows <= 64 ? 1 : 0, 1, 0, 0, 0 };
        Inputs in = make_inputs(c);
        Outputs ref, got;
        r4d_hc_read_pin_auto(nullptr);
        const int rc0 = run(c, in, 0, 0, ref);
        r4d_hc_read_pin_auto(w.rule);
        const int rc1 = run(c, in, 0, 0, got);
        r4d_hc_read_pin_auto(nullptr);
        ++cases;
        std::string bad = rc0 == RAD_OK && rc1 == RAD_OK ? diff(ref, got) : std::string(" (refused)");
        /* The split launches: their two (per-row) or more (tiled) grids, none of them hc_one_. */
        const bool form_ok = *w.kernel ? grids == w.grids && kernel.find(w.kernel) != std::string::npos
                                       : grids >= w.grids && kernel.find("hc_one_") == std::string::npos;
        if (!form_ok) bad += " (ran " + std::to_string(grids) + " grids, last " + kernel + ")";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL RADIANCE_HC_AUTO=%s at %lld rows:%s\n", w.rule, w.rows, bad.c_str());
        } else {
            std::printf("ok   RADIANCE_HC_AUTO=%s at %lld rows: %s, byte-identical\n", w.rule, w.rows,
                        *w.kernel ? w.kernel : "the split launches");
        }
    }
}

/* Every output a late form writes, d included, byte for byte. */
std::string diff_all(const Outputs& a, const Outputs& b) {
    std::string bad = diff(a, b);
    if (a.d != b.d) bad += " d";
    return bad;
}

bool has(const std::string& s, const char* t) { return s.find(t) != std::string::npos; }

/* MAINLOBE hcnorm: the norm off the critical path on one read (see the header). */
void check_late(const Case& c) {
    const long long n = c.n, hc = c.hc, lr = c.lr, HN = hc * n, M = c.rows;
    const long long hp = HN + c.hpad, xp = n + c.xpad;
    const bool tiled = M >= 8;
    std::printf("late case %s: n %lld, hc %lld, lowrank %lld, %lld rows\n", c.what, n, hc, lr, M);
    Inputs in = make_inputs(c, true);
    auto fail = [&](const std::string& what) {
        ++fails;
        std::printf("FAIL %s, late norm: %s\n", c.what, what.c_str());
    };

    r4d_hc_read_pin_late(0);
    Outputs ref;
    int rc = run(c, in, 0, 0, ref);
    ++cases;
    if (rc != RAD_OK || has(kernels, "late")) {
        fail("the default split launches: rc " + std::to_string(rc) + ", ran " + kernels);
        r4d_hc_read_pin_late(-1);
        return;
    }
    r4d_hc_read_pin_late(1);
    Outputs late;
    rc = run(c, in, 0, 0, late);
    ++cases;
    const char* want = tiled ? "hc_down_late_kernel" : "hc_read_a_late_kernel";
    if (rc != RAD_OK || !has(kernels, want) || has(kernels, "hc_norm_scale") ||
        (tiled && !has(kernels, "hc_down_reduce_late_kernel"))) {
        fail("the late split launches: rc " + std::to_string(rc) + ", ran " + kernels);
        r4d_hc_read_pin_late(-1);
        return;
    }
    std::printf("ok   %s, late split launches: %s\n", c.what, kernels.c_str());

    /* The late one launch at each width it serves, then RADIANCE_HC_AUTO=1: the same bytes. */
    const char* one = tiled ? "hc_one_tile_late_kernel" : "hc_one_row_late_kernel";
    const std::vector<int> upws = tiled ? std::vector<int>{ 0 } : std::vector<int>{ 0, 1, 2, 4 };
    for (int upw : upws) {
        Outputs o;
        rc = run(c, in, 1, upw, o);
        ++cases;
        std::string bad = rc == RAD_OK ? diff_all(late, o) : std::string(" (refused)");
        if (grids != 1 || !has(kernel, one)) bad += " (ran " + kernels + ")";
        if (!bad.empty())
            fail("the one launch, upw " + std::to_string(upw) +
                 ", differs from the late split launches in" + bad);
        else
            std::printf("ok   %s, late one launch upw %d: byte-identical to the late split "
                        "launches\n", c.what, upw);
    }
    {
        Outputs o;
        r4d_hc_read_pin_auto("1");
        rc = run(c, in, 0, 0, o);
        r4d_hc_read_pin_auto(nullptr);
        ++cases;
        /* The built-in rule under the late norm: the split launches below eight rows. */
        const char* aw = M < 8 ? "hc_read_a_late_kernel" : "hc_one_tile_late_kernel";
        std::string bad = rc == RAD_OK ? diff_all(late, o) : std::string(" (refused)");
        if (!has(kernels, aw)) bad += " (ran " + kernels + ")";
        if (!bad.empty()) fail("RADIANCE_HC_AUTO=1 differs from the late split launches in" + bad);
        else std::printf("ok   %s, late under RADIANCE_HC_AUTO=1 (%s): byte-identical\n", c.what, aw);
    }
    /* The one launch with the guard pages before every buffer, then 16 blocks at once, jittered. */
    for (int pass = 0; pass < 2; ++pass) {
        Outputs o;
        g_guard_before = pass == 0;
        emu_resident = pass == 1 ? 16 : 0;
        emu_jitter_us = pass == 1 ? 50 : 0;
        rc = run(c, in, 1, upws[0], o);
        g_guard_before = false;
        emu_resident = 0;
        emu_jitter_us = 0;
        ++cases;
        std::string bad = rc == RAD_OK ? diff_all(late, o) : std::string(" (refused)");
        if (grids != 1 || !has(kernel, one)) bad += " (ran " + kernels + ")";
        const char* how = pass == 0 ? "guard pages before every buffer" : "16 blocks at once, jittered";
        if (!bad.empty()) fail(std::string("the one launch, ") + how + ", differs in" + bad);
        else std::printf("ok   %s, late one launch, %s: byte-identical\n", c.what, how);
    }
    /* A row range: a read inside it takes the late bytes in every form and runs late kernels, one
     * outside it the plain bytes and plain kernels (the split launches, the one launch, and AUTO's
     * own table: below eight rows it takes the split launches only for a late read). */
    for (const char* spec : { "1-7", "8-64" }) {
        r4d_hc_read_pin_late_spec(spec);
        const bool inside = spec[0] == '1' ? M <= 7 : M >= 8;
        const Outputs& want = inside ? late : ref;
        const char* k_split = inside ? (tiled ? "hc_down_late_kernel" : "hc_read_a_late_kernel")
                                     : (tiled ? "hc_norm_scale" : "hc_read_a_kernel");
        const char* k_one   = inside ? one : (tiled ? "hc_one_tile_kernel" : "hc_one_row_kernel");
        const char* k_auto  = inside ? (tiled ? "hc_one_tile_late_kernel" : "hc_read_a_late_kernel")
                            : tiled  ? "hc_one_tile_kernel"
                            : M <= 2 ? "hc_one_row_kernel<2" : "hc_read_a_kernel";
        struct Form { int launch, upw; bool autorule; const char* kern; const char* name; };
        const Form forms[] = { { 0, 0, false, k_split, "the split launches" },
                               { 1, upws[0], false, k_one, "the one launch" },
                               { 0, 0, true, k_auto, "RADIANCE_HC_AUTO=1" } };
        for (const Form& f : forms) {
            Outputs o;
            if (f.autorule) r4d_hc_read_pin_auto("1");
            rc = run(c, in, f.launch, f.upw, o);
            if (f.autorule) r4d_hc_read_pin_auto(nullptr);
            ++cases;
            std::string bad = rc == RAD_OK ? diff_all(want, o) : std::string(" (refused)");
            if (!has(kernels, f.kern) || (!inside && has(kernels, "late")))
                bad += " (ran " + kernels + ")";
            if (!bad.empty())
                fail(std::string("RADIANCE_HC_LATE_NORM=") + spec + ", " + f.name + ": not the " +
                     (inside ? "late" : "plain") + " bytes or kernels:" + bad);
            else
                std::printf("ok   %s, RADIANCE_HC_LATE_NORM=%s, %s: the %s bytes\n", c.what, spec,
                            f.name, inside ? "late" : "plain");
        }
    }
    r4d_hc_read_pin_late(1);
    /* The fast form has no late form: under the switch it is still the default's bytes. */
    if (!tiled) {
        Outputs o;
        rc = run(c, in, 2, 0, o);
        ++cases;
        const bool fast = grids == 1 && has(kernel, "hc_one_fast_kernel");
        std::string bad = rc == RAD_OK ? diff_all(ref, o) : std::string(" (refused)");
        if (fast && !bad.empty())
            fail("the fast form under the switch differs from the default in" + bad);
        else std::printf("ok   %s, the fast form under the switch: %s\n", c.what,
                         fast ? "the default's bytes" : "declined");
    }
    r4d_hc_read_pin_late(-1);

    /* Both against the f64 read, within the bound. */
    const long long dld = r4d_hc8::row_bytes(HN, r4d_hc8::down_group(HN));
    const long long uld = r4d_hc8::row_bytes(lr, r4d_hc8::up_group(lr));
    const r4d_hcb::Read m = r4d_hcb::model(in.h.data(), hp, in.w.data(), in.down.data(), dld,
                                           in.up.data(), uld, c.inject ? in.injw.data() : nullptr,
                                           M, n, hc, lr, 1e-6, 1.0, tiled);
    ++cases;
    const r4d_hcb::Fit fd0 = r4d_hcb::fit(m.d, ref.d.data(), M, lr, lr);
    const r4d_hcb::Fit fd1 = r4d_hcb::fit(m.d, late.d.data(), M, lr, lr);
    const r4d_hcb::Fit fx0 = r4d_hcb::fit(m.x, ref.x.data(), M, n, xp);
    const r4d_hcb::Fit fx1 = r4d_hcb::fit(m.x, late.x.data(), M, n, xp);
    r4d_hcb::Fit fg0, fg1;
    if (c.inject) {
        fg0 = r4d_hcb::fit(m.g, ref.inj.data(), M, hc, hc);
        fg1 = r4d_hcb::fit(m.g, late.inj.data(), M, hc, hc);
    }
    std::string bad;
    const std::pair<const char*, const r4d_hcb::Fit*> fits[] = {
        { "default d", &fd0 }, { "late d", &fd1 }, { "default x", &fx0 }, { "late x", &fx1 },
        { "default gains", &fg0 }, { "late gains", &fg1 } };
    for (const auto& [nm, f] : fits) {
        if (f->over > 0 || !f->finite || f->max_w > 1.0)
            bad += std::string(" ") + nm + ": " + std::to_string(f->over) + " of " +
                   std::to_string(f->n) + " past the bound (largest " + std::to_string(f->max_b) +
                   " of it)" + (f->finite ? "" : ", non-finite");
    }
    /* The late form no worse than the default by relative L2 (the same model's errors). */
    if (fd1.rel_l2 > 1.5 * fd0.rel_l2 + 1e-7)
        bad += " late d's relative L2 " + std::to_string(fd1.rel_l2) + " against " +
               std::to_string(fd0.rel_l2);
    if (fx1.rel_l2 > 1.5 * fx0.rel_l2 + 1e-7)
        bad += " late x's relative L2 " + std::to_string(fx1.rel_l2) + " against " +
               std::to_string(fx0.rel_l2);
    const r4d_hcb::Diff dd = r4d_hcb::diff(m.d, ref.d.data(), late.d.data(), M, lr, lr);
    const r4d_hcb::Diff dx = r4d_hcb::diff(m.x, ref.x.data(), late.x.data(), M, n, xp);
    if (!bad.empty()) {
        fail("against the f64 read:" + bad);
    } else {
        std::printf("ok   %s, within the bound of the f64 read (largest error / bound: d %.3f "
                    "default %.3f late, x %.3f / %.3f, gains %.3f / %.3f; relative L2 d %.2e / "
                    "%.2e, x %.2e / %.2e)\n",
                    c.what, fd0.max_b, fd1.max_b, fx0.max_b, fx1.max_b, fg0.max_b, fg1.max_b,
                    fd0.rel_l2, fd1.rel_l2, fx0.rel_l2, fx1.rel_l2);
    }
    std::printf("     late - default: d max |diff| %.3e (%.2e of |d*| + bound), rel L2 %.2e, "
                "%lld of %lld differ; x max |diff| %.3e (%.2e), rel L2 %.2e, %lld of %lld differ\n",
                dd.max_abs, dd.max_rel, dd.rel_l2, dd.differ, M * lr, dx.max_abs, dx.max_rel,
                dx.rel_l2, dx.differ, M * n);
}

/* A malformed RADIANCE_HC_LATE_NORM is off: the plain kernels and bytes. */
void check_late_malformed() {
    const Case c = { "n 512 hc 4, 4 rows", 512, 4, 320, 4, 1, 1, 1, 1, 0, 0, 0 };
    Inputs in = make_inputs(c, true);
    Outputs ref;
    r4d_hc_read_pin_late(0);
    const int rc0 = run(c, in, 0, 0, ref);
    for (const char* spec : { "7-1", "0-7", "1-65", "4", "x", "1-7x", "-7", "1-", "" }) {
        Outputs o;
        r4d_hc_read_pin_late_spec(spec);
        const int rc1 = run(c, in, 0, 0, o);
        ++cases;
        std::string bad = rc0 == RAD_OK && rc1 == RAD_OK ? diff_all(ref, o) : std::string(" (refused)");
        if (has(kernels, "late")) bad += " (ran " + kernels + ")";
        if (!bad.empty()) {
            ++fails;
            std::printf("FAIL RADIANCE_HC_LATE_NORM=\"%s\" is not off:%s\n", spec, bad.c_str());
        } else {
            std::printf("ok   RADIANCE_HC_LATE_NORM=\"%s\": off (the plain kernels and bytes)\n", spec);
        }
    }
    r4d_hc_read_pin_late(-1);
}

/* A read the late forms do not take (n not whole 512-code steps a stream) keeps the default's
 * kernels and bytes under the switch. */
void check_late_declined(const Case& c) {
    Inputs in = make_inputs(c, true);
    Outputs ref, o;
    r4d_hc_read_pin_late(0);
    const int rc0 = run(c, in, 0, 0, ref);
    r4d_hc_read_pin_late(1);
    const int rc1 = run(c, in, 0, 0, o);
    const std::string k1 = kernels;
    r4d_hc_read_pin_late(-1);
    ++cases;
    std::string bad = rc0 == RAD_OK && rc1 == RAD_OK ? diff_all(ref, o) : std::string(" (refused)");
    if (has(k1, "late")) bad += " (ran " + k1 + ")";
    if (!bad.empty()) {
        ++fails;
        std::printf("FAIL %s, late norm declined: differs in%s\n", c.what, bad.c_str());
    } else {
        std::printf("ok   %s, late norm declined: the default's kernels and bytes\n", c.what);
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    /* Every case but check_late's runs the default forms, whatever the environment says. */
    r4d_hc_read_pin_late(0);
    /* Qwen3.8-Flash-Next's connections at decode, as qwen4exp_fp8 declares them: the attention-side
     * read (int8 codes), the MoE-side read (int8 codes and the rotated E4M3 twin), the final mixer
     * (no gains, no codes). 4 rows is one user at three drafts, 1 an MTP draft pass at one user,
     * 8 an MTP draft pass at eight users, 32 eight users. */
    check({ "flash-next attn read, 4 rows", 2560, 4, 320, 4, 1, 1, 0, 1, 0, 0, 0 }, { 0, 1, 2, 4 });
    check({ "flash-next ffn read, 4 rows", 2560, 4, 320, 4, 1, 1, 1, 1, 0, 0, 64 }, { 0 });
    check({ "flash-next ffn read, 1 row", 2560, 4, 320, 1, 1, 1, 1, 1, 0, 0, 0 }, { 0, 1 });
    check({ "flash-next mixer, 1 row", 2560, 4, 320, 1, 0, 0, 0, 0, 0, 0, 0 }, { 0 });
    check({ "flash-next ffn read, 8 rows", 2560, 4, 320, 8, 1, 1, 1, 1, 0, 0, 0 }, { 0 });
    /* The first tiled case of r4d_selftest's hc_read_one, where the card trapped (2026-10-25). */
    check({ "flash-next attn read, 8 rows", 2560, 4, 320, 8, 1, 1, 0, 1, 0, 0, 0 }, { 0 }, false);
    check({ "flash-next attn read, 32 rows", 2560, 4, 320, 32, 1, 1, 0, 1, 0, 0, 0 }, { 0 }, false);
    check({ "flash-next ffn read, 32 rows", 2560, 4, 320, 32, 1, 1, 1, 1, 0, 0, 4096 }, { 0 }, false);
    check({ "flash-next mixer, 32 rows", 2560, 4, 320, 32, 0, 0, 0, 0, 0, 0, 0 }, { 0 }, false);

    /* Narrower streams: every per-row count, pitched rows, E4M3 codes, hc 2 (32 channels a pass). */
    for (long long rows : { 2, 3, 5, 7 })
        check({ "n 512 hc 4 pitched, per-row", 512, 4, 320, rows, 1, 1, 1, 0, 8, 24, 0 }, { 0, 1, 2 });
    check({ "n 512 hc 2, 3 rows", 512, 2, 320, 3, 1, 1, 0, 1, 0, 0, 0 }, { 0, 1, 2 });
    check({ "n 1024 hc 2, 6 rows, codes only", 1024, 2, 320, 6, 0, 1, 0, 0, 0, 0, 0 }, { 0 });
    /* The tiles: 32-row (8..32 rows) and 64-row (33..64), rows a multiple of the finisher's rows a
     * wave so the split launches' own finisher runs here (see the kernel's note on dead rows). */
    for (long long rows : { 12, 16, 40, 48, 64 })
        check({ "n 512 hc 4 pitched, tiled", 512, 4, 320, rows, 1, 1, 1, 1, 8, 24, 0 }, { 0 });
    check({ "n 1024 hc 2, 16 rows", 1024, 2, 320, 16, 1, 1, 1, 0, 0, 0, 0 }, { 0 });
    check({ "n 512 hc 4, 24 rows, no gains", 512, 4, 320, 24, 0, 1, 0, 1, 0, 0, 0 }, { 0 });

    /* Reads the one launch does not take run the split launches. */
    check({ "lowrank 256 (declined)", 512, 4, 256, 4, 1, 1, 0, 1, 0, 0, 0 }, { 0 });
    check({ "hc 3 (declined)", 512, 3, 320, 4, 1, 1, 0, 1, 0, 0, 0 }, { 0 });
    check({ "65 rows (declined)", 512, 4, 320, 65, 1, 1, 0, 1, 0, 0, 0 }, { 0 }, false);

    /* The fast form's chunked N at other stream widths: 8 steps (four 1024-element chunks), 12
     * (six), and a width past its 20 steps, which it declines. */
    check({ "n 1024 hc 4, 4 rows (four chunks)", 1024, 4, 320, 4, 1, 1, 1, 1, 0, 0, 0 }, { 0 });
    check({ "n 1536 hc 4 pitched, 5 rows (six chunks)", 1536, 4, 320, 5, 1, 1, 0, 0, 8, 8, 0 }, { 0 });
    check({ "n 3072 hc 4, 2 rows (fast declined)", 3072, 4, 320, 2, 1, 1, 0, 1, 0, 0, 0 }, { 0 });

    check_auto();

    /* MAINLOBE hcnorm: the late norm at every per-row count and at the 8- and 32-row tiles, both
     * connection kinds (attention-side: int8 codes; MoE-side: int8 and rotated codes), the final
     * mixer, hc 2, pitched rows, a wider band, and a tiled shape whose K chunks cross a stream
     * boundary (n 1024 hc 4: chunks of 192). Flash-Next's own chunks (448 of 2560) cross three. */
    for (long long rows : { 1, 2, 3, 4, 5, 6, 7, 8, 32 }) {
        check_late({ "flash-next attn read", 2560, 4, 320, rows, 1, 1, 0, 1, 0, 0, 0 });
        check_late({ "flash-next ffn read", 2560, 4, 320, rows, 1, 1, 1, 1, 0, 0, 0 });
    }
    check_late({ "flash-next mixer, 1 row", 2560, 4, 320, 1, 0, 0, 0, 0, 0, 0, 0 });
    check_late({ "flash-next mixer, 32 rows", 2560, 4, 320, 32, 0, 0, 0, 0, 0, 0, 0 });
    check_late({ "n 512 hc 2 pitched, 3 rows", 512, 2, 320, 3, 1, 1, 0, 1, 8, 24, 0 });
    check_late({ "n 1024 hc 4 pitched, 16 rows, chunks crossing", 1024, 4, 320, 16, 1, 1, 1, 0, 8, 24,
                 0 });
    check_late({ "n 1024 hc 4, 4 rows, band 64", 1024, 4, 320, 4, 1, 1, 1, 1, 0, 0, 64 });
    check_late_declined({ "n 640 hc 4, 4 rows", 640, 4, 320, 4, 1, 1, 0, 1, 0, 0, 0 });
    check_late_declined({ "n 640 hc 4, 16 rows", 640, 4, 320, 16, 1, 1, 0, 1, 0, 0, 0 });
    check_late_malformed();

    std::printf("%s: %d case(s), %d failure(s)\n", fails ? "FAIL" : "PASS", cases, fails);
    return fails ? 1 : 0;
}
