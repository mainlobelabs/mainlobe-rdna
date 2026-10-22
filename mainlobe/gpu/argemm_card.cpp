/* argemm_card.cpp -- MAINLOBE Tier 1b+1c on two cards: libr4d's ar_gemm_hc_write (the out
 * projection with the TP=2 all-reduce and the hc write as its epilogue) launched on both R9700s
 * through the built libr4d.so, held to the unfused pair it replaces, gemm_i8a8_nt_m16 then
 * ar_hc_write, run by the same library on the same inputs.
 *
 *   1. Correctness at Flash-Next's shape (N 2560, K 3072, hc 4) for M in {1, 4, 8, 13, 16, 24,
 *      32, 48, 64}: sum bf16 byte-identical to the pair (y and h); sum f32 within bf16 rounding of
 *      the pair (half an ulp of each rank's partial plus an ulp of the sum); both ranks leave the
 *      same y and h. Over the host mailbox (--p2p off, production) and, when the cards reach each
 *      other, over P2P.
 *   2. Cost: microseconds a launch pair vs fused at M 4, 16 and 32 (both ranks issue the same
 *      sequence, timed by events on each rank's stream; the max of the two ranks is reported).
 *
 * Build (in radiance-mainlobe:fa-build; see mainlobe/gpu-tests.sh):
 *   g++-14 -std=c++20 -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -I/src/abi \
 *     /src/mainlobe/gpu/argemm_card.cpp -L/opt/rocm/lib -lamdhip64 -ldl -lpthread -o /tmp/argemm_card
 * Run: /tmp/argemm_card [path/to/libr4d.so] [dev0 dev1]   (exit 0 = pass)
 */
#include <hip/hip_runtime.h>
#include <dlfcn.h>

#include "rad_abi.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

typedef int  (*LaunchFn)(const RadArgs*, RadStream);
typedef int  (*InitFn)(const RadParam*, int, int, int, void**);
typedef void (*FiniFn)(void*);
LaunchFn g_gemm = nullptr, g_arhc = nullptr, g_fused = nullptr;
InitFn   g_ln_init = nullptr, g_ln_host = nullptr, g_ag_init = nullptr, g_ag_host = nullptr;
FiniFn   g_fini = nullptr;
std::atomic<int> g_fail{0};

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

constexpr int N = 2560, K = 3072, HC = 4, NKB = K / 128, MMAX = 64;

RadTensor t2(void* d, uint32_t dt, int64_t r, int64_t c, int64_t ld = 0) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = ld ? ld : c; t.stride[1] = 1;
    return t;
}
RadParam pint(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam pstr(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

uint64_t g_rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd(uint64_t& s) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
float urand(uint64_t& s, float lo, float hi) { return lo + (hi - lo) * (float)(rnd(s) >> 40) * (1.0f / 16777216.0f); }
uint16_t rne(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }

/* Shared between the two rank threads: the replicated inputs, and each rank's results. */
struct Shared {
    std::vector<uint16_t> inj, h0;
    std::vector<uint16_t> y[2][3], h[2][3];   /* [rank][pair, bf16, f32] at the current M */
    std::vector<uint16_t> part[2];            /* each rank's GEMM partial (the pair's y before the reduce) */
    double us[2][3] = {};
};

/* One rank: its own weight and activation (a K slice of the projection), the shared streams. */
struct Rank {
    int r = 0, dev = 0;
    bool host = true;
    Shared* sh = nullptr;
    void* inst_ln = nullptr;     /* ar_hc_write's */
    void* inst_b = nullptr;      /* ar_gemm_hc_write sum bf16 */
    void* inst_f = nullptr;      /* sum f32 */
    hipStream_t s = nullptr;
    int8_t* a = nullptr; float* as = nullptr; int8_t* w = nullptr; uint16_t* ws = nullptr;
    uint16_t* y = nullptr; uint16_t* inj = nullptr; uint16_t* h = nullptr;
};

int pair(Rank& R, int M) {
    RadParam pg[5] = { pint("M", M), pint("N", N), pint("K", K), pint("group", 128), pstr("dtype", "i8a8") };
    RadTensor tg[5] = { t2(R.a, RAD_I8, M, K), t2(R.as, RAD_F32, M, NKB), t2(R.w, RAD_I8, N, K),
                        t2(R.ws, RAD_BF16, N, NKB), t2(R.y, RAD_BF16, M, N) };
    RadArgs ag{}; ag.t = tg; ag.n_t = 5; ag.p = pg; ag.n_p = 5; ag.rank = R.r; ag.world_size = 2;
    int rc = g_gemm(&ag, (RadStream)R.s);
    if (rc != RAD_OK) return rc;
    RadParam pa[6] = { pint("M", M), pint("n", N), pint("hc", HC), pint("world_size", 2),
                       pstr("dtype", "bf16"), pint("wire", 0) };
    RadTensor ta[3] = { t2(R.y, RAD_BF16, M, N), t2(R.inj, RAD_BF16, M, HC), t2(R.h, RAD_BF16, M, HC * N) };
    RadArgs aa{}; aa.t = ta; aa.n_t = 3; aa.p = pa; aa.n_p = 6; aa.instance = R.inst_ln; aa.rank = R.r; aa.world_size = 2;
    rc = g_arhc(&aa, (RadStream)R.s);
    return rc == RAD_LINK_ENDED ? RAD_OK : rc;
}

int fused(Rank& R, int M, bool f32) {
    RadParam p[8] = { pint("M", M), pint("N", N), pint("K", K), pint("group", 128), pstr("dtype", "i8a8"),
                      pint("hc", HC), pint("world_size", 2), pstr("sum", f32 ? "f32" : "bf16") };
    RadTensor t[7] = { t2(R.a, RAD_I8, M, K), t2(R.as, RAD_F32, M, NKB), t2(R.w, RAD_I8, N, K),
                       t2(R.ws, RAD_BF16, N, NKB), t2(R.y, RAD_BF16, M, N), t2(R.inj, RAD_BF16, M, HC),
                       t2(R.h, RAD_BF16, M, HC * N) };
    RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 8; a.instance = f32 ? R.inst_f : R.inst_b;
    a.rank = R.r; a.world_size = 2;
    return g_fused(&a, (RadStream)R.s);
}

std::atomic<int> g_bar{0};
std::atomic<bool> g_abort{false};
/* A two-thread barrier with a generation; a rank that failed sets g_abort and releases the other. */
void barrier2(int& gen) {
    const int want = 2 * (++gen);
    g_bar.fetch_add(1);
    while (g_bar.load() < want && !g_abort.load()) std::this_thread::yield();
}

void compare(Shared& S, int M, const char* lane);
const char* g_lane = "";

void rank_main(Rank* Rp, const std::vector<int>* Ms, int* rc_out) {
    struct Abort { int* rc; ~Abort() { if (*rc) g_abort = true; } } guard{ rc_out };
    Rank& R = *Rp;
    int gen = 0;
    *rc_out = 0;
    if (hipSetDevice(R.dev) != hipSuccess || hipStreamCreate(&R.s) != hipSuccess) { *rc_out = 2; return; }
    RadParam pl[6] = { pint("world_size", 2), pint("M", MMAX), pint("n", N), pint("hc", HC),
                       pstr("dtype", "bf16"), pint("wire", 0) };
    RadParam pb[8] = { pint("world_size", 2), pint("M", MMAX), pint("N", N), pint("K", K),
                       pint("group", 128), pstr("dtype", "i8a8"), pint("hc", HC), pstr("sum", "bf16") };
    RadParam pf[8] = { pint("world_size", 2), pint("M", MMAX), pint("N", N), pint("K", K),
                       pint("group", 128), pstr("dtype", "i8a8"), pint("hc", HC), pstr("sum", "f32") };
    InitFn li = R.host ? g_ln_host : g_ln_init, gi = R.host ? g_ag_host : g_ag_init;
    if (li(pl, 6, R.r, 2, &R.inst_ln) != RAD_OK || gi(pb, 8, R.r, 2, &R.inst_b) != RAD_OK ||
        gi(pf, 8, R.r, 2, &R.inst_f) != RAD_OK) { *rc_out = 3; return; }

    uint64_t s = 0x1234567ull * (uint64_t)(R.r + 7);
    std::vector<int8_t> a((size_t)MMAX * K), w((size_t)N * K);
    std::vector<float> as((size_t)MMAX * NKB);
    std::vector<uint16_t> ws((size_t)N * NKB);
    for (auto& v : a) v = (int8_t)((int)(rnd(s) % 255) - 127);
    for (auto& v : w) v = (int8_t)((int)(rnd(s) % 255) - 127);
    for (auto& v : as) v = urand(s, 0.002f, 0.08f);
    for (auto& v : ws) v = rne(urand(s, 0.0002f, 0.004f));
    bool ok = hipMalloc(&R.a, a.size()) == hipSuccess && hipMalloc(&R.as, as.size() * 4) == hipSuccess &&
              hipMalloc(&R.w, w.size()) == hipSuccess && hipMalloc(&R.ws, ws.size() * 2) == hipSuccess &&
              hipMalloc(&R.y, (size_t)MMAX * N * 2) == hipSuccess &&
              hipMalloc(&R.inj, (size_t)MMAX * HC * 2) == hipSuccess &&
              hipMalloc(&R.h, (size_t)MMAX * HC * N * 2) == hipSuccess;
    if (!ok) { *rc_out = 4; return; }
    hipMemcpy(R.a, a.data(), a.size(), hipMemcpyHostToDevice);
    hipMemcpy(R.as, as.data(), as.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(R.w, w.data(), w.size(), hipMemcpyHostToDevice);
    hipMemcpy(R.ws, ws.data(), ws.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(R.inj, R.sh->inj.data(), (size_t)MMAX * HC * 2, hipMemcpyHostToDevice);

    for (int M : *Ms) {
        for (int v = 0; v < 3; ++v) {
            hipMemcpy(R.h, R.sh->h0.data(), (size_t)MMAX * HC * N * 2, hipMemcpyHostToDevice);
            hipMemset(R.y, 0xff, (size_t)MMAX * N * 2);
            int rc;
            if (v == 0) {
                /* The partial alone first (for the f32 bound), then the pair. */
                RadParam pg[5] = { pint("M", M), pint("N", N), pint("K", K), pint("group", 128), pstr("dtype", "i8a8") };
                RadTensor tg[5] = { t2(R.a, RAD_I8, M, K), t2(R.as, RAD_F32, M, NKB), t2(R.w, RAD_I8, N, K),
                                    t2(R.ws, RAD_BF16, N, NKB), t2(R.y, RAD_BF16, M, N) };
                RadArgs ag{}; ag.t = tg; ag.n_t = 5; ag.p = pg; ag.n_p = 5;
                rc = g_gemm(&ag, (RadStream)R.s);
                hipStreamSynchronize(R.s);
                R.sh->part[R.r].resize((size_t)M * N);
                hipMemcpy(R.sh->part[R.r].data(), R.y, (size_t)M * N * 2, hipMemcpyDeviceToHost);
                if (rc == RAD_OK) rc = pair(R, M);
            } else {
                rc = fused(R, M, v == 2);
            }
            if (hipStreamSynchronize(R.s) != hipSuccess || rc != RAD_OK) { *rc_out = 10 + v; return; }
            R.sh->y[R.r][v].resize((size_t)M * N);
            R.sh->h[R.r][v].resize((size_t)M * HC * N);
            hipMemcpy(R.sh->y[R.r][v].data(), R.y, (size_t)M * N * 2, hipMemcpyDeviceToHost);
            hipMemcpy(R.sh->h[R.r][v].data(), R.h, (size_t)M * HC * N * 2, hipMemcpyDeviceToHost);
        }
        barrier2(gen);   /* both ranks' results stored: rank 0 compares, rank 1 waits */
        if (R.r == 0) compare(*R.sh, M, g_lane);
        barrier2(gen);
    }
    /* ---- cost */
    for (int M : { 4, 16, 32 }) {
        for (int v = 0; v < 3; ++v) {
            for (int i = 0; i < 20; ++i) (void)(v == 0 ? pair(R, M) : fused(R, M, v == 2));
            hipStreamSynchronize(R.s);
            barrier2(gen);
            hipEvent_t e0, e1;
            hipEventCreate(&e0); hipEventCreate(&e1);
            const int it = 400;
            hipEventRecord(e0, R.s);
            for (int i = 0; i < it; ++i) (void)(v == 0 ? pair(R, M) : fused(R, M, v == 2));
            hipEventRecord(e1, R.s);
            hipEventSynchronize(e1);
            float ms = 0;
            hipEventElapsedTime(&ms, e0, e1);
            R.sh->us[R.r][v] = 1000.0 * ms / it;
            hipEventDestroy(e0); hipEventDestroy(e1);
            barrier2(gen);
        }
        if (R.r == 0) {
            const Shared& S = *R.sh;
            const double up = std::max(S.us[0][0], S.us[1][0]), ub = std::max(S.us[0][1], S.us[1][1]),
                         uf = std::max(S.us[0][2], S.us[1][2]);
            std::printf("cost %s M=%d: pair %.2f us, fused bf16 %.2f us (%+.2f), fused f32 %.2f us (%+.2f)\n",
                        g_lane, M, up, ub, ub - up, uf, uf - up);
        }
        barrier2(gen);
    }
    g_fini(R.inst_ln); g_fini(R.inst_b); g_fini(R.inst_f);
    for (void* p : { (void*)R.a, (void*)R.as, (void*)R.w, (void*)R.ws, (void*)R.y, (void*)R.inj, (void*)R.h })
        if (p) hipFree(p);
}

double ulp(float v) { return v == 0.0f ? std::ldexp(1.0, -133) : std::ldexp(1.0, std::ilogb(std::fabs(v)) - 7); }

void compare(Shared& S, int M, const char* lane) {
    char tag[96];
    std::snprintf(tag, sizeof tag, "%s M=%d", lane, M);
    for (int r = 0; r < 2; ++r) {
        check(S.y[r][1] == S.y[r][0] && S.h[r][1] == S.h[r][0],
              std::string(tag) + ": sum bf16 is byte-identical to gemm_i8a8_nt_m16 + ar_hc_write (rank " + std::to_string(r) + ")");
    }
    for (int v = 0; v < 3; ++v)
        check(S.y[0][v] == S.y[1][v] && S.h[0][v] == S.h[1][v],
              std::string(tag) + ": both ranks hold the same y and h (" + (v == 0 ? "pair" : v == 1 ? "bf16" : "f32") + ")");
    size_t moved = 0, over = 0;
    for (size_t i = 0; i < S.y[0][2].size(); ++i) {
        const float a = bf2f(S.y[0][0][i]), b = bf2f(S.y[0][2][i]);
        if (S.y[0][0][i] == S.y[0][2][i]) continue;
        ++moved;
        const double bound = 0.5 * ulp(bf2f(S.part[0][i])) + 0.5 * ulp(bf2f(S.part[1][i])) +
                             ulp(std::fabs(a) > std::fabs(b) ? a : b);
        if (std::fabs((double)a - (double)b) > bound) ++over;
    }
    check(over == 0, std::string(tag) + ": sum f32 within bf16 rounding of the pair (" + std::to_string(moved) +
                         " of " + std::to_string(S.y[0][2].size()) + " y elements moved)");
}

}  /* namespace */

int main(int argc, char** argv) {
    const char* so = argc > 1 ? argv[1] : "/build/radiance_home/kernels/libr4d.so";
    const int d0 = argc > 3 ? std::atoi(argv[2]) : 0, d1 = argc > 3 ? std::atoi(argv[3]) : 1;
    void* lib = dlopen(so, RTLD_NOW | RTLD_LOCAL);
    if (!lib) { std::printf("cannot load %s: %s\n", so, dlerror()); return 2; }
    g_gemm = (LaunchFn)dlsym(lib, "r4d_rad_gemm_i8a8_m16");
    g_arhc = (LaunchFn)dlsym(lib, "r4d_rad_ar_hc_write");
    g_fused = (LaunchFn)dlsym(lib, "r4d_rad_ar_gemm_hc_write");
    g_ln_init = (InitFn)dlsym(lib, "r4d_rad_ar_ln_init");
    g_ln_host = (InitFn)dlsym(lib, "r4d_rad_ar_ln_host_init");
    g_ag_init = (InitFn)dlsym(lib, "r4d_rad_ar_gemm_hc_init");
    g_ag_host = (InitFn)dlsym(lib, "r4d_rad_ar_gemm_hc_host_init");
    g_fini = (FiniFn)dlsym(lib, "r4d_rad_ar_fini");
    if (!g_gemm || !g_arhc || !g_fused || !g_ln_init || !g_ln_host || !g_ag_init || !g_ag_host || !g_fini) {
        std::printf("%s lacks ar_gemm_hc_write or its neighbours\n", so);
        return 2;
    }
    int ndev = 0;
    hipGetDeviceCount(&ndev);
    if (ndev < 2) { std::printf("needs two cards, found %d\n", ndev); return 2; }
    for (int d : { d0, d1 }) {
        hipDeviceProp_t p{};
        hipGetDeviceProperties(&p, d);
        std::printf("device %d: %s (%s)\n", d, p.name, p.gcnArchName);
    }
    int can01 = 0, can10 = 0;
    hipDeviceCanAccessPeer(&can01, d0, d1);
    hipDeviceCanAccessPeer(&can10, d1, d0);

    const std::vector<int> Ms = { 1, 4, 8, 13, 16, 24, 32, 48, 64 };
    for (int lane = 0; lane < 2; ++lane) {
        const bool host = lane == 0;
        if (!host && !(can01 && can10)) { std::printf("skip P2P: the cards report no peer access\n"); continue; }
        const char* lname = host ? "host mailbox" : "P2P";
        Shared S;
        uint64_t s = 0xfeedfaceull;
        S.inj.resize((size_t)MMAX * HC);
        S.h0.resize((size_t)MMAX * HC * N);
        for (auto& v : S.inj) v = rne(urand(s, 0.05f, 1.95f));
        for (auto& v : S.h0) v = rne(urand(s, -4.0f, 4.0f));
        Rank R[2];
        int rc[2] = { 0, 0 };
        g_bar = 0;
        g_abort = false;
        g_lane = lname;
        for (int r = 0; r < 2; ++r) { R[r].r = r; R[r].dev = r ? d1 : d0; R[r].host = host; R[r].sh = &S; }
        std::thread t0(rank_main, &R[0], &Ms, &rc[0]), t1(rank_main, &R[1], &Ms, &rc[1]);
        t0.join(); t1.join();
        check(rc[0] == 0 && rc[1] == 0, std::string(lname) + ": every launch ran (codes " +
                                            std::to_string(rc[0]) + ", " + std::to_string(rc[1]) + ")");
    }
    std::printf("%s: %d failure(s)\n", g_fail ? "FAIL" : "PASS", g_fail.load());
    return g_fail ? 1 : 0;
}
