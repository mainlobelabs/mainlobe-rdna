/* ar_gemm_hc_write (MAINLOBE, r4d_gemm_fp8a8.hip's ARHC tile): the device source run by the
 * emulator, two ranks, against
 *
 *   the unfused chain   gemm_i8a8_nt_m16 (the same source, emulated) on each rank, then the
 *                       all-reduce's bf16 sum and hc_write's arithmetic on the host: sum bf16 must
 *                       equal it byte for byte, y and every stream of h;
 *   a host model        of the tile's f32 accumulators (int8 products summed exactly per 128-K
 *                       block, folded as raw * (w_scale * a_scale) in block order), first checked
 *                       against the emulated GEMM's bf16 store, then summed across the ranks and
 *                       rounded once: sum f32 must equal it byte for byte;
 *
 * and both ranks must leave identical y and h (the residual stream is replicated).
 *
 * The emulator runs blocks one after another on one thread, so the handshake cannot be
 * concurrent. Each launch runs rank 1 first with its own flags pre-raised (its pushes land in rank
 * 0's mailbox; its result is discarded), then rank 0 (which finds rank 1's flags and data), then
 * rank 1 again from its saved counters and stream (now finding rank 0's). The instance (mailboxes,
 * flags, counters) persists across cases, so consecutive launches alternate slots as on a card. */
#include "rad_abi.h"
#include "r4d.h"
#include "r4d_fp8_frag.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) { ++fails; std::printf("FAIL %s\n", what); }
}

uint64_t rs = 0x243F6A8885A308D3ull;
uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
float urand(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() >> 40) * (1.0f / 16777216.0f); }

float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
/* f32 -> bf16 round to nearest even (the GEMM's store). */
uint16_t rne(float f) { const uint32_t u = fbits(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }
/* (__hip_bfloat16) rounding: as rne, a NaN quieted (the all-reduce's store). */
uint16_t rne_nan(float f) {
    const uint32_t u = fbits(f);
    if (f != f) return (uint16_t)((u | 0x400000u) >> 16);
    return rne(f);
}
/* hc_write's pack: round half away from zero. */
uint16_t away(float f) { return (uint16_t)((fbits(f) + 0x8000u) >> 16); }

struct Rank {
    std::vector<int8_t>   w;        /* row-major [N][K] */
    std::vector<uint8_t>  wst;      /* stored: fragment order */
    std::vector<uint16_t> ws;       /* row-major [N][nkb] */
    std::vector<uint16_t> wsst;     /* stored: tile-major [N/16][nkb][16] */
    std::vector<int8_t>   a;        /* [M][K] */
    std::vector<float>    as;       /* [M][nkb] */
    std::vector<float>    acc;      /* host model: [M][N] f32 */
};

/* The instance: two mailboxes of two slots, flags and counters per rank. */
constexpr unsigned kNbw = 512;
constexpr long kSlot16 = 1L << 16;   /* 1 MiB a slot */
struct Inst {
    std::vector<uint8_t> box[2];
    std::vector<unsigned> flags[2], ctr[2];
    Inst() {
        for (int r = 0; r < 2; ++r) {
            box[r].assign((size_t)(2 * kSlot16 * 16), 0);
            flags[r].assign(kNbw, 0u);
            ctr[r].assign(2 * kNbw + 32, 0u);
        }
    }
};

long P(const void* p) { return (long)(uintptr_t)p; }

void make_rank(Rank& R, int M, int K, int N) {
    const int nkb = K / 128;
    R.w.resize((size_t)N * K);
    for (auto& v : R.w) v = (int8_t)((int)(rnd() % 255) - 127);
    R.ws.resize((size_t)N * nkb);
    for (auto& v : R.ws) v = rne(urand(0.0005f, 0.02f));
    R.a.resize((size_t)M * K);
    for (auto& v : R.a) v = (int8_t)((int)(rnd() % 255) - 127);
    R.as.resize((size_t)M * nkb);
    for (auto& v : R.as) v = urand(0.002f, 0.08f);
    /* Stored forms (r4d_fp8_layout.cpp's i8 relayout). */
    R.wst.assign((size_t)N * K, 0);
    int64_t at = 0;
    for (int64_t rt = 0; rt < N / 16; ++rt)
        for (int64_t ks = 0; ks < K / r4d_fp8::kSuperK; ++ks)
            for (int lane = 0; lane < r4d_fp8::kTileBytes / r4d_fp8::kLaneBytes; ++lane)
                for (int t = 0; t < r4d_fp8::kLaneBytes / 8; ++t, at += 8) {
                    int64_t row, k;
                    r4d_fp8::frag_src(rt, ks, lane, t, 0, &row, &k);
                    std::memcpy(R.wst.data() + at, R.w.data() + row * K + k, 8);
                }
    R.wsst.assign((size_t)N * nkb, 0);
    for (int r = 0; r < N; ++r)
        for (int kb = 0; kb < nkb; ++kb) R.wsst[((size_t)(r / 16) * nkb + kb) * 16 + r % 16] = R.ws[(size_t)r * nkb + kb];
    /* The tile's accumulators: exact int per 128-K block, folded in block order. */
    R.acc.assign((size_t)M * N, 0.0f);
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float out = 0.0f;
            for (int kb = 0; kb < nkb; ++kb) {
                int32_t raw = 0;
                for (int k = kb * 128; k < kb * 128 + 128; ++k)
                    raw += (int32_t)R.w[(size_t)n * K + k] * (int32_t)R.a[(size_t)m * K + k];
                const float sc = bf2f(R.ws[(size_t)n * nkb + kb]) * R.as[(size_t)m * nkb + kb];
                const float pr = (float)raw * sc;
                out = out + pr;
            }
            R.acc[(size_t)m * N + n] = out;
        }
}

int fused(Inst& I, int r, Rank& R, std::vector<uint16_t>& y, std::vector<uint16_t>& inj,
          std::vector<uint16_t>& h, int M, int K, int N, int hc, long irow, long hrow, int wire32) {
    const int p = 1 - r;
    return r4d_ar_gemm_hc_write(P(R.a.data()), P(R.as.data()), P(R.wst.data()), P(R.wsst.data()),
                                P(y.data()), P(inj.data()), P(h.data()), M, K, N, hc, irow, hrow,
                                0, 0, P(I.box[p].data()), P(I.box[r].data()),
                                P(I.flags[p].data()), P(I.flags[r].data()), P(I.ctr[r].data()),
                                kSlot16, kNbw, (int)kNbw, wire32, 3, 0, 0);
}

void run_case(Inst& I, int M, int K, int N, int hc, int wire32) {
    char tag[160];
    std::snprintf(tag, sizeof tag, "M=%d K=%d N=%d hc=%d sum=%s", M, K, N, hc, wire32 ? "f32" : "bf16");
    Rank R[2];
    for (int r = 0; r < 2; ++r) make_rank(R[r], M, K, N);
    const long irow = hc + 3, hrow = (long)hc * N + 8;
    std::vector<uint16_t> inj((size_t)M * irow), h0((size_t)M * hrow);
    for (auto& v : inj) v = rne(urand(0.05f, 1.95f));
    for (auto& v : h0) v = rne(urand(-4.0f, 4.0f));

    /* ---- the emulated unfused GEMM, held to the host model */
    std::vector<uint16_t> yg[2];
    for (int r = 0; r < 2; ++r) {
        yg[r].assign((size_t)M * N, 0);
        const int e = r4d_gemm_i8a8_nt_m16(P(R[r].a.data()), P(R[r].as.data()), P(R[r].wst.data()),
                                           P(R[r].wsst.data()), P(yg[r].data()), M, K, N, 0, 0, 0, 0,
                                           0, 0, 0);
        check(e == 0, "gemm_i8a8_nt_m16 launches");
        size_t bad = 0;
        for (size_t i = 0; i < yg[r].size(); ++i) bad += yg[r][i] != rne(R[r].acc[i]);
        if (bad) { std::printf("  %s rank %d: %zu GEMM elements differ from the host model\n", tag, r, bad); }
        check(bad == 0, "the host model is the GEMM's accumulator");
    }

    /* ---- the expected chain */
    std::vector<uint16_t> ye((size_t)M * N), he = h0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            const size_t i = (size_t)m * N + n;
            const float v = wire32 ? R[0].acc[i] + R[1].acc[i] : bf2f(yg[0][i]) + bf2f(yg[1][i]);
            ye[i] = rne_nan(v);
            const float yv = bf2f(ye[i]);
            for (int c = 0; c < hc; ++c) {
                uint16_t& hv = he[(size_t)m * hrow + (size_t)c * N + n];
                const float g = bf2f(inj[(size_t)m * irow + c]);
                const float pr = g * yv;
                hv = away(bf2f(hv) + pr);
            }
        }

    /* ---- the fused launch on both ranks (see the header for the order) */
    std::vector<uint16_t> y[2], h[2];
    for (int r = 0; r < 2; ++r) { y[r].assign((size_t)M * N, 0xdead); h[r] = h0; }
    const std::vector<unsigned> ctr1 = I.ctr[1];
    /* Rank 1's flags raised to the values this launch takes, so its first run passes. */
    for (unsigned b = 0; b < kNbw; ++b) I.flags[1][b] = ctr1[b] + 1u;
    int e1 = fused(I, 1, R[1], y[1], inj, h[1], M, K, N, hc, irow, hrow, wire32);
    const int e0 = fused(I, 0, R[0], y[0], inj, h[0], M, K, N, hc, irow, hrow, wire32);
    I.ctr[1] = ctr1;
    h[1] = h0;
    e1 = e1 ? e1 : fused(I, 1, R[1], y[1], inj, h[1], M, K, N, hc, irow, hrow, wire32);
    check(e0 == 0 && e1 == 0, "ar_gemm_hc_write launches");
    if (e0 || e1) { std::printf("  %s: launch codes %d %d\n", tag, e0, e1); return; }

    for (int r = 0; r < 2; ++r) {
        size_t by = 0, bh = 0;
        for (size_t i = 0; i < ye.size(); ++i) by += y[r][i] != ye[i];
        for (int m = 0; m < M; ++m)
            for (long j = 0; j < (long)hc * N; ++j) bh += h[r][(size_t)m * hrow + j] != he[(size_t)m * hrow + j];
        /* The pitch's padding is never written. */
        size_t pad = 0;
        for (int m = 0; m < M; ++m)
            for (long j = (long)hc * N; j < hrow; ++j) pad += h[r][(size_t)m * hrow + j] != h0[(size_t)m * hrow + j];
        if (by || bh || pad)
            std::printf("  %s rank %d: y %zu, h %zu, pad %zu elements differ\n", tag, r, by, bh, pad);
        check(by == 0 && bh == 0 && pad == 0, "fused == the unfused chain (bf16) / the one-rounding model (f32)");
    }
    check(y[0] == y[1] && h[0] == h[1], "both ranks hold the same y and h");

    /* sum f32 against the pair: within bf16 rounding. The pair rounds each partial (half an ulp
     * of each) and the sum; the one-rounding form rounds the sum once. So the two differ by at
     * most half an ulp of each partial plus an ulp of the larger result; relative to y alone the
     * difference can be many ulps where the partials cancel. */
    if (wire32) {
        auto ulp = [](float v) { return v == 0.0f ? std::ldexp(1.0f, -133)
                                                  : std::ldexp(1.0f, std::ilogb(std::fabs(v)) - 7); };
        size_t moved = 0, over = 0;
        double worst = 0.0;
        for (size_t i = 0; i < ye.size(); ++i) {
            const uint16_t pair = rne_nan(bf2f(yg[0][i]) + bf2f(yg[1][i]));
            if (pair == ye[i]) continue;
            ++moved;
            const float a = bf2f(pair), b = bf2f(ye[i]);
            const double d = std::fabs((double)a - (double)b);
            const double bound = 0.5 * ulp(bf2f(yg[0][i])) + 0.5 * ulp(bf2f(yg[1][i])) +
                                 ulp(std::fabs(a) > std::fabs(b) ? a : b);
            if (d > bound) ++over;
            if (d / bound > worst) worst = d / bound;
        }
        std::printf("  %s: one rounding moves %zu of %zu y elements from the pair's, worst %.2f of "
                    "the rounding bound\n", tag, moved, ye.size(), worst);
        check(over == 0, "sum f32 is within bf16 rounding of the pair");
    }
    std::printf("ok   %s\n", tag);
}

}  /* namespace */

int main() {
    Inst inst;
    struct C { int M, K, N, hc; };
    /* The narrow tile's (MW, NT) arms: 4x1 at M <= 16, 8x2 to 32, 16x3/16x4 at N >= 2048, 8x3/8x4
     * below; partial and full token tiles; two and four 128-K scale blocks. */
    const C cases[] = {
        { 1, 256, 256, 4 }, { 4, 256, 256, 4 }, { 16, 256, 256, 2 }, { 13, 256, 512, 4 },
        { 24, 256, 256, 4 }, { 32, 256, 256, 3 }, { 40, 256, 256, 4 }, { 64, 256, 256, 2 },
        { 4, 512, 2048, 4 }, { 20, 512, 2048, 4 }, { 36, 512, 2048, 2 },
    };
    for (int wire32 : { 0, 1 })
        for (const C& c : cases) run_case(inst, c.M, c.K, c.N, c.hc, wire32);
    /* Shapes the tile does not serve are refused before anything launches. */
    {
        std::vector<uint8_t> z(1 << 20);
        const long b = P(z.data());
        check(r4d_ar_gemm_hc_write(b, b, b, b, b, b, b, 4, 384, 256, 4, 4, 1024, 0, 0, b, b, b, b, b,
                                   kSlot16, kNbw, (int)kNbw, 0, 3, 0, 0) < 0, "K not in 256s is refused");
        check(r4d_ar_gemm_hc_write(b, b, b, b, b, b, b, 4, 256, 384, 4, 4, 1536, 0, 0, b, b, b, b, b,
                                   kSlot16, kNbw, (int)kNbw, 0, 3, 0, 0) < 0, "N not in 256s is refused");
        check(r4d_ar_gemm_hc_write(b, b, b, b, b, b, b, 65, 256, 256, 4, 4, 1024, 0, 0, b, b, b, b, b,
                                   kSlot16, kNbw, (int)kNbw, 0, 3, 0, 0) < 0, "M above 64 is refused");
        check(r4d_ar_gemm_hc_write(b, b, b, b, b, b, b, 4, 512, 256, 4, 4, 1024, 0, 0, b, b, b, b, b,
                                   kSlot16, kNbw, (int)kNbw, 0, 3, 0, 0) < 0, "a split-K shape is refused");
        check(r4d_ar_gemm_hc_write(b, b, b, b, b, b, b, 64, 256, 256, 4, 4, 1024, 0, 0, b, b, b, b, b,
                                   16, kNbw, (int)kNbw, 1, 3, 0, 0) < 0, "a mailbox too small is refused");
        check(r4d_ar_gemm_hc_mailbox_bytes(16, 3072, 2560, 0) == 2560L * 16 * 2, "mailbox bytes, bf16");
        check(r4d_ar_gemm_hc_mailbox_bytes(32, 3072, 2560, 1) == 2560L * 32 * 4, "mailbox bytes, f32");
    }
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
