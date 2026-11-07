/* gemm_i6a8_nt_m16 and gemm_i6a8_tiled (MAINLOBE W6A8, r4d_gemm_fp8a8.hip's W6 instantiations):
 * the device source run by the emulator, the weight stored through libr4d's own i6 relayout hook
 * (r4d_fp8_layout.cpp), against
 *
 *   a host reference   the container's planes as they decode -- the i6 codes read off the canonical
 *                      bit stream, value = code * scale -- multiplied the way the int8 path rounds:
 *                      per 128-K block the exact integer sum of code * a, folded into an f32
 *                      accumulator in block order, as (float)sum * (w_scale * a_scale) on the
 *                      narrow tile and fmaf(sum, a_scale * w_scale, acc) on the prefill tile, then
 *                      one bf16 rounding. Byte for byte, on every unsplit launch;
 *   the int8 kernels   gemm_i8a8_nt_m16 / gemm_i8a8_tiled (the same source, emulated) over the codes
 *                      widened to int8, stored through the int8 hook: byte for byte on every launch,
 *                      split-K included. This is the claim the format rests on: each stored byte is
 *                      four times its code and the fold takes a quarter of the scale, both exact, so
 *                      W6A8 is the int8 path with only the weight's bytes changed.
 *
 * The hook's inverse must give the canonical plane back, the i6 scale plane must be the int8 one's
 * bytes, and a split launch must stay within rounding of the reference. Codes cover the full range,
 * -32 and 31 included; activations are any int8. */
#include "rad_abi.h"
#include "r4d.h"
#include "r4d_plugin.h"
#include "r4d_i6_frag.h"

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

uint64_t rs = 0x9E3779B97F4A7C15ull;
uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
float urand(float lo, float hi) { return lo + (hi - lo) * (float)(rnd() >> 40) * (1.0f / 16777216.0f); }

float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
/* f32 -> bf16 round to nearest even (the GEMMs' store). */
uint16_t rne(float f) { const uint32_t u = fbits(f); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

long P(const void* p) { return (long)(uintptr_t)p; }

RadParam pi(const char* k, long long v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; }
RadParam ps(const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; }

RadTensor plane(void* data, uint32_t dt, int64_t rows, int64_t cols) {
    RadTensor t{};
    t.data = data; t.dtype = dt; t.rank = 2;
    t.shape[0] = rows; t.shape[1] = cols; t.stride[0] = cols; t.stride[1] = 1;
    return t;
}

/* One weight in both forms, its activation, and the stored planes. */
struct Fix {
    int M = 0, K = 0, N = 0, nkb = 0;
    std::vector<int8_t>   s;        /* the codes, [N][K], -32..31 */
    std::vector<uint8_t>  canon;    /* the container's i6 plane: [N][K*6/8] bit stream */
    std::vector<uint16_t> ws;       /* bf16 [N][nkb] */
    std::vector<int8_t>   a;        /* [M][K] */
    std::vector<float>    as;       /* [M][nkb] */
    std::vector<uint8_t>  w6, ws6;  /* stored by the i6 hook: tiles, tile-major scales */
    std::vector<uint8_t>  w8, ws8;  /* the widened codes stored by the int8 hook */
};

int relayout(bool six, int operand, Fix& f, std::vector<uint8_t>* out) {
    const RadParam kp[] = { pi("N", f.N), pi("K", f.K), pi("group", 128), ps("dtype", six ? "i6a8" : "i8a8") };
    RadEncoding enc = rad_enc_affine(six ? RAD_I6 : RAD_I8, RAD_BF16, 1, 128);
    const int sel = operand == 2 ? 0 : 1;
    RadTensor pl = operand == 2 ? plane(six ? (void*)f.canon.data() : (void*)f.s.data(),
                                        six ? RAD_I6 : RAD_I8, f.N, f.K)
                                : plane(f.ws.data(), RAD_BF16, f.N, f.nkb);
    RadLayout L{};
    int rc = six ? r4d_rad_layout_i6_block(kp, 4, operand, &enc, &sel, &pl, 1, &L)
                 : r4d_rad_layout_i8_block(kp, 4, operand, &enc, &sel, &pl, 1, &L);
    if (rc != RAD_OK) return rc;
    out->assign((size_t)L.bytes, 0xA5);
    rc = six ? r4d_rad_relayout_i6_block(kp, 4, operand, &enc, &sel, &pl, 1, out->data(), L.bytes)
             : r4d_rad_relayout_i8_block(kp, 4, operand, &enc, &sel, &pl, 1, out->data(), L.bytes);
    if (rc != RAD_OK || !six) return rc;
    /* ...and back */
    const RadEncoding e6 = enc;
    std::vector<uint8_t> back(operand == 2 ? f.canon.size() : f.ws.size() * 2, 0x5A);
    RadTensor bp = operand == 2 ? plane(back.data(), RAD_I6, f.N, f.K)
                                : plane(back.data(), RAD_BF16, f.N, f.nkb);
    rc = r4d_rad_unrelayout_i6_block(kp, 4, operand, &e6, &sel, out->data(), L.bytes, &bp, 1);
    if (rc != RAD_OK) return rc;
    const bool same = operand == 2 ? back == f.canon
                                   : std::memcmp(back.data(), f.ws.data(), back.size()) == 0;
    check(same, "the i6 hook's inverse gives the canonical plane back");
    return RAD_OK;
}

void make(Fix& f, int M, int K, int N) {
    f.M = M; f.K = K; f.N = N; f.nkb = K / 128;
    f.s.resize((size_t)N * K);
    for (size_t i = 0; i < f.s.size(); ++i) {
        const uint64_t r = rnd();
        /* every code, with the two extremes over-represented */
        f.s[i] = (r & 15) == 0 ? (int8_t)-32 : (r & 15) == 1 ? (int8_t)31 : (int8_t)((int)((r >> 8) % 64) - 32);
    }
    const int64_t rowb = rad_enc_row_bytes(RAD_I6, K);
    f.canon.assign((size_t)(N * rowb), 0);
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k)
            rad_store_bits(f.canon.data() + n * rowb, 6, k, (uint32_t)f.s[(size_t)n * K + k] & 63u);
    f.ws.resize((size_t)N * f.nkb);
    for (auto& v : f.ws) v = rne(urand(0.0005f, 0.02f));
    f.a.resize((size_t)M * K);
    for (auto& v : f.a) v = (int8_t)((int)(rnd() % 255) - 127);
    f.as.resize((size_t)M * f.nkb);
    for (auto& v : f.as) v = urand(0.002f, 0.08f);
    check(relayout(true, 2, f, &f.w6) == RAD_OK, "the i6 codes relayout");
    check(relayout(true, 3, f, &f.ws6) == RAD_OK, "the i6 scale relayout");
    check(relayout(false, 2, f, &f.w8) == RAD_OK, "the widened codes' int8 relayout");
    check(relayout(false, 3, f, &f.ws8) == RAD_OK, "the int8 scale relayout");
    check(f.w6.size() == (size_t)N * K * 3 / 4, "the i6 tiles are N*K*6/8 bytes");
    check(f.ws6 == f.ws8, "the i6 scale plane is the int8 twin's bytes");
}

/* The reference: narrow (`fma` false) or prefill (`fma` true) arithmetic, unsplit. */
std::vector<uint16_t> reference(const Fix& f, bool fma) {
    std::vector<uint16_t> y((size_t)f.M * f.N);
    for (int m = 0; m < f.M; ++m)
        for (int n = 0; n < f.N; ++n) {
            float out = 0.0f;
            for (int kb = 0; kb < f.nkb; ++kb) {
                int32_t raw = 0;
                for (int k = kb * 128; k < kb * 128 + 128; ++k) {
                    /* the code as the container stores it, read back off the bit stream */
                    const uint8_t* row = f.canon.data() + (size_t)n * (f.K / 4 * 3);
                    const int32_t c = (int32_t)(rad_load_bits(row, 6, k) ^ 32u) - 32;
                    raw += c * (int32_t)f.a[(size_t)m * f.K + k];
                }
                const float sw = bf2f(f.ws[(size_t)n * f.nkb + kb]), sa = f.as[(size_t)m * f.nkb + kb];
                if (fma) out = std::fmaf((float)raw, sa * sw, out);
                else {
                    const float pr = (float)raw * (sw * sa);
                    out = out + pr;
                }
            }
            y[(size_t)m * f.N + n] = rne(out);
        }
    return y;
}

/* The exact product in double, for the split launch's rounding bound. */
double exact(const Fix& f, int m, int n) {
    double acc = 0.0;
    for (int k = 0; k < f.K; ++k)
        acc += (double)f.s[(size_t)n * f.K + k] * f.a[(size_t)m * f.K + k] *
               bf2f(f.ws[(size_t)n * f.nkb + k / 128]) * f.as[(size_t)m * f.nkb + k / 128];
    return acc;
}

size_t differ(const std::vector<uint16_t>& x, const std::vector<uint16_t>& y) {
    size_t d = 0;
    for (size_t i = 0; i < x.size(); ++i) d += x[i] != y[i];
    return d;
}

void narrow_case(int M, int K, int N) {
    char tag[128];
    std::snprintf(tag, sizeof tag, "nt_m16 M=%d K=%d N=%d", M, K, N);
    Fix f;
    make(f, M, K, N);
    const std::vector<uint16_t> ref = reference(f, false);
    const long sbytes = r4d_gemm_fp8a8_nt_m16_scratch(M, K, N);
    std::vector<float> scr6((size_t)(sbytes > 0 ? sbytes / 4 : 1)), scr8 = scr6;
    for (int split : { 0, 1 }) {
        if (split && sbytes <= 0) continue;
        std::vector<uint16_t> y6((size_t)M * N, 0xdead), y8((size_t)M * N, 0xbeef);
        const int e6 = r4d_gemm_i6a8_nt_m16(P(f.a.data()), P(f.as.data()), P(f.w6.data()), P(f.ws6.data()),
                                            P(y6.data()), M, K, N, 0, 0, 0, 0,
                                            split ? P(scr6.data()) : 0, split ? sbytes : 0, 0);
        const int e8 = r4d_gemm_i8a8_nt_m16(P(f.a.data()), P(f.as.data()), P(f.w8.data()), P(f.ws8.data()),
                                            P(y8.data()), M, K, N, 0, 0, 0, 0,
                                            split ? P(scr8.data()) : 0, split ? sbytes : 0, 0);
        check(e6 == 0 && e8 == 0, "the narrow launches");
        if (e6 || e8) { std::printf("  %s: launch codes %d %d\n", tag, e6, e8); continue; }
        const size_t d8 = differ(y6, y8);
        if (d8) std::printf("  %s%s: %zu elements differ from gemm_i8a8_nt_m16 over the widened codes\n",
                            tag, split ? " split" : "", d8);
        check(d8 == 0, "gemm_i6a8_nt_m16 == gemm_i8a8_nt_m16 over the widened codes, byte for byte");
        /* RADIANCE_GEMM_NARROW_STAGE (STG in r4d_gemm_fp8a8.hip): the staged scales and the quad
         * finisher against the unstaged kernels, i6a8 and its int8 twin, byte for byte, through the
         * hook. At K % 256 shapes only (the 128-byte K step has no staged form, and must agree with
         * itself). */
        {
            std::vector<uint16_t> o6((size_t)M * N, 0x1111), o8((size_t)M * N, 0x2222),
                                  n6((size_t)M * N, 0x3333), n8((size_t)M * N, 0x4444);
            int ec = 0;
            for (int pass = 0; pass < 2; ++pass) {
                r4d_gemm_fp8a8_pin_stage(pass == 0 ? 1 : 2);
                std::vector<uint16_t>& a6 = pass == 0 ? o6 : n6;
                std::vector<uint16_t>& a8 = pass == 0 ? o8 : n8;
                ec |= r4d_gemm_i6a8_nt_m16(P(f.a.data()), P(f.as.data()), P(f.w6.data()), P(f.ws6.data()),
                                           P(a6.data()), M, K, N, 0, 0, 0, 0,
                                           split ? P(scr6.data()) : 0, split ? sbytes : 0, 0);
                ec |= r4d_gemm_i8a8_nt_m16(P(f.a.data()), P(f.as.data()), P(f.w8.data()), P(f.ws8.data()),
                                           P(a8.data()), M, K, N, 0, 0, 0, 0,
                                           split ? P(scr8.data()) : 0, split ? sbytes : 0, 0);
            }
            r4d_gemm_fp8a8_pin_stage(0);
            check(ec == 0, "the staged and unstaged launches");
            const size_t d6 = differ(o6, n6), d8s = differ(o8, n8);
            if (d6 || d8s) std::printf("  %s%s: staged differs from unstaged: i6a8 %zu, i8a8 %zu\n",
                                       tag, split ? " split" : "", d6, d8s);
            check(d6 == 0 && d8s == 0, "RADIANCE_GEMM_NARROW_STAGE: staged == unstaged, byte for byte");
        }
        if (!split) {
            const size_t dr = differ(y6, ref);
            if (dr) std::printf("  %s: %zu elements differ from the reference\n", tag, dr);
            check(dr == 0, "gemm_i6a8_nt_m16 == the reference, byte for byte");
        } else {
            /* Summed a slice at a time: within a few bf16 ulps of the exact product. */
            size_t over = 0;
            for (int m = 0; m < M; ++m)
                for (int n = 0; n < N; ++n) {
                    const double e = exact(f, m, n), got = bf2f(y6[(size_t)m * N + n]);
                    const double ulp = std::ldexp(1.0, std::ilogb(std::fabs(e) > 1e-30 ? e : 1e-30) - 7);
                    if (std::fabs(got - e) > 2.0 * ulp + 1e-6 * std::fabs(e)) ++over;
                }
            check(over == 0, "a split launch is within bf16 rounding of the exact product");
        }
    }
    std::printf("ok   %s (%s)\n", tag, sbytes > 0 ? "unsplit and split" : "unsplit");
}

void tiled_case(int M, int K, int N) {
    char tag[128];
    std::snprintf(tag, sizeof tag, "tiled M=%d K=%d N=%d", M, K, N);
    Fix f;
    make(f, M, K, N);
    const std::vector<uint16_t> ref = reference(f, true);
    std::vector<uint16_t> y6((size_t)M * N, 0xdead), y8((size_t)M * N, 0xbeef);
    const int e6 = r4d_gemm_i6a8_tiled(P(f.a.data()), P(f.as.data()), P(f.w6.data()), P(f.ws6.data()),
                                       P(y6.data()), M, K, N, 0, 0, 0, 0, 0);
    const int e8 = r4d_gemm_i8a8_tiled(P(f.a.data()), P(f.as.data()), P(f.w8.data()), P(f.ws8.data()),
                                       P(y8.data()), M, K, N, 0, 0, 0, 0, 0);
    check(e6 == 0 && e8 == 0, "the tiled launches");
    if (e6 || e8) { std::printf("  %s: launch codes %d %d\n", tag, e6, e8); return; }
    const size_t d8 = differ(y6, y8), dr = differ(y6, ref);
    if (d8 || dr) std::printf("  %s: %zu differ from gemm_i8a8_tiled, %zu from the reference\n", tag, d8, dr);
    check(d8 == 0, "gemm_i6a8_tiled == gemm_i8a8_tiled over the widened codes, byte for byte");
    check(dr == 0, "gemm_i6a8_tiled == the reference, byte for byte");
    std::printf("ok   %s\n", tag);
}

/* The format itself, off the kernels: every 6-bit pattern in every slot of a lane survives
 * pack/unpack, and the device's unpack gives four times the code as int8. */
void format_case() {
    size_t bad = 0;
    for (int trial = 0; trial < 64; ++trial) {
        uint8_t u[8][8], v[8][8];
        for (int t = 0; t < 8; ++t)
            for (int j = 0; j < 8; ++j) u[t][j] = (uint8_t)((trial * 13 + t * 8 + j * 5 + (int)(rnd() % 64)) & 63);
        uint32_t a[4], b[4], c[4];
        r4d_i6::pack_lane(u, a, b, c);
        r4d_i6::unpack_lane(a, b, c, v);
        for (int t = 0; t < 8; ++t)
            for (int j = 0; j < 8; ++j) bad += u[t][j] != v[t][j];
        for (int g = 0; g < 4; ++g) {
            const uint32_t d[4] = { r4d_i6::q_a(a[g]), r4d_i6::q_b(b[g]), r4d_i6::q_c(c[g]),
                                    r4d_i6::q_d(a[g], b[g], c[g]) };
            for (int q = 0; q < 4; ++q)
                for (int i = 0; i < 4; ++i) {
                    const int t = 2 * g + q / 2, j = (q % 2) * 4 + i;
                    const int code = (int)(u[t][j] ^ 32u) - 32;
                    bad += (int)(int8_t)(uint8_t)(d[q] >> (8 * i)) != 4 * code;
                }
        }
    }
    check(bad == 0, "pack/unpack round trip, and each unpacked byte is four times its code");
    std::printf("ok   format: pack, unpack, int8 = 4 * code\n");
}

}  /* namespace */

int main() {
    format_case();
    /* The narrow tile's arms (MW 4 / 8 / 16, NT 1-4, the 128-byte K step at K = 640), ragged N,
     * split-K where the rule splits (N = 256 and 512), and per-rank decode shapes: GDN's out
     * projection (K 3072), the input projection's K 2560. */
    const int nc[][3] = {
        { 1, 256, 256 },   { 4, 512, 256 },  { 5, 384, 272 },   { 16, 1024, 512 },
        { 17, 256, 384 },  { 32, 768, 256 }, { 33, 640, 256 },  { 48, 256, 2048 },
        { 64, 256, 2048 }, { 4, 3072, 512 }, { 32, 2560, 256 }, { 8, 2560, 1024 },
    };
    for (const auto& c : nc) narrow_case(c[0], c[1], c[2]);
    /* The prefill tile: one block and an odd count (the two-block loop's tail), ragged M, a
     * 128-row band past one, grouped bands (more than kGroupM = 8 bands of 128 rows). */
    const int tc[][3] = {
        { 1, 128, 128 }, { 65, 256, 256 }, { 130, 384, 256 }, { 200, 640, 128 },
        { 256, 1024, 384 }, { 1100, 256, 128 },
    };
    for (const auto& c : tc) tiled_case(c[0], c[1], c[2]);
    /* Shapes the kernels do not serve are refused before anything launches. */
    {
        std::vector<uint8_t> z(1 << 16);
        const long b = P(z.data());
        check(r4d_gemm_i6a8_nt_m16(b, b, b, b, b, 4, 200, 256, 0, 0, 0, 0, 0, 0, 0) < 0, "K not in 128s is refused");
        check(r4d_gemm_i6a8_nt_m16(b, b, b, b, b, 4, 256, 200, 0, 0, 0, 0, 0, 0, 0) < 0, "N not in 16s is refused");
        check(r4d_gemm_i6a8_tiled(b, b, b, b, b, 4, 256, 200, 0, 0, 0, 0, 0) < 0, "a tiled N not in 128s is refused");
        /* The hook refuses what the kernels do not read. */
        Fix f;
        f.N = 24; f.K = 256; f.nkb = 2;
        f.canon.assign((size_t)f.N * f.K * 3 / 4, 0);
        f.ws.assign((size_t)f.N * f.nkb, 0);
        const RadParam kp[] = { pi("N", f.N), pi("K", f.K), pi("group", 128), ps("dtype", "i6a8") };
        RadEncoding e8 = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128), e6 = rad_enc_affine(RAD_I6, RAD_BF16, 1, 128);
        const int sel = 0;
        RadTensor pl = plane(f.canon.data(), RAD_I6, f.N, f.K);
        RadLayout L{};
        check(r4d_rad_layout_i6_block(kp, 4, 2, &e8, &sel, &pl, 1, &L) == RAD_E_DTYPE, "an int8 weight is refused");
        check(r4d_rad_layout_i6_block(kp, 4, 2, &e6, &sel, &pl, 1, &L) == RAD_E_SHAPE, "N not in 16s is refused");
        RadEncoding er = e6;
        rad_enc_copy_str(er.transform, "fwht128");
        f.N = 32;
        RadParam kp2[] = { pi("N", 32), pi("K", f.K), pi("group", 128), ps("dtype", "i6a8") };
        pl.shape[0] = 32;
        check(r4d_rad_layout_i6_block(kp2, 4, 2, &er, &sel, &pl, 1, &L) == RAD_E_DTYPE, "a rotated weight is refused");
        check(r4d_rad_layout_i6_block(kp2, 4, 2, &e6, &sel, &pl, 1, &L) == RAD_OK && L.bytes == 32 * 256 * 3 / 4,
              "a whole tile is served at N*K*6/8 bytes");
    }
    std::printf("%s: %d failure(s)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
