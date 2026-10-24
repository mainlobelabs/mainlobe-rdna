/* tests/r4d_emu: launches stepped past the R9700's full-card cliff (r4d_cliff_rows, r4d_common.h)
 * and the loads-first row copies of embed_lookup and gather_rows, on the host SIMT emulator.
 *
 * r4d_cliff_rows is held to its contract over every shape libr4d calls it with: the count it
 * returns is the first at or past `rows` whose wavefronts clear the window (the last 32 below each
 * multiple of 2048), and a row of whole cards is launched as it is (v1.11.0's guard).
 *
 * Each padded launch runs at sizes in the window and is held, byte for byte, to the same work done
 * at sizes clear of it, with every row past the real count left as it was; the grid the launcher
 * sized is checked to have stepped past:
 *   rmsnorm, 253 to 257 rows of 128 (eight waves a row), against the rows in two launches;
 *   router_topk, a 2048-row MoE pass (512 workgroups of four waves, one card), against two halves;
 *   moe_gemm_w4a8's decode forms at the verify sizes in the window, gate_up at 120 routed rows
 *     (128 x 12 workgroups of four waves) and down at 240 (256 x 20), against the uniform prefill
 *     grid of the same launcher;
 *   embed_lookup_q, 101 and 102 tokens of sixteen n-gram rows (253 and 255 workgroups), against
 *     the table decoded on the host.
 *
 * embed_lookup and gather_rows: the vector form (16-byte rows, every load of a lane before its
 * first store) against the copy made on the host, at the decode widths (2560 and 10240), a single
 * vector and a row too wide for the form (the element loop's), with ids off the rank's shard,
 * indices past the source and negative ones (zero rows), pitched rows whose padding must survive,
 * and 256 rows (padded past the cliff). An odd pitch takes the element loop, held to the same
 * copy, and the kernel that ran is checked by name. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "r4d_common.h"
#include "ref_host.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern const char* emu_last_kernel;
extern "C" void r4d_moe_gemm_pin_prefill(int form);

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
RadParam pf64(const char* k, double v) { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; }
int call(int (*fn)(const RadArgs*, RadStream), std::vector<RadTensor>& t, std::vector<RadParam>& p) {
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = p.data();
    a.n_p = (int)p.size();
    return fn(&a, nullptr);
}

/* A sentinel bf16 no kernel here writes. */
constexpr uint16_t kSent = 0x7e57;

/* ------------------------------------------------------------------ r4d_cliff_rows */
bool in_window(uint64_t w) {
    const uint64_t r = w % kR4dCliffWaves;
    return w > 0 && (r == 0 || r > kR4dCliffWaves - kR4dCliffWindow);
}
void cliff_rows() {
    /* every per-row width libr4d passes it, and the obvious others */
    const uint32_t per_rows[] = { 1, 2, 3, 4, 5, 6, 8, 10, 12, 13, 16, 20, 24, 32, 40, 48, 64, 128, 256 };
    const uint32_t waves[] = { 1, 2, 3, 4, 8, 16, 32 };
    long bad = 0;
    for (uint32_t pr : per_rows)
        for (uint32_t wv : waves)
            for (uint32_t rows = 1; rows <= 4200; ++rows) {
                const uint32_t r = r4d_cliff_rows(rows, pr, wv);
                const uint64_t row = (uint64_t)pr * wv;
                bool ok;
                if (row % kR4dCliffWaves == 0) {
                    ok = r == rows;                     /* whole cards a row: as it is */
                } else {
                    ok = r >= rows && !in_window((uint64_t)r * row);
                    for (uint32_t q = rows; ok && q < r; ++q) ok = in_window((uint64_t)q * row);
                }
                if (!ok && ++bad <= 4)
                    std::printf("FAIL r4d_cliff_rows(%u, %u, %u) = %u\n", rows, pr, wv, r);
            }
    check(bad == 0, "r4d_cliff_rows over every (rows, per_row, waves)");
    /* the launches this branch pads, by hand */
    check(r4d_cliff_rows(256, 1, 8) == 257, "rmsnorm at 256 rows of eight waves -> 257");
    check(r4d_cliff_rows(252, 1, 8) == 252, "252 rows of eight waves stay");
    check(r4d_cliff_rows(128, 12, 4) == 129, "gate_up's decode grid at 120 routed rows -> 129");
    check(r4d_cliff_rows(256, 20, 4) == 257, "down's decode grid at 240 routed rows -> 257");
    check(r4d_cliff_rows(512, 1, 4) == 513, "router_topk at 2048 rows -> 513");
    check(r4d_cliff_rows(32, 4, 16) == 33, "QSA's split select, 32 rows x 4 chunks -> 33");
    check(r4d_cliff_rows(256, 4, 8) == 257, "sample_temp, 256 vocabulary blocks at 4 rows -> 257");
    check(r4d_cliff_rows(4, 256, 8) == 4, "a row of whole cards is launched as it is");
}

/* ------------------------------------------------------------------ rmsnorm */
void rmsnorm() {
    const int n = 128, ld = n + 8;
    std::normal_distribution<float> d(0.f, 2.f), g(1.f, .3f);
    for (const int M : { 253, 254, 255, 256, 257 }) {
        const int R = M + 3;
        std::vector<uint16_t> x((size_t)R * ld), y1((size_t)R * ld, kSent), y2((size_t)R * ld, kSent);
        for (auto& v : x) v = f2b(d(rng));
        std::vector<float> w((size_t)n);
        for (auto& v : w) v = g(rng);
        std::vector<RadParam> p = { pint("n", n), pf64("eps", 1e-6), pf64("wadd", 0.0),
                                    pstr("dtype", "bf16") };
        auto run = [&](int r0, int rows, std::vector<uint16_t>& y) {
            std::vector<RadTensor> t = {
                ten(x.data() + (size_t)r0 * ld, RAD_BF16, { rows, n }, { ld, 1 }),
                ten(w.data(), RAD_F32, { n }, { 1 }),
                ten(y.data() + (size_t)r0 * ld, RAD_BF16, { rows, n }, { ld, 1 }) };
            return call(r4d_rad_rmsnorm, t, p);
        };
        const int rc = run(0, M, y1);
        const unsigned gx = emu_last_grid.x;
        const int rc2 = run(0, 128, y2) | run(128, M - 128, y2);
        check(rc == RAD_OK && rc2 == RAD_OK, "rmsnorm launches at M=" + std::to_string(M));
        check(gx == r4d_cliff_rows((uint32_t)M, 1, 8) && (M == 257 || gx == 257),
              "rmsnorm grid at M=" + std::to_string(M) + ": " + std::to_string(gx));
        check(y1 == y2, "rmsnorm at M=" + std::to_string(M) +
                            " (padded) == two launches clear of the cliff, rows and pitch alike");
        bool rest = true;
        for (size_t i = (size_t)M * ld; i < y1.size(); ++i) rest = rest && y1[i] == kSent;
        check(rest, "rmsnorm leaves the rows past M alone at M=" + std::to_string(M));
    }
}

/* ------------------------------------------------------------------ router_topk */
void router_topk() {
    const int M = 2048, E = 512, K = 10, R = M + 2;
    std::normal_distribution<float> d(0.f, 1.5f);
    std::vector<uint16_t> lg((size_t)R * E);
    for (auto& v : lg) v = f2b(d(rng));
    /* ties: some rows with repeated values */
    for (int m = 0; m < M; m += 37)
        for (int e = 0; e < E; e += 3) lg[(size_t)m * E + e] = lg[(size_t)m * E];
    std::vector<int32_t> id1((size_t)R * K, -7), id2((size_t)R * K, -7);
    std::vector<uint16_t> w1((size_t)R * K, kSent), w2((size_t)R * K, kSent);
    std::vector<RadParam> p = { pint("n_expert", E), pint("top_k", K), pint("norm", 1),
                                pstr("dtype", "bf16") };
    auto run = [&](int r0, int rows, std::vector<int32_t>& ids, std::vector<uint16_t>& w) {
        std::vector<RadTensor> t = {
            ten(lg.data() + (size_t)r0 * E, RAD_BF16, { rows, E }, { E, 1 }),
            ten(ids.data() + (size_t)r0 * K, RAD_I32, { rows, K }, { K, 1 }),
            ten(w.data() + (size_t)r0 * K, RAD_BF16, { rows, K }, { K, 1 }) };
        return call(r4d_rad_router_topk, t, p);
    };
    const int rc = run(0, M, id1, w1);
    const unsigned gx = emu_last_grid.x;
    const int rc2 = run(0, M / 2, id2, w2) | run(M / 2, M / 2, id2, w2);
    check(rc == RAD_OK && rc2 == RAD_OK, "router_topk launches");
    check(gx == 513, "router_topk's 2048-row grid steps to 513 workgroups: " + std::to_string(gx));
    check(id1 == id2 && w1 == w2, "router_topk at 2048 rows (padded) == two 1024-row launches");
    bool rest = true;
    for (size_t i = (size_t)M * K; i < id1.size(); ++i) rest = rest && id1[i] == -7 && w1[i] == kSent;
    check(rest, "router_topk leaves the rows past M alone");
    bool live = false;
    for (int i = 0; i < M * K && !live; ++i) live = id1[(size_t)i] >= 0 && id1[(size_t)i] < E;
    check(live, "router_topk selected experts");
}

/* ------------------------------------------------------------------ moe_gemm_w4a8 decode forms
 * w4nl64a8h experts as pointer tables over a few distinct planes, so 512 experts cost little. */
struct Moe {
    int N, K, N_odd, K_odd, parts, n_expert, top_k, T, live;
    bool sorted_a;
};
void moe_case(const Moe& c, unsigned want_gx, const char* what) {
    const int ncls = 2, kPlanes = 6;
    const int Nc[2] = { c.N, c.N_odd }, Kc[2] = { c.K, c.K_odd };
    const int nec[2] = { (c.n_expert + 1) / 2, c.n_expert / 2 };
    std::uniform_int_distribution<int> byte(0, 255), sbyte(0x30, 0x40), act(8, 118);
    std::vector<std::vector<uint8_t>> wpl[2], spl[2];
    std::vector<const void*> wtab[2], stab[2];
    for (int q = 0; q < ncls; ++q) {
        for (int i = 0; i < kPlanes; ++i) {
            std::vector<uint8_t> w((size_t)Nc[q] * Kc[q] / 2), s((size_t)Nc[q] * (Kc[q] / 64));
            for (auto& v : w) v = (uint8_t)byte(rng);
            for (auto& v : s) v = (uint8_t)sbyte(rng);
            wpl[q].push_back(std::move(w));
            spl[q].push_back(std::move(s));
        }
        for (int e = 0; e < nec[q]; ++e) {
            wtab[q].push_back(wpl[q][(size_t)(e % kPlanes)].data());
            stab[q].push_back(spl[q][(size_t)((e * 5 + q) % kPlanes)].data());
        }
    }
    const int N = std::max(c.N, c.N_odd), K = std::max(c.K, c.K_odd);
    const int M = c.sorted_a ? c.T : (c.T + c.top_k - 1) / c.top_k;
    std::vector<uint8_t> aq((size_t)M * K);
    for (size_t i = 0; i < aq.size(); ++i) aq[i] = (uint8_t)(act(rng) | ((i * 7) & 0x80u));
    std::vector<float> as((size_t)M * (K / 128));
    for (size_t i = 0; i < as.size(); ++i) as[i] = 0.004f + 0.0005f * (float)(i % 13);

    /* Routing: each token's top_k distinct experts, a stable sort by expert, the last T - live
     * slots dropped (protected experts' rows, zeroed by the GEMM). */
    const int tokens = (c.T + c.top_k - 1) / c.top_k;
    std::vector<int> slot_e((size_t)c.T);
    std::uniform_int_distribution<int> ex(0, c.n_expert - 1);
    for (int t = 0; t < tokens; ++t) {
        std::vector<int> pick;
        while ((int)pick.size() < c.top_k) {
            const int e = ex(rng) % (1 + ex(rng));          /* skewed to low ids */
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < c.top_k && t * c.top_k + k < c.T; ++k) slot_e[(size_t)(t * c.top_k + k)] = pick[(size_t)k];
    }
    std::vector<int32_t> off((size_t)c.n_expert + 1, 0), sorted((size_t)c.T, -1);
    std::vector<int> order(c.live);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return slot_e[(size_t)a] < slot_e[(size_t)b]; });
    for (int i = 0; i < c.live; ++i) {
        sorted[(size_t)i] = order[(size_t)i];
        ++off[(size_t)slot_e[(size_t)order[(size_t)i]] + 1];
    }
    for (int e = 0; e < c.n_expert; ++e) off[(size_t)e + 1] += off[(size_t)e];

    std::vector<RadParam> p = { pint("N", c.N), pint("K", c.K), pint("N_odd", c.N_odd),
                                pint("K_odd", c.K_odd), pint("parts", c.parts),
                                pint("n_expert", c.n_expert), pint("top_k", c.top_k),
                                pint("group", 128), pstr("a_order", c.sorted_a ? "sorted" : "token"),
                                pstr("dtype", "w4nl64a8h") };
    const int R = c.T + 2, yld = N + 64;
    auto run = [&](int form, std::vector<uint16_t>& y) {
        r4d_moe_gemm_pin_prefill(form);
        std::vector<RadTensor> t = {
            ten(aq.data(), RAD_F8E4M3, { M, K }, { K, 1 }),
            ten(as.data(), RAD_F32, { M, K / 128 }, { K / 128, 1 }),
            ten((void*)wtab[0].data(), R4D_DT_MOEW4, { nec[0], c.N, c.K }, { 0, c.K, 1 }),
            ten((void*)stab[0].data(), RAD_F8E4M3, { nec[0], c.N, c.K / 64 }, { 0, c.K / 64, 1 }),
            ten(sorted.data(), RAD_I32, { c.T }, { 1 }),
            ten(off.data(), RAD_I32, { c.n_expert + 1 }, { 1 }),
            ten((void*)wtab[1].data(), R4D_DT_MOEW4, { nec[1], c.N_odd, c.K_odd }, { 0, c.K_odd, 1 }),
            ten((void*)stab[1].data(), RAD_F8E4M3, { nec[1], c.N_odd, c.K_odd / 64 },
                { 0, c.K_odd / 64, 1 }),
            ten(y.data(), RAD_BF16, { c.T, N }, { yld, 1 }) };
        const int rc = call(r4d_rad_moe_gemm_w4a8, t, p);
        r4d_moe_gemm_pin_prefill(0);
        return rc;
    };
    std::vector<uint16_t> yd((size_t)R * yld, kSent), yu((size_t)R * yld, kSent);
    const int rc = run(0, yd);
    const unsigned gx = emu_last_grid.x;
    const std::string kd = emu_last_kernel;
    const int rc2 = run(3, yu);
    check(rc == RAD_OK && rc2 == RAD_OK, std::string(what) + ": launches");
    check(gx == want_gx, std::string(what) + ": the decode grid steps past the cliff to " +
                             std::to_string(want_gx) + " (got " + std::to_string(gx) + ", " + kd + ")");
    size_t diff = 0, nz = 0;
    for (size_t i = 0; i < yd.size(); ++i) {
        diff += yd[i] != yu[i];
        nz += (i % (size_t)yld) < (size_t)N && i < (size_t)c.T * yld && (yd[i] & 0x7fffu) != 0;
    }
    check(diff == 0, std::string(what) + ": the decode form (padded) == the uniform prefill grid, " +
                         std::to_string(diff) + " elements differ");
    check(nz > (size_t)c.live * N / 4, std::string(what) + ": products are nonzero");
    bool rest = true;
    for (size_t i = (size_t)c.T * yld; i < yd.size(); ++i) rest = rest && yd[i] == kSent;
    for (int r = 0; r < c.T; ++r)
        for (int j = N; j < yld; ++j) rest = rest && yd[(size_t)r * yld + j] == kSent;
    check(rest, std::string(what) + ": rows past T and the pitch's padding are left alone");
    bool dropped = true;
    for (int r = c.live; r < c.T; ++r)
        for (int j = 0; j < N; ++j) dropped = dropped && yd[(size_t)r * yld + j] == 0;
    check(dropped, std::string(what) + ": dropped slots' rows are zero");
}

/* ------------------------------------------------------------------ embed_lookup_q */
void embed_q() {
    const int n = 160, V = 5000;
    std::uniform_int_distribution<int> code(0, 255), id(-3, V + 3);
    std::vector<uint8_t> tab((size_t)V * n);
    for (auto& v : tab) {
        int c;
        do c = code(rng); while ((c & 0x7f) == 0x7f);     /* not E4M3's NaN */
        v = (uint8_t)c;
    }
    const float sc = 0.0371f;
    for (const int tokens : { 101, 102, 100 }) {
        const int M = 16 * tokens, R = M + 2;
        std::vector<int32_t> tok((size_t)M);
        for (auto& v : tok) v = id(rng);
        std::vector<uint16_t> x((size_t)R * n, kSent);
        std::vector<RadParam> p = { pint("n_embd", n), pint("n_vocab", V), pint("vocab_offset", 0),
                                    pstr("dtype", "bf16") };
        std::vector<RadTensor> t = { ten(tok.data(), RAD_I32, { M }, { 1 }),
                                     ten(tab.data(), RAD_F8E4M3, { V, n }, { n, 1 }),
                                     ten((void*)&sc, RAD_F32, { 1 }, { 1 }),
                                     ten(x.data(), RAD_BF16, { M, n }, { n, 1 }) };
        const int rc = call(r4d_rad_embed_lookup_q, t, p);
        const unsigned gx = emu_last_grid.x, blocks = (unsigned)((M * (n / 4) + 255) / 256);
        check(rc == RAD_OK, "embed_lookup_q launches at " + std::to_string(tokens) + " tokens");
        check(gx == r4d_cliff_rows(blocks, 1, 8) && (tokens == 100 || gx == 257),
              "embed_lookup_q's grid at " + std::to_string(tokens) + " tokens: " + std::to_string(gx));
        bool ok = true;
        for (int m = 0; m < M && ok; ++m)
            for (int j = 0; j < n; ++j) {
                const int32_t e = tok[(size_t)m];
                const uint16_t want = e < 0 || e >= V ? 0
                                    : f2b(rad_fp8e4m3_to_f32(tab[(size_t)e * n + j]) * sc);
                if (x[(size_t)m * n + j] != want) { ok = false; break; }
            }
        for (size_t i = (size_t)M * n; i < x.size(); ++i) ok = ok && x[i] == kSent;
        check(ok, "embed_lookup_q at " + std::to_string(tokens) + " tokens == the host decode");
    }
}

/* ------------------------------------------------------------------ the row copies */
void embed_rows() {
    const int V = 600, voff = 300;
    std::normal_distribution<float> d(0.f, 1.f);
    std::uniform_int_distribution<int> id(-5, 950);
    for (const int n : { 2560, 8, 16392 }) {
        std::vector<uint16_t> tab((size_t)V * n);
        for (auto& v : tab) v = f2b(d(rng));
        for (const int ld_pad : { 0, 8, 1 }) {
            for (const int M : { 1, 4, 32, 256 }) {
                if (n == 16392 && M > 4) continue;
                const int ld = n + ld_pad, R = M + 2;
                std::vector<int32_t> tok((size_t)M);
                for (auto& v : tok) v = id(rng);
                tok[0] = voff + 7;                          /* at least one on the shard */
                std::vector<uint16_t> x((size_t)R * ld, kSent);
                std::vector<RadParam> p = { pint("n_embd", n), pint("n_vocab", V),
                                            pint("vocab_offset", voff), pstr("dtype", "bf16") };
                std::vector<RadTensor> t = { ten(tok.data(), RAD_I32, { M }, { 1 }),
                                             ten(tab.data(), RAD_BF16, { V, n }, { n, 1 }),
                                             ten(x.data(), RAD_BF16, { M, n }, { ld, 1 }) };
                const int rc = call(r4d_rad_embed_lookup, t, p);
                const std::string k = emu_last_kernel;
                const unsigned gx = emu_last_grid.x;
                const bool vec = ld % 8 == 0 && n % 8 == 0 && n / 8 <= 8 * 256;
                const std::string tag = "embed_lookup n=" + std::to_string(n) + " ld=" +
                                        std::to_string(ld) + " M=" + std::to_string(M);
                check(rc == RAD_OK, tag + ": launches");
                check((k.find("embed_lookup_v_kernel") != std::string::npos) == vec,
                      tag + ": took the " + (vec ? "vector form" : "element loop") + " (" + k + ")");
                check(!vec || gx == r4d_cliff_rows((uint32_t)M, 1, 8),
                      tag + ": grid " + std::to_string(gx));
                bool ok = true;
                for (int m = 0; m < R && ok; ++m)
                    for (int j = 0; j < ld; ++j) {
                        const size_t o = (size_t)m * ld + j;
                        uint16_t want = kSent;
                        if (m < M && j < n) {
                            const int e = tok[(size_t)m] - voff;
                            want = e < 0 || e >= V ? 0 : tab[(size_t)e * n + j];
                        }
                        if (x[o] != want) { ok = false; break; }
                    }
                check(ok, tag + ": == the host copy, zero rows off the shard, the rest untouched");
            }
        }
    }
}

void gather() {
    std::normal_distribution<float> d(0.f, 1.f);
    std::uniform_int_distribution<int> pick(-3, 44);
    const int S = 40;
    for (const int n : { 10240, 2560, 8, 16392 }) {
        for (const int ld_pad : { 8, 0, 3 }) {
            const int xld = n + 16;
            std::vector<uint16_t> x((size_t)S * xld);
            for (auto& v : x) v = f2b(d(rng));
            for (const int M : { 1, 4, 32, 256 }) {
                if (n >= 10240 && M > 32) continue;
                const int yld = n + ld_pad, R = M + 2;
                std::vector<int32_t> idx((size_t)M);
                for (auto& v : idx) v = pick(rng);
                idx[0] = 3;
                std::vector<uint16_t> y((size_t)R * yld, kSent);
                std::vector<RadParam> p = { pint("n", n), pstr("dtype", "bf16") };
                std::vector<RadTensor> t = { ten(x.data(), RAD_BF16, { S, n }, { xld, 1 }),
                                             ten(idx.data(), RAD_I32, { M }, { 1 }),
                                             ten(y.data(), RAD_BF16, { M, n }, { yld, 1 }) };
                const int rc = call(r4d_rad_gather_rows, t, p);
                const std::string k = emu_last_kernel;
                const unsigned gx = emu_last_grid.x;
                const bool vec = yld % 8 == 0 && n % 8 == 0 && n / 8 <= 8 * 256;
                const std::string tag = "gather_rows n=" + std::to_string(n) + " yld=" +
                                        std::to_string(yld) + " M=" + std::to_string(M);
                check(rc == RAD_OK, tag + ": launches");
                check((k.find("gather_rows_v_kernel") != std::string::npos) == vec,
                      tag + ": took the " + (vec ? "vector form" : "element loop") + " (" + k + ")");
                check(!vec || gx == r4d_cliff_rows((uint32_t)M, 1, 8),
                      tag + ": grid " + std::to_string(gx));
                bool ok = true;
                for (int m = 0; m < R && ok; ++m)
                    for (int j = 0; j < yld; ++j) {
                        const size_t o = (size_t)m * yld + j;
                        uint16_t want = kSent;
                        if (m < M && j < n) {
                            const int r = idx[(size_t)m];
                            want = r < 0 || r >= S ? 0 : x[(size_t)r * xld + j];
                        }
                        if (y[o] != want) { ok = false; break; }
                    }
                check(ok, tag + ": == the host copy, zero rows past the source, the rest untouched");
            }
        }
    }
}

}  // namespace

int main() {
    cliff_rows();
    rmsnorm();
    router_topk();
    /* Qwen3.8-Flash-Next's slices at two ranks, K cut to keep the emulator quick (the grid does
     * not depend on K): gate_up at three sequences' verify, down at six. */
    moe_case(Moe{ 768, 256, 512, 256, 2, 512, 10, 120, 118, false }, 129,
             "moe_gemm_w4a8 gate_up, 120 routed rows");
    moe_case(Moe{ 2560, 384, 2560, 256, 1, 256, 10, 240, 237, true }, 257,
             "moe_gemm_w4a8 down, 240 routed rows");
    embed_q();
    embed_rows();
    gather();
    std::printf("%s: %d of %d checks failed\n", fails ? "FAIL" : "PASS", fails, checks);
    return fails ? 1 : 0;
}
