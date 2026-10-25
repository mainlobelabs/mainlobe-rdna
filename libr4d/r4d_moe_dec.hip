// r4d_moe_dec.hip -- MAINLOBE: a decode step's routed feed-forward in two launches
// (RADIANCE_MOE_FUSED; arch/common/rad_block_moe_fp8.h, mainlobe/MOEDEC.md).
//
// Between its router and the gated residual's reducing write, Qwen3.8-Flash-Next's routed block
// issues six kernels at a decode or verify step, three of them behind a dependent barrier:
//
//   moe_gemm_q gate_up -> gated_had_quant_fp8 -> moe_gemm_q down     the routed experts
//   gemm_nt_q gate_up  -> gated_quant_fp8     -> gemm_nt_q down      the shared expert, int8
//
// and the write gathers the routed rows (ar_gather_hc_write). These two kernels replace the six:
//
//   moe_dec_up    the routed gate_up and the shared expert's gate_up, each followed by its
//                 activation quantiser (SiLU, product, rotation for the routed codes, codes);
//   moe_dec_down  the routed down and the shared expert's down, then the weighted top-k combine
//                 with the shared expert folded in under its gate, so the reducing write that
//                 follows takes no gather (ar_hc_write instead of ar_gather_hc_write).
//
// A layer that keeps experts plain bf16 (protected experts, docs/MOE-W4.md) still runs their three
// kernels between these two: a launch divides its weights into tables by count alone
// (docs/OPS.md, "Weight operands and weight tables"), so their tables cannot ride in this one. The
// combine reads the rows their down projection wrote.
//
// ---- work items
//
// A workgroup is four waves and one item: a 16-row tile of rows against 64 weight rows, wave w on
// columns [16w, 16w + 16). That is the tile the separate kernels use, so the card stays as busy as
// it was; what changes is what happens when an item ends.
//
//   moe_dec_up, a 1-D grid
//     S   the first (gate_up rows / 64) x nz workgroups: a 64-row tile of the shared expert's
//         gate_up over one of the nz K slices gemm_i8a8_nt_m16 splits it into, every token; the
//         partial goes to scratch.
//     R   then one a (run tile, quantiser group, quarter): a quarter is 64 gate or 64 up rows of
//         the group's 128 each. The bf16 product goes to `egu` as moe_gemm_q stores it.
//     Each item counts itself done on its group's arrival counter. The fourth quarter of a run
//     tile's group (all slices of a shared group) quantises the group: the shared one sums its
//     slices from 0.0f in slice order first, as the narrow tile's finisher does.
//   moe_dec_down, (item, column group of 64 G)
//     S   item < nst: a 16-token tile of the shared expert's down;
//     R   then run tiles: run tile j's down;
//     C   the last workgroup to finish a column group combines it for every token.
//
// Run tiles are moe_down_dec_kernel's: a run of up to 16 rows of one expert is one tile, a longer
// run one tile a 16 rows, each starting at the run's first row plus a multiple of 16. A tile is
// addressed by the 16-row window of the sort its first row falls in and its place among the tiles
// starting there (at most 16), as the (tile, run) gate_up grid addresses runs. So empty slots sit
// beside full ones through the launch, as they do in that grid, and unlike that grid a run that
// crosses a window is staged once.
//
// ---- byte-identical to the six launches
//
// Every element is computed by the arithmetic the separate kernels use, over the same values in
// the same order; only which workgroup computes it and where a load is issued move.
//
//   routed gate_up and down   moe_gemm_q_kernel's decode form and moe_down_dec_kernel: a 128-wide
//                             K block a pass, the same fragments into the same WMMA chains (one a
//                             64-wide scale group, each from zero), the fold `v = raw * w0;
//                             v += rx * w1; out += v * a`, one bf16 rounding;
//   rotated quantiser         gated_quant_fp8_kernel<silu, rot> over the bf16 gate_up: SiLU in
//                             f32, the product rounded to bf16, the 128-wide Hadamard, the group's
//                             amax, the E4M3 codes;
//   shared gate_up            gemm_i8a8_nt_m16: per 128-wide K block the exact int32 dot, folded
//                             as `out += raw * (w * a)`, over the K slices that kernel splits it
//                             into at this shape (r4d_gemm_fp8a8_nt_m16_split), each from zero,
//                             summed from 0.0f in slice order, one bf16 rounding;
//   int8 quantiser            gated_quant_fp8_kernel<silu, int8>;
//   shared down               the narrow tile, unsplit (checked at launch);
//   combine                   r4d_ar_gather_word, the gathering write's own word function, over
//                             the slot table it builds, the same way.
//
// tests/r4d_emu/test_moedec.cpp holds every output byte to the separate kernels on the host;
// r4d_selftest --case moe_dec_up_w4nl64 compares them on a card.
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_fp8_wmma.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"
#include "r4d_moe_sort.h"   // wave_incl_scan_i32, kMaxExpert: the run tiles' search
#include "r4d_fwht.h"       // the routed quantiser's in-register rotation
#include "r4d_q8.h"         // E4M3 and int8 codes
#include "r4d_ar_hc.h"      // r4d_ar_gather_word: the combine, as the gathering write computes it
#include "r4d_moe_dec.h"    // the argument blocks; RADIANCE_MOE_PERSIST's launches

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kBlock   = 128;           // the scale block and quantiser group along K
constexpr uint32_t kMdFK    = 128;           // K staged a pass: one scale block
constexpr uint32_t kMdWaves = 4;
constexpr uint32_t kMdThr   = kMdWaves * kWave;   // 128
constexpr uint32_t kMdFM    = 16;            // rows a tile
constexpr uint32_t kMdFN    = kMdWaves * 16; // 64 columns an item, a wave a 16-column tile
constexpr uint32_t kMdTok   = 32;            // tokens a launch: the shared expert's two tiles
constexpr uint32_t kMdMaxSlots = 1024;       // sorted rows a launch, the combine's table
constexpr uint32_t kMdPitch = kMdFK + 8u;   // r4d_fp8::lds_pitch<kMdFK>(), a staged row's bytes
using r4d_moesort::kMaxExpert;
constexpr uint32_t kMdNpt = kMaxExpert / kMdThr;             // experts a thread searches: 4
static_assert(kMaxExpert % kMdThr == 0, "the offsets divide over the workgroup's threads");

/* The LDS, by role. The combine reuses the staging area once the down projection is done. */
constexpr uint32_t kOffB   = 0;                                  // weight, 64 rows
constexpr uint32_t kOffA   = kOffB + kMdFN * kMdPitch;           // activation, up to 32 rows
constexpr uint32_t kOffAs  = kOffA + kMdTok * kMdPitch;          // 32 activation scales
constexpr uint32_t kOffWs  = kOffAs + kMdTok * 4;                // 2 x 64 weight scales
constexpr uint32_t kOffTok = kOffWs + 2 * kMdFN * 4;             // a tile's activation rows
constexpr uint32_t kOffRc  = kOffTok + kMdFM * 4;                // the search's wave totals
constexpr uint32_t kOffSel = kOffRc + 2 * kMdWaves * 4;          // its answer
constexpr uint32_t kMdLds  = kOffSel + 16;
static_assert(kMdMaxSlots * 8 + kMdTok * 4 <= kOffAs, "the combine's table fits in B and A");
static_assert(kMdLds <= 64 * 1024, "one workgroup's LDS");

/* An op instance's arrival counters (taken at init, see "the arrival counters" below):
 * moe_dec_up's shared groups first, kMdShGroups of them, then one a (run-tile slot, quantiser
 * group); moe_dec_down's one a column group. */
constexpr uint32_t kMdShGroups = 16;         // the shared expert's quantiser groups: N_sh <= 4096

using r4d_fp8::i2v;
using r4d_fp8::f8v;
using r4d_fp8::Stage8;

/* ---- moe_gemm_q's weight access, as r4d_moe.hip has it (copies, so that unit's code is
 * untouched): the table entry, the four-bit expansion, UW's uniform global loads. */
__device__ __forceinline__ const uint8_t* md_wtab(const void* const* tab, size_t stride0, uint32_t e) {
    if (stride0 == 0) return (const uint8_t*)tab[e];
    return (const uint8_t*)tab + (size_t)e * stride0;
}
__device__ __forceinline__ uint32_t md_w4_e4m3(uint32_t nib, const uint32_t (&tab)[4]) {
    const uint32_t m   = nib & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(tab[1], tab[0], m);
    const uint32_t hi  = __builtin_amdgcn_perm(tab[3], tab[2], m);
    const uint32_t sel = 0x03020100u + ((nib & 0x08080808u) >> 1);
    return __builtin_amdgcn_perm(hi, lo, sel);
}
__device__ __forceinline__ Stage8 md_w4_expand(uint4 p, const uint32_t (&tab)[4]) {
    const uint32_t d[4] = { p.x, p.y, p.z, p.w };
    uint32_t o[8];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        o[2 * i]     = md_w4_e4m3(d[i] & 0x0F0F0F0Fu, tab);
        o[2 * i + 1] = md_w4_e4m3((d[i] >> 4) & 0x0F0F0F0Fu, tab);
    }
    Stage8 r;
    r.v = make_uint4(o[0], o[1], o[2], o[3]);
    r.w = make_uint4(o[4], o[5], o[6], o[7]);
    return r;
}
typedef unsigned md_u4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const md_u4v*   md_gu4;
typedef __attribute__((address_space(1))) const uint16_t* md_gu16;
template <typename P>
__device__ __forceinline__ const P* md_uw(const P* p) {
    const uint64_t v  = (uint64_t)(uintptr_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return (const P*)(uintptr_t)(((uint64_t)hi << 32) | lo);
}
__device__ __forceinline__ uint4 md_ld16(const uint8_t* src) {
    const md_u4v v = *(md_gu4)src;
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ Stage8 md_ld32(const uint8_t* src) {
    Stage8 r;
    r.v = md_ld16(src);
    r.w = md_ld16(src + 16);
    return r;
}
__device__ __forceinline__ uint32_t md_ldu16(const uint16_t* p) { return *(md_gu16)p; }

/* gated_quant_fp8_kernel's group quantiser (r4d_fused_quant_fp8.hip, quant_group): one wave a
 * 128-column group, four bf16-rounded values a lane, the amax a wave maximum. */
template <bool I8>
__device__ __forceinline__ void md_quant_group(const float v[4], float* __restrict__ s,
                                               uint8_t* __restrict__ q, size_t s_at, uint32_t c0,
                                               uint32_t n, uint32_t lane) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = r4d_wave_max(m);
    const float sc = m > 0.0f ? m * (1.0f / q8_top<I8>()) : 1.0f;
    if (lane == 0) s[s_at] = sc;
    const float inv = 1.0f / sc;
    const uint32_t pk = q8_pack4<I8>(v[0], v[1], v[2], v[3], inv);
    if (c0 < n) *(uint32_t*)(q + c0) = pk;
}

/* SiLU(gate) * up as gated_quant_fp8_kernel forms it from the bf16 gate_up: both widened, SiLU in
 * f32, the product rounded to bf16 and widened again. */
__device__ __forceinline__ float md_silu(uint16_t gate, uint16_t up) {
    const float g = bf16_to_f32(gate);
    const float a = g / (1.0f + expf(-g));
    return bf16_to_f32(f32_to_bf16(a * bf16_to_f32(up)));
}

}  // namespace

/* ---- the kernels' arguments: r4d_moe_dec.h (RADIANCE_MOE_PERSIST's unit fills its kernels from
 * them too) */

namespace {

using r4d_md::Cls;
using r4d_md::UpArgs;
using r4d_md::DownArgs;

/* The run tiles of experts [0, n_expert), rows clamped to T: moe_down_dec_kernel's tiles, found
 * by window. Returns the tile count over every window, the same in every thread; when the
 * `slot`-th tile starting in window `win` (rows [16 win, 16 win + 16)) exists, sets its expert and
 * rows [rs, re) and `*hit`. A run [a, b) has at most one tile starting in a window, at the row of
 * the window congruent to a mod 16. Two LDS barriers. */
__device__ __forceinline__ uint32_t md_tiles(const int32_t* __restrict__ off, uint32_t n_expert,
                                             uint32_t T, uint32_t win, uint32_t slot,
                                             uint8_t* lds, bool* hit, uint32_t* e,
                                             uint32_t* rs, uint32_t* re) {
    uint32_t* const s_rc  = (uint32_t*)(lds + kOffRc);     /* [2][kMdWaves] */
    uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    /* Every offset this thread needs in one round trip, unconditional (past the experts it
     * re-reads off[n_expert]), as moe_down_dec_kernel loads them. */
    uint32_t ov[kMdNpt + 1];
#pragma unroll
    for (uint32_t k = 0; k <= kMdNpt; ++k) {
        const uint32_t x = tid * kMdNpt + k;
        const uint32_t raw = (uint32_t)off[x <= n_expert ? x : n_expert];
        const uint32_t o = x <= n_expert ? raw : 0u;
        ov[k] = o < T ? o : T;
    }
    const uint32_t w0 = win * kMdFM;
    uint32_t tiles = 0, here = 0, pm = 0;
#pragma unroll
    for (uint32_t k = 0; k < kMdNpt; ++k) {
        if (tid * kMdNpt + k >= n_expert) continue;
        const uint32_t a = ov[k], b = ov[k + 1];
        tiles += (b - a + kMdFM - 1) / kMdFM;
        const uint32_t r = w0 + (a & (kMdFM - 1));
        const bool p = a < b && a <= r && r < b;
        pm |= (uint32_t)p << k;
        here += p ? 1u : 0u;
    }
    const uint32_t ti = (uint32_t)r4d_moesort::wave_incl_scan_i32((int32_t)tiles, lane);
    const uint32_t hi = (uint32_t)r4d_moesort::wave_incl_scan_i32((int32_t)here, lane);
    if (lane == kWave - 1) {
        s_rc[wave] = ti;
        s_rc[kMdWaves + wave] = hi;
    }
    lds_barrier();
    uint32_t ntile = 0, before = hi - here;
#pragma unroll
    for (uint32_t w = 0; w < kMdWaves; ++w) {
        ntile += s_rc[w];
        before += w < wave ? s_rc[kMdWaves + w] : 0u;
    }
    if (slot >= before && slot < before + here) {
        uint32_t m = slot - before;
#pragma unroll
        for (uint32_t k = 0; k < kMdNpt; ++k) {
            if (!((pm >> k) & 1u)) continue;
            if (m == 0) {
                const uint32_t r = w0 + (ov[k] & (kMdFM - 1));
                s_sel[0] = tid * kMdNpt + k;
                s_sel[1] = r;
                s_sel[2] = r + kMdFM < ov[k + 1] ? r + kMdFM : ov[k + 1];
            }
            --m;
        }
    }
    /* Whether the slot is a tile: the window's count, the same in every thread. */
    uint32_t here_all = 0;
#pragma unroll
    for (uint32_t w = 0; w < kMdWaves; ++w) here_all += s_rc[kMdWaves + w];
    lds_barrier();
    *hit = slot < here_all;
    if (*hit) {
        *e  = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[0]);
        *rs = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[1]);
        *re = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[2]);
    }
    return ntile;
}

/* A 16-row tile against `ntile` 64-row tiles of a four-bit expert's weight (w4nl64a8h: E4M3 scales
 * a 64 of K under kW4G64Scale): moe_gemm_q_kernel's decode K loop at one M tile, the passes over
 * (column tile, K block) one pipeline as moe_down_dec_kernel runs them. `wrow(t, c)` is column c of
 * tile t's weight row, `s_tok[r]` row r's activation row (-1: dead), and `done(t, out)` takes a
 * tile's finished accumulator: lane l holds column 16 w + frag_c(l), rows acc_row(l, t). */
template <typename WRow, typename Done>
__device__ __forceinline__ void md_w4_tiles(const uint8_t* __restrict__ Aq,
                                            const float* __restrict__ As, uint32_t a_ld,
                                            uint32_t as_ld, const uint8_t* Wp, const uint16_t* Wsp,
                                            uint32_t K, uint32_t w_ld, uint32_t ws_ld,
                                            uint32_t ntile, WRow wrow, Done done,
                                            const uint32_t (&tab)[4], uint8_t* lds) {
    constexpr uint32_t FK = kMdFK, kTPR = FK / 32, kRPP = kMdThr / kTPR, kBP = kMdFN / kRPP;
    static_assert(kMdFM <= kRPP && kMdFN % kRPP == 0 && kMdFM + kMdFN <= kMdThr,
                  "a staging pass covers the rows; a thread a row's or a column's scale");
    uint8_t* const s_b  = lds + kOffB;
    uint8_t* const s_a  = lds + kOffA;
    float*   const s_as = (float*)(lds + kOffAs);
    float*   const s_ws = (float*)(lds + kOffWs);
    const int32_t* const s_tok = (const int32_t*)(lds + kOffTok);
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * 32u;
    const bool srole = tid >= kMdFM && tid < kMdFM + kMdFN;
    const uint32_t nK = K / FK, P = ntile * nK;

    /* Operands one pass ahead, as the UW decode path holds them: unconditional scale loads, the
     * zero selected at the LDS store. */
    Stage8   apre;
    uint4    bpre4[kBP];
    float    pau = 0.0f;
    uint32_t pwu = 0;
    bool     pok = false;
    auto issue = [&](uint32_t p) {
        const uint32_t t = p / nK, cc = (p % nK) * FK, kbk = p % nK;
        if (tid < kMdFM) {
            const int32_t tok = s_tok[tid];
            pok = tok >= 0;
            pau = As[(size_t)(pok ? tok : 0) * as_ld + kbk];
        } else if (srole) {
            pok = true;
            pwu = md_ldu16(Wsp + (size_t)wrow(t, tid - kMdFM) * ws_ld + kbk);
        }
        if (sn < kMdFM) {
            const int32_t tok = s_tok[sn];
            const bool ok = tok >= 0;
            apre = r4d_fp8::stage8_load(Aq + (size_t)(ok ? tok : 0) * a_ld + cc + sk, ok);
        }
#pragma unroll
        for (uint32_t i = 0; i < kBP; ++i)
            bpre4[i] = md_ld16(Wp + (size_t)wrow(t, sn + i * kRPP) * w_ld + ((cc + sk) >> 1));
    };

    f8v out = r4d_fp8::acc_zero();
    issue(0u);
    for (uint32_t p = 0; p < P; ++p) {
        lds_barrier();                         /* the previous pass's reads are done */
        /* The prefetch collected in one wait, as moe_gemm_q_kernel's UW K loop does. */
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        if (sn < kMdFM) r4d_fp8::stage8_store<FK>(s_a, sn, sk, apre);
#pragma unroll
        for (uint32_t i = 0; i < kBP; ++i)
            r4d_fp8::stage8_store<FK>(s_b, sn + i * kRPP, sk, md_w4_expand(bpre4[i], tab));
        if (tid < kMdFM) {
            s_as[tid] = pok ? pau : 0.0f;
        } else if (srole) {
            const uint32_t pws = pok ? pwu : 0u;
            s_ws[tid - kMdFM] = r4d_fp8::e4m3(pws & 0xFFu) * kW4G64Scale;
            s_ws[kMdFN + tid - kMdFM] = r4d_fp8::e4m3((pws >> 8) & 0xFFu) * kW4G64Scale;
        }
        if (p + 1 < P) issue(p + 1);
        lds_barrier();

        /* Two 64-wide scale groups, each its own chain from zero, then the fold. */
        f8v raw, rx;
#pragma unroll
        for (uint32_t ks = 0; ks < FK / 2; ks += r4d_fp8::kK) {
            const i2v af = r4d_fp8::frag<FK>(s_a, 0, ks, lane);
            const i2v bf = r4d_fp8::frag<FK>(s_b, wave * 16, ks, lane);
            raw = r4d_fp8::mma(af, bf, ks == 0 ? r4d_fp8::acc_zero() : raw);
        }
#pragma unroll
        for (uint32_t ks = FK / 2; ks < FK; ks += r4d_fp8::kK) {
            const i2v af = r4d_fp8::frag<FK>(s_a, 0, ks, lane);
            const i2v bf = r4d_fp8::frag<FK>(s_b, wave * 16, ks, lane);
            rx = r4d_fp8::mma(af, bf, ks == FK / 2 ? r4d_fp8::acc_zero() : rx);
        }
        float as[8];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) as[t] = s_as[r4d_fp8::acc_row(lane, t)];
        const float wq0 = s_ws[wave * 16 + r4d_fp8::frag_c(lane)];
        const float wq1 = s_ws[kMdFN + wave * 16 + r4d_fp8::frag_c(lane)];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            float v = raw[t] * wq0;
            v += rx[t] * wq1;
            out[t] += v * as[t];
        }
        /* A column tile's last K block: its result, then a fresh accumulator. */
        if (p % nK == nK - 1) {
            done(p / nK, out);
            out = r4d_fp8::acc_zero();
        }
    }
}

/* MT 16-row tiles of int8 activation rows [m0, m0 + 16 MT) (rows at or past M dead) against 64
 * rows of an int8 weight in fragment order with its tile-major bf16 scales, over K [k0, k1):
 * gemm_i8a8_nt_m16's arithmetic, the exact int32 dot of each 128-wide block folded as
 * `out += raw * (w * a)` from zero. Lane l holds column 16 w + frag_c(l), rows acc_row(l, t). */
template <uint32_t MT, typename WRow>
__device__ __forceinline__ void md_i8_tile(f8v (&out)[MT], const uint8_t* __restrict__ A,
                                           const float* __restrict__ As, uint32_t a_ld,
                                           uint32_t as_ld, uint32_t M, uint32_t m0,
                                           const uint8_t* W, const uint16_t* Ws, uint32_t K,
                                           uint32_t k0, uint32_t k1, WRow wrow, uint8_t* lds) {
    constexpr uint32_t FK = kMdFK, kTPR = FK / 32, kRPP = kMdThr / kTPR;
    constexpr uint32_t kAR = MT * kMdFM;                  /* activation rows */
    constexpr uint32_t kLanes = r4d_fp8::kTileBytes / r4d_fp8::kLaneBytes;   /* 32 a tile */
    constexpr uint32_t kSup = FK / r4d_fp8::kSuperK;      /* 64-wide K steps a pass: 2 */
    constexpr uint32_t kPairs = kMdFN / r4d_fp8::kFragRows * kSup * kLanes;
    constexpr uint32_t kBP = kPairs / kMdThr;             /* fragment-order lanes a thread: 2 */
    static_assert(kAR <= kRPP && kPairs % kMdThr == 0 && kAR + kMdFN <= kMdThr,
                  "one staging pass covers the activation, a thread a row's or a column's scale");
    uint8_t* const s_b  = lds + kOffB;
    uint8_t* const s_a  = lds + kOffA;
    float*   const s_as = (float*)(lds + kOffAs);
    float*   const s_ws = (float*)(lds + kOffWs);
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * 32u;
    const uint32_t nkb = K / kBlock, ksuper = K / r4d_fp8::kSuperK;

    /* Each thread's fragment-order lanes: (16-row tile, 64-wide K step) of the pass, and the lane
     * within it. The weight's 16-row tiles are its rows' own (64-row items start on 64). */
    uint32_t grt[kBP], stl[kBP], fl[kBP], rtl[kBP];
#pragma unroll
    for (uint32_t i = 0; i < kBP; ++i) {
        const uint32_t pp = tid + i * kMdThr, tl = pp / kLanes;
        fl[i]  = pp % kLanes;
        rtl[i] = tl / kSup;
        stl[i] = tl % kSup;
        grt[i] = wrow(rtl[i] * r4d_fp8::kFragRows) / r4d_fp8::kFragRows;
    }
    const bool srole = tid >= kAR && tid < kAR + kMdFN;
    const uint32_t wr = srole ? wrow(tid - kAR) : 0u;

    Stage8   apre, bpre[kBP];
    float    pau = 0.0f;
    uint32_t pwu = 0;
    bool     pok = false;
    auto issue = [&](uint32_t cc) {
        const uint32_t kbk = cc / kBlock;
        if (tid < kAR) {
            const uint32_t row = m0 + tid;
            pok = row < M;
            pau = As[(size_t)(pok ? row : 0u) * as_ld + kbk];
        } else if (srole) {
            pok = true;
            pwu = md_ldu16(Ws + ((size_t)(wr / 16u) * nkb + kbk) * 16u + wr % 16u);
        }
        if (sn < kAR) {
            const uint32_t row = m0 + sn;
            const bool ok = row < M;
            apre = r4d_fp8::stage8_load(A + (size_t)(ok ? row : 0u) * a_ld + cc + sk, ok);
        }
#pragma unroll
        for (uint32_t i = 0; i < kBP; ++i)
            bpre[i] = md_ld32(W + ((size_t)grt[i] * ksuper + cc / r4d_fp8::kSuperK + stl[i]) *
                                      r4d_fp8::kTileBytes + fl[i] * r4d_fp8::kLaneBytes);
    };

    f8v raw[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        raw[m] = r4d_fp8::acc_zero();
        out[m] = r4d_fp8::acc_zero();
    }
    issue(k0);
    for (uint32_t cc = k0; cc < k1; cc += FK) {
        lds_barrier();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "global");
        if (sn < kAR) r4d_fp8::stage8_store<FK>(s_a, sn, sk, apre);
#pragma unroll
        for (uint32_t i = 0; i < kBP; ++i)
            r4d_fp8::stage8_store_frag<FK>(s_b, rtl[i] * r4d_fp8::kFragRows + (fl[i] & 15u),
                                           stl[i] * r4d_fp8::kSuperK + (fl[i] >> 4) * 8u,
                                           bpre[i]);
        if (tid < kAR) s_as[tid] = pok ? pau : 0.0f;
        else if (srole) s_ws[tid - kAR] = r4d_fp8::bscale(pok ? pwu : 0u);
        if (cc + FK < k1) issue(cc + FK);
        lds_barrier();

#pragma unroll
        for (uint32_t ks = 0; ks < FK; ks += r4d_fp8::kK) {
            const i2v bf = r4d_fp8::frag<FK>(s_b, wave * 16, ks, lane);
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m)
                raw[m] = r4d_fp8::mma8<true>(r4d_fp8::frag<FK>(s_a, m * kMdFM, ks, lane), bf,
                                             raw[m]);
        }
        const float ws = s_ws[wave * 16 + r4d_fp8::frag_c(lane)];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m)
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                out[m][t] += r4d_fp8::acc_val<true>(raw[m][t]) *
                             (ws * s_as[m * kMdFM + r4d_fp8::acc_row(lane, t)]);
                raw[m][t] = 0.0f;
            }
    }
}

/* This workgroup's stores visible device-wide, then its arrival on `ctr`; true in the workgroup
 * that completes `target`, which resets the counter for the next launch and acquires the others'
 * stores (router_gemm_topk_scatter's handshake). */
__device__ __forceinline__ bool md_arrive(unsigned int* ctr, uint32_t target, uint32_t* s_last) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
        *s_last = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
                  target;
    __syncthreads();
    if (!*s_last) return false;
    if (threadIdx.x == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    return true;
}

/* ==================================================================== moe_dec_up */

__device__ __forceinline__ void md_up_routed(const UpArgs& p, uint32_t r, uint8_t* lds) {
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    /* (window, place) fast, then (group, quarter): the (tile, run) grid's order. */
    const uint32_t x = r % p.X, y = r / p.X, g = y / 4u, qtr = y % 4u;
    bool hit = false;
    uint32_t e = 0, rs = 0, re = 0;
    (void)md_tiles(p.off, p.n_expert, p.T, x / kMdFM, x % kMdFM, lds, &hit, &e, &rs, &re);
    if (!hit) return;
    /* The class and this group's place in the expert: gate rows [0, fc), up rows [fc, 2 fc). A
     * narrower class has no group past its width, and the down projection reads none of it. */
    const bool odd = (e & 1u) != 0;
    const uint32_t fc = (odd ? p.c1.n : p.c0.n) / 2u;
    const uint32_t c0 = g * kBlock;
    if (c0 >= fc) return;
    int32_t* const s_tok = (int32_t*)(lds + kOffTok);
    if (tid < kMdFM) s_tok[tid] = rs + tid < re ? p.sorted[rs + tid] / (int32_t)p.top_k : -1;
    lds_barrier();
    const uint32_t ent = e >> 1;
    const uint8_t*  Wp  = md_uw(md_wtab(odd ? p.c1.w : p.c0.w, odd ? p.c1.w_s0 : p.c0.w_s0, ent));
    const uint16_t* Wsp = md_uw((const uint16_t*)md_wtab(odd ? p.c1.s : p.c0.s,
                                                         odd ? p.c1.s_s0 : p.c0.s_s0, ent));
    const uint32_t K = odd ? p.c1.k : p.c0.k;
    const uint32_t w_ld = odd ? p.c1.w_ld : p.c0.w_ld, ws_ld = odd ? p.c1.s_ld : p.c0.s_ld;
    /* The quarter's 64 rows: gate or up (part 0 or 1 of the weight and of the output), first or
     * second half of the group. */
    const uint32_t part = qtr / 2u, j0 = c0 + (qtr % 2u) * kMdFN;
    const uint32_t wn0 = part * fc + j0, n0 = part * p.ff + j0;
    auto wrow = [&](uint32_t, uint32_t c) { return wn0 + c; };
    auto done = [&](uint32_t, const f8v& out) {
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            const uint32_t row = rs + r4d_fp8::acc_row(lane, t);
            if (row < re)
                p.gu[(size_t)row * p.gu_ld + n0 + wave * 16 + r4d_fp8::frag_c(lane)] =
                    f32_to_bf16(out[t]);
        }
    };
    md_w4_tiles(p.aq, p.as, p.a_ld, p.as_ld, Wp, Wsp, K, w_ld, ws_ld, 1u, wrow, done, p.tab, lds);

    /* The group's fourth quarter quantises it: gated_had_quant_fp8 over its rows, one wave a row,
     * from the bf16 gate_up the quarters stored. */
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel + 12);
    if (!md_arrive(&p.ctr[kMdShGroups + x * p.ng + g], 4u, s_last)) return;
    for (uint32_t i = rs + wave; i < re; i += kMdWaves) {
        const uint16_t* const gr = p.gu + (size_t)i * p.gu_ld;
        const uint32_t c = c0 + 4 * lane;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = md_silu(gr[c + k], gr[p.ff + c + k]);
        r4d_fwht_wave<(int)kBlock>(v, (int)lane);
        md_quant_group<false>(v, p.s, p.q + (size_t)i * p.q_ld, (size_t)i * p.s_ld + g, c, p.ff,
                              lane);
    }
}

__device__ __forceinline__ void md_up_shared(const UpArgs& p, uint32_t b, uint8_t* lds) {
    const uint32_t lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
    /* A 64-row tile of the [gate | up] weight over one K slice. */
    const uint32_t nct = 2u * p.nsh / kMdFN, ct = b % nct, z = b / nct;
    const uint32_t k0 = p.sck ? z * p.sck : 0u;
    const uint32_t k1 = p.sck ? std::min(p.K, k0 + p.sck) : p.K;
    auto wrow = [&](uint32_t c) { return ct * kMdFN + c; };
    f8v out[2];
    md_i8_tile<2>(out, p.sa, p.sas, p.sa_ld, p.sas_ld, p.M, 0u, p.sw, p.sws, p.K, k0, k1, wrow,
                  lds);
    /* The slice's partial, f32, as the split tile stores it. */
    const uint32_t N2 = 2u * p.nsh;
    float* const pz = p.part + (size_t)z * p.M * N2;
#pragma unroll
    for (uint32_t m = 0; m < 2; ++m)
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            const uint32_t row = m * kMdFM + r4d_fp8::acc_row(lane, t);
            if (row < p.M) pz[(size_t)row * N2 + ct * kMdFN + wave * 16 + r4d_fp8::frag_c(lane)] = out[m][t];
        }
    /* A quantiser group is gate tiles 2g, 2g + 1 and up tiles nsh/64 + 2g, + 1, over every slice;
     * the last of them sums the slices and quantises. */
    const uint32_t g = (ct % (p.nsh / kMdFN)) / 2u;
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel + 12);
    if (!md_arrive(&p.ctr[g], 4u * p.nz, s_last)) return;
    const uint32_t c = g * kBlock + 4 * lane;
    for (uint32_t row = wave; row < p.M; row += kMdWaves) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            /* The finisher's sum: from 0.0f in slice order, or the one partial when unsplit. */
            float gs = 0.0f, us = 0.0f;
            if (p.nz == 1) {
                gs = p.part[(size_t)row * N2 + c + k];
                us = p.part[(size_t)row * N2 + p.nsh + c + k];
            } else {
                for (uint32_t zz = 0; zz < p.nz; ++zz) {
                    gs += p.part[((size_t)zz * p.M + row) * N2 + c + k];
                    us += p.part[((size_t)zz * p.M + row) * N2 + p.nsh + c + k];
                }
            }
            v[k] = md_silu(f32_to_bf16(gs), f32_to_bf16(us));
        }
        md_quant_group<true>(v, p.ss, p.sq + (size_t)row * p.sq_ld, (size_t)row * p.ss_ld + g, c,
                             p.nsh, lane);
    }
}

__global__ __launch_bounds__(kMdThr) void moe_dec_up_kernel(const UpArgs p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kMdLds];
    if (blockIdx.x < p.nsi) md_up_shared(p, blockIdx.x, lds);
    else md_up_routed(p, blockIdx.x - p.nsi, lds);
}

/* ==================================================================== moe_dec_down */

/* The combine of the column group at n0: every token's routed rows summed in slot order with the
 * shared expert folded in, r4d_ar_gather_word's arithmetic over the slot table
 * r4d_ar_gather_hc_write builds. */
__device__ __forceinline__ void md_combine(const DownArgs& p, uint32_t n0, uint32_t width,
                                           uint8_t* lds) {
    const uint32_t tid = threadIdx.x, K = p.top_k, nslot = p.M * K;
    int*   const s_i = (int*)(lds + kOffB);
    float* const s_w = (float*)(lds + kOffB + kMdMaxSlots * 4);
    float* const s_g = (float*)(lds + kOffB + kMdMaxSlots * 8);
    for (uint32_t x = tid; x < nslot; x += kMdThr) s_i[x] = -1;
    __syncthreads();
    for (uint32_t i = tid; i < p.T; i += kMdThr) {
        const int f = p.sorted[i];
        if (f >= 0 && f < (int)nslot) s_i[f] = (int)i;
    }
    for (uint32_t x = tid; x < nslot; x += kMdThr)
        s_w[x] = bf2f(p.ew[(size_t)(x / K) * p.ew_ld + x % K]);
    if (p.sh)
        for (uint32_t r = tid; r < p.M; r += kMdThr) {
            const float v0 = bf2f(p.sg[(size_t)r * p.sg_ld]);
            s_g[r] = p.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
        }
    __syncthreads();
    R4dArGather G;
    G.ye = p.ye; G.ew = p.ew; G.sorted = p.sorted; G.sh = p.sh; G.sg = p.sg;
    G.ye_ld = (long)p.ye_ld; G.ew_ld = (long)p.ew_ld; G.sh_ld = (long)p.sh_ld;
    G.sg_ld = (long)p.sg_ld; G.top_k = (int)K; G.T = (int)p.T; G.sig = (int)p.sig;
    const uint32_t wpr = width / 8u;                     /* 16-byte words a row of the group */
    for (uint32_t w = tid; w < p.M * wpr; w += kMdThr) {
        const uint32_t row = w / wpr, i0 = n0 + (w % wpr) * 8u;
        const int4 o = r4d_ar_gather_word<false>(G, nullptr, s_i, s_w, s_g, (int)row, (int)row,
                                                  (int)i0);
        *reinterpret_cast<int4*>(p.y + (size_t)row * p.y_ld + i0) = o;
    }
}

__global__ __launch_bounds__(kMdThr) void moe_dec_down_kernel(const DownArgs p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kMdLds];
    const uint32_t tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
    const uint32_t item = blockIdx.x, cg = blockIdx.y, n0 = cg * p.G * kMdFN;
    const bool shared = item < p.nst;
    const uint32_t x = shared ? 0u : item - p.nst;
    /* Every workgroup counts the run tiles: the combine's arrival target is them and the shared
     * tiles. */
    bool hit = false;
    uint32_t e = 0, rs = 0, re = 0;
    const uint32_t ntile = md_tiles(p.off, p.n_expert, p.T, x / kMdFM, shared ? kMdFM : x % kMdFM,
                                    lds, &hit, &e, &rs, &re);
    const uint32_t target = p.nst + ntile;

    bool worked = false;
    if (shared) {
        /* A 16-token tile of the shared expert's down, G 64-column tiles: its output columns are
         * weight rows. */
        const uint32_t m0 = item * kMdFM;
        for (uint32_t t = 0; t < p.G; ++t) {
            const uint32_t c0 = n0 + t * kMdFN;
            auto wrow = [&](uint32_t c) { return c0 + c; };
            f8v res[1];
            md_i8_tile<1>(res, p.sa, p.sas, p.sa_ld, p.sas_ld, p.M, m0, p.sw, p.sws, p.nsh, 0u,
                          p.nsh, wrow, lds);
#pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t row = m0 + r4d_fp8::acc_row(lane, k);
                if (row < p.M)
                    p.sh[(size_t)row * p.sh_ld + c0 + wave * 16 + r4d_fp8::frag_c(lane)] =
                        f32_to_bf16(res[0][k]);
            }
        }
        worked = true;
    } else if (hit) {
        /* Run tile (window, place)'s down over the group's columns: rows [rs, re) of gate_up's
         * codes, sorted order. */
        int32_t* const s_tok = (int32_t*)(lds + kOffTok);
        if (tid < kMdFM) s_tok[tid] = rs + tid < re ? (int32_t)(rs + tid) : -1;
        lds_barrier();
        const bool odd = (e & 1u) != 0;
        const uint32_t ent = e >> 1;
        const uint8_t*  Wp  = md_uw(md_wtab(odd ? p.c1.w : p.c0.w, odd ? p.c1.w_s0 : p.c0.w_s0, ent));
        const uint16_t* Wsp = md_uw((const uint16_t*)md_wtab(odd ? p.c1.s : p.c0.s,
                                                             odd ? p.c1.s_s0 : p.c0.s_s0, ent));
        const uint32_t K = odd ? p.c1.k : p.c0.k;
        const uint32_t w_ld = odd ? p.c1.w_ld : p.c0.w_ld, ws_ld = odd ? p.c1.s_ld : p.c0.s_ld;
        auto wrow = [&](uint32_t t, uint32_t c) { return n0 + t * kMdFN + c; };
        auto done = [&](uint32_t t, const f8v& out) {
#pragma unroll
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t row = rs + r4d_fp8::acc_row(lane, k);
                if (row < re)
                    p.ye[(size_t)row * p.ye_ld + n0 + t * kMdFN + wave * 16 + r4d_fp8::frag_c(lane)] =
                        f32_to_bf16(out[k]);
            }
        };
        md_w4_tiles(p.aq, p.as, p.a_ld, p.as_ld, Wp, Wsp, K, w_ld, ws_ld, p.G, wrow, done, p.tab,
                    lds);
        worked = true;
    }

    /* A workgroup past the tiles counts nothing, unless nothing counts at all (no shared expert
     * and no run tile), when item 0 combines. */
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel + 12);
    if (worked) {
        if (!md_arrive(&p.ctr[cg], target, s_last)) return;
    } else if (!(target == 0 && item == 0)) {
        return;
    }
    md_combine(p, n0, p.G * kMdFN, lds);
}

/* ==================================================================== the arrival counters
 *
 * Both ops take their counters at init, as router_gemm_topk_scatter takes its one (r4d_moe.hip,
 * "the arrival counter"): they persist between launches, zeroed (the workgroup completing a count
 * resets it), so scratch cannot hold them, and taking them at init keeps them inside the VRAM
 * budget. init sizes them for the widest step (md_ctr_words) and a launch past that is
 * refused. They are carved a line at a time from one zeroed block a device, never reused while the
 * block lives (a returned slice may not be zero if its last launch did not finish), and the block
 * is freed with its last instance. Qwen3.8-Flash-Next at 32 tokens takes 976 words for moe_dec_up
 * and 40 for moe_dec_down, so a block serves some hundred declares of its 48 layers. */
constexpr uint32_t kMdPoolWords = 1u << 20;   /* 4 MiB a device */
constexpr uint32_t kMdLine      = 16;         /* words a 64-byte line */

struct MdPool {
    unsigned int* base = nullptr;
    uint32_t next = 0;                        /* words handed out */
    uint32_t live = 0;
};
struct MdInst {
    int dev = 0;
    unsigned int* ctr = nullptr;
    uint32_t words = 0;
};
std::mutex g_md_mu;
std::map<int, MdPool> g_md_pools;

/* ==================================================================== the launchers */

/* Operand positions (oMoeDecUp, oMoeDecDown in r4d_rows.cpp). Both start as moe_gemm_q's, so the
 * expert tables sit where its layout hook expects them. */
enum { MU_A = 0, MU_AS = 1, MU_W = 2, MU_WS = 3, MU_SORTED = 4, MU_OFF = 5, MU_WO = 6, MU_WOS = 7,
       MU_GU = 8, MU_Q = 9, MU_QS = 10, MU_SA = 11, MU_SAS = 12, MU_SW = 13, MU_SWS = 14,
       MU_SQ = 15, MU_SQS = 16 };
enum { MD_A = 0, MD_AS = 1, MD_W = 2, MD_WS = 3, MD_SORTED = 4, MD_OFF = 5, MD_WO = 6, MD_WOS = 7,
       MD_EW = 8, MD_YE = 9, MD_Y = 10, MD_SA = 11, MD_SAS = 12, MD_SW = 13, MD_SWS = 14,
       MD_SG = 15, MD_SH = 16 };

/* moe_dec_down's column tiles a workgroup: one, or two from kMdG2Rows routed rows on, as
 * moe_down_dec_kernel's rule (kMoeDownDecG2Rows); a constant, so a recorded pass and a live one
 * agree. */
constexpr long long kMdG2Rows = 200;

/* A table operand as moe_gemm_launch reads one (wtab_of): a zero leading stride marks a pointer
 * array, else a stacked plane whose stride is in elements of the weight's own width. */
int md_wtab_of(const RadTensor* t, uint32_t dtype, int bits, long long cnt, long long rows,
               long long cols, const void* const** tab, size_t* stride0, long long* ld) {
    if (!t || !t->data || t->rank != 3) return R4D_NO(RAD_E_SHAPE);
    if (t->dtype != dtype) return R4D_NO(RAD_E_DTYPE);
    if (t->shape[0] < cnt || t->shape[1] < rows || t->shape[2] < cols) return R4D_NO(RAD_E_SHAPE);
    if (t->stride[2] != 1) return R4D_NO(RAD_E_STRIDE);
    *tab = (const void* const*)t->data;
    *stride0 = (size_t)((t->stride[0] * (int64_t)bits) / 8);
    *ld = t->stride[1];
    return RAD_OK;
}

/* One class of w4nl64a8h experts as moe_gemm_launch<2> builds its MoeCls: codes R4D_DT_MOEW4
 * [n, k], E4M3 scales a 64 of K, the scale pitch a 16-bit word a 128 of K. */
int md_cls(const RadTensor* w, const RadTensor* ws, long long cnt, long long n, long long k,
           Cls* c) {
    long long w_ld = 0, ws_ld = 0;
    size_t w_s0 = 0, s_s0 = 0;
    int rc = md_wtab_of(w, (uint32_t)R4D_DT_MOEW4, 4, cnt, n, k, &c->w, &w_s0, &w_ld);
    if (rc != RAD_OK) return rc;
    rc = md_wtab_of(ws, RAD_F8E4M3, 8, cnt, n, k / (kBlock / 2), &c->s, &s_s0, &ws_ld);
    if (rc != RAD_OK) return rc;
    if (w_ld % 2) return R4D_NO(RAD_E_STRIDE);
    if (w_s0 > 0xFFFFFFFFull || s_s0 > 0xFFFFFFFFull) return R4D_NO(RAD_E_STRIDE);
    c->w_s0 = (uint32_t)w_s0;
    c->s_s0 = (uint32_t)s_s0;
    c->n = (uint32_t)n;
    c->k = (uint32_t)k;
    c->w_ld = (uint32_t)(w_ld / 2);
    c->s_ld = (uint32_t)(k / kBlock);
    return RAD_OK;
}

/* The routed half both ops share: geometry, the two classes, the sort. T is the sorted rows a
 * launch serves (M * top_k), M its tokens. */
struct MdRouted {
    Cls c0{}, c1{};
    long long N = 0, K = 0, Nc[2] = {}, Kc[2] = {}, n_expert = 0, top_k = 0, M = 0, T = 0;
};
int md_routed(const RadArgs* a, MdRouted* r) {
    const RadTensor* sorted = r4d_opt(a, MU_SORTED);
    const RadTensor* off    = r4d_opt(a, MU_OFF);
    if (!sorted || !off || !sorted->data || !off->data) return R4D_NO(RAD_E_INVAL);
    if (sorted->dtype != RAD_I32 || off->dtype != RAD_I32) return R4D_NO(RAD_E_DTYPE);
    const char* dt = r4d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "w4nl64a8h")) return R4D_NO(RAD_E_DTYPE);
    if (r4d_geti_or(a, "group", kBlock) != (long long)kBlock) return R4D_NO(RAD_E_SHAPE);
    r->Nc[0] = r4d_geti_or(a, "N", 0);
    r->Kc[0] = r4d_geti_or(a, "K", 0);
    r->Nc[1] = r4d_geti_or(a, "N_odd", r->Nc[0]);
    r->Kc[1] = r4d_geti_or(a, "K_odd", r->Kc[0]);
    r->n_expert = r4d_geti_or(a, "n_expert", 0);
    r->top_k = r4d_geti_or(a, "top_k", 0);
    if (r->n_expert < 2 || r->n_expert > (long long)kMaxExpert || r->top_k < 1 ||
        r->top_k > (long long)kWave)
        return R4D_NO(RAD_E_SHAPE);
    for (int q = 0; q < 2; ++q) {
        if (r->Nc[q] <= 0 || r->Kc[q] <= 0 || r->Kc[q] % kBlock) return R4D_NO(RAD_E_SHAPE);
        r->N = std::max(r->N, r->Nc[q]);
        r->K = std::max(r->K, r->Kc[q]);
    }
    r->T = r4d_numel(sorted);
    if (r->T < 1 || r->T % r->top_k || !r4d_contig(sorted)) return R4D_NO(RAD_E_SHAPE);
    r->M = r->T / r->top_k;
    if (r->M > (long long)kMdTok || r->T > (long long)kMdMaxSlots) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(off) < r->n_expert + 1 || !r4d_contig(off)) return R4D_NO(RAD_E_SHAPE);
    int rc = md_cls(r4d_opt(a, MU_W), r4d_opt(a, MU_WS), (r->n_expert + 1) / 2, r->Nc[0], r->Kc[0],
                    &r->c0);
    if (rc == RAD_OK)
        rc = md_cls(r4d_opt(a, MU_WO), r4d_opt(a, MU_WOS), r->n_expert / 2, r->Nc[1], r->Kc[1],
                    &r->c1);
    return rc;
}

/* An int8 weight in fragment order, [N, K], and its scale plane [N, K/128] (tile-major in memory,
 * r4d_fp8_layout.cpp), as gemm_i8a8_nt_m16 receives them. */
int md_i8w(const RadTensor* w, const RadTensor* ws, long long N, long long K) {
    if (!w || !ws || !w->data || !ws->data) return R4D_NO(RAD_E_INVAL);
    if (w->dtype != RAD_I8 || ws->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (w->rank != 2 || ws->rank != 2 || w->shape[0] != N || w->shape[1] != K ||
        ws->shape[0] != N || ws->shape[1] != K / (long long)kBlock)
        return R4D_NO(RAD_E_SHAPE);
    if (N % kMdFN || K % kBlock || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);
    return RAD_OK;
}

/* [rows, n] at a row pitch, n dense: the pitch in elements, or -1. */
long long md_pitch(const RadTensor* t, uint32_t dtype, long long rows, long long n) {
    if (!t || !t->data || t->dtype != dtype) return -1;
    long long got = 0;
    const long long ld = r4d_rows_pitch(t, n, &got);
    return ld >= n && got >= rows ? ld : -1;
}

/* The shared gate_up's K split at M tokens (the narrow tile's own), and the scratch its partials
 * take. */
int md_up_split(long long M, long long K, long long nsh, int* ck) {
    *ck = 0;
    return r4d_gemm_fp8a8_nt_m16_split((int)M, (int)K, (int)(2 * nsh), ck);
}

}  // namespace

extern "C" int64_t r4d_rad_moe_dec_up_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), K = r4d_geti_or(a, "K", 0);
    const long long nsh = r4d_geti_or(a, "N_sh", 0) / 2;
    if (M < 1 || K < 1 || nsh < 1) return 0;
    /* The split does not shrink with M at these shapes (it follows N / 16); the bound is taken at
     * every M of the band anyway, so a smaller launch never needs more than this. */
    int64_t need = 0;
    for (long long m = 1; m <= std::min(M, (long long)kMdTok); ++m) {
        int ck = 0;
        const int nz = md_up_split(m, K, nsh, &ck);
        need = std::max<int64_t>(need, (int64_t)std::max(nz, 1) * m * 2 * nsh * 4);
    }
    return need;
}

namespace {

/* moe_dec_up's arguments into its block, checked as the launch checks them (the one launch,
 * moe_dec_one, fills its gate_up half here too). `inst` is the op instance's counters. */
int md_up_fill(const RadArgs* a, const MdInst* inst, UpArgs* pp) {
    UpArgs& p = *pp;
    MdRouted r;
    int rc = md_routed(a, &r);
    if (rc != RAD_OK) return rc;
    if (r4d_geti_or(a, "parts", 2) != 2) return R4D_NO(RAD_E_SHAPE);
    /* gate_up: a class is two parts of its width, each whole quantiser groups, over one K. */
    for (int q = 0; q < 2; ++q)
        if (r.Nc[q] % (2 * kBlock) || r.Kc[q] != r.K) return R4D_NO(RAD_E_SHAPE);
    const long long ff = r.N / 2, K = r.K;
    const long long nsh = r4d_geti_or(a, "N_sh", 0) / 2;
    const char* sdt = r4d_gets(a, "sh_dtype");
    if (nsh < (long long)kBlock || nsh % kBlock || !sdt || std::strcmp(sdt, "i8a8"))
        return R4D_NO(RAD_E_SHAPE);

    const long long a_ld   = md_pitch(r4d_opt(a, MU_A), RAD_F8E4M3, r.M, K);
    const long long as_ld  = md_pitch(r4d_opt(a, MU_AS), RAD_F32, r.M, K / kBlock);
    const long long gu_ld  = md_pitch(r4d_opt(a, MU_GU), RAD_BF16, r.T, 2 * ff);
    const long long q_ld   = md_pitch(r4d_opt(a, MU_Q), RAD_F8E4M3, r.T, ff);
    const long long s_ld   = md_pitch(r4d_opt(a, MU_QS), RAD_F32, r.T, ff / kBlock);
    const long long sa_ld  = md_pitch(r4d_opt(a, MU_SA), RAD_I8, r.M, K);
    const long long sas_ld = md_pitch(r4d_opt(a, MU_SAS), RAD_F32, r.M, K / kBlock);
    const long long sq_ld  = md_pitch(r4d_opt(a, MU_SQ), RAD_I8, r.M, nsh);
    const long long ss_ld  = md_pitch(r4d_opt(a, MU_SQS), RAD_F32, r.M, nsh / kBlock);
    if (a_ld < 0 || as_ld < 0 || gu_ld < 0 || q_ld < 0 || s_ld < 0 || sa_ld < 0 || sas_ld < 0 ||
        sq_ld < 0 || ss_ld < 0)
        return R4D_NO(RAD_E_SHAPE);
    if (q_ld % 4 || sq_ld % 4) return R4D_NO(RAD_E_STRIDE);   /* a dword of codes a lane */
    rc = md_i8w(r4d_opt(a, MU_SW), r4d_opt(a, MU_SWS), 2 * nsh, K);
    if (rc != RAD_OK) return rc;
    /* The narrow tile's split of this projection at this many tokens, and room for its partials. */
    int ck = 0;
    const int nz = md_up_split(r.M, K, nsh, &ck);
    if (nz < 1 || (nz > 1 && (ck <= 0 || ck % (int)kMdFK))) return R4D_NO(RAD_E_SHAPE);
    if (!a->scratch || a->scratch_bytes < (int64_t)nz * r.M * 2 * nsh * 4) return R4D_NO(RAD_E_NOMEM);
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    const long long ng = ff / kBlock, X = kMdFM * ((r.T + kMdFM - 1) / kMdFM);
    if (nsh / kBlock > (long long)kMdShGroups || kMdShGroups + X * ng > (long long)inst->words)
        return R4D_NO(RAD_E_SHAPE);

    std::memset(&p, 0, sizeof p);           /* the padding is part of the argument bytes */
    p.aq = (const uint8_t*)r4d_opt(a, MU_A)->data;
    p.as = (const float*)r4d_opt(a, MU_AS)->data;
    p.sorted = (const int32_t*)r4d_opt(a, MU_SORTED)->data;
    p.off = (const int32_t*)r4d_opt(a, MU_OFF)->data;
    p.c0 = r.c0;
    p.c1 = r.c1;
    for (int i = 0; i < 4; ++i) p.tab[i] = kW4nlPerm[i];
    p.gu = (uint16_t*)r4d_opt(a, MU_GU)->data;
    p.q = (uint8_t*)r4d_opt(a, MU_Q)->data;
    p.s = (float*)r4d_opt(a, MU_QS)->data;
    p.a_ld = (uint32_t)a_ld; p.as_ld = (uint32_t)as_ld; p.gu_ld = (uint32_t)gu_ld;
    p.q_ld = (uint32_t)q_ld; p.s_ld = (uint32_t)s_ld;
    p.M = (uint32_t)r.M; p.T = (uint32_t)r.T; p.ff = (uint32_t)ff;
    p.n_expert = (uint32_t)r.n_expert; p.top_k = (uint32_t)r.top_k;
    p.ng = (uint32_t)ng; p.X = (uint32_t)X;
    p.sa = (const uint8_t*)r4d_opt(a, MU_SA)->data;
    p.sas = (const float*)r4d_opt(a, MU_SAS)->data;
    p.sw = (const uint8_t*)r4d_opt(a, MU_SW)->data;
    p.sws = (const uint16_t*)r4d_opt(a, MU_SWS)->data;
    p.sq = (uint8_t*)r4d_opt(a, MU_SQ)->data;
    p.ss = (float*)r4d_opt(a, MU_SQS)->data;
    p.part = (float*)a->scratch;
    p.sa_ld = (uint32_t)sa_ld; p.sas_ld = (uint32_t)sas_ld;
    p.sq_ld = (uint32_t)sq_ld; p.ss_ld = (uint32_t)ss_ld;
    p.K = (uint32_t)K; p.nsh = (uint32_t)nsh;
    p.sck = nz > 1 ? (uint32_t)ck : 0u;
    p.nz = (uint32_t)nz;
    p.nsi = (uint32_t)(2 * nsh / kMdFN * nz);
    p.ctr = inst->ctr;
    return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_moe_dec_up(const RadArgs* a, RadStream stream) {
    const MdInst* const inst = (const MdInst*)a->instance;
    UpArgs p;
    int rc = md_up_fill(a, inst, &p);
    if (rc != RAD_OK) return rc;
    const uint32_t ng = p.ng, X = p.X;

    /* MAINLOBE RADIANCE_MOE_PERSIST: the same items as a packed work list in a persistent grid
     * (r4d_moe_persist.hip), its claim counter the line init keeps past the instance's words. */
    if (r4d_mp_mode() >= 1) return r4d_mp_up(p, inst->ctr + inst->words, inst->words, stream);

    /* The shared items, then (run-tile slot, group, quarter), slots fast. Stepped past the
     * full-card cliff (r4d_cliff_rows); a workgroup past the end finds no tile and leaves. */
    const uint32_t gx = r4d_cliff_rows((uint32_t)(p.nsi + X * ng * 4), 1u, kMdWaves);
    rc = R4D_EMIT(stream, moe_dec_up_kernel, dim3(gx), dim3(kMdThr), 0, p);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

namespace {

/* moe_dec_down's arguments into its block, as the launch checks them (moe_dec_one fills its down
 * half here through a view of its operands). */
int md_down_fill(const RadArgs* a, const MdInst* inst, DownArgs* pp) {
    DownArgs& p = *pp;
    MdRouted r;
    int rc = md_routed(a, &r);
    if (rc != RAD_OK) return rc;
    if (r4d_geti_or(a, "parts", 1) != 1) return R4D_NO(RAD_E_SHAPE);
    const long long n = r.Nc[0], ff = r.K;
    const long long G = r.T >= kMdG2Rows ? 2 : 1;
    /* down: every class is the full output width, in whole column groups. */
    if (r.Nc[1] != n || n % (G * kMdFN)) return R4D_NO(RAD_E_SHAPE);
    const long long nsh = r4d_geti_or(a, "K_sh", 0);
    const char* sdt = r4d_gets(a, "sh_dtype");
    if (nsh < (long long)kBlock || nsh % kBlock || !sdt || std::strcmp(sdt, "i8a8"))
        return R4D_NO(RAD_E_SHAPE);
    const char* act = r4d_gets(a, "act");
    if (act && std::strcmp(act, "sigmoid") && std::strcmp(act, "none"))
        return R4D_NO(RAD_E_UNSUPPORTED);

    const long long a_ld   = md_pitch(r4d_opt(a, MD_A), RAD_F8E4M3, r.T, ff);
    const long long as_ld  = md_pitch(r4d_opt(a, MD_AS), RAD_F32, r.T, ff / kBlock);
    const long long ew_ld  = md_pitch(r4d_opt(a, MD_EW), RAD_BF16, r.M, r.top_k);
    const long long ye_ld  = md_pitch(r4d_opt(a, MD_YE), RAD_BF16, r.T, n);
    const long long y_ld   = md_pitch(r4d_opt(a, MD_Y), RAD_BF16, r.M, n);
    const long long sa_ld  = md_pitch(r4d_opt(a, MD_SA), RAD_I8, r.M, nsh);
    const long long sas_ld = md_pitch(r4d_opt(a, MD_SAS), RAD_F32, r.M, nsh / kBlock);
    const long long sg_ld  = md_pitch(r4d_opt(a, MD_SG), RAD_BF16, r.M, 1);
    const long long sh_ld  = md_pitch(r4d_opt(a, MD_SH), RAD_BF16, r.M, n);
    if (a_ld < 0 || as_ld < 0 || ew_ld < 0 || ye_ld < 0 || y_ld < 0 || sa_ld < 0 || sas_ld < 0 ||
        sg_ld < 0 || sh_ld < 0)
        return R4D_NO(RAD_E_SHAPE);
    /* 16-byte words: the combine's loads and stores, as the gathering write's. */
    if (ye_ld % 8 || y_ld % 8 || sh_ld % 8) return R4D_NO(RAD_E_STRIDE);
    rc = md_i8w(r4d_opt(a, MD_SW), r4d_opt(a, MD_SWS), n, nsh);
    if (rc != RAD_OK) return rc;
    /* The shared down is never split at these shapes (K below 512, or N wide enough); checked,
     * since an unsplit sum is what this kernel computes. */
    int ck = 0;
    if (r4d_gemm_fp8a8_nt_m16_split((int)r.M, (int)nsh, (int)n, &ck) != 1)
        return R4D_NO(RAD_E_SHAPE);
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    if (n / (G * kMdFN) > (long long)inst->words) return R4D_NO(RAD_E_SHAPE);

    std::memset(&p, 0, sizeof p);
    p.aq = (const uint8_t*)r4d_opt(a, MD_A)->data;
    p.as = (const float*)r4d_opt(a, MD_AS)->data;
    p.sorted = (const int32_t*)r4d_opt(a, MD_SORTED)->data;
    p.off = (const int32_t*)r4d_opt(a, MD_OFF)->data;
    p.c0 = r.c0;
    p.c1 = r.c1;
    for (int i = 0; i < 4; ++i) p.tab[i] = kW4nlPerm[i];
    p.ye = (uint16_t*)r4d_opt(a, MD_YE)->data;
    p.ew = (const uint16_t*)r4d_opt(a, MD_EW)->data;
    p.y = (uint16_t*)r4d_opt(a, MD_Y)->data;
    p.a_ld = (uint32_t)a_ld; p.as_ld = (uint32_t)as_ld; p.ye_ld = (uint32_t)ye_ld;
    p.ew_ld = (uint32_t)ew_ld; p.y_ld = (uint32_t)y_ld;
    p.M = (uint32_t)r.M; p.T = (uint32_t)r.T; p.n = (uint32_t)n;
    p.n_expert = (uint32_t)r.n_expert; p.top_k = (uint32_t)r.top_k;
    p.nst = (uint32_t)((r.M + kMdFM - 1) / kMdFM);
    p.G = (uint32_t)G;
    p.sa = (const uint8_t*)r4d_opt(a, MD_SA)->data;
    p.sas = (const float*)r4d_opt(a, MD_SAS)->data;
    p.sw = (const uint8_t*)r4d_opt(a, MD_SW)->data;
    p.sws = (const uint16_t*)r4d_opt(a, MD_SWS)->data;
    p.sg = (const uint16_t*)r4d_opt(a, MD_SG)->data;
    p.sh = (uint16_t*)r4d_opt(a, MD_SH)->data;
    p.sa_ld = (uint32_t)sa_ld; p.sas_ld = (uint32_t)sas_ld; p.sg_ld = (uint32_t)sg_ld;
    p.sh_ld = (uint32_t)sh_ld; p.nsh = (uint32_t)nsh;
    p.sig = (act && !std::strcmp(act, "none")) ? 0u : 1u;
    p.ctr = inst->ctr;
    return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_moe_dec_down(const RadArgs* a, RadStream stream) {
    const MdInst* const inst = (const MdInst*)a->instance;
    DownArgs p;
    int rc = md_down_fill(a, inst, &p);
    if (rc != RAD_OK) return rc;
    const long long n = p.n, G = p.G;

    /* MAINLOBE RADIANCE_MOE_PERSIST: as moe_dec_up's (above); the persistent form picks its own
     * column tiles an item. */
    if (r4d_mp_mode() >= 1) return r4d_mp_down(p, inst->ctr + inst->words, inst->words, stream);

    /* (item, column group): the shared tiles, then the run-tile slots (16 a window), along x, as
     * moe_down_dec_kernel's grid. Stepped past the full-card cliff. */
    const long long X = kMdFM * ((p.T + kMdFM - 1) / kMdFM);
    const uint32_t gy = (uint32_t)(n / (G * kMdFN));
    const uint32_t gx = r4d_cliff_rows((uint32_t)(p.nst + X), gy, kMdWaves);
    rc = R4D_EMIT(stream, moe_dec_down_kernel, dim3(gx, gy), dim3(kMdThr), 0, p);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ==================================================================== moe_dec_one
 *
 * MAINLOBE RADIANCE_MOE_PERSIST=2 (mainlobe/MOE2.md): both launches in one persistent grid
 * (r4d_moe_persist.hip, moe_persist_one_kernel). Its operands are moe_dec_up's seventeen, then the
 * down's: the down tables (each class's codes and scales), the routing weights, y_expert (inout),
 * y, the shared down's weight and scale, the shared gate and the shared output. The down half
 * reads the codes the gate_up half writes (q, q_scale, sh_q, sh_q_scale). Its parameters are
 * moe_dec_up's, then the down's N_dn, K_dn, K_dn_odd, K_sh and act. Each half is filled and checked
 * as its own op's launch does it: the gate_up half from the operands as they stand, the down half
 * through a view that puts them where moe_dec_down's are. */
enum { MO_DW = 17, MO_DWS = 18, MO_DWO = 19, MO_DWOS = 20, MO_EW = 21, MO_YE = 22, MO_Y = 23,
       MO_SDW = 24, MO_SDWS = 25, MO_SG = 26, MO_SH = 27, MO_N = 28 };

namespace {

struct MdDownView {
    RadTensor t[17];
    RadParam  p[12];
    RadArgs   a;
};
int md_down_view(const RadArgs* a, MdDownView* v) {
    if (!a || !a->t || a->n_t < MO_N) return R4D_NO(RAD_E_INVAL);
    static const int map[17] = { MU_Q, MU_QS, MO_DW, MO_DWS, MU_SORTED, MU_OFF, MO_DWO, MO_DWOS,
                                 MO_EW, MO_YE, MO_Y, MU_SQ, MU_SQS, MO_SDW, MO_SDWS, MO_SG, MO_SH };
    for (int i = 0; i < 17; ++i) v->t[i] = a->t[map[i]];
    const long long n = r4d_geti_or(a, "N_dn", 0), k = r4d_geti_or(a, "K_dn", 0);
    const long long ko = r4d_geti_or(a, "K_dn_odd", k);
    auto pi = [](const char* key, long long x) {
        RadParam q{}; q.key = key; q.kind = RAD_P_INT; q.ival = x; return q;
    };
    auto ps = [](const char* key, const char* x) {
        RadParam q{}; q.key = key; q.kind = RAD_P_STR; q.sval = x; return q;
    };
    const char* dt = r4d_gets(a, "dtype");
    const char* sdt = r4d_gets(a, "sh_dtype");
    const char* act = r4d_gets(a, "act");
    int np = 0;
    v->p[np++] = pi("M", r4d_geti_or(a, "M", 0));
    v->p[np++] = pi("N", n);
    v->p[np++] = pi("K", k);
    v->p[np++] = pi("n_expert", r4d_geti_or(a, "n_expert", 0));
    v->p[np++] = pi("top_k", r4d_geti_or(a, "top_k", 0));
    v->p[np++] = pi("group", r4d_geti_or(a, "group", 0));
    v->p[np++] = pi("N_odd", n);
    v->p[np++] = pi("K_odd", ko);
    v->p[np++] = pi("K_sh", r4d_geti_or(a, "K_sh", 0));
    if (dt) v->p[np++] = ps("dtype", dt);
    if (sdt) v->p[np++] = ps("sh_dtype", sdt);
    if (act) v->p[np++] = ps("act", act);
    std::memset(&v->a, 0, sizeof v->a);
    v->a.t = v->t;
    v->a.n_t = 17;
    v->a.p = v->p;
    v->a.n_p = np;
    v->a.instance = a->instance;
    v->a.rank = a->rank;
    v->a.world_size = a->world_size;
    return RAD_OK;
}

}  // namespace

extern "C" int64_t r4d_rad_moe_dec_one_scratch(const RadArgs* a) {
    return r4d_rad_moe_dec_up_scratch(a);
}

extern "C" int r4d_rad_moe_dec_one(const RadArgs* a, RadStream stream) {
    const MdInst* const inst = (const MdInst*)a->instance;
    if (a->n_t < MO_N) return R4D_NO(RAD_E_INVAL);
    UpArgs u;
    int rc = md_up_fill(a, inst, &u);
    if (rc != RAD_OK) return rc;
    MdDownView v;
    rc = md_down_view(a, &v);
    if (rc != RAD_OK) return rc;
    DownArgs d;
    rc = md_down_fill(&v.a, inst, &d);
    if (rc != RAD_OK) return rc;
    return r4d_mp_one(u, d, inst->ctr, inst->words, stream);
}

namespace {

/* The counters an instance of either op needs at its widest step: moe_dec_up's shared groups and
 * one a (run-tile slot, quantiser group) at kMdTok tokens, whatever the band (a few hundred words
 * more for a narrow one), moe_dec_down's one a column group at one 64-wide tile a group. 0 for a
 * geometry neither op takes. */
uint32_t md_ctr_words(const RadParam* p, int n) {
    RadArgs a{};
    a.p = p;
    a.n_p = n;
    const long long top_k = r4d_geti_or(&a, "top_k", 0);
    if (top_k < 1 || top_k > (long long)kWave) return 0;
    if (r4d_geti_or(&a, "N_sh", 0) > 0) {
        const long long N = std::max(r4d_geti_or(&a, "N", 0), r4d_geti_or(&a, "N_odd", 0));
        const long long ng = (N / 2 + kBlock - 1) / kBlock;
        const long long X = kMdFM * ((kMdTok * top_k + kMdFM - 1) / kMdFM);
        return ng > 0 ? (uint32_t)(kMdShGroups + X * ng) : 0u;
    }
    if (r4d_geti_or(&a, "K_sh", 0) > 0) {
        const long long N = r4d_geti_or(&a, "N", 0);
        return N >= (long long)kMdFN ? (uint32_t)(N / kMdFN) : 0u;
    }
    return 0;
}

}  // namespace

namespace {

/* `need` counter words from the device's block, a whole number of lines plus one more line:
 * RADIANCE_MOE_PERSIST's claim counter (r4d_moe_persist.hip), zero like the rest. The kernels of
 * this unit read `words` only. */
int md_take(uint32_t need, void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    if (need == 0) return RAD_E_SHAPE;
    const uint32_t words = (need + kMdLine - 1) / kMdLine * kMdLine;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return RAD_E_DEVICE;
    std::lock_guard<std::mutex> lk(g_md_mu);
    MdPool& pool = g_md_pools[dev];
    if (!pool.base) {
        const size_t bytes = (size_t)kMdPoolWords * sizeof(unsigned int);
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return RAD_E_NOMEM;
        /* Zero before any launch reads it: the memset is on the null stream, which the engine's
         * streams need not wait for, so wait here. */
        if (hipMemset(p, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
            (void)hipFree(p);
            return RAD_E_DEVICE;
        }
        pool.base = (unsigned int*)p;
        pool.next = 0;
    }
    if (words + kMdLine > kMdPoolWords - pool.next) return RAD_E_FULL;
    MdInst* in = new MdInst;
    in->dev = dev;
    in->ctr = pool.base + pool.next;
    in->words = words;
    pool.next += words + kMdLine;
    ++pool.live;
    *out = in;
    return RAD_OK;
}

}  // namespace

/* The instance's counters (see the arrival-counter note above), for either op. */
extern "C" int r4d_rad_moe_dec_init(const RadParam* params, int n_params, int, int, void** out) {
    return md_take(md_ctr_words(params, n_params), out);
}

/* moe_dec_one's counters: r4d_mp_one_words at its widest step (kMdTok tokens). */
extern "C" int r4d_rad_moe_dec_one_init(const RadParam* params, int n_params, int, int,
                                        void** out) {
    RadArgs a{};
    a.p = params;
    a.n_p = n_params;
    const long long top_k = r4d_geti_or(&a, "top_k", 0), n = r4d_geti_or(&a, "N_dn", 0);
    const long long N = std::max(r4d_geti_or(&a, "N", 0), r4d_geti_or(&a, "N_odd", 0));
    const long long ng = (N / 2 + kBlock - 1) / kBlock;
    if (top_k < 1 || top_k > (long long)kWave || ng < 1 || n < (long long)kMdFN)
        return md_take(0, out);
    return md_take(r4d_mp_one_words((uint32_t)(kMdTok * top_k), (uint32_t)ng, (uint32_t)n), out);
}

/* Test hook (MAINLOBE moe2): an instance's counter block and its words, the claim line
 * RADIANCE_MOE_PERSIST takes past them included, so a test can see every word back at zero. */
extern "C" int r4d_moe_dec_counters(void* inst, const unsigned int** ctr, uint32_t* words) {
    const MdInst* in = (const MdInst*)inst;
    if (!in || !in->ctr || !ctr || !words) return RAD_E_INVAL;
    *ctr = in->ctr;
    *words = in->words + kMdLine;
    return RAD_OK;
}

extern "C" void r4d_rad_moe_dec_fini(void* inst) {
    MdInst* in = (MdInst*)inst;
    if (!in) return;
    std::lock_guard<std::mutex> lk(g_md_mu);
    auto it = g_md_pools.find(in->dev);
    if (it != g_md_pools.end() && it->second.live > 0 && --it->second.live == 0) {
        int prev = 0;
        const bool moved = hipGetDevice(&prev) == hipSuccess && prev != in->dev &&
                           hipSetDevice(in->dev) == hipSuccess;
        (void)hipFree(it->second.base);
        if (moved) (void)hipSetDevice(prev);
        g_md_pools.erase(it);
    }
    delete in;
}
