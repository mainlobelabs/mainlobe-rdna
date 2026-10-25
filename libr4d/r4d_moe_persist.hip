// r4d_moe_persist.hip -- MAINLOBE RADIANCE_MOE_PERSIST: a decode step's routed block as packed work
// lists in persistent launches (mainlobe/MOE2.md).
//
// moe_dec_up and moe_dec_down (r4d_moe_dec.hip, RADIANCE_MOE_FUSED) launch one workgroup a possible
// item: a grid of 16-row run-tile slots by window, (slots x quantiser groups x 4) workgroups for the
// gate_up and (shared tiles + slots) x column groups for the down. Most slots are empty at decode:
// at four users' 160 sorted rows the gate_up grid has 1920 routed workgroups for ~650 items and
// the down 6440 workgroups for ~2100 items at eight users. Every workgroup, empty or not, first
// searches the expert offsets (two barriers), and a down item is two or three K passes of 4 KB
// behind that search, the table loads and an arrival: a chain of memory round trips for 8-13 KB.
//
// Here the same items run as a packed list in a persistent grid:
//
//   up    the shared items (moe_dec_up's S, first, unchanged), then every (run tile, quantiser
//         group, quarter) of every expert, expert by expert. A tile's four quarters are adjacent,
//         so they finish together and the last of them quantises the group.
//   down  the shared down's (token tile, column chunk) items, then every (run tile, column
//         chunk), expert by expert. A chunk is G 64-column tiles: one up to 16 tokens (moe_dec's
//         item, 8-13 KB), two above (17-25 KB through one pipeline).
//   one   (the one launch, moe_dec_one) both lists in one grid: a down item waits for its tile's
//         groups, a shared down item for the shared groups. A wait is only ever on an item of a
//         smaller ticket, so it is already running and waits on nothing later (hc_read's one
//         launch's argument, r4d_hc_bf16.hip): no co-residency, no cooperative launch.
//
// The grid is P workgroups, the card's resident count (9 a WGP at this LDS). In the two-launch
// form workgroup b takes item b, then claims the next from a counter until the list is done; in
// the one launch every item is claimed, in ticket order. A workgroup works out the list from the
// expert offsets in registers (four experts a thread) with one scan an item.
//
// The routed weight tiles are read two K passes ahead (moe_dec keeps one): 8 KB of a 64-row
// weight tile in flight a workgroup instead of 4, every load unconditional so the waits count
// exactly.
//
// ---- byte-identical to moe_dec_up and moe_dec_down (and so to the six separate launches)
//
// Every element is computed by moe_dec's arithmetic over the same values in the same order; only
// which workgroup computes it, the order items run in and when a load is issued move:
//
//   routed gate_up and down   md_w4_tiles' passes: the same fragments into the same WMMA chains,
//                             the fold `v = raw * w0; v += rx * w1; out += v * a` a 128 block in K
//                             order, one bf16 rounding; dead activation rows staged as zeros
//   quantisers                the last arriver of a group runs moe_dec's quantiser code
//   shared gate_up, down      md_i8_tile's arithmetic over the same K slices; the down's G column
//                             tiles one pipeline, each column tile's sum from zero
//   combine                   the last arriver of a column chunk, md_combine over the chunk's
//                             columns (r4d_ar_gather_word: every output word on its own)
//
// tests/r4d_emu/test_moedec.cpp holds every byte to the separate kernels and to moe_dec's pair,
// with workgroups one at a time and at once (jittered); r4d_selftest --case moe_dec_up_w4nl64
// compares them on a card and --perfmoe2 times them.
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_fp8_wmma.h"
#include "r4d_plugin.h"
#include "r4d_emit.h"
#include "r4d_moe_sort.h"   // wave_incl_scan_i32, kMaxExpert
#include "r4d_fwht.h"
#include "r4d_q8.h"
#include "r4d_ar_hc.h"      // r4d_ar_gather_word
#include "r4d_moe_dec.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace {

constexpr uint32_t kWave   = 32;
constexpr uint32_t kBlock  = 128;            // the scale block and quantiser group along K
constexpr uint32_t kFK     = 128;            // K staged a pass
constexpr uint32_t kWaves  = 4;
constexpr uint32_t kThr    = kWaves * kWave; // 128
constexpr uint32_t kFM     = 16;             // rows a tile
constexpr uint32_t kFN     = kWaves * 16;    // 64 columns an item's tile
constexpr uint32_t kTok    = 32;             // tokens a launch
constexpr uint32_t kMaxSlots = 1024;         // sorted rows a launch
constexpr uint32_t kPitch  = kFK + 8u;       // r4d_fp8::lds_pitch<kFK>()
using r4d_moesort::kMaxExpert;
constexpr uint32_t kNpt = kMaxExpert / kThr; // experts a thread: 4
static_assert(kMaxExpert % kThr == 0, "the offsets divide over the workgroup's threads");
constexpr uint32_t kShGroups = 16;           // moe_dec_up's shared groups' counters, first
#ifndef R4D_MP_SPIN_MAX
#define R4D_MP_SPIN_MAX (1u << 24)           // polls before the one launch's wait traps (>= 2.5 s)
#endif

/* The LDS, as moe_dec's: weight 64 rows, activation up to 32, their scales, a tile's rows; then
 * the list's scan (two totals a wave) and an item's decode, its arrival flag and its claim. The
 * combine reuses the staging area. */
constexpr uint32_t kOffB   = 0;
constexpr uint32_t kOffA   = kOffB + kFN * kPitch;
constexpr uint32_t kOffAs  = kOffA + kTok * kPitch;
constexpr uint32_t kOffWs  = kOffAs + kTok * 4;
constexpr uint32_t kOffTok = kOffWs + 2 * kFN * 4;
constexpr uint32_t kOffRc  = kOffTok + kFM * 4;          // [2][kWaves] wave totals
constexpr uint32_t kOffSel = kOffRc + 2 * kWaves * 4;    // decode: e, j, ubase, rs, re; last; claim
constexpr uint32_t kLds    = kOffSel + 8 * 4;
static_assert(kMaxSlots * 8 + kTok * 4 <= kOffAs, "the combine's table fits in B and A");
constexpr uint32_t kSelLast = 5, kSelClaim = 6;
/* Workgroups a WGP holds at this LDS (128 KiB a WGP): the persistent grid's ceiling a WGP. */
constexpr uint32_t kWgpWgs = (128u * 1024u) / kLds;
static_assert(kWgpWgs == 9, "nine workgroups a WGP, as moe_dec's");

using r4d_fp8::i2v;
using r4d_fp8::f8v;
using r4d_fp8::Stage8;
using r4d_md::Cls;
using r4d_md::UpArgs;
using r4d_md::DownArgs;

/* ---- moe_dec's weight access and quantiser (r4d_moe_dec.hip), copies so that unit's code is
 * untouched. */
__device__ __forceinline__ const uint8_t* mp_wtab(const void* const* tab, size_t stride0, uint32_t e) {
    if (stride0 == 0) return (const uint8_t*)tab[e];
    return (const uint8_t*)tab + (size_t)e * stride0;
}
__device__ __forceinline__ uint32_t mp_w4_e4m3(uint32_t nib, const uint32_t (&tab)[4]) {
    const uint32_t m   = nib & 0x07070707u;
    const uint32_t lo  = __builtin_amdgcn_perm(tab[1], tab[0], m);
    const uint32_t hi  = __builtin_amdgcn_perm(tab[3], tab[2], m);
    const uint32_t sel = 0x03020100u + ((nib & 0x08080808u) >> 1);
    return __builtin_amdgcn_perm(hi, lo, sel);
}
__device__ __forceinline__ Stage8 mp_w4_expand(uint4 p, const uint32_t (&tab)[4]) {
    const uint32_t d[4] = { p.x, p.y, p.z, p.w };
    uint32_t o[8];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        o[2 * i]     = mp_w4_e4m3(d[i] & 0x0F0F0F0Fu, tab);
        o[2 * i + 1] = mp_w4_e4m3((d[i] >> 4) & 0x0F0F0F0Fu, tab);
    }
    Stage8 r;
    r.v = make_uint4(o[0], o[1], o[2], o[3]);
    r.w = make_uint4(o[4], o[5], o[6], o[7]);
    return r;
}
typedef unsigned mp_u4v __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(1))) const mp_u4v*   mp_gu4;
typedef __attribute__((address_space(1))) const uint16_t* mp_gu16;
typedef __attribute__((address_space(1))) const float*    mp_gf32;
template <typename P>
__device__ __forceinline__ const P* mp_uw(const P* p) {
    const uint64_t v  = (uint64_t)(uintptr_t)p;
    const uint32_t lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)v);
    const uint32_t hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(v >> 32));
    return (const P*)(uintptr_t)(((uint64_t)hi << 32) | lo);
}
__device__ __forceinline__ uint4 mp_ld16(const uint8_t* src) {
    const mp_u4v v = *(mp_gu4)src;
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ Stage8 mp_ld32(const uint8_t* src) {
    Stage8 r;
    r.v = mp_ld16(src);
    r.w = mp_ld16(src + 16);
    return r;
}
__device__ __forceinline__ uint32_t mp_ldu16(const uint16_t* p) { return *(mp_gu16)p; }
__device__ __forceinline__ float mp_ldf(const float* p) { return *(mp_gf32)p; }

template <bool I8>
__device__ __forceinline__ void mp_quant_group(const float v[4], float* __restrict__ s,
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
__device__ __forceinline__ float mp_silu(uint16_t gate, uint16_t up) {
    const float g = bf16_to_f32(gate);
    const float a = g / (1.0f + expf(-g));
    return bf16_to_f32(f32_to_bf16(a * bf16_to_f32(up)));
}

/* The thread's index, opaque: an asm the compiler can neither hoist out of a loop nor merge with
 * another call. Every item reads it afresh, so what it derives from it (row and column offsets,
 * staging addresses) is computed in the item that uses it instead of being hoisted out of the
 * persistent loop and held in VGPRs across every other kind of item: with plain threadIdx.x the
 * loop costs the gate_up kernel ~50 VGPRs (188 against 140 for one item, 9 -> 7 waves a SIMD). */
__device__ __forceinline__ uint32_t mp_tid() {
    uint32_t t = threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("" : "+v"(t));
#endif
    return t;
}

}  // namespace

/* ---- the kernels' arguments */
namespace r4d_mp {

struct Args {
    r4d_md::UpArgs   u;     // the gate_up half (form up, one)
    r4d_md::DownArgs d;     // the down half (form down, one); d.G is the column tiles a chunk
    unsigned int* claim;    // the list's claim counter, zero at rest
    unsigned int* ready;    // the one launch: [0] the shared groups quantised, [1 + q] a tile's
    uint32_t P;             // persistent workgroups
    uint32_t nch;           // column chunks: n / (64 G)
};

}  // namespace r4d_mp

namespace {

enum : int { kPhUp = 1, kPhDown = 2, kPhOne = 3 };

/* The kernel's argument block through a pointer the compiler cannot see through (as mp_tid): an
 * item's uniform arguments are loaded (scalar loads from the kernarg segment) in the item that
 * reads them, not hoisted to the kernel's start and held in SGPRs across the persistent loop,
 * which spills them into VGPR lanes. */
__device__ __forceinline__ const r4d_mp::Args& mp_args(const r4d_mp::Args& p) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef __attribute__((address_space(4))) const r4d_mp::Args* KA;
    KA a = (KA)__builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(a));
    return *(const r4d_mp::Args*)a;
#else
    return p;
#endif
}


/* ---- the list
 *
 * Expert e's run of sorted rows is [off[e], off[e + 1]), clamped to T, cut into 16-row tiles at
 * its first row (moe_down_dec_kernel's and moe_dec's tiles). Its gate_up items are tiles x groups
 * x 4 quarters (groups: the class's width / 2 / 128), its down items tiles x column chunks; both
 * lists run expert by expert. A thread holds four experts' offsets; an item is found by a scan of
 * the counts and the owning thread's answer. */
struct MpDec {
    uint32_t e, j, ubase, rs, re;   // expert, item within it, its first gate_up item, tile rows
};

__device__ __forceinline__ void mp_offsets(const int32_t* __restrict__ off, uint32_t n_expert,
                                           uint32_t T, uint32_t (&ov)[kNpt + 1]) {
    const uint32_t tid = mp_tid();
    /* Every offset a thread needs in one round trip, unconditional (past the experts it re-reads
     * off[n_expert]), as md_tiles loads them. */
#pragma unroll
    for (uint32_t k = 0; k <= kNpt; ++k) {
        const uint32_t x = tid * kNpt + k;
        const uint32_t raw = (uint32_t)off[x <= n_expert ? x : n_expert];
        const uint32_t o = x <= n_expert ? raw : 0u;
        ov[k] = o < T ? o : T;
    }
}

/* Item `i` of kind 0 (gate_up) or 1 (down): true and `*d` when it exists. Every thread returns the
 * totals of both kinds in `*nru` and `*nrd`. Two LDS barriers. */
__device__ __forceinline__ bool mp_decode(const uint32_t (&ov)[kNpt + 1], uint32_t n_expert,
                                          uint32_t ng0, uint32_t ng1, uint32_t nch, int kind,
                                          uint32_t i, uint8_t* lds, MpDec* d, uint32_t* nru,
                                          uint32_t* nrd) {
    uint32_t* const s_rc  = (uint32_t*)(lds + kOffRc);
    uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    uint32_t cu[kNpt], cd[kNpt], su = 0, sd = 0;
#pragma unroll
    for (uint32_t k = 0; k < kNpt; ++k) {
        const uint32_t e = tid * kNpt + k;
        const uint32_t tiles = e < n_expert ? (ov[k + 1] - ov[k] + kFM - 1) / kFM : 0u;
        const uint32_t ng = (e & 1u) ? ng1 : ng0;
        cu[k] = tiles * ng * 4u;
        cd[k] = tiles * nch;
        su += cu[k];
        sd += cd[k];
    }
    const uint32_t iu = (uint32_t)r4d_moesort::wave_incl_scan_i32((int32_t)su, lane);
    const uint32_t id = (uint32_t)r4d_moesort::wave_incl_scan_i32((int32_t)sd, lane);
    if (lane == kWave - 1) {
        s_rc[wave] = iu;
        s_rc[kWaves + wave] = id;
    }
    lds_barrier();
    uint32_t bu = iu - su, bd = id - sd, tu = 0, td = 0;
#pragma unroll
    for (uint32_t w = 0; w < kWaves; ++w) {
        const uint32_t xu = s_rc[w], xd = s_rc[kWaves + w];
        tu += xu;
        td += xd;
        bu += w < wave ? xu : 0u;
        bd += w < wave ? xd : 0u;
    }
#pragma unroll
    for (uint32_t k = 0; k < kNpt; ++k) {
        const uint32_t b = kind ? bd : bu, c = kind ? cd[k] : cu[k];
        if (i >= b && i - b < c) {
            const uint32_t e = tid * kNpt + k, j = i - b;
            const uint32_t per = kind ? nch : ((e & 1u) ? ng1 : ng0) * 4u;
            const uint32_t rs = ov[k] + (j / per) * kFM;
            s_sel[0] = e;
            s_sel[1] = j;
            s_sel[2] = bu;
            s_sel[3] = rs;
            s_sel[4] = rs + kFM < ov[k + 1] ? rs + kFM : ov[k + 1];
        }
        bu += cu[k];
        bd += cd[k];
    }
    *nru = tu;
    *nrd = td;
    lds_barrier();
    const bool hit = i < (kind ? td : tu);
    if (hit) {
        d->e     = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[0]);
        d->j     = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[1]);
        d->ubase = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[2]);
        d->rs    = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[3]);
        d->re    = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[4]);
    }
    return hit;
}

/* The next ticket: thread 0 draws it, every thread reads it. */
__device__ __forceinline__ uint32_t mp_claim(unsigned int* claim, uint8_t* lds) {
    uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
    if (mp_tid() == 0)
        s_sel[kSelClaim] = __hip_atomic_fetch_add(claim, 1u, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    return (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[kSelClaim]);
}

/* This workgroup's stores visible device-wide, then its arrival on `ctr`; true in the workgroup
 * that completes `target`, which resets the counter and acquires the others' stores (md_arrive). */
__device__ __forceinline__ bool mp_arrive(unsigned int* ctr, uint32_t target, uint8_t* lds) {
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel) + kSelLast;
    __threadfence();
    __syncthreads();
    if (mp_tid() == 0)
        *s_last = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
                  target;
    __syncthreads();
    if (!*s_last) return false;
    if (mp_tid() == 0) __hip_atomic_store(ctr, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __threadfence();
    return true;
}

/* The one launch's readiness: after a quantiser's last store, one count (hc_read's one_done). */
__device__ __forceinline__ void mp_done(unsigned int* w) {
    __threadfence();
    __syncthreads();
    if (mp_tid() == 0)
        __hip_atomic_fetch_add(w, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
/* ... and before a down item's first read of what it waits for: thread 0 polls relaxed (a
 * device-scope load served by L2), sleeping between polls, then acquires once; every wave then
 * acquires (hc_read's one_wait: no cache invalidate or clock read a poll, bounded by a poll
 * count). */
__device__ __forceinline__ void mp_wait(unsigned int* w, uint32_t want) {
    if (mp_tid() == 0) {
        uint32_t z = 0;
        while (__hip_atomic_load(w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) < want) {
            __builtin_amdgcn_s_sleep(2);
            if (++z > R4D_MP_SPIN_MAX) __builtin_trap();
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    }
    __syncthreads();
    __threadfence();
}

/* ---- the routed tiles: md_w4_tiles' passes, two ahead
 *
 * A 16-row tile against `ntile` 64-row tiles of a four-bit expert weight, K in 128-wide passes
 * over (column tile, K block), one pipeline. The arithmetic is md_w4_tiles' to the instruction
 * order of every value it produces; what changes is that pass p + 2's operands are loaded while
 * pass p is staged and computed (two register sets, the loop unrolled by two), and that every
 * load is issued by every thread (the roles pick at the LDS store), so a wait counts loads
 * exactly. `wrow(t, c)`, `s_tok[r]` and `done(t, out)` as md_w4_tiles'. */
struct MpPre {
    uint4 a0, a1;          // the activation's 32 bytes (row sn & 15)
    uint4 b0, b1;          // weight rows sn and sn + 32, 64 four-bit codes each
    float au;              // the activation scale of row tid & 15
    uint32_t wu;           // the two E4M3 weight scales of row (tid - 16) & 63
};

template <typename WRow, typename Done>
__device__ __forceinline__ void mp_w4_tiles(const uint8_t* __restrict__ Aq,
                                            const float* __restrict__ As, uint32_t a_ld,
                                            uint32_t as_ld, const uint8_t* Wp, const uint16_t* Wsp,
                                            uint32_t K, uint32_t w_ld, uint32_t ws_ld,
                                            uint32_t ntile, WRow wrow, Done done,
                                            const uint32_t (&tab)[4], uint8_t* lds) {
    constexpr uint32_t FK = kFK, kTPR = FK / 32, kRPP = kThr / kTPR;
    static_assert(kFN == 2 * kRPP && kFM <= kRPP && kFM + kFN <= kThr,
                  "two weight rows a thread a pass; a thread a row's or a column's scale");
    uint8_t* const s_b  = lds + kOffB;
    uint8_t* const s_a  = lds + kOffA;
    float*   const s_as = (float*)(lds + kOffAs);
    float*   const s_ws = (float*)(lds + kOffWs);
    const int32_t* const s_tok = (const int32_t*)(lds + kOffTok);
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * 32u;
    /* The rows this thread loads from: its staging row's activation (threads past 64 load the
     * same rows again), its scale row's scale, its scale column's weight scales. A dead row reads
     * row 0 and stages zeros, as stage8_load's does. */
    const int32_t ta = s_tok[sn & (kFM - 1)];
    const bool oka = ta >= 0;
    const uint8_t* const arow = Aq + (size_t)(oka ? ta : 0) * a_ld + sk;
    const int32_t ts = s_tok[tid & (kFM - 1)];
    const bool oks = ts >= 0;
    const float* const srow = As + (size_t)(oks ? ts : 0) * as_ld;
    const uint32_t cs = (tid - kFM) & (kFN - 1);
    const uint32_t nK = K / FK, P = ntile * nK;
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    /* The next pass to load: column tile, K block, and how many are left after it. A load is
     * issued every pass, past the last one again of the last pass (its lines are in the cache), so
     * every path through the loop has the same loads in flight and each wait counts the next
     * set's six loads as outstanding: a pass's loads land while the one before it is staged and
     * computed. */
    uint32_t it = 0, ik = 0, left = P;
    auto issue = [&](MpPre& x) {
        const uint32_t cc = ik * FK;
        x.au = mp_ldf(srow + ik);
        x.wu = mp_ldu16(Wsp + (size_t)wrow(it, cs) * ws_ld + ik);
        x.a0 = mp_ld16(arow + cc);
        x.a1 = mp_ld16(arow + cc + 16);
        x.b0 = mp_ld16(Wp + (size_t)wrow(it, sn) * w_ld + ((cc + sk) >> 1));
        x.b1 = mp_ld16(Wp + (size_t)wrow(it, sn + kRPP) * w_ld + ((cc + sk) >> 1));
        if (left > 1) {
            --left;
            if (++ik == nK) { ik = 0; ++it; }
        }
    };
    uint32_t ct = 0, ck = 0;          /* the pass being computed */
    f8v out = r4d_fp8::acc_zero();
    auto step = [&](MpPre& x) {
        lds_barrier();                         /* the previous pass's reads are done */
        if (sn < kFM) {
            Stage8 a;
            a.v = oka ? x.a0 : z4;
            a.w = oka ? x.a1 : z4;
            r4d_fp8::stage8_store<FK>(s_a, sn, sk, a);
        }
        r4d_fp8::stage8_store<FK>(s_b, sn, sk, mp_w4_expand(x.b0, tab));
        r4d_fp8::stage8_store<FK>(s_b, sn + kRPP, sk, mp_w4_expand(x.b1, tab));
        if (tid < kFM) {
            s_as[tid] = oks ? x.au : 0.0f;
        } else if (tid < kFM + kFN) {
            s_ws[tid - kFM] = r4d_fp8::e4m3(x.wu & 0xFFu) * kW4G64Scale;
            s_ws[kFN + tid - kFM] = r4d_fp8::e4m3((x.wu >> 8) & 0xFFu) * kW4G64Scale;
        }
        issue(x);
        lds_barrier();

        /* Two 64-wide scale groups, each its own chain from zero, then the fold. The second
         * chain's fragments are read after the first chain is issued: all sixteen at once is the
         * kernels' VGPR peak (the one launch past the 168 that keeps nine waves a SIMD). */
        f8v raw, rx;
#pragma unroll
        for (uint32_t ks = 0; ks < FK / 2; ks += r4d_fp8::kK) {
            const i2v af = r4d_fp8::frag<FK>(s_a, 0, ks, lane);
            const i2v bf = r4d_fp8::frag<FK>(s_b, wave * 16, ks, lane);
            raw = r4d_fp8::mma(af, bf, ks == 0 ? r4d_fp8::acc_zero() : raw);
        }
        __builtin_amdgcn_sched_barrier(0);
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
        const float wq1 = s_ws[kFN + wave * 16 + r4d_fp8::frag_c(lane)];
#pragma unroll
        for (uint32_t t = 0; t < 8; ++t) {
            float v = raw[t] * wq0;
            v += rx[t] * wq1;
            out[t] += v * as[t];
        }
        /* A column tile's last K block: its result, then a fresh accumulator. */
        if (ck == nK - 1) {
            done(ct, out);
            out = r4d_fp8::acc_zero();
        }
        if (++ck == nK) { ck = 0; ++ct; }
    };

    /* Both steps in the loop unconditionally and an odd pass after it: every path into the loop
     * head has the first set's loads older than the second's. */
    MpPre x0, x1;
    issue(x0);
    issue(x1);
    uint32_t p = 0;
    for (; p + 1 < P; p += 2) {
        step(x0);
        step(x1);
    }
    if (p < P) step(x0);
}

/* ---- the shared expert's tiles: md_i8_tile's arithmetic over `ntile` 64-row weight tiles in one
 * pipeline (one pass ahead, as there), each tile's sum from zero. `wrow(t, c)` is column c of tile
 * t's weight row; `done(t, out)` takes tile t's MT accumulators. */
template <uint32_t MT, typename WRow, typename Done>
__device__ __forceinline__ void mp_i8_tiles(const uint8_t* __restrict__ A,
                                            const float* __restrict__ As, uint32_t a_ld,
                                            uint32_t as_ld, uint32_t M, uint32_t m0,
                                            const uint8_t* W, const uint16_t* Ws, uint32_t K,
                                            uint32_t k0, uint32_t k1, uint32_t ntile, WRow wrow,
                                            Done done, uint8_t* lds) {
    constexpr uint32_t FK = kFK, kTPR = FK / 32, kRPP = kThr / kTPR;
    constexpr uint32_t kAR = MT * kFM;
    constexpr uint32_t kLanes = r4d_fp8::kTileBytes / r4d_fp8::kLaneBytes;
    constexpr uint32_t kSup = FK / r4d_fp8::kSuperK;
    constexpr uint32_t kPairs = kFN / r4d_fp8::kFragRows * kSup * kLanes;
    constexpr uint32_t kBP = kPairs / kThr;
    static_assert(kAR <= kRPP && kPairs % kThr == 0 && kAR + kFN <= kThr,
                  "one staging pass covers the activation, a thread a row's or a column's scale");
    uint8_t* const s_b  = lds + kOffB;
    uint8_t* const s_a  = lds + kOffA;
    float*   const s_as = (float*)(lds + kOffAs);
    float*   const s_ws = (float*)(lds + kOffWs);
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    const uint32_t sn = tid / kTPR, sk = (tid % kTPR) * 32u;
    const uint32_t nkb = K / kBlock, ksuper = K / r4d_fp8::kSuperK;

    uint32_t stl[kBP], fl[kBP], rtl[kBP];
#pragma unroll
    for (uint32_t i = 0; i < kBP; ++i) {
        const uint32_t pp = tid + i * kThr, tl = pp / kLanes;
        fl[i]  = pp % kLanes;
        rtl[i] = tl / kSup;
        stl[i] = tl % kSup;
    }
    const bool srole = tid >= kAR && tid < kAR + kFN;

    Stage8   apre, bpre[kBP];
    float    pau = 0.0f;
    uint32_t pwu = 0;
    bool     pok = false;
    uint32_t it = 0, ic = k0;         /* the next pass to load */
    auto issue = [&]() {
        const uint32_t cc = ic, kbk = cc / kBlock;
        if (tid < kAR) {
            const uint32_t row = m0 + tid;
            pok = row < M;
            pau = As[(size_t)(pok ? row : 0u) * as_ld + kbk];
        } else if (srole) {
            pok = true;
            const uint32_t wr = wrow(it, tid - kAR);
            pwu = mp_ldu16(Ws + ((size_t)(wr / 16u) * nkb + kbk) * 16u + wr % 16u);
        }
        if (sn < kAR) {
            const uint32_t row = m0 + sn;
            const bool ok = row < M;
            apre = r4d_fp8::stage8_load(A + (size_t)(ok ? row : 0u) * a_ld + cc + sk, ok);
        }
#pragma unroll
        for (uint32_t i = 0; i < kBP; ++i) {
            const uint32_t grt = wrow(it, rtl[i] * r4d_fp8::kFragRows) / r4d_fp8::kFragRows;
            bpre[i] = mp_ld32(W + ((size_t)grt * ksuper + cc / r4d_fp8::kSuperK + stl[i]) *
                                      r4d_fp8::kTileBytes + fl[i] * r4d_fp8::kLaneBytes);
        }
        ic += FK;
        if (ic >= k1) { ic = k0; ++it; }
    };

    f8v raw[MT], out[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) raw[m] = r4d_fp8::acc_zero();
    const uint32_t nps = (k1 - k0) / FK;
    issue();
    /* A tile's passes in the inner loop and its result after it, so the loop body holds no store
     * of a result (the next tile's first pass is still loaded one pass ahead). */
    for (uint32_t t = 0; t < ntile; ++t) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) out[m] = r4d_fp8::acc_zero();
        for (uint32_t cp = 0; cp < nps; ++cp) {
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
            if (t + 1 < ntile || cp + 1 < nps) issue();
            lds_barrier();

#pragma unroll
            for (uint32_t ks = 0; ks < FK; ks += r4d_fp8::kK) {
                const i2v bf = r4d_fp8::frag<FK>(s_b, wave * 16, ks, lane);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m)
                    raw[m] = r4d_fp8::mma8<true>(r4d_fp8::frag<FK>(s_a, m * kFM, ks, lane), bf,
                                                 raw[m]);
            }
            const float ws = s_ws[wave * 16 + r4d_fp8::frag_c(lane)];
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m)
#pragma unroll
                for (uint32_t r = 0; r < 8; ++r) {
                    out[m][r] += r4d_fp8::acc_val<true>(raw[m][r]) *
                                 (ws * s_as[m * kFM + r4d_fp8::acc_row(lane, r)]);
                    raw[m][r] = 0.0f;
                }
        }
        done(t, out);
    }
}

/* ==================================================================== the items */

/* moe_dec_up's shared item b: a 64-row tile of the [gate | up] weight over one K slice; the last
 * of a group's 4 nz items sums the slices and quantises (md_up_shared). `ready`, in the one
 * launch, counts the groups quantised. */
__device__ __forceinline__ void mp_up_shared(const UpArgs& p, uint32_t b, uint8_t* lds,
                                             unsigned int* ready) {
    const uint32_t lane = mp_tid() % kWave, wave = mp_tid() / kWave;
    const uint32_t nct = 2u * p.nsh / kFN, ct = b % nct, z = b / nct;
    const uint32_t k0 = p.sck ? z * p.sck : 0u;
    const uint32_t k1 = p.sck ? std::min(p.K, k0 + p.sck) : p.K;
    const uint32_t N2 = 2u * p.nsh;
    float* const pz = p.part + (size_t)z * p.M * N2;
    auto wrow = [&](uint32_t, uint32_t c) { return ct * kFN + c; };
    auto done = [&](uint32_t, const f8v (&out)[2]) {
#pragma unroll
        for (uint32_t m = 0; m < 2; ++m)
#pragma unroll
            for (uint32_t t = 0; t < 8; ++t) {
                const uint32_t row = m * kFM + r4d_fp8::acc_row(lane, t);
                if (row < p.M)
                    pz[(size_t)row * N2 + ct * kFN + wave * 16 + r4d_fp8::frag_c(lane)] = out[m][t];
            }
    };
    mp_i8_tiles<2>(p.sa, p.sas, p.sa_ld, p.sas_ld, p.M, 0u, p.sw, p.sws, p.K, k0, k1, 1u, wrow,
                   done, lds);
    const uint32_t g = (ct % (p.nsh / kFN)) / 2u;
    if (!mp_arrive(&p.ctr[g], 4u * p.nz, lds)) return;
    const uint32_t c = g * kBlock + 4 * lane;
    for (uint32_t row = wave; row < p.M; row += kWaves) {
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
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
            v[k] = mp_silu(f32_to_bf16(gs), f32_to_bf16(us));
        }
        mp_quant_group<true>(v, p.ss, p.sq + (size_t)row * p.sq_ld, (size_t)row * p.ss_ld + g, c,
                             p.nsh, lane);
    }
    if (ready) mp_done(ready);
}

/* A gate_up item (md_up_routed after its search): quarter `qtr` of group `g` of tile `t` of
 * expert d.e. The group's counter is its first quarter's item / 4 past the shared ones; the last
 * quarter quantises the group. `ready`, in the one launch, is the tiles' readiness (a tile's slot
 * is its first group's item / 4). */
__device__ __forceinline__ void mp_up_routed(const UpArgs& p, const MpDec& d, uint8_t* lds,
                                             unsigned int* ready) {
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    const bool odd = (d.e & 1u) != 0;
    const uint32_t fc = (odd ? p.c1.n : p.c0.n) / 2u, ng = fc / kBlock;
    const uint32_t r = d.j % (ng * 4u), g = r / 4u, qtr = r % 4u;
    const uint32_t c0 = g * kBlock, rs = d.rs, re = d.re;
    int32_t* const s_tok = (int32_t*)(lds + kOffTok);
    if (tid < kFM) s_tok[tid] = rs + tid < re ? p.sorted[rs + tid] / (int32_t)p.top_k : -1;
    lds_barrier();
    const uint32_t ent = d.e >> 1;
    const uint8_t*  Wp  = mp_uw(mp_wtab(odd ? p.c1.w : p.c0.w, odd ? p.c1.w_s0 : p.c0.w_s0, ent));
    const uint16_t* Wsp = mp_uw((const uint16_t*)mp_wtab(odd ? p.c1.s : p.c0.s,
                                                         odd ? p.c1.s_s0 : p.c0.s_s0, ent));
    const uint32_t K = odd ? p.c1.k : p.c0.k;
    const uint32_t w_ld = odd ? p.c1.w_ld : p.c0.w_ld, ws_ld = odd ? p.c1.s_ld : p.c0.s_ld;
    const uint32_t part = qtr / 2u, j0 = c0 + (qtr % 2u) * kFN;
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
    mp_w4_tiles(p.aq, p.as, p.a_ld, p.as_ld, Wp, Wsp, K, w_ld, ws_ld, 1u, wrow, done, p.tab, lds);

    const uint32_t q0 = (d.ubase + d.j - qtr) / 4u;   /* the group's first quarter's item / 4 */
    if (!mp_arrive(&p.ctr[kShGroups + q0], 4u, lds)) return;
    for (uint32_t i = rs + wave; i < re; i += kWaves) {
        const uint16_t* const gr = p.gu + (size_t)i * p.gu_ld;
        const uint32_t c = c0 + 4 * lane;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) v[k] = mp_silu(gr[c + k], gr[p.ff + c + k]);
        r4d_fwht_wave<(int)kBlock>(v, (int)lane);
        mp_quant_group<false>(v, p.s, p.q + (size_t)i * p.q_ld, (size_t)i * p.s_ld + g, c, p.ff,
                              lane);
    }
    if (ready) mp_done(ready + (q0 - g));
}

/* One output word of the combine (r4d_ar_gather_word<false>'s arithmetic, the gathering write's own:
 * the row's slots summed in ascending slot order, each a bf16 row times its weight, rounded to bf16,
 * the shared arm folded under its gate) with every slot row and the shared row asked for at once:
 * there a word is three dependent round trips to L2 (four slots at a time), here one (a top-10
 * row). */
constexpr int kCB = 12;   /* slot rows a batch: a top-10 row in one */
struct MpWord {
    int   ii[kCB];
    int4  v[kCB];
    int4  sh;
};
__device__ __forceinline__ void mp_word_load(const DownArgs& p, const int* s_i, uint32_t row,
                                             uint32_t i0, int j0, MpWord& w) {
    const int K = (int)p.top_k;
#pragma unroll
    for (int u = 0; u < kCB; ++u) {
        w.ii[u] = j0 + u < K ? s_i[row * (uint32_t)K + (uint32_t)(j0 + u)] : -1;
        w.v[u] = *reinterpret_cast<const int4*>(p.ye + (size_t)(w.ii[u] < 0 ? 0 : w.ii[u]) * p.ye_ld +
                                                 i0);
    }
}
__device__ __forceinline__ void mp_word_sum(const DownArgs& p, const float* s_w, uint32_t row,
                                            int j0, const MpWord& w, float (&acc)[8]) {
    const int K = (int)p.top_k;
#pragma unroll
    for (int u = 0; u < kCB; ++u) {
        if (w.ii[u] < 0) continue;
        const float wj = s_w[row * (uint32_t)K + (uint32_t)(j0 + u)];
        const unsigned short* ve = reinterpret_cast<const unsigned short*>(&w.v[u]);
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] += wj * bf2f(ve[e]);
    }
}
__device__ __forceinline__ int4 mp_word_out(const DownArgs& p, const float* s_g, uint32_t row,
                                            const int4& sh, const float (&acc)[8]) {
    int4 out;
    unsigned short* oe = reinterpret_cast<unsigned short*>(&out);
    if (!p.sh) {
#pragma unroll
        for (int e = 0; e < 8; ++e) oe[e] = arg_bf16_rne(acc[e]);
    } else {
        const float gate = s_g[row];
        const unsigned short* shp = reinterpret_cast<const unsigned short*>(&sh);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const unsigned short g = arg_bf16_rne(acc[e]);
            const unsigned short pr = arg_bf16_rne(bf2f(shp[e]) * gate);
            oe[e] = arg_bf16_rne(bf2f(pr) + bf2f(g));
        }
    }
    return out;
}

/* The combine of the column chunk at n0 (md_combine): every token's routed rows summed in slot
 * order with the shared expert folded in, over the slot table r4d_ar_gather_hc_write builds. */
__device__ __forceinline__ void mp_combine(const DownArgs& p, uint32_t n0, uint32_t width,
                                           uint8_t* lds) {
    const uint32_t tid = mp_tid(), K = p.top_k, nslot = p.M * K;
    int*   const s_i = (int*)(lds + kOffB);
    float* const s_w = (float*)(lds + kOffB + kMaxSlots * 4);
    float* const s_g = (float*)(lds + kOffB + kMaxSlots * 8);
    for (uint32_t x = tid; x < nslot; x += kThr) s_i[x] = -1;
    __syncthreads();
    for (uint32_t i = tid; i < p.T; i += kThr) {
        const int f = p.sorted[i];
        if (f >= 0 && f < (int)nslot) s_i[f] = (int)i;
    }
    for (uint32_t x = tid; x < nslot; x += kThr)
        s_w[x] = bf2f(p.ew[(size_t)(x / K) * p.ew_ld + x % K]);
    if (p.sh)
        for (uint32_t r = tid; r < p.M; r += kThr) {
            const float v0 = bf2f(p.sg[(size_t)r * p.sg_ld]);
            s_g[r] = p.sig ? (1.0f / (1.0f + __expf(-v0))) : v0;
        }
    __syncthreads();
    const uint32_t wpr = width / 8u, nw = p.M * wpr;
    for (uint32_t w = tid; w < nw; w += kThr) {
        const uint32_t row = w / wpr, i0 = n0 + (w % wpr) * 8u;
        float acc[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = 0.0f;
        /* The shared row with the slots, unconditionally (a block without the arm reads a slot
         * row it does not use), so it waits with them. */
        const int4 sh = *reinterpret_cast<const int4*>(p.sh ? p.sh + (size_t)row * p.sh_ld + i0
                                                            : p.ye + i0);
        for (int j0 = 0; j0 < (int)K; j0 += kCB) {
            MpWord x;
            mp_word_load(p, s_i, row, i0, j0, x);
            mp_word_sum(p, s_w, row, j0, x, acc);
        }
        *reinterpret_cast<int4*>(p.y + (size_t)row * p.y_ld + i0) = mp_word_out(p, s_g, row, sh, acc);
    }
}

/* moe_dec_down's shared item b: a 16-token tile (b / nch) of the shared expert's down over column
 * chunk b % nch, its G 64-column tiles one pipeline; then the chunk's arrival. */
__device__ __forceinline__ void mp_down_shared(const DownArgs& p, uint32_t nch, uint32_t b,
                                               uint32_t target, uint8_t* lds) {
    const uint32_t lane = mp_tid() % kWave, wave = mp_tid() / kWave;
    const uint32_t ch = b % nch, m0 = (b / nch) * kFM, n0 = ch * p.G * kFN;
    auto wrow = [&](uint32_t t, uint32_t c) { return n0 + t * kFN + c; };
    auto done = [&](uint32_t t, const f8v (&res)[1]) {
        const uint32_t c0 = n0 + t * kFN;
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t row = m0 + r4d_fp8::acc_row(lane, k);
            if (row < p.M)
                p.sh[(size_t)row * p.sh_ld + c0 + wave * 16 + r4d_fp8::frag_c(lane)] =
                    f32_to_bf16(res[0][k]);
        }
    };
    mp_i8_tiles<1>(p.sa, p.sas, p.sa_ld, p.sas_ld, p.M, m0, p.sw, p.sws, p.nsh, 0u, p.nsh, p.G,
                   wrow, done, lds);
    if (mp_arrive(&p.ctr[ch], target, lds)) mp_combine(p, n0, p.G * kFN, lds);
}

/* A down item: tile t (d.j / nch) of expert d.e over column chunk d.j % nch, rows [rs, re) of
 * gate_up's codes in sorted order; then the chunk's arrival. */
__device__ __forceinline__ void mp_down_routed(const DownArgs& p, uint32_t nch, const MpDec& d,
                                               uint32_t target, uint8_t* lds) {
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    const uint32_t ch = d.j % nch, n0 = ch * p.G * kFN, rs = d.rs, re = d.re;
    int32_t* const s_tok = (int32_t*)(lds + kOffTok);
    if (tid < kFM) s_tok[tid] = rs + tid < re ? (int32_t)(rs + tid) : -1;
    lds_barrier();
    const bool odd = (d.e & 1u) != 0;
    const uint32_t ent = d.e >> 1;
    const uint8_t*  Wp  = mp_uw(mp_wtab(odd ? p.c1.w : p.c0.w, odd ? p.c1.w_s0 : p.c0.w_s0, ent));
    const uint16_t* Wsp = mp_uw((const uint16_t*)mp_wtab(odd ? p.c1.s : p.c0.s,
                                                         odd ? p.c1.s_s0 : p.c0.s_s0, ent));
    const uint32_t K = odd ? p.c1.k : p.c0.k;
    const uint32_t w_ld = odd ? p.c1.w_ld : p.c0.w_ld, ws_ld = odd ? p.c1.s_ld : p.c0.s_ld;
    auto wrow = [&](uint32_t t, uint32_t c) { return n0 + t * kFN + c; };
    auto done = [&](uint32_t t, const f8v& out) {
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t row = rs + r4d_fp8::acc_row(lane, k);
            if (row < re)
                p.ye[(size_t)row * p.ye_ld + n0 + t * kFN + wave * 16 + r4d_fp8::frag_c(lane)] =
                    f32_to_bf16(out[k]);
        }
    };
    mp_w4_tiles(p.aq, p.as, p.a_ld, p.as_ld, Wp, Wsp, K, w_ld, ws_ld, p.G, wrow, done, p.tab, lds);
    if (mp_arrive(&p.ctr[ch], target, lds)) mp_combine(p, n0, p.G * kFN, lds);
}

/* ==================================================================== the kernels */

/* The two-launch forms (PH up or down): workgroup b runs item b, then claims items P, P + 1, ...
 * while there are any. When the list fits the grid nothing is claimed; otherwise every
 * workgroup's last claim fails, and the one that draws the last ticket returns the counter to
 * zero (every other has drawn its last by then).
 *
 * A workgroup's tickets only grow, so it runs the shared items in one loop and the routed ones in
 * the next: the compiler hoists each kind's per-thread setup out of its own loop only, instead of
 * keeping every kind's live across one loop that runs them all. */
template <int PH>
__device__ __forceinline__ void mp_two(const r4d_mp::Args& p, uint8_t* lds) {
    constexpr bool up = PH == kPhUp;
    const int32_t* const off = up ? p.u.off : p.d.off;
    const uint32_t T = up ? p.u.T : p.d.T, n_expert = up ? p.u.n_expert : p.d.n_expert;
    /* groups a part of each class: gate_up's width / 2 / 128, which is down's K / 128 */
    const uint32_t ng0 = up ? p.u.c0.n / 2u / kBlock : p.d.c0.k / kBlock;
    const uint32_t ng1 = up ? p.u.c1.n / 2u / kBlock : p.d.c1.k / kBlock;
    const uint32_t nch = up ? 1u : p.nch;
    const uint32_t nS = up ? p.u.nsi : p.d.nst * nch;
    uint32_t ov[kNpt + 1];
    mp_offsets(off, n_expert, T, ov);
    uint32_t t = blockIdx.x;
    /* A shared gate_up item needs no routing: it starts before the list is worked out. */
    if (up && t < nS) mp_up_shared(mp_args(p).u, t, lds, nullptr);
    MpDec d{};
    uint32_t nru = 0, nrd = 0;
    bool hit = mp_decode(ov, n_expert, ng0, ng1, nch, up ? 0 : 1, t >= nS ? t - nS : ~0u, lds, &d,
                         &nru, &nrd);
    const uint32_t N = nS + (up ? nru : nrd);
    /* the down's arrival target a chunk: the shared tiles and every run tile */
    const uint32_t target = up ? 0u : p.d.nst + nrd / nch;
    /* The next ticket is drawn when an item starts and read when it ends, so the claim's round
     * trip to L2 runs under the item (the two-launch forms never wait, so holding the next ticket
     * early delays nothing but that ticket). */
    const bool claims = N > p.P;
    const uint32_t tid0 = mp_tid();
    uint32_t pend = 0;
    auto ahead = [&]() {
        if (claims && tid0 == 0)
            pend = __hip_atomic_fetch_add(p.claim, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    };
    auto take = [&]() -> uint32_t {
        if (!claims) return N;
        uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
        if (tid0 == 0) s_sel[kSelClaim] = pend;
        __syncthreads();
        const uint32_t r = (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[kSelClaim]);
        /* the last draw: every workgroup has drawn its last, none draws again */
        if (r == N - 1 && tid0 == 0)
            __hip_atomic_store(p.claim, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return p.P + r;
    };
    if (t < nS) {
        ahead();
        if (!up) mp_down_shared(mp_args(p).d, nch, t, target, lds);
        t = take();
    }
    while (t < nS) {                  /* only when the grid is narrower than the shared items */
        ahead();
        if (up) mp_up_shared(mp_args(p).u, t, lds, nullptr);
        else    mp_down_shared(mp_args(p).d, nch, t, target, lds);
        t = take();
    }
    while (t < N) {
        ahead();
        if (!hit) (void)mp_decode(ov, n_expert, ng0, ng1, nch, up ? 0 : 1, t - nS, lds, &d, &nru,
                                  &nrd);
        hit = false;
        if (up) mp_up_routed(mp_args(p).u, d, lds, nullptr);
        else    mp_down_routed(mp_args(p).d, nch, d, target, lds);
        t = take();
    }
}

/* The one launch: every item claimed in ticket order -- the shared gate_up items, the gate_up
 * items, the shared down items (each waiting for every shared group), the down items (each
 * waiting for its tile's groups), one loop a kind as above. A gate_up item draws the next ticket
 * when it ends, so no ticket a later item may wait for is held behind a running item; a down item
 * draws it when it starts (nothing waits for a down item), so the claim's round trip runs under
 * it. A workgroup counts itself out when its last draw fails; the last one out returns the claim
 * counter, the exit counter and the readiness words to zero. */
__device__ __forceinline__ void mp_one(const r4d_mp::Args& p, uint8_t* lds) {
    const uint32_t ng0 = p.u.c0.n / 2u / kBlock, ng1 = p.u.c1.n / 2u / kBlock, nch = p.nch;
    uint32_t ov[kNpt + 1];
    mp_offsets(p.u.off, p.u.n_expert, p.u.T, ov);
    MpDec d{};
    uint32_t nru = 0, nrd = 0;
    (void)mp_decode(ov, p.u.n_expert, ng0, ng1, nch, 0, ~0u, lds, &d, &nru, &nrd);
    const uint32_t A = p.u.nsi + nru, nsd = p.d.nst * nch, B = A + nsd, N = B + nrd;
    const uint32_t target = p.d.nst + nrd / nch;
    const uint32_t nshg = p.u.nsh / kBlock;
    unsigned int* const exitc = p.claim + 1;
    uint32_t pend = 0;
    auto ahead = [&]() {
        if (mp_tid() == 0)
            pend = __hip_atomic_fetch_add(p.claim, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    };
    auto take = [&]() -> uint32_t {
        uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
        if (mp_tid() == 0) s_sel[kSelClaim] = pend;
        __syncthreads();
        return (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[kSelClaim]);
    };
    uint32_t t = mp_claim(p.claim, lds);
    while (t < p.u.nsi) {
        mp_up_shared(mp_args(p).u, t, lds, p.ready);
        t = mp_claim(p.claim, lds);
    }
    while (t < A) {
        (void)mp_decode(ov, p.u.n_expert, ng0, ng1, nch, 0, t - p.u.nsi, lds, &d, &nru, &nrd);
        mp_up_routed(mp_args(p).u, d, lds, p.ready + 1);
        t = mp_claim(p.claim, lds);
    }
    while (t < B) {
        ahead();
        mp_wait(&p.ready[0], nshg);
        mp_down_shared(mp_args(p).d, nch, t - A, target, lds);
        t = take();
    }
    while (t < N) {
        ahead();
        (void)mp_decode(ov, p.u.n_expert, ng0, ng1, nch, 1, t - B, lds, &d, &nru, &nrd);
        const uint32_t ng = (d.e & 1u) ? ng1 : ng0;
        /* the tile's slot: its first group's gate_up item / 4 */
        mp_wait(p.ready + 1 + (d.ubase / 4u + (d.j / nch) * ng), ng);
        mp_down_routed(mp_args(p).d, nch, d, target, lds);
        t = take();
    }
    /* Out: every item this workgroup took is done. The last out has every workgroup's done. */
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel) + kSelLast;
    __syncthreads();
    if (mp_tid() == 0)
        *s_last = __hip_atomic_fetch_add(exitc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
                  p.P;
    __syncthreads();
    if (*s_last) {
        for (uint32_t x = mp_tid(); x <= nru / 4u; x += kThr)
            __hip_atomic_store(&p.ready[x], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (mp_tid() == 0) {
            __hip_atomic_store(p.claim, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(exitc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ __launch_bounds__(kThr) void moe_persist_up_kernel(const r4d_mp::Args p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLds];
    mp_two<kPhUp>(p, lds);
}
__global__ __launch_bounds__(kThr) void moe_persist_down_kernel(const r4d_mp::Args p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLds];
    mp_two<kPhDown>(p, lds);
}
__global__ __launch_bounds__(kThr) void moe_persist_one_kernel(const r4d_mp::Args p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLds];
    mp_one(p, lds);
}

/* ==================================================================== the switch and the grids */

std::mutex       g_mp_mu;
std::atomic<int> g_mp_mode{ -1 };   /* -1 unread, else 0, 1 or 2 */
std::atomic<int> g_mp_wgs{ 0 };     /* a test's workgroup count, 0 the rule */
std::atomic<int> g_mp_g{ 0 };       /* a test's column tiles a down chunk, 0 the rule */
std::atomic<int> g_mp_told{ 0 };

/* The card's resident workgroups of a kernel: kWgpWgs a WGP (multiProcessorCount counts WGPs on
 * RDNA, r4d_common.h), fewer where its VGPRs allow fewer waves a SIMD. */
uint32_t mp_resident(int which) {
    static std::atomic<uint32_t> cached[3];
    uint32_t r = cached[which].load(std::memory_order_acquire);
    if (r) return r;
    int dev = 0, wgp = 32;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.multiProcessorCount > 0)
        wgp = prop.multiProcessorCount;
    uint32_t per = kWgpWgs;
#if defined(__HIP_PLATFORM_AMD__)
    /* A SIMD's 1536 VGPRs a lane in wave32, eight at a time, sixteen waves at most; a WGP's four
     * SIMDs hold four waves of each workgroup. */
    const void* const k[3] = { (const void*)moe_persist_up_kernel,
                               (const void*)moe_persist_down_kernel,
                               (const void*)moe_persist_one_kernel };
    hipFuncAttributes at{};
    if (hipFuncGetAttributes(&at, k[which]) == hipSuccess && at.numRegs > 0) {
        const uint32_t v = ((uint32_t)at.numRegs + 7u) / 8u * 8u;
        per = std::min(per, std::min(16u, 1536u / v));
    }
#endif
    r = std::max(1u, per) * (uint32_t)wgp;
    cached[which].store(r, std::memory_order_release);
    return r;
}

/* Persistent workgroups of kernel `which` (0 up, 1 down, 2 one) for a list of at most `nmax`
 * items, clear of the full-card cliff. */
uint32_t mp_grid(int which, uint32_t nmax) {
    const int pin = g_mp_wgs.load(std::memory_order_relaxed);
    uint32_t P = pin > 0 ? (uint32_t)pin : mp_resident(which);
    P = std::max(1u, std::min(P, nmax));
    return r4d_cliff_rows(P, 1u, kWaves);
}

/* Column tiles a down chunk: one through 16 tokens, two above; a test's pin; whole chunks of n.
 * The moe2 window (port/moe2) measured four through 16 tokens: a chunk of four tiles is 33-50 KB
 * a workgroup, and at the engine's 25-75 distinct experts the list's last round of such items left
 * the down 11-13 % slower than moe_dec_down at 1 and 4 users; --perfmoe2's sweep had one tile best
 * at 4 tokens and one or two equal at 32. */
uint32_t mp_chunk(uint32_t M, uint32_t n) {
    const int pin = g_mp_g.load(std::memory_order_relaxed);
    uint32_t G = pin > 0 ? (uint32_t)pin : (M <= 16u ? 1u : 2u);
    while (G > 1u && n % (G * kFN)) G /= 2u;
    return G;
}

void mp_tell(int mode) {
    if (g_mp_told.exchange(1)) return;
    const int pin = g_mp_wgs.load(std::memory_order_relaxed);
    std::fprintf(stderr, "[r4d] RADIANCE_MOE_PERSIST=%d: the routed block's experts as packed work "
                 "lists in %s, up to %u persistent workgroups (MAINLOBE moe2)\n", mode,
                 mode == 2 ? "one launch where it is declared, else two" : "two launches",
                 pin > 0 ? (uint32_t)pin : mp_resident(mode == 2 ? 2 : 0));
}

}  // namespace

int r4d_mp_mode() {
    int v = g_mp_mode.load(std::memory_order_acquire);
    if (v >= 0) return v;
    std::lock_guard<std::mutex> lk(g_mp_mu);
    v = g_mp_mode.load(std::memory_order_relaxed);
    if (v >= 0) return v;
    const char* e = std::getenv("RADIANCE_MOE_PERSIST");
    v = 0;
    if (e && *e && std::strcmp(e, "0") != 0) {
        if (!std::strcmp(e, "1")) v = 1;
        else if (!std::strcmp(e, "2")) v = 2;
        else
            std::fprintf(stderr, "[r4d] RADIANCE_MOE_PERSIST=\"%s\" ignored (1, 2 or 0); the routed "
                         "block keeps moe_dec's kernels\n", e);
    }
    g_mp_mode.store(v, std::memory_order_release);
    return v;
}

/* Test hook (r4d.h): the mode (-1 the environment again), the workgroups and the column tiles a
 * chunk (0 the rules). */
extern "C" void r4d_moe_persist_pin(int mode, int wgs, int g) {
    std::lock_guard<std::mutex> lk(g_mp_mu);
    g_mp_mode.store(mode < 0 ? -1 : mode, std::memory_order_release);
    g_mp_wgs.store(wgs > 0 ? wgs : 0, std::memory_order_relaxed);
    g_mp_g.store(g > 0 ? g : 0, std::memory_order_relaxed);
}

int r4d_mp_up(const r4d_md::UpArgs& u, unsigned int* claim, uint32_t ctr_words, RadStream stream) {
    if (!claim || u.ng < 1) return R4D_NO(RAD_E_STATE);
    /* the quarter counters: a group's first gate_up item / 4, fewer than T groups a part */
    if ((uint64_t)kShGroups + (uint64_t)u.T * u.ng > ctr_words) return R4D_NO(RAD_E_SHAPE);
    r4d_mp::Args a;
    std::memset(&a, 0, sizeof a);   /* the padding is part of the argument bytes */
    a.u = u;
    a.claim = claim;
    a.nch = 1;
    const uint32_t nmax = u.nsi + u.T * u.ng * 4u;
    a.P = mp_grid(0, nmax);
    mp_tell(r4d_mp_mode());
    const int rc = R4D_EMIT(stream, moe_persist_up_kernel, dim3(a.P), dim3(kThr), 0, a);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

int r4d_mp_down(const r4d_md::DownArgs& d, unsigned int* claim, uint32_t ctr_words,
                RadStream stream) {
    if (!claim) return R4D_NO(RAD_E_STATE);
    r4d_mp::Args a;
    std::memset(&a, 0, sizeof a);
    a.d = d;
    a.d.G = mp_chunk(d.M, d.n);
    a.nch = d.n / (a.d.G * kFN);
    if (a.nch < 1 || a.nch > ctr_words || d.n % (a.d.G * kFN)) return R4D_NO(RAD_E_SHAPE);
    a.claim = claim;
    const uint32_t nmax = (d.nst + d.T) * a.nch;
    a.P = mp_grid(1, nmax);
    mp_tell(r4d_mp_mode());
    const int rc = R4D_EMIT(stream, moe_persist_down_kernel, dim3(a.P), dim3(kThr), 0, a);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

uint32_t r4d_mp_one_words(uint32_t T, uint32_t ng, uint32_t n) {
    /* shared groups, quarter counters (T ng), the readiness words (1 + T ng), the column chunks
     * (n / 64 at most), the claim and the exit counters */
    return kShGroups + T * ng + (1u + T * ng) + n / kFN + 2u;
}

int r4d_mp_one(const r4d_md::UpArgs& u, const r4d_md::DownArgs& d, unsigned int* ctr,
               uint32_t ctr_words, RadStream stream) {
    if (!ctr || u.ng < 1) return R4D_NO(RAD_E_STATE);
    if (u.T != d.T || u.M != d.M || u.n_expert != d.n_expert || u.off != d.off ||
        u.sorted != d.sorted || u.top_k != d.top_k)
        return R4D_NO(RAD_E_INVAL);
    if (r4d_mp_one_words(u.T, u.ng, d.n) > ctr_words) return R4D_NO(RAD_E_SHAPE);
    r4d_mp::Args a;
    std::memset(&a, 0, sizeof a);
    a.u = u;
    a.d = d;
    a.d.G = mp_chunk(d.M, d.n);
    a.nch = d.n / (a.d.G * kFN);
    if (a.nch < 1 || d.n % (a.d.G * kFN)) return R4D_NO(RAD_E_SHAPE);
    /* the block: [0, 16) shared groups, quarter counters, readiness, chunks, claim */
    a.u.ctr = ctr;
    a.ready = ctr + kShGroups + u.T * u.ng;
    a.d.ctr = a.ready + 1u + u.T * u.ng;
    a.claim = a.d.ctr + d.n / kFN;
    const uint32_t nmax = u.nsi + u.T * u.ng * 4u + (d.nst + d.T) * a.nch;
    a.P = mp_grid(2, nmax);
    mp_tell(2);
    const int rc = R4D_EMIT(stream, moe_persist_one_kernel, dim3(a.P), dim3(kThr), 0, a);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ==================================================================== moe_prot_one
 *
 * MAINLOBE RADIANCE_MOE_PROT=1 (mainlobe/MOE2.md, round 2): a layer's protected experts -- the few
 * it keeps unquantised, sorted last behind the quantised ones -- in one launch. They are three ops
 * between moe_dec_up and moe_dec_down: moe_gemm (bf16 gate_up: a block map, then the GEMM),
 * silu_mul, moe_gemm (bf16 down: a block map, then the GEMM). Five kernels, each but the first
 * block map ordered behind everything ahead of it on the queue, so the chain starts when
 * moe_dec_up ends and holds moe_dec_down back by 27-35 us a layer of two (46-78 of four; the moe2
 * window's timelines), mostly launch gaps: at one user no row is routed to them three times in
 * four.
 *
 * Here they are one launch, which the block issues ahead of the routed experts' first. That reads
 * nothing it writes, so the recorded pass leaves it unordered behind this one and the two run
 * together; the down, which reads both, waits for both.
 *
 * The list, in ticket order: every (tile, half, column tile) of the [gate | up] product, a tile's
 * 2 fp / 64 adjacent; then every (tile, column tile) of the down. A tile is 16 rows of a run from its
 * first row (the routed experts' tiles). The two halves of a column tile count on a pair counter,
 * and the second applies silu_mul to the pair's 16 x 64 and counts on the tile's readiness word;
 * the tile's down items wait for its fp / 64 counts (hc_read's one-launch wait: bounded, one
 * acquire). A wait is only ever for smaller tickets, which running workgroups hold.
 *
 * Byte-identical to the three ops: an output element is moe_gemm_bf16_kernel's -- the bf16 WMMA
 * over the same fragments, one f32 accumulator over all of K in 16-deep steps from 0.0f, one bf16
 * rounding -- and silu_mul's f32 expression over the stored gate and up. Rows past the live count
 * are zeroed in gate_up and the down's rows, as the GEMMs' block maps zero them. */

namespace r4d_mp {

struct ProtArgs {
    const uint16_t* x;            // [M, K] the block input, a token's row
    const void* const* wgu;       // np planes [2 fp, K]: the gate's rows, then the up's
    const void* const* wdn;       // np planes [n, fp]
    const int32_t* sorted;        // [T]
    const int32_t* off;           // [np + 1]: the protected runs, the live count last
    uint16_t* gu;                 // [T, 2 fp] out
    uint16_t* ff;                 // [T, fp] out
    uint16_t* y;                  // [T, n] out: the protected rows and the dropped slots
    unsigned int* ctr;            // [0] claim, [1] exit, the pairs, then the tiles' readiness
    size_t wgu_s0, wdn_s0;        // a stacked plane's entry bytes; 0 marks a pointer table
    uint32_t x_ld, wgu_ld, wdn_ld, gu_ld, ff_ld, y_ld;
    uint32_t T, K, fp, n, np, top_k, ntmax;
};

}  // namespace r4d_mp

namespace {

constexpr uint32_t kBK16  = 64;                          // bf16 K a pass (moe_gemm_bf16's)
constexpr uint32_t kP16   = kBK16 + 8;                   // its LDS pitch, in elements
constexpr uint32_t kPmax  = 8;                           // protected experts a layer
constexpr uint32_t kPOffB = 0;                           // [64][kP16] the weight's rows
constexpr uint32_t kPOffA = kPOffB + kFN * kP16 * 2;     // [16][kP16] the activation's
static_assert(kPOffA + kFM * kP16 * 2 <= kOffAs, "the bf16 staging lies below the item words");
constexpr uint32_t kProtWgs = 32;                        // the rule's grid: one a WGP

typedef __bf16 mp_v8bf __attribute__((ext_vector_type(8)));
typedef float  mp_v8f  __attribute__((ext_vector_type(8)));

/* moe_gemm_bf16_kernel's WMMA and fragment (r4d_moe.hip: mb_mma, mb_frag), copies. */
__device__ __forceinline__ mp_v8f mp_mma16(mp_v8bf a, mp_v8bf b, mp_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ mp_v8bf mp_frag16(const uint16_t* __restrict__ tile, uint32_t lane) {
    const uint2* pw = (const uint2*)(tile + (lane & 15u) * kP16 + 4u * (lane >> 4));
    union { uint2 w[2]; mp_v8bf f; } u;
    u.w[0] = pw[0];
    u.w[1] = pw[2];
    return u.f;
}
/* silu_mul_kernel's element (r4d_model_bf16.hip): the gate first. */
__device__ __forceinline__ uint16_t mp_silu_mul(uint16_t gate, uint16_t up) {
    const float g = bf16_to_f32(gate);
    return f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(up));
}

/* A 16-row tile (s_tok: each row's activation row, -1 for none) against `ntile` 64-row tiles of a
 * bf16 weight, K in 64-deep passes over (column tile, K pass), one pipeline. Wave w computes
 * columns [16 w, 16 w + 16) of a tile: per pass four WMMA in K order, one accumulator a column tile
 * from zero, as moe_gemm_bf16_kernel's wave does for its 16 x 16. The loads run three passes ahead
 * in three register sets (the loop unrolled by three, the odd passes after it), each load issued by
 * every thread (a dead row reads row 0 and stages zeros), so a wait counts loads exactly. `done(t,
 * acc)` takes column tile t's accumulator; `wrow(t, r)` is its weight row r. */
struct MpPre16 {
    uint4 b[4];          // the weight's 16-byte chunks tid + 128 i of the pass's 512
    uint4 a;             // the activation's chunk tid of 128
};
template <typename WRow, typename Done>
__device__ __forceinline__ void mp_bf16_tiles(const uint16_t* __restrict__ A, uint32_t a_ld,
                                              const uint16_t* W, uint32_t w_ld, uint32_t K,
                                              uint32_t ntile, WRow wrow, Done done, uint8_t* lds) {
    constexpr uint32_t kCPR = kBK16 / 8;                 // 16-byte chunks a staged row
    constexpr uint32_t kBC = kFN * kCPR / kThr;
    static_assert(kFM * kCPR == kThr && kBC == 4, "a chunk of the activation a thread, four of the weight");
    uint16_t* const s_b = (uint16_t*)(lds + kPOffB);
    uint16_t* const s_a = (uint16_t*)(lds + kPOffA);
    const int32_t* const s_tok = (const int32_t*)(lds + kOffTok);
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    const uint32_t ar = tid / kCPR, ak = (tid % kCPR) * 8u;
    const int32_t ta = s_tok[ar];
    const bool oka = ta >= 0;
    const uint16_t* const arow = A + (size_t)(oka ? ta : 0) * a_ld + ak;
    const uint32_t nK = K / kBK16, P = ntile * nK;

    uint32_t it = 0, ik = 0, left = P;      /* the next pass to load, and how many after it */
    /* Both lambdas always inline (five call sites of `step`): an outlined one would take the
     * register sets by address. */
    auto issue = [&](MpPre16& x) __attribute__((always_inline)) {
        const uint32_t k0 = ik * kBK16;
        x.a = mp_ld16((const uint8_t*)(arow + k0));
#pragma unroll
        for (uint32_t i = 0; i < kBC; ++i) {
            const uint32_t c = tid + i * kThr;
            x.b[i] = mp_ld16((const uint8_t*)(W + (size_t)wrow(it, c / kCPR) * w_ld + k0 +
                                              (c % kCPR) * 8u));
        }
        if (left > 1) {
            --left;
            if (++ik == nK) { ik = 0; ++it; }
        }
    };
    uint32_t ct = 0, ck = 0;                /* the pass being computed */
    mp_v8f acc = (mp_v8f)(0.0f);
    auto step = [&](MpPre16& x) __attribute__((always_inline)) {
        lds_barrier();                       /* the previous pass's fragments are read */
        /* A value select: `oka ? x.a : z4` is an lvalue select, and a select of addresses keeps the
         * register sets out of SROA (in scratch). */
        uint4 av = x.a;
        if (!oka) av = make_uint4(0, 0, 0, 0);
        *(uint4*)(s_a + ar * kP16 + ak) = av;
#pragma unroll
        for (uint32_t i = 0; i < kBC; ++i) {
            const uint32_t c = tid + i * kThr;
            *(uint4*)(s_b + (c / kCPR) * kP16 + (c % kCPR) * 8u) = x.b[i];
        }
        issue(x);
        lds_barrier();
#pragma unroll
        for (uint32_t ks = 0; ks < kBK16; ks += 16)
            acc = mp_mma16(mp_frag16(s_a + ks, lane), mp_frag16(s_b + wave * 16u * kP16 + ks, lane),
                           acc);
        if (ck == nK - 1) {
            done(ct, acc);
            acc = (mp_v8f)(0.0f);
        }
        if (++ck == nK) { ck = 0; ++ct; }
    };
    MpPre16 x0, x1, x2;
    issue(x0);
    issue(x1);
    issue(x2);
    uint32_t p = 0;
    for (; p + 2 < P; p += 3) {
        step(x0);
        step(x1);
        step(x2);
    }
    if (p < P) step(x0);
    if (p + 1 < P) step(x1);
}

/* The protected runs, clamped to the live count: run e is [lo[e], hi[e]). Returns their 16-row
 * tiles. */
struct MpPRuns {
    uint32_t lo[kPmax], hi[kPmax];
    uint32_t live;
};
__device__ __forceinline__ uint32_t mp_prot_runs(const r4d_mp::ProtArgs& p, MpPRuns* r) {
    const uint32_t ol = (uint32_t)p.off[p.np], live = ol < p.T ? ol : p.T;
    uint32_t ntp = 0;
#pragma unroll
    for (uint32_t e = 0; e < kPmax; ++e) {
        uint32_t a = 0, b = 0;
        if (e < p.np) {
            const uint32_t oa = (uint32_t)p.off[e], ob = (uint32_t)p.off[e + 1];
            a = oa < live ? oa : live;
            b = ob < live ? ob : live;
            b = b > a ? b : a;
        }
        r->lo[e] = a;
        r->hi[e] = b;
        ntp += (b - a + kFM - 1) / kFM;
    }
    r->live = live;
    return ntp;
}
/* Tile `tl`: its expert and rows. */
__device__ __forceinline__ void mp_prot_tile(const MpPRuns& r, uint32_t tl, uint32_t* pe,
                                             uint32_t* rs, uint32_t* re) {
    uint32_t base = 0;
    *pe = 0; *rs = 0; *re = 0;
#pragma unroll
    for (uint32_t e = 0; e < kPmax; ++e) {
        const uint32_t c = (r.hi[e] - r.lo[e] + kFM - 1) / kFM;
        if (tl >= base && tl < base + c) {
            *pe = e;
            *rs = r.lo[e] + (tl - base) * kFM;
            *re = *rs + kFM < r.hi[e] ? *rs + kFM : r.hi[e];
        }
        base += c;
    }
}

/* Gate_up item: half `h` (gate, up) of column tile `ct` of tile `tl`; the pair's second applies
 * silu_mul and counts on the tile's readiness. */
__device__ __forceinline__ void mp_prot_gu(const r4d_mp::ProtArgs& p, uint32_t pe, uint32_t rs,
                                           uint32_t re, uint32_t tl, uint32_t h, uint32_t ct,
                                           unsigned int* ready, uint8_t* lds) {
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    int32_t* const s_tok = (int32_t*)(lds + kOffTok);
    if (tid < kFM) {
        int32_t tok = -1;
        if (rs + tid < re) {
            const int32_t f = p.sorted[rs + tid];
            tok = f < 0 ? -1 : f / (int32_t)p.top_k;
        }
        s_tok[tid] = tok;
    }
    lds_barrier();
    const uint16_t* const W = mp_uw((const uint16_t*)mp_wtab(p.wgu, p.wgu_s0, pe));
    const uint32_t w0 = h * p.fp + ct * kFN;
    auto wrow = [&](uint32_t, uint32_t c) { return w0 + c; };
    auto done = [&](uint32_t, const mp_v8f& acc) {
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t row = rs + 8u * (lane >> 4) + k;
            if (row < re)
                p.gu[(size_t)row * p.gu_ld + w0 + wave * 16u + (lane & 15u)] = f32_to_bf16(acc[k]);
        }
    };
    mp_bf16_tiles(p.x, p.x_ld, W, p.wgu_ld, p.K, 1u, wrow, done, lds);
    const uint32_t nct = p.fp / kFN;
    if (!mp_arrive(p.ctr + 2u + tl * nct + ct, 2u, lds)) return;
    for (uint32_t e = tid; e < kFM * kFN; e += kThr) {
        const uint32_t row = rs + e / kFN, c = ct * kFN + e % kFN;
        if (row < re) {
            const uint16_t* const gr = p.gu + (size_t)row * p.gu_ld;
            p.ff[(size_t)row * p.ff_ld + c] = mp_silu_mul(gr[c], gr[p.fp + c]);
        }
    }
    mp_done(ready + tl);
}

/* Down item: column tile `ch` of tile `tl`, after the tile's silu_mul. */
__device__ __forceinline__ void mp_prot_dn(const r4d_mp::ProtArgs& p, uint32_t pe, uint32_t rs,
                                           uint32_t re, uint32_t ch, uint8_t* lds) {
    const uint32_t tid = mp_tid(), lane = tid % kWave, wave = tid / kWave;
    int32_t* const s_tok = (int32_t*)(lds + kOffTok);
    if (tid < kFM) {
        int32_t tok = -1;
        if (rs + tid < re) tok = p.sorted[rs + tid] < 0 ? -1 : (int32_t)(rs + tid);
        s_tok[tid] = tok;
    }
    lds_barrier();
    const uint16_t* const W = mp_uw((const uint16_t*)mp_wtab(p.wdn, p.wdn_s0, pe));
    const uint32_t n0 = ch * kFN;
    auto wrow = [&](uint32_t, uint32_t c) { return n0 + c; };
    auto done = [&](uint32_t, const mp_v8f& acc) {
#pragma unroll
        for (uint32_t k = 0; k < 8; ++k) {
            const uint32_t row = rs + 8u * (lane >> 4) + k;
            if (row < re)
                p.y[(size_t)row * p.y_ld + n0 + wave * 16u + (lane & 15u)] = f32_to_bf16(acc[k]);
        }
    };
    mp_bf16_tiles(p.ff, p.ff_ld, W, p.wdn_ld, p.fp, 1u, wrow, done, lds);
}

/* The launch: the dropped slots zeroed, then every item claimed in ticket order -- a gate_up item
 * draws its next ticket when it ends, a down item when it starts -- and the last workgroup out
 * returns the claim, exit and readiness words to zero (the pair counters return themselves). A
 * layer with no protected row does nothing past the zeroing. */
__global__ __launch_bounds__(kThr) void moe_prot_one_kernel(const r4d_mp::ProtArgs p) {
    __shared__ __attribute__((aligned(16))) uint8_t lds[kLds];
    MpPRuns runs;
    const uint32_t ntp = mp_prot_runs(p, &runs);
    if (runs.live < p.T)
        for (uint32_t row = runs.live + blockIdx.x; row < p.T; row += gridDim.x) {
            for (uint32_t c = mp_tid(); c < 2u * p.fp; c += kThr) p.gu[(size_t)row * p.gu_ld + c] = 0;
            for (uint32_t c = mp_tid(); c < p.n; c += kThr) p.y[(size_t)row * p.y_ld + c] = 0;
        }
    const uint32_t nct = p.fp / kFN, nch = p.n / kFN;
    const uint32_t A = ntp * 2u * nct, N = A + ntp * nch;
    if (N == 0) return;
    unsigned int* const claim = p.ctr;
    unsigned int* const exitc = p.ctr + 1;
    unsigned int* const ready = p.ctr + 2u + p.ntmax * nct;
    uint32_t pend = 0;
    auto ahead = [&]() {
        if (mp_tid() == 0)
            pend = __hip_atomic_fetch_add(claim, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    };
    auto take = [&]() -> uint32_t {
        uint32_t* const s_sel = (uint32_t*)(lds + kOffSel);
        if (mp_tid() == 0) s_sel[kSelClaim] = pend;
        __syncthreads();
        return (uint32_t)__builtin_amdgcn_readfirstlane((int)s_sel[kSelClaim]);
    };
    uint32_t pe = 0, rs = 0, re = 0;
    uint32_t t = mp_claim(claim, lds);
    while (t < A) {
        const uint32_t tl = t / (2u * nct), r = t % (2u * nct);
        mp_prot_tile(runs, tl, &pe, &rs, &re);
        mp_prot_gu(p, pe, rs, re, tl, r / nct, r % nct, ready, lds);
        t = mp_claim(claim, lds);
    }
    while (t < N) {
        ahead();
        const uint32_t x = t - A, tl = x / nch;
        mp_prot_tile(runs, tl, &pe, &rs, &re);
        mp_wait(ready + tl, nct);
        mp_prot_dn(p, pe, rs, re, x % nch, lds);
        t = take();
    }
    uint32_t* const s_last = (uint32_t*)(lds + kOffSel) + kSelLast;
    __syncthreads();
    if (mp_tid() == 0)
        *s_last = __hip_atomic_fetch_add(exitc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u ==
                  gridDim.x;
    __syncthreads();
    if (*s_last) {
        for (uint32_t i = mp_tid(); i < ntp; i += kThr)
            __hip_atomic_store(&ready[i], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (mp_tid() == 0) {
            __hip_atomic_store(claim, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(exitc, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* ---- the code-cache flush (a test's, r4d_selftest --perfmoe2 --cold-code): every workgroup runs
 * 96 KiB of straight-line code once, more than a WGP's instruction cache holds, so the next
 * launch fetches its code as the engine's do behind the other kernels of a layer. */
__global__ __launch_bounds__(64) void moe_code_flush_kernel(uint32_t* sink) {
    uint32_t x = threadIdx.x, y = blockIdx.x, z = 7u;
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile(".rept 12288\n\tv_add3_u32 %0, %0, %1, %2\n.endr" : "+v"(x) : "v"(y), "v"(z));
#else
    x += y + z;
#endif
    if (x == 0xFFFFFFFFu && sink) sink[0] = y;
}

std::atomic<int> g_prot_wgs{ 0 };    /* a test's grid, 0 the rule */

struct PrInst {
    unsigned int* ctr = nullptr;
    uint32_t words = 0, ntmax = 0, nct = 0;
};

}  // namespace

/* ---- moe_prot_one's launch (rows: moe_prot_one_bf16). Operands: the block input x [M, K], the
 * gate_up table [np][2 fp, K], sorted, the protected offsets [np + 1], gate_up [T, 2 fp] out, the
 * down table [np][n, fp], ff [T, fp] out, y [T, n] (the protected rows out). Parameters: N (2 fp), K,
 * N_dn (n), K_dn (fp), n_expert (np), top_k, dtype. */
namespace {
int mp_ptab(const RadTensor* t, long long np, long long rows, long long cols,
            const void* const** tab, size_t* s0, uint32_t* ld) {
    if (!t || !t->data || t->rank != 3 || t->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (t->shape[0] < np || t->shape[1] < rows || t->shape[2] < cols) return R4D_NO(RAD_E_SHAPE);
    if (t->stride[2] != 1 || t->stride[1] % 8 || (t->stride[0] * 2) % 16) return R4D_NO(RAD_E_STRIDE);
    *tab = (const void* const*)t->data;
    *s0 = (size_t)(t->stride[0] * 2);
    *ld = (uint32_t)t->stride[1];
    return RAD_OK;
}
}  // namespace

extern "C" int r4d_rad_moe_prot_one(const RadArgs* a, RadStream stream) {
    const PrInst* const inst = (const PrInst*)a->instance;
    if (!inst || !inst->ctr) return R4D_NO(RAD_E_STATE);
    const RadTensor* X  = r4d_opt(a, 0);
    const RadTensor* S  = r4d_opt(a, 2);
    const RadTensor* O  = r4d_opt(a, 3);
    const RadTensor* GU = r4d_opt(a, 4);
    const RadTensor* FF = r4d_opt(a, 6);
    const RadTensor* Y  = r4d_opt(a, 7);
    if (!X || !S || !O || !GU || !FF || !Y || !X->data || !S->data || !O->data || !GU->data ||
        !FF->data || !Y->data)
        return R4D_NO(RAD_E_INVAL);
    const char* dt = r4d_gets(a, "dtype");
    if (!dt || std::strcmp(dt, "bf16")) return R4D_NO(RAD_E_DTYPE);
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long n = r4d_geti_or(a, "N_dn", 0), fp = r4d_geti_or(a, "K_dn", 0);
    const long long np = r4d_geti_or(a, "n_expert", 0), top_k = r4d_geti_or(a, "top_k", 0);
    if (N != 2 * fp || fp < (long long)kFN || fp % kFN || K < (long long)kBK16 || K % kBK16 ||
        n < (long long)kFN || n % kFN || np < 1 || np > (long long)kPmax || top_k < 1 ||
        top_k > (long long)kWave)
        return R4D_NO(RAD_E_SHAPE);
    if (X->dtype != RAD_BF16 || GU->dtype != RAD_BF16 || FF->dtype != RAD_BF16 ||
        Y->dtype != RAD_BF16 || S->dtype != RAD_I32 || O->dtype != RAD_I32)
        return R4D_NO(RAD_E_DTYPE);
    long long M = 0, T = 0, T2 = 0, T3 = 0;
    const long long x_ld = r4d_rows_pitch(X, K, &M);
    const long long gu_ld = r4d_rows_pitch(GU, N, &T);
    const long long ff_ld = r4d_rows_pitch(FF, fp, &T2);
    const long long y_ld = r4d_rows_pitch(Y, n, &T3);
    if (x_ld < 0 || gu_ld < 0 || ff_ld < 0 || y_ld < 0 || T < 1 || T2 < T || T3 < T)
        return R4D_NO(RAD_E_STRIDE);
    if (x_ld % 8 || ((uintptr_t)X->data % 16) || ((uintptr_t)FF->data % 16) || ff_ld % 8)
        return R4D_NO(RAD_E_STRIDE);
    if (M < (T + top_k - 1) / top_k || r4d_numel(S) < T || r4d_numel(O) < np + 1)
        return R4D_NO(RAD_E_SHAPE);
    if ((T + kFM - 1) / kFM + np > (long long)inst->ntmax || fp / kFN > (long long)inst->nct)
        return R4D_NO(RAD_E_SHAPE);
    r4d_mp::ProtArgs p;
    std::memset(&p, 0, sizeof p);   /* the padding is part of the argument bytes */
    int rc = mp_ptab(r4d_opt(a, 1), np, N, K, &p.wgu, &p.wgu_s0, &p.wgu_ld);
    if (rc != RAD_OK) return rc;
    rc = mp_ptab(r4d_opt(a, 5), np, n, fp, &p.wdn, &p.wdn_s0, &p.wdn_ld);
    if (rc != RAD_OK) return rc;
    p.x = (const uint16_t*)X->data;
    p.sorted = (const int32_t*)S->data;
    p.off = (const int32_t*)O->data;
    p.gu = (uint16_t*)GU->data;
    p.ff = (uint16_t*)FF->data;
    p.y = (uint16_t*)Y->data;
    p.ctr = inst->ctr;
    p.x_ld = (uint32_t)x_ld; p.gu_ld = (uint32_t)gu_ld; p.ff_ld = (uint32_t)ff_ld;
    p.y_ld = (uint32_t)y_ld;
    p.T = (uint32_t)T; p.K = (uint32_t)K; p.fp = (uint32_t)fp; p.n = (uint32_t)n;
    p.np = (uint32_t)np; p.top_k = (uint32_t)top_k; p.ntmax = inst->ntmax;
    const int pin = g_prot_wgs.load(std::memory_order_relaxed);
    const uint32_t P = r4d_cliff_rows(pin > 0 ? (uint32_t)pin : kProtWgs, 1u, kWaves);
    rc = R4D_EMIT(stream, moe_prot_one_kernel, dim3(P), dim3(kThr), 0, p);
    if (rc != RAD_OK) return rc;
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* The instance: its counters, zeroed, at the widest step (kTok tokens). */
extern "C" int r4d_rad_moe_prot_one_init(const RadParam* params, int n_params, int, int,
                                         void** out) {
    if (!out) return RAD_E_INVAL;
    *out = nullptr;
    RadArgs a{};
    a.p = params;
    a.n_p = n_params;
    const long long top_k = r4d_geti_or(&a, "top_k", 0), fp = r4d_geti_or(&a, "K_dn", 0);
    if (top_k < 1 || top_k > (long long)kWave || fp < (long long)kFN || fp % kFN)
        return RAD_E_SHAPE;
    PrInst* in = new PrInst;
    in->ntmax = (uint32_t)((kTok * top_k + kFM - 1) / kFM) + kPmax;
    in->nct = (uint32_t)(fp / kFN);
    in->words = 2u + in->ntmax * (in->nct + 1u);
    void* d = nullptr;
    const size_t bytes = (size_t)in->words * sizeof(unsigned int);
    if (hipMalloc(&d, bytes) != hipSuccess) { delete in; return RAD_E_NOMEM; }
    /* Zero before any launch reads it: the memset is on the null stream, which the engine's
     * streams need not wait for, so wait here (md_take's note). */
    if (hipMemset(d, 0, bytes) != hipSuccess || hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(d);
        delete in;
        return RAD_E_DEVICE;
    }
    in->ctr = (unsigned int*)d;
    *out = in;
    return RAD_OK;
}

extern "C" void r4d_rad_moe_prot_one_fini(void* inst) {
    PrInst* in = (PrInst*)inst;
    if (!in) return;
    if (in->ctr) (void)hipFree(in->ctr);
    delete in;
}

/* Test hooks (r4d.h): moe_prot_one's workgroups (0 the rule); an instance's counters, every word
 * of which is zero at rest; the code-cache flush on `stream` (a hipStream_t) over `wgs` workgroups. */
extern "C" void r4d_moe_prot_pin(int wgs) {
    g_prot_wgs.store(wgs > 0 ? wgs : 0, std::memory_order_relaxed);
}
extern "C" int r4d_moe_prot_counters(void* inst, const unsigned int** ctr, uint32_t* words) {
    const PrInst* in = (const PrInst*)inst;
    if (!in || !in->ctr || !ctr || !words) return RAD_E_INVAL;
    *ctr = in->ctr;
    *words = in->words;
    return RAD_OK;
}
extern "C" int r4d_moe_code_flush(void* stream, int wgs) {
    hipLaunchKernelGGL(moe_code_flush_kernel, dim3(wgs > 0 ? (uint32_t)wgs : 288u), dim3(64), 0,
                       (hipStream_t)stream, nullptr);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
