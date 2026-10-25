// r4d_moe_dec.h -- MAINLOBE: the argument blocks of a decode step's routed-block kernels, shared by
// r4d_moe_dec.hip (moe_dec_up and moe_dec_down, RADIANCE_MOE_FUSED; mainlobe/MOEDEC.md) and
// r4d_moe_persist.hip (their persistent forms, RADIANCE_MOE_PERSIST; mainlobe/MOE2.md). The blocks
// are moe_dec's, unchanged: the launchers of r4d_moe_dec.hip fill them, and with the switch on hand
// them to the persistent launches below instead of their own kernels.
#pragma once
#include "rad_types.h"   // RadStream

#include <cstdint>

namespace r4d_md {

/* One class of experts, as moe_gemm_q's MoeCls: expert e is entry e / 2 of class e % 2. */
struct Cls {
    const void* const* w;
    const void* const* s;
    uint32_t w_s0, s_s0;     // bytes an entry of a stacked plane; 0 marks a pointer table
    uint32_t n, k, w_ld, s_ld;
};

struct UpArgs {
    /* the routed experts: the rotated E4M3 codes of the block input and their scales */
    const uint8_t* aq; const float* as;
    const int32_t* sorted; const int32_t* off;
    Cls c0, c1;
    uint32_t tab[4];
    uint16_t* gu;                            // [T, 2 ff] the bf16 gate_up, as moe_gemm_q stores it
    uint8_t* q; float* s;                    // [T, ff] codes and [T, ff/128] scales out
    uint32_t a_ld, as_ld, gu_ld, q_ld, s_ld;
    uint32_t M, T, ff, n_expert, top_k, ng, X;   // X: run-tile slots, 16 a window
    /* the shared expert: the int8 codes of the block input, its gate_up in fragment order with a
     * tile-major scale plane, its codes out, and the K slices' partials in scratch */
    const uint8_t* sa; const float* sas;
    const uint8_t* sw; const uint16_t* sws;
    uint8_t* sq; float* ss;
    float* part;                             // [nz, M, 2 nsh] f32
    uint32_t sa_ld, sas_ld, sq_ld, ss_ld;
    uint32_t K, nsh, sck, nz, nsi;           // K, width, slice, slices, shared items
    unsigned int* ctr;
};

struct DownArgs {
    /* the routed experts: gate_up's codes, sorted order */
    const uint8_t* aq; const float* as;
    const int32_t* sorted; const int32_t* off;
    Cls c0, c1;
    uint32_t tab[4];
    uint16_t* ye;                            // [T, n] each sorted row's output
    const uint16_t* ew;                      // [M, top_k] routing weights
    uint16_t* y;                             // [M, n] the block's output
    uint32_t a_ld, as_ld, ye_ld, ew_ld, y_ld;
    uint32_t M, T, n, n_expert, top_k, nst, G;   // nst: shared token tiles; G: tiles a group
    /* the shared expert */
    const uint8_t* sa; const float* sas;
    const uint8_t* sw; const uint16_t* sws;
    const uint16_t* sg; uint16_t* sh;        // its gate [M, 1] and output [M, n]
    uint32_t sa_ld, sas_ld, sg_ld, sh_ld, nsh, sig;
    unsigned int* ctr;                       // one arrival counter a column group
};

}  // namespace r4d_md

/* ---- RADIANCE_MOE_PERSIST (r4d_moe_persist.hip)
 *
 * The switch, read once a process (a test's pin first): 0 off (unset, empty, "0"), 1 the two
 * launches as persistent packed-work-list kernels (moe_dec_up's and moe_dec_down's launchers
 * dispatch them), 2 the same plus the one-launch form `moe_dec_one`, which the architecture
 * declares in place of the pair (it falls back to the pair, at form 1, where it does not resolve).
 * Anything else is off with one warning. */
int r4d_mp_mode();

/* moe_dec_up's and moe_dec_down's persistent forms over the blocks their launchers filled.
 * `claim` is one zeroed word of the op instance's counters, apart from the ones `ctr` names (the
 * launch returns it to zero); `ctr_words` how many `ctr` holds. Same bytes as moe_dec_up and
 * moe_dec_down. */
int r4d_mp_up(const r4d_md::UpArgs& u, unsigned int* claim, uint32_t ctr_words, RadStream stream);
int r4d_mp_down(const r4d_md::DownArgs& d, unsigned int* claim, uint32_t ctr_words,
                RadStream stream);
/* The one launch (moe_dec_one): both halves in one persistent grid, the down items waiting on the
 * tiles their gate_up quantised. `ctr` is the instance's whole block (r4d_mp_one_words). */
int r4d_mp_one(const r4d_md::UpArgs& u, const r4d_md::DownArgs& d, unsigned int* ctr,
               uint32_t ctr_words, RadStream stream);
/* The counter words the one launch takes at T sorted rows, ng groups a part at most, and an n-wide
 * output: the shared groups, the quarter counters, the tiles' readiness, the column chunks and
 * the claim. */
uint32_t r4d_mp_one_words(uint32_t T, uint32_t ng, uint32_t n);
