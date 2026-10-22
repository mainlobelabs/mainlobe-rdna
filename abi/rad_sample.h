/* rad_sample.h -- the per-sequence sampling row.
 *
 * Every sampler op takes `params` as an operand: an array of the struct below, one row per sampled
 * position, uploaded once per step. Its layout is therefore a wire format between the core and
 * every kernel plugin, stated here because a plugin cannot include a core header.
 *
 * ============================== WHY NOT PARAMETERS ==============================
 *
 * `rep`, `freq`, `pres`, `k` and `p` read like op parameters, and docs/OPS.md names them that way,
 * but parameters are geometry: the selector matches constraints against them and they are frozen
 * at declare (spec §2.2). Two requests in one batch with different top_p would need two
 * resolutions of the same op. So the values are data and travel as an operand. `seed` and
 * `offset`, which docs/OPS.md gives `sample_pick` as two more operands, are row fields for the
 * same reason.
 *
 * core/sample/sampler.h carries the full schema table this implies; libref implements it.
 */
#ifndef RAD_SAMPLE_H
#define RAD_SAMPLE_H

#include "rad_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Flags, so a kernel can skip a stage for a sequence with one integer test instead of reading
 * five floats to find they are the identity.
 *
 * RAD_SP_GREEDY owns the row's token. `sample_argmax` writes it, and every later candidate stage
 * (`sample_topk`, the narrowing stages, `sample_merge_topk`, `sample_pick`) treats the row as
 * having no candidates and leaves `token` alone. A batch mixing greedy and sampled rows issues
 * both paths over every row, so a stage that ignored the flag would overwrite the argmax with a
 * draw. A greedy row that must go through the candidate chain (a split vocabulary, where the
 * argmax column is not a token id) is staged at top_k = 1 without this flag. */
enum {
    RAD_SP_GREEDY  = 1 << 0,   /* argmax path; the candidate chain is not run for this sequence */
    RAD_SP_PENALTY = 1 << 1,   /* any of rep / freq / pres is non-identity */
    RAD_SP_MASK    = 1 << 2,   /* a grammar is constraining this sequence this step */
    RAD_SP_XTC     = 1 << 3,
    RAD_SP_DRY     = 1 << 4,
    RAD_SP_LOGPROBS = 1 << 5   /* `sample_logprobs` summarises this row's raw logits */
};

/* One row per sampled position. Laid out so the 8-byte fields are aligned and the struct has no
 * padding anywhere, including at the tail.
 *
 * History window: `hist_off` and `hist_len` address the row's own row of the history plane,
 * [M, max_hist] int32 with row m belonging to sampled position m; the window is
 * history[m][hist_off .. hist_off + hist_len), clamped to the row. Token ids in it are global
 * vocabulary ids; a stage over a vocabulary shard subtracts its `vocab_off` parameter.
 *
 * `penalty_last_n` and `dry_penalty_last_n` window the tail of that span: 0 turns the stage off
 * for the row, a negative value takes the whole span, and n > 0 the last n tokens (llama.cpp's
 * meaning for `repeat_last_n` and `dry_penalty_last_n`).
 *
 * `dry_rep_limit` is the longest repeat DRY may count for the row, fixed by the most recent
 * sequence breaker in the DRY window (llama.cpp's `rep_limit`), or 0 when no breaker occurs there
 * and repeats are not limited. The breakers themselves are resolved against the vocabulary on the
 * host, which is also where that limit is found; see `sample_dry`'s optional `breakers` operand
 * for the other half. */
typedef struct RadSampleParams {
    uint64_t seed;              /* the request's seed */
    uint64_t pos;               /* output position: the RNG's second coordinate */

    float    temp;
    float    top_p;
    float    min_p;
    float    typical_p;

    float    rep_penalty;
    float    freq_penalty;
    float    pres_penalty;
    float    xtc_probability;

    float    xtc_threshold;
    float    dry_multiplier;
    float    dry_base;

    int32_t  top_k;
    int32_t  penalty_last_n;
    int32_t  dry_allowed_length;
    int32_t  dry_penalty_last_n;

    int32_t  hist_off;          /* start of the window within this row's own history row */
    int32_t  hist_len;
    int32_t  mask_row;          /* row into the bitmask plane, or -1 when unconstrained */
    int32_t  flags;             /* RAD_SP_* */

    int32_t  dry_rep_limit;     /* the breaker-imposed repeat limit, 0 when there is none */
} RadSampleParams;

/* The row is uploaded as an array and addressed as 24 words by every plugin, so its size is fixed
 * and every byte of it is a named field. */
#ifdef __cplusplus
static_assert(sizeof(RadSampleParams) == 96, "RadSampleParams is 96 bytes on the wire");
static_assert(offsetof(RadSampleParams, dry_rep_limit) + sizeof(int32_t) == sizeof(RadSampleParams),
              "RadSampleParams must pack without a tail hole");
#endif

/* The random draw is specified here, not left to a library, because a host reference, a device
 * kernel and a rerun must produce the same stream (spec §13). splitmix64 over
 * (seed * golden ratio + pos), taking 24 bits as a float in [0, 1): exactly f32's mantissa, so no
 * double is needed anywhere.
 *
 * Independent draws at one position use independent streams: the request's seed XORed with a key,
 * `rad_sample_uniform01(seed ^ key, pos)`. The pick uses the seed itself. XTC's firing coin has its
 * own key so the pick is not correlated with it; speculative acceptance and its residual draw have
 * theirs. Every implementation of a stage takes its key from here. */
#define RAD_SAMPLE_KEY_PICK   0x0ull
#define RAD_SAMPLE_KEY_XTC    0x58544311ull
#define RAD_SAMPLE_KEY_ACCEPT 0x41435054ull
#define RAD_SAMPLE_KEY_RESID  0x52534944ull
/* MAINLOBE: a sampled draft's own draw (`draft_sample`). */
#define RAD_SAMPLE_KEY_DRAFT  0x44524654ull

static inline uint64_t rad_sample_splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
static inline float rad_sample_uniform01(uint64_t seed, uint64_t pos) {
    const uint64_t z = rad_sample_splitmix64(seed * 0x9E3779B97F4A7C15ull + pos);
    return (float)(uint32_t)(z >> 40) * (1.0f / 16777216.0f);
}

/* ============================== SAMPLED DRAFTS (MAINLOBE) ==============================
 *
 * Opt-in (--draft-sampling sampled). A serial draft head's round samples its proposal from q, a
 * distribution built over the head's exactly-rescored candidates with the request's own
 * temperature, top_k and top_p (`draft_sample`), and keeps (ids, q) in a per-sequence cache. The
 * verify step then accepts draft d with probability min(1, p(d) / q(d)) and, on a rejection,
 * draws from normalise(max(p - q, 0)) (`sample_pick_spec`): speculative sampling (Leviathan et
 * al. 2023; Chen et al. 2023), whose output is distributed exactly as p.
 *
 * Every row below is a wire format between the core and the kernel plugins, like
 * RadSampleParams, and is addressed as 32-bit words. */

/* One drafting row of a draft pass, as `draft_sample` reads it. temp <= 0 leaves the row's
 * proposal as the head wrote it (the greedy draft) and writes no cache row. */
typedef struct RadDraftRow {
    uint64_t seed;        /* the request's seed */
    uint64_t pos;         /* the draw's coordinate in the RAD_SAMPLE_KEY_DRAFT stream */
    float    temp;
    float    top_p;
    int32_t  top_k;       /* q keeps at most this many; <= 0 means the cache width */
    int32_t  cache_row;   /* the q-cache row to write, -1 for none */
    uint32_t stamp_id;    /* written into the cache row, checked by the verify */
    uint32_t stamp_pos;
    int32_t  pad[2];
} RadDraftRow;

/* One sampled position of a verify step, as `sample_pick_spec` reads it, beside its
 * RadSampleParams row. A row whose `cache_row` is negative, or whose cache row does not carry
 * exactly this draft and stamp, is left as `sample_pick` drew it: agreement with the target's own
 * draw, exact for a draft of any origin (core/sample/accept.h). */
typedef struct RadSpecRow {
    int32_t  draft;       /* the draft token this position verifies; -1 at the bonus position */
    int32_t  cache_row;   /* the q-cache row holding that draft's q, or -1 */
    uint32_t stamp_id;
    uint32_t stamp_pos;
} RadSpecRow;

/* A q-cache row: RAD_QCACHE_HDR header words, then `kq` (int32 id, f32 q) pairs, 32-bit words
 * throughout. Header: the sampled token, the number of pairs with q > 0, the two stamp words.
 * Pairs past the count carry id -1 and q 0. */
#define RAD_QCACHE_HDR 4
static inline int64_t rad_qcache_words(int64_t kq) { return RAD_QCACHE_HDR + 2 * kq; }

#ifdef __cplusplus
static_assert(sizeof(RadDraftRow) == 48, "RadDraftRow is 48 bytes on the wire");
static_assert(sizeof(RadSpecRow) == 16, "RadSpecRow is 16 bytes on the wire");
#endif

#ifdef __cplusplus
}   /* extern "C" */
#endif
#endif /* RAD_SAMPLE_H */
