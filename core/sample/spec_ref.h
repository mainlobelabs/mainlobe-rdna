/* spec_ref.h -- sampled drafts and q-aware verification, the host reference (MAINLOBE).
 *
 * The rule (speculative sampling: Leviathan, Kalman, Matias 2023, arXiv:2211.17192; Chen et al.
 * 2023, arXiv:2302.01318). A draft d is drawn from q; the verify accepts it with probability
 * min(1, p(d) / q(d)), and on a rejection emits a draw from the residual
 *
 *     r(t) = max(p(t) - q(t), 0) / sum_t' max(p(t') - q(t'), 0).
 *
 * The emitted token is then distributed exactly as p, whatever q is, provided d really was drawn
 * from the q the verify reads. Per position the acceptance probability is sum_t min(p(t), q(t)) =
 * 1 - TV(p, q), against p(argmax q) for a greedy draft verified by agreement (accept.h).
 *
 * Two places compute q and p, and both follow the request's own chain so that q approximates p:
 *
 *   q   draft_q_build: over the head's exactly-rescored candidates (rad_block_mtp_hc.h), logits
 *       times 1/temp, sorted descending (ties to the lower id), the first min(top_k, kq), softmax,
 *       then top_p's shortest prefix reaching the mass, renormalised. kq is the cache width.
 *   p   the target's candidate plane after the whole chain (penalties, temperature, mask, top-k,
 *       top-p, min-p, typical, XTC), exactly what `sample_pick` draws from.
 *
 * Losslessness needs nothing from the match between them: only that the verify reads the q the
 * draft was drawn from, which the cache guarantees by storing it (with a stamp the verify checks).
 * Draws come from rad_sample.h's streams: the draft from RAD_SAMPLE_KEY_DRAFT, the acceptance coin
 * from RAD_SAMPLE_KEY_ACCEPT and the residual draw from RAD_SAMPLE_KEY_RESID, at the row's own
 * coordinate, so the three are independent of each other and of the target's own pick
 * (RAD_SAMPLE_KEY_PICK), which a bonus position and every row without a cached q keep.
 *
 * This file is the arithmetic both device paths are held to: libref's ops (ref_spec.cpp) restate
 * it, and libr4d's kernels (r4d_spec_sample_f32.hip) follow it with parallel reductions. The
 * statistical tests (tests/spec_sample_test.cpp) run against it.
 */
#pragma once
#include "rad_sample.h"

#include <cstdint>

namespace rad {

/* q over one row of `n` candidates (ids, values: exact logits; id < 0 or value -inf is a hole).
 * Writes up to `kq` (id, q) pairs into out_ids/out_q, in descending q order, and returns how many
 * (0 when the row has no candidate or temp <= 0). top_k <= 0 means kq; top_p outside (0, 1) is
 * off. */
int draft_q_build(const int32_t* ids, const float* vals, int64_t n, float temp, int32_t top_k,
                  float top_p, int64_t kq, int32_t* out_ids, float* out_q);

/* The inverse-CDF draw over (ids, q)[0, n) at `u` in [0, 1), accumulating in f32 in order; a draw
 * that falls through takes the last entry. -1 when n is 0. */
int32_t draft_q_draw(const int32_t* ids, const float* q, int n, float u);

/* The verify of one position. `ci`/`cv` is the target's candidate plane (holes are id -1), p its
 * softmax over the live candidates. `q_ids`/`q` (n_q pairs) is the draft's cached q. Returns the
 * token to emit there: `draft` when the coin `u_acc` accepts it, else a draw at `u_res` from the
 * residual. *accepted says which. A draft absent from q (q(d) = 0, which a real draw never gives)
 * is never accepted by this rule; callers fall back to agreement for such rows. */
int32_t spec_verify(const int32_t* ci, const float* cv, int64_t n_cand, int32_t draft,
                    const int32_t* q_ids, const float* q, int n_q, float u_acc, float u_res,
                    bool* accepted);

/* ------------------------------------------------------------------ the op rows
 * What `draft_sample` and `sample_pick_spec` do for one row, against the wire formats of
 * rad_sample.h; libref's ops are these over every row. */

/* `pairs` is n (int32 id bits, f32 value) pairs. Writes *proposal and the cache row (both left
 * alone for a row with temp <= 0 or no candidate). */
void draft_sample_row(const float* pairs, int64_t n, const RadDraftRow& r, int64_t kq,
                      int32_t* proposal, uint32_t* cache_row);

/* The pair count of a cache row that carries exactly this draft and stamp; 0 otherwise. */
int qcache_lookup(const uint32_t* cache_row, int64_t kq, const RadSpecRow& s);

/* The token `sample_pick_spec` leaves for one row: `token_in` (sample_pick's draw) unless the row
 * has a valid cached q, in which case spec_verify's answer at the row's own coordinates. */
int32_t pick_spec_row(const int32_t* ci, const float* cv, int64_t n_cand, const RadSampleParams& sp,
                      const RadSpecRow& s, const uint32_t* cache, int64_t cache_rows, int64_t kq,
                      int32_t token_in, bool* q_aware, bool* accepted);

}  /* namespace rad */
