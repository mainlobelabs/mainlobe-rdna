# Cheaper drafting and verify (MAINLOBE, branch `mainlobe/draft`)

Kernel work item 7. The task asked for a cheaper draft head and verify on Qwen3.8-Flash-Next at
TP2. This note maps today's path, says which of the four candidates were worth building, and how
they were checked. Everything new is off by default: with the switches unset the declared graph,
the steps and the output are kern1's (arch_test's pinned hashes pass, and every kernel kern1 had is
instruction-identical on gfx1201).

**Switches:**
- `RADIANCE_DRAFT_SELECT=1`: a draft round's candidates in one `draft_select` a rank (§3).
- `RADIANCE_VERIFY_FAST=1` with `RADIANCE_TUNE=sample_topk:sel=1`: the verify's sampler without
  its no-op temperature launch, and its top-k found threshold first (§4).

Both change no draft and no token: the drafts are bit-identical, and the verify's choices are
byte-identical.

## 1. Today's path (kern1, production flags)

Production: `--tp 2 --p2p off --num-speculative-tokens 3 --draft-sampling sampled` (support 64,
q's top-16), `RADIANCE_ML_HIST_MASK=1`, T 1.0, top_p 0.95, top_k 20, container `mainlobe-r0.rad`.

### The heads

| | Format | Stored on a card | Read |
|---|---|---|---|
| Vocabulary | 248320 rows (248077 tokens, the rest padding) | 124160 a rank | |
| Trunk lm_head `output.weight` | **int8**, a bf16 scale a (row, 128 columns) (`rtn codes=i8 group=128`), not bf16 | rows of 2560 codes + 20 scales, padded to 2608 B (`r4d.i8lm.r128`): **308.8 MiB a card** | once a verify step, `logits_gemm_i8` (324 MB) |
| 2-bit draft head `mtp.draft_head.weight` | u2 codes, f16 scale and u8 zero a (row, 128), made by the recipe from the same lm_head | codes 79.5 MB + (scale, zero) dwords 9.9 MB (`r4d.w2a8.frag.g128`): **85.3 MiB a card** | once a draft pass, `gemm_nt_q w2a8` (89 MB) |

Both are **sharded by vocabulary** (`RAD_SHARD_ROW`): rank r holds rows [124160 r, 124160 (r+1)).
Neither rank ever holds a whole logits row. The ranks combine **candidate sets, not logits and not a
bare argmax**: each rank selects its own best candidates as (global id, value) pairs, an
`all_gather` lays both ranks' pairs side by side (through pinned host memory under `--p2p off`),
and a merge on every rank reduces them identically.

"Our bf16 logits take ~0.5 ms a call" is the verify's `logits_gemm`: an int8 head read with bf16
activations into f32 logits, 535 µs at 4 rows and 581 µs at 32 (profiled, window 2), about
600 GB/s, the memory roofline. **The draft passes do not run it.** They read the 2-bit head and then
rescore a few dozen candidates exactly against the int8 head's rows.

### A draft pass (each of the three: the history pass carries round 1, then rounds 2 and 3)

After the head's layer and its output mixer, on L drafting rows (L = users):

| # | Op | Launches | What | Profiled µs a pass, 1 / 8 users |
|---|---|---|---|---|
| 1 | `quant_act_i8` | 1 | the mixer output to int8 + group sums | 8.7 / 8.6 |
| 2 | `gemm_nt_q` w2a8 | 1 | coarse logits [L, 124160] bf16 from the 2-bit head | 149 / 156 |
| 3 | `row_topk` R=8 (+pairs) | 2 | the greedy chain: coarse top-8, global ids | 23.2 / 25.5 |
| 4 | `logit_rerank` R=8 (+pairs) | 1 | exact scores against the int8 head, re-sorted | 15.5 / 15.7 |
| 5 | `all_gather` | 1 | 16 pairs a row | 10.6 / 10.1 |
| 6 | `row_topk_merge` R=8 | 1 | column 0: the greedy draft | 7.3 / 7.4 |
| 7 | `row_topk` R=32 | 2 | the sampled drafts' wide chain: coarse top-32 | 61.3 / 68.1 |
| 8 | `logit_rerank` R=32 (+pairs) | 1 | exact scores | 37.8 / 39.0 |
| 9 | `all_gather` | 1 | 64 pairs a row: the candidate plane | 12.2 / 10.8 |
| 10 | `draft_sample` (core) | 1 | temperature, top-k, top-p and the draw from q over the 64; writes column 0 for sampled rows and the q-cache row (q's top-16) | not profiled |

12 kernels a pass, 36 a step. Rows 3-9 are **0.53 ms of the draft head's ~1.0 ms logits work a
step** (profiled, 1 user); the 2-bit GEMM is the other 0.45 ms. In sampled mode the greedy chain
(rows 3-6) still runs on every pass, though `draft_sample` overwrites its answer on every sampled
row.

### The verify (one a step, 4 rows a sequence)

| # | Op | What | Cost |
|---|---|---|---|
| 1 | `logits_gemm` (int8) | [4n, 124160] f32 a rank | 535 / 581 µs profiled |
| 2 | `sample_temp` | a launch of 4n × 257 workgroups of 8 waves; at T 1.0 every block returns at once | launch-bound |
| 3 | `sample_topk` | one 1024-thread workgroup a row: four radix passes over the 485 KB row (the first counts every logit into a 256-bin LDS histogram whose few hot bins serialise the atomics), a collect pass, a sort; writes 1024 candidates and pairs | ~50-60 µs whatever the rows (estimate: KERNELS.md has 120 µs at 248320 columns) |
| 4 | `all_gather` | 1024 pairs (8 KiB) a row a rank through host memory | 32 KiB at 1 user, 256 KiB at 8 |
| 5 | `sample_merge_topk` | 11 bitonic merge passes over 2048 pairs a row, re-applies top_k | |
| 6-8 | `sample_topp`, `sample_pick`, `sample_pick_spec` | one 256-thread block a row over the 1024-wide plane, ~20 live | a few µs each |

8 kernels. The sampler's launches were missing from `--profile-ops`: `Ctx::run_step` reset the
profile ring before collecting, so whatever the sampler launched behind a pass was dropped. This
branch collects it (one more sync a pass, profiled runs only), so the next window measures them.

### Launches and bytes a step (logits and sampling only, per rank)

| | 1 user | 8 users |
|---|---|---|
| Launches, verify + 3 draft passes | 8 + 36 = 44 | 44 |
| ... with both switches | 7 + 18 = 25 | 25 |
| int8 head read by the verify | 324 MB | 324 MB |
| 2-bit head read by the drafts | 3 × 89 = 268 MB | 268 MB |
| Logits written by the verify, then read 5x by `sample_topk` (from cache) | 2.0 MB | 15.9 MB |
| Coarse logits written a pass, then read by both `row_topk`s (from L2) | 0.25 MB | 2.0 MB |
| int8 head rows read by the reranks a pass (40 rows a draft row) | 0.10 MB | 0.83 MB |
| Gathered through host memory: verify / drafts | 32 KiB / 1 KiB | 256 KiB / 8 KiB |

### What in the verify scales badly from 1 to 4 rows

Nothing in its logits and sampler: `logits_gemm` is +2 % from 1 to 4 rows (KERNELS.md, 2037 →
2080 µs on the 27B fixture), and every sampler stage is one workgroup a row, flat to 64 rows. What
the 4-row verify pays there is fixed per-step cost that does not shrink at 1 row either: the radix
top-k's serial passes, the no-op temperature launch, three dependent launches over a 1024-wide
plane that holds 20 live candidates, and the gather of that plane through host memory. The real
1 → 4-row growth is outside this path: the routed experts (up to 40 distinct slices a layer instead
of 10) and the head's history pass, whose attention runs over all 4n rows. RefEngine's +2.7 ms for its
3 extra rows suggests most of that is expert traffic. `dr-ab`'s optional `drspec0` arm (no drafts)
gives Radiance's own 1-row step for the comparison.

## 2. The candidates

**(a) An int8 per-row copy of the head for the draft passes: rejected.** It answers a premise
that does not hold here: the draft passes read neither a bf16 nor an int8 head in full. The trunk's
head is already int8 (2608 B a row), so a per-row-scaled copy saves 2 % of its bytes; read by every
draft pass it would be 324 MB a pass against the 2-bit head's 89 MB (3.6x, about +1.1 ms a step at
600 GB/s) and cost **308.8 MiB a card** of expert slab. The 1.10.0 fallback (no 2-bit head) already
does this with the trunk's own head, at no VRAM cost and the same 3.6x read.

**(b) A two-stage draft head: it already exists (Tier 1a), so the work went into its cost.** Today:
a 2-bit pass, the top 32 a rank, exact int8 rescoring, a gather, and `draft_sample` with the
request's temperature, top_k and top_p over the 64 candidates, recording q exactly in the q-cache.
What is wasteful is how it gets there: two selection chains where one would do, `row_topk` at R=32
in two launches (a single wave's insertion chain over 61 × 32 survivors), `logit_rerank` at R=32
with four candidates a wave in sequence and 80 dependent byte loads each, and a second gather.
**Built: `draft_select` (§3).** M: 64 by default; under the switch the support can go to 128
(`--draft-support 128`, 64 a rank), which the chains refuse. Window 1 measured q's top-21 against
top-16 within noise, so 128 is offered as the `drsel128` experiment, not a default. A 4-bit coarse
pass would double the coarse bytes for a better first-stage ranking; the exact rescoring already
recovers the top-1 99.6 % of the time at R=8, so it is not worth 89 MB more a pass.

**(c) A fused draft sampler.** The draft side is one kernel already (`draft_sample`: temperature →
top-k → top-p → draw over the candidates, no full-vocabulary softmax). The verify can't be one
kernel at TP2: its top-k candidates must cross ranks before top-p. **Built, byte-identical: the
parts around the gather (§4).** Not built: one kernel for merge → top-p → pick → pick_spec. It
would save three dependent launches (~15 µs a step), and keeping it byte-identical means restating
three kernels' reduction orders.

**(d) Verify inefficiencies at 4 rows: three found, two fixed.**
- **Fixed:** the no-op temperature launch.
- **Fixed:** the radix top-k's serial passes.
- **Not fixed:** the 1024-wide candidate plane. Every row with 0 < top_k ≤ 64 (production's 20)
  could use a 64-wide plane. The gather would then move 1/16 of the bytes (256 → 16 KiB a step at
  8 users), and the merge would shrink from 2048 pairs to 128. The choices stay byte-identical,
  because the live entries keep their positions, so every block reduction and serial walk sees the
  same values in the same order. This needs a second set of sampler declarations; next step.
- Also found and fixed: the profiler gap (§1).

**RefEngine** (its open Python only): its int2 draft head runs a GEMV with a per-128-row top-8 in the
epilogue, then one call selects, rescores against its int8 head, exchanges across ranks and samples.
`draft_select` is the same split, minus the exchange: ours goes through a separate `all_gather`
because the collectives under `--p2p off` are their own kernels.

## 3. `draft_select` (RADIANCE_DRAFT_SELECT=1)

**The op** (`libr4d/r4d_rowtopk_bf16.hip`, libref and libavx forms, docs/OPS.md):
`draft_select` M N R G n_vocab n_embd vocab_off dtype | x, head w, y → pairs.
- One 1024-thread workgroup a row:
  1. Each thread finds its largest key over the coarse row y (row_topk's key: the bf16's order, ties
     to the lower column). L is the R-th largest of those 1024 maxima, found by a bitonic sort in
     LDS. At least R columns reach L.
  2. Every key ≥ L is collected through an LDS counter (about R of them on a real row) and sorted:
     that gives the exact top-R in row_topk's order. A row that collects more than 1024 (the top
     columns in a few threads' slices) takes an exact bisection for the R-th key instead.
  3. Each of the 32 waves scores a candidate against the head's stored row with
     `logit_rerank`'s arithmetic: lane j accumulates columns j, j+32, ... with
     fmaf(code × scale, x, acc), then `r4d_wave_sum`. Only the loads differ: 8 bytes a lane, 10 of
     them in flight, handed over through LDS.
  4. It writes R (id, score) pairs. Pair 0 is the best of the first G = 8 by `logit_rerank`'s order
     (score, then the lower id). The others follow in coarse order.
- 2 reads of an L2-resident 248 KB row and one HBM round of R head rows, against 2 + 1 + 2 + 1
  launches today.

**The head step under the switch** (`arch/common/rad_block_mtp_hc.h`): `quant_act_i8` →
`gemm_nt_q` w2a8 → `draft_select` (R = the support a rank, else 8) → `all_gather` (one run a rank)
→ `row_topk_merge` at R = 1 with the new `run` parameter, which reads each rank's first pair and
writes column 0 of the proposal plane at its pitch. Under sampled drafts the gathered runs are the
candidate plane `draft_sample` reads (`rad_drafter_candidates`). 6 kernels a pass instead of 12, and
one gather.

**Why the drafts are the same bits:**
- Greedy column: today's is the best exact (score, id) among the union of the ranks' coarse top-8.
  The top-8 by row_topk's key are the first 8 of the exact top-R, and the scores are
  `logit_rerank`'s bit for bit. So each rank's pair 0 is what its R=8 rerank sorts first, and the
  merge's maximum over the ranks' pair 0 is today's merge's column 0. The ordering is
  `tk_key_f32`'s, as in both of today's kernels, so even ±0 and NaN scores order alike.
- Sampled drafts: the gathered plane holds the same 64 (id, score) pairs in another order.
  `draft_sample` ranks every candidate by counting, so the order never reaches q or the draw. This
  holds while today's `row_topk` at R=32 is exact. It uses 8 candidates a lane in stage 1, so it is
  exact unless 9 of a 2048-column chunk's top 32 sit in one lane's 64 columns. Equal-scored NaN
  candidates are another exception. There q's support can differ, and the output distribution is
  still exactly p, because the cache holds the q the draft was drawn from.
- So at T=0 the verify sees the same drafts, and the output is byte-identical by construction, not
  by batch invariance.

**Resources (gfx1201, ROCm 10.1 clang):**
- `draft_select` (both heads): 87 VGPRs, 92 SGPRs, no scratch, 33,288 B of LDS a block, occupancy
  16 waves a SIMD.
- `row_topk_merge` `run` (its own kernel, so the plain one is untouched): 134 VGPRs, 24 SGPRs, no
  LDS or scratch, occupancy 10, the plain merge's.

**VRAM:** no new resident weight. Under the switch the plugin declares fewer planes (no wide-chain
`sidx`/`sval`, and no greedy pair planes with sampled drafts), a few KiB of arena less.

## 4. The verify (RADIANCE_VERIFY_FAST=1, RADIANCE_TUNE=sample_topk:sel=1)

- **No no-op temperature launch** (`core/sample/sampler.cpp`): `sample_temp` scales a row only at a
  temperature above 0 and not 1. When no staged row is like that (production at T 1.0, greedy rows),
  the switch skips the launch. Upstream #160 (3ef9ce3, in the WORKLOG's list, not applied) does the
  same unconditionally, looking at chain rows only; taking it retires this half of the switch.
- **The top-k threshold first** (`topk_fast_kernel`, the `sel` axis of `sample_topk_f32`):
  1. Each thread finds its largest packed (key, ~id) word (topk_kernel's k = 1 scan). L is the k-th
     largest of the 1024, from an LDS sort.
  2. The kernel collects every word ≥ L and sorts them; the first k are the set.
  - This reads the row twice instead of four or five times, with no contended histogram.
  - It covers 2 ≤ k ≤ 256. Other rows, and a row whose step 2 overflows 1024 words, run the radix
    select itself (copied unchanged).
  - The store is topk_kernel's, so every output byte is the same.
- `topk_fast_kernel`: 26 VGPRs, 38 SGPRs, 10,544 B of static LDS plus 8 KiB dynamic, no scratch,
  occupancy 16. `topk_kernel` itself is unchanged; `sel` 0 launches it.

## 5. Tests (all off-GPU)

| Test | What | Result |
|---|---|---|
| `r4d_emu_draft` (new; ROCm clang + the SIMT emulator) | `draft_select` against `row_topk` + `logit_rerank` at R and at 8: pair 0, every score to the bit, the coarse order. int8 and E4M3 heads, R 8/32/64, rank 1's shard, Flash-Next's K 2560, bf16 ties, a plateau, a row narrower than R, the bisection. The two-rank head step, old chains against the run: the greedy column, the candidate plane, and through `draft_sample` every draft and q-cache row. `row_topk_merge` `run` against a host model. `sample_topk` `sel` 1 against `sel` 0, every byte: k 1 to n_cand, greedy rows, -inf, NaN, ties, a pitched row, the fast path overflowing | 253 checks, 0 failures |
| `r4d_emu_spec`, linked with the two new units | unchanged | pass |
| gfx1201 compile, `-Wall -Wextra` | `r4d_rowtopk_bf16.hip`, `r4d_sample_stages_f32.hip`; every kernel kern1 had, label-normalised | clean; all instruction-identical |
| `spec_sample_test` (+1) | the accept rule with a two-stage head's approximate q: candidates from a coarse, rounded copy of the head's logits on two ranks, exact head scores (not the target's), draft_select's run layout, through `draft_sample_row`, the target's pick and `pick_spec_row`; production settings, a narrow support that misses most of p, and T 0.7 / q top-21 | chi-square below the 5-sigma critical value in all 9 contexts; acceptance = sum min(p, q) within 6 SE |
| `sample_test` (+1) | `RADIANCE_VERIFY_FAST` skips `sample_temp` only on unscaled steps; tokens equal step for step | pass |
| `arch_test` (+1) | the switch declares `draft_select`, one gather and the `run` merge (no `row_topk`, `logit_rerank`); issued once a head pass over its rows; candidates and pitch; unset, `0`, unknown or no library: the chains | 149/149, pinned hashes included |
| `ref_test` | `draft_select` in the vocabulary and the sweeps (described, run, zero rows refused) | pass |
| `avx_check` | libavx's `draft_select` and the merge's `run` against libref | pass |
| The image's test stage (`--target test`, gfx1201, untagged) | the whole tree's build and `ctest -LE 'gpu\|oot'`, the emulator suites and ops_doc included | 106/106 |

**On a card (the GPU window, `mainlobe/gpu-tests.sh dr-selftest`):**
- `r4d_selftest --case draft_select_i8` and `--case draft_select`: the same comparisons at
  Flash-Next's shard (124160 × 2560) and at R 64.
- `--case rowtopk_merge`: the `run` form.
- `--case sample_topk_f32`: `sel` 1 against 0 at the shard's width.
- `--perfdraft M`: the old chains and `draft_select` at M = 1, 8 and 32, warm and cold, with
  `sample_temp` and `sample_topk` at `sel` 0 and 1.

## 6. Expected gain (to be measured)

**Per draft pass** (window-2 profile, 1 user), the selection work goes from 155.7 µs to about
15-20 µs:
- today: `row_topk` 8 (23.2), `logit_rerank` 8 (15.5), gather (10.6), merge (7.3), `row_topk` 32
  (61.3), `logit_rerank` 32 (37.8);
- new: `draft_select` ~8-12 µs (two reads of an L2-resident 248 KB row, two LDS sorts, one HBM
  round of 32 head rows) and the `run` merge ~6 µs, a one-wave kernel like today's merge.
- That is ~135-140 µs a pass, ~0.41 ms a step. Six fewer dependent launches a pass is another
  15-45 µs at 1-3 µs a gap.

**Verify:** about −40 µs a step: `sample_topk` ~50 → ~15 µs, and the temperature launch.

**Per step:**

| | Step now (window 1, T 1, sampled) | Saved | tok/s |
|---|---|---|---|
| 1 user | 15.3-16.4 ms | ~0.45 ms | **+2.7-3.0 %** |
| 8 users | ~30 ms | ~0.47 ms (the draft rows grow 1 → 8, the select work barely) | **+1.5 %** |

Acceptance should not move: the drafts are the same. `--perfdraft` and `dr-profile` measure the
pieces; `dr-ab` the whole.

## 7. Open

1. **The `draft_select` time is an estimate.** It is mostly workgroup barriers: 55 in the sort of
   the 1024 maxima, 15-21 in the second sort, and 2 a 256-byte step in the scoring (20 a round at
   K 2560). If they dominate, a radix select over the maxima (or 4 maxima a thread) cuts the first,
   and the scoring's hand-over could use wave-scope barriers, since each wave's slot is its own.
2. **The 64-wide verify plane** (§2 d): byte-identical, est. 5-30 µs a step, the gather's share at 8
   users.
3. **The head's other per-pass costs**, outside this item:
   - `mtp_enter` (51-78 µs a pass: 13 MB of E4M3 fc weights at ~250 GB/s);
   - the drafted token's embedding (`embed_lookup` on the vocab-sharded table in host RAM, 19 µs,
     plus an exact `all_reduce`, 24 µs; a replicated table in RAM would drop the all-reduce);
   - the 2-bit GEMM itself (149 µs, at the roofline: only fewer bytes help, e.g. a frequency-pruned
     draft vocabulary, which changes greedy drafts).
4. **A fused merge → top-p → pick → pick_spec kernel** for the verify (~15 µs).
5. **The `run` merge's first launch:** like every kernel here it is new on gfx1201 until
   `dr-selftest` runs it.
