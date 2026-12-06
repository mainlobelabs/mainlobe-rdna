# The routed block in two launches (MAINLOBE, branch `mainlobe/moedec`)

A decode or verify step of Qwen3.8-Flash-Next runs, in each of its 48 routed blocks, six expert
kernels between the router and the reducing write, three of them behind a dependent barrier. This
change runs them as two kernels, `moe_dec_up` and `moe_dec_down`, and moves the weighted top-k sum
from the write into the second one. The output is byte-identical, and it's off by default.

**Switch:** `RADIANCE_MOE_FUSED=1` (or `on`): every step of up to 32 tokens. A number from 2 to 32
is that many tokens at most (`8` takes 1-2 users' verify steps). Unset, empty, `0` or `off`
declares nothing, so the graph and every step are the ones without the change. The architecture
reads it at declare (`arch/common/rad_arch.h: moe_fused_rows`).

## 1. Today's decode path at 1-32 rows

A decode step at U users with 3 drafts is a verify step of T = 4U rows (4 at 1 user, 32 at 8),
then the MTP head's history pass and two rounds (U rows each in the head's MoE). Per rank, TP2:

| # | Op (kernel) | Reads | Writes | Order behind the one before |
|---|---|---|---|---|
| 0 | `hc_read` (the feed-forward connection) | h | x bf16 [T, 2560], inj, int8 codes + scales, rotated E4M3 codes + scales | |
| 1 | `rad_expert_prefetch` (≤ 16 rows): next layer's prediction | x | its own stream | host + side stream |
| 2 | `router_gemm_topk_scatter` (router GEMM, top-10, stable sort, shared gate) | x, router 512 × 2560 bf16 | logits, ids, weights, `sorted`, offsets, counts, `sgate` | ordered |
| 3 | prefetch step (patches this layer's tables with the predicted copies) | | the tables | ordered |
| 4 | `moe_gemm_q` gate_up (`moe_gemm_q_kernel` decode form, `w4nl64a8h`) | rotated codes, the expert tables | `egu` bf16 [10T, 768] | ordered |
| 5 | `gemm_nt_q` i8a8 shared gate_up (narrow tile, K 2560 split in 3 (rank 0) or 4 (rank 1) slices, a finisher sums them) | int8 codes, 768 (rank 1: 512) × 2560 int8 | `sgu` bf16 [T, 768 or 512] | unordered (no overlap with 4) |
| 6 | `gated_had_quant_fp8` (silu, product, 128 Hadamard, E4M3) | `egu` | `eff` codes + scales | ordered (reads 4) |
| 7 | `gated_quant_fp8` int8 (silu, product, int8) | `sgu` | `sff` int8 codes + scales | unordered |
| 8 | `moe_gemm_q` down (`moe_down_dec_kernel`) | `eff`, the tables | `edn` bf16 [10T, 2560] | ordered (reads 6) |
| 9 | protected experts, 11 of 48 layers: `moe_gemm` bf16 gate_up, `silu_mul`, `moe_gemm` bf16 down | x, 26 bf16 experts in all | `edn`'s trailing rows | ordered |
| 10 | `gemm_nt_q` i8a8 shared down (unsplit at N 2560) | `sff`, 2560 × 384 (rank 1: 256) int8 | `sout` | unordered |
| 11 | `ar_gather_hc_write` (exact or wht6 wire): the gather (weighted sum over each token's 10 slots in slot order, `sout` folded under sigmoid(`sgate`)), the TP2 all-reduce, h += inj · y | `edn`, weights, `sorted`, `sout`, `sgate` | h | ordered |

"Ordered" is the AQL barrier bit (`Ctx::haz_mark`): a packet that overlaps an earlier one's buffers
waits for every earlier packet. The shared arm's launches are issued right behind the routed ones
and run beside them.

**The tables (RAD_WTAB).** Each projection's experts are two tables by parity: even experts at
entry e/2 of class 0, odd ones of class 1 (`rad_block_moe_fp8.h`). A table is a device array of
pointers the engine keeps current (`Ctx::table_refresh`): an expert resident on the card points into
VRAM, one in the host tier (`--placement expert_tiered --host-pool-mib 12288`) into pinned host
memory the kernel reads over the link, and the expert prefetch swaps predicted experts' entries for
copies it made into a ring before the step.

**TP2.** Every rank holds a slice of every expert: three 128-column blocks (384) of the experts of
its parity and two (256) of the others, so each class has one width and gate_up is two parts of
the wider one (768). The shared expert is 384 columns on rank 0 and 256 on rank 1. Each rank's
block output is a partial sum; the write's all-reduce adds them.

**Launches and barriers.** From the router to the write, per layer:

| | Kernel launches | Ordered (barrier) | Per step, 48 layers (+11 × 3 protected) |
|---|---|---|---|
| Today | router, prefetch step, 6 expert kernels, write: 9 | router, step, gate_up, quantiser, down, write: 6 | 432 + 33 launches, 288 barriers |
| Two launches | router, prefetch step, 2, write: 5 | router, step, up, down, write: 5 | 240 + 33 launches, 240 barriers |

The same at 4 and 32 rows: the grids grow with T, the launch count does not. The MTP head runs one
routed block a pass (3 a step), at U rows.

**Bytes a layer.** The expert weights dominate: about 1.07 MB an expert per rank (codes 4 bits,
E4M3 scales 1/64 byte an element), 40 slots at 4 rows touching about 35 experts (~37 MB) and 320 at
32 rows touching about 230 (~250 MB), plus the shared linears (2.95 MB int8). The intermediates
are small: `egu` 1.5 KB a slot, `eff` 0.4 KB, `edn` 5 KB, `sgu` 1.5 KB a token, `sout` 5 KB, the
narrow tile's split partials 9 KB a token (rank 0). At 32 rows that is about 2.6 MB a layer, all
cache-resident. The fusion is about launches, barriers and tails, not bytes.

## 2. Design

**`moe_dec_up`**, one grid of 4-wave workgroups (`libr4d/r4d_moe_dec.hip`):
- S items (first): a 64-row tile of the shared gate_up over one of the K slices the narrow tile
  splits it into (`r4d_gemm_fp8a8_nt_m16_split`, new export of `r4d_gemm_fp8a8.hip`), all the step's
  tokens (two 16-token tiles), its f32 partial to scratch.
- R items: a (run tile, 128-column quantiser group, quarter). A run tile is `moe_down_dec_kernel`'s:
  up to 16 rows of one expert, starting at the run's first row plus a multiple of 16. It is
  addressed by the 16-row window of the sort its first row falls in and its place among the tiles
  starting there, as the separate gate_up's (tile, run) grid addresses runs, so empty slots sit
  beside full ones through the launch. A quarter is 64 gate or 64 up rows of the group.
- Each item counts itself done on its group's arrival counter. The fourth quarter of a run tile's
  group runs `gated_had_quant_fp8`'s arithmetic over the bf16 gate_up the four stored; the last of
  a shared group's items sums the slices from 0.0f in slice order, as the finisher does, then runs
  `gated_quant_fp8`'s int8 form. No item waits; the last to arrive does the work.

**`moe_dec_down`**, a grid of (item, column group):
- S items: a 16-token tile of the shared down over a column group (64 columns, 128 from 200 routed
  rows, as `moe_down_dec_kernel`'s rule).
- R items: a run tile's down over the column group.
- Every item arrives on its column group's counter; the last one (the target is the shared tiles
  plus every run tile, counted in each workgroup from the offsets) sums the group for every token:
  `r4d_ar_gather_word`, the gathering write's own word function, over the slot table it builds,
  with the shared arm folded under its gate. The result goes to the block's output (`h.x`), and
  the write behind the block reduces it with `ar_hc_write` instead of `ar_gather_hc_write`
  (`HyperConn::moe_fused_rows`; the block and the write decide on the same T).

**No grid barrier, no co-residency.** A workgroup never waits on another; the counters only name
the last arriver. So there is no forward-progress question: any residency and any dispatch order
give the same bytes. A single persistent kernel (up and down in one grid) would need run tiles'
down items to wait for their gate_up groups; on RDNA4 that is safe only with an ordered ticket
(waiting only on smaller tickets, as `hc_read`'s one launch does), and it would save one more
launch (~2.1 µs a layer, ~0.1 ms a step) at the cost of the down items' weight streaming starting
behind a spin. Not a clear gap at these sizes; not done.

**Counters.** Taken per op instance at init (`r4d_rad_moe_dec_init`), as
`router_gemm_topk_scatter`'s: 16 + one per (run-tile slot, group) at 32 tokens for `moe_dec_up`
(976 words at Flash-Next), one per column group for `moe_dec_down` (40), carved from one zeroed 4 MiB
block a device. The last arriver resets its counter, so the next launch finds zeros. Both rows are
`rad_kernel_concurrent`.

**What stays separate.**
- The router (`router_gemm_topk_scatter`) and the prefetch step.
- Protected experts (`docs/MOE-W4.md`): a launch divides its weights over its table operands by
  count alone, so their bf16 tables cannot ride in a launch whose tables are the codebook's. Their
  three launches run between the two; their down writes the trailing `edn` rows, which
  `moe_dec_down` sums and leaves as written (it computes only routed rows).
- A narrower class's gate_up columns past its width and the quantised rows past the routed ones
  are not written (the separate GEMM writes zeros there that the down never reads).

**Tiered experts (a miss is an expert read over the link).** The kernels cannot tell a host-tier
entry from a VRAM one: the table holds addresses and nothing else, and the pool's ranges live in
the core (`Mover::pool_ranges`, which the expert prefetch is handed at bring-up). So a miss's tiles
are not started first or spread on purpose; they fall where their window puts them, as today.
Proposal: an optional plugin export the core calls with the pool ranges after placement, and a
first pass in `md_tiles` that numbers host-tier tiles first. Not done here.

**The expert prefetch keeps working.** With the switch on, each expert run is named by two ops
(the separate GEMM, still declared for prompt steps, and the fused one). The prefetch binds no
weight held in two tables (`xp_bind`), so `Ctx::ensure_weight_table` now gives two ops naming the
same run one table (`core/runtime/issue.cpp`). No other op names another's run, so nothing else
changes; with the switch off no run is shared.

**The cliff.** Both grids step past the full-card window (`r4d_cliff_rows`).

**MTP head.** Its routed block takes the pair too (its passes are 1-8 rows).

**Where it is declared.** `MoeFP8::declare_dec`, after every op it stands in for (so each buffer
it touches is live across the block, and the shared arm's buffers are already out of the sharing
pool), only for: `w4nl64a8h` experts in two parity tables holding every expert (no expert
parallelism), the softmax router, no SwiGLU clamp, no calibration tap, and an int8 shared expert
whose gate_up reads the connection's int8 codes and whose quantiser writes int8 codes and no bf16
plane. Anything else, or an op that does not resolve, keeps the separate launches (a note says
why, once). Rows: `moe_dec_up_w4nl64`, `moe_dec_down_w4nl64` (M ≤ 32, ≤ 512 experts, top-k ≤ 32, the
shared gate_up at most 16 groups, the down at N ≥ 2048 where the narrow tile never splits).

## 3. Exactness: byte-identical

Every element is computed by the arithmetic the separate kernels use, over the same values in the
same order; only which workgroup computes it and where a load is issued differ.

| Stage | Reproduces | How |
|---|---|---|
| routed gate_up, down | `moe_gemm_q_kernel` decode form, `moe_down_dec_kernel` | the same fragments into the same WMMA chains (A the activation, B the weight), one chain a 64-wide scale group from zero, the fold `v = raw·w0; v += rx·w1; out += v·a` a 128 block in K order (the separate kernel's 256-wide pass folds its two blocks in order the same way), one bf16 rounding |
| routed quantiser | `gated_quant_fp8_kernel<silu, rot>` | SiLU in f32 with `expf`, the product rounded to bf16, `r4d_fwht_wave<128>`, the wave's amax, `q8_pack4` |
| shared gate_up | `gemm_i8a8_nt_m16` | the exact int32 dot a 128 block, folded `out += raw·(w·a)`, over the same K slices (the launch's own rule, exported), summed from 0.0f in slice order (one slice: the partial itself) |
| shared quantiser | `gated_quant_fp8_kernel<silu, int8>` | as above, int8 codes |
| shared down | the narrow tile, unsplit | the row requires N ≥ 2048, the launch checks the rule |
| combine | `moe_gather` / `ar_gather_hc_write` | `r4d_ar_gather_word`: slots in order, bf16 sum, `bf16(sh·gate)`, `bf16(p + g)` |

`ar_hc_write` reads the stored bf16 message, which is the word the gathering write would have
reduced, so the all-reduce sees the same bytes on both wires. No KL gate is needed.

**The default path is unchanged:** nothing new is declared with the switch off (`arch_test`'s
pinned graphs pass), and the only edits to existing units are device-neutral: the device code
objects of `r4d_gemm_fp8a8.hip` (a host export added) and `r4d_fused_quant_fp8.hip` (one inline
asm put under `__HIP_DEVICE_COMPILE__`, so the emulator builds the unit) are byte-identical to
`mainlobe/kern1`'s.

## 4. Tests (no GPU used)

| Test | Result |
|---|---|
| `r4d_emu_moedec` (new): both kernels in the SIMT emulator against the seven separate launches, all emulated (`moe_gemm_w4a8` twice, `gated_had_quant_fp8`, `gemm_i8a8_nt_m16` twice with its split and finisher, `gated_quant_fp8` int8, `moe_gather`). Routing by `router_topk_scatter` over random, tied (five values) and skewed logits; Flash-Next's both TP2 slices; 1-32 tokens; 16-512 experts; top-1, 4 and 10; 0-8 protected experts; hidden widths that split the shared gate_up 1, 2, 3 (short last slice) and 4 ways; guard rows and pitch padding on every output; one instance of each op for every case; refusals (33 tokens, no instance, short scratch, a split shared down, dtype) | **PASS, 323 checks in 35 s**; `sweep` (every M 1-32 at 512 experts, top-10): **PASS, 834 checks in 93 s**. Byte-identical gate_up, codes, scales, down rows, shared down and output; protected rows untouched; nothing written past a live row or class width |
| `arch_test`, `flashnext_moe_fused_runs_the_experts_in_two_launches_at_decode` (new) | PASS at 1 and 2 ranks: the pair in all 8 trunk blocks and the head, over the separate GEMMs' tables + the shared weights; decode 4 rows, verify 16 and 32 rows and the head's passes issue it (no `moe_gemm_q`, quantisers, gather or shared GEMMs; `ar_hc_write` twice a layer at TP2), layer 1's protected pair between; 64- and 45-row steps issue the switch-off ops exactly; off/`0`/unknown/undeclared/unresolved/fp8 experts declare nothing; every pass lints clean |
| `runtime_test` `two_ops_naming_one_run_share_its_table` (new) | PASS: two ops naming one run get one device table, a move resolved once for both, another run its own table. Fails on kern1's `issue.cpp` (11 lookups, not 7) |
| gfx1201 compile of `r4d_moe_dec.hip` (ROCm 10.1 clang, `-O3 -ffp-contract=off`, `-Wall -Wextra`) | clean, no scratch. `moe_dec_up_kernel` 134 VGPRs, 63 SGPRs, 9 waves/SIMD, 13.5 KiB LDS; `moe_dec_down_kernel` 123 VGPRs, 84 SGPRs, 9 waves/SIMD, 13.5 KiB LDS. For comparison, `moe_gemm_q_kernel`'s w4nl64a8h decode form is 97 VGPRs (10 waves) at a 128-wide K pass and 159 (5 waves) at the 256-wide one it takes up to 80 sorted rows; `gated_quant_fp8_kernel` 17-38 (16 waves) |
| `r4d_selftest.cpp` with HIP | compiles (no new warnings, clang and g++-14) |
| Image test stage (`--target test` of 160f57f, throwaway) | **107/107**: the tree for gfx1201 with the new unit, `r4d_emu_moedec` (27 s) and its sweep (71 s), every other emulator test linked against the two added units, `ops_doc` over libr4d.so (the rows match this document), `arch_test`, `runtime_test` |
| Host build + `ctest -LE gpu` | as the base: `images_test`, `videos_test` (no ffmpeg), `ops_doc` (mawk) fail for the environment; `trigger_test` failed once on a CPU-time ratio under load and passes alone |

On a card (GPU window): `r4d_selftest --case moe_dec_up_w4nl64` holds both kernels to the seven
launches at Flash-Next's widths, both ranks, M 1-32, two protected experts on every third shape,
twice on one instance; `--perfmoedec M [iters] [pooled%] [rank]` times one layer's seven launches
against the two over every expert's own planes, all-hit or with a share in pinned host memory,
warm or `--cold 256`.

## 5. Estimate: what a step saves

Launch floor: 2.14 µs a dependent launch (`docs/KERNELS.md`).

| | 1 user (T = 4) | 8 users (T = 32) |
|---|---|---|
| Barriers removed a layer | 1 (the routed quantiser) | 1 |
| Launches removed a layer | 4 (3 of them unordered, beside another) | 4 |
| Floor a step (48 layers + 3 head passes) | 51 × 2.14 = **0.11 ms**, plus the unordered launches' issue and drain, ~1 µs each: **0.15-0.25 ms** | the same, **0.15-0.25 ms** |
| Gate_up staging | | the separate grid stages a run that crosses a 16-row window once a window: ~5% of runs at 320 slots (the emulator's sweep), about 3% of the routed weight bytes read again, mostly from cache: **0-0.1 ms** |
| The gather | moves from the write into the down's last workgroups: the write gets shorter by what the down's tail gets longer | |
| Estimate a step | **0.15-0.25 ms** | **0.15-0.35 ms** |

Against Phase 0's step times (14.7-16.2 ms at 1 user, ~30 ms at 8; HCREAD.md) that is 1-1.7 %
at 1 user and 0.5-1.2 % at 8: far less than the gap to RefEngine, which this change does not close
on its own. Costs not in the estimate: 134 VGPRs (9 waves a SIMD) against the separate kernels'
counts; the last arriver of each group does the quantiser or the combine alone, a short serial
tail; the run-tile search (two LDS barriers) in every workgroup, empty slots included.

## 6. What the GPU window must measure (`mainlobe/gpu-tests.sh moedec`)

Build first (off-GPU, BuildKit): `mainlobe/build-image.sh -r mainlobe/moedec -T moedec` and
`mainlobe/build-image.sh -r mainlobe/moedec -T moedec-build --target build`.

1. **`md-selftest`:** `--case moe_dec_up_w4nl64` must be all `ok` (byte-identical on gfx1201 with
   real concurrency and the real memory model); `--perfmoedec` at 1, 4, 8, 16, 32 tokens, all-hit
   and 25 % pooled, warm and cold; then the full selftest and `ctest -L gpu`.
2. **`md-ab`:** arms `mdoff` (this image, default) and `mdon` (`RADIANCE_MOE_FUSED=1`), with
   production's sampled drafts and history mask. T=0 text must be IDENTICAL; ms/step should fall
   by about 0.15-0.3 ms; acceptance unchanged. Optional `prod` (sd4, must equal mdoff) and `md8`.
3. **`md-profile`:** `--profile-ops` at 1 and 8 users: `moe_dec_up` + `moe_dec_down` µs a call
   against `moe_gemm_q` + quantisers + shared GEMMs, and `ar_hc_write` against
   `ar_gather_hc_write`.
4. **Watch for** a hang or wrong output on the first request after start (the counters' first use)
   and the host-tier share of experts (`--perfmoedec ... 25`).

## 7. Files

| File | Change |
|---|---|
| `libr4d/r4d_moe_dec.hip` (new) | the two kernels, their launchers, the instance counters |
| `libr4d/r4d_rows.cpp`, `r4d_plugin.h`, `r4d_layout.cpp`, `CMakeLists.txt` | schemas, rows, layout hooks (the expert tables as `moe_gemm_q`'s, the shared weight as `gemm_nt_q`'s), the unit |
| `libr4d/r4d_gemm_fp8a8.hip`, `r4d.h` | `r4d_gemm_fp8a8_nt_m16_split`: the narrow tile's K split as slices |
| `libr4d/r4d_fused_quant_fp8.hip` | one inline asm under `__HIP_DEVICE_COMPILE__` (device code identical) |
| `arch/common/rad_block_moe_fp8.h` | `Config::fused_rows`, `declare_dec`, `pass_dec`, `issue_prot` |
| `arch/common/rad_block_hc.h` | `moe_fused_rows`: no gather on those steps |
| `arch/common/rad_arch.h` | `moe_fused_rows()`, RADIANCE_MOE_FUSED |
| `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`, `arch/common/rad_block_mtp_hc.h` | the switch, the write's bound, the startup line |
| `core/runtime/issue.cpp` | ops naming one run share its table |
| `libr4d/r4d_selftest.cpp` | `--case moe_dec_*_w4nl64`, `--perfmoedec` |
| `tests/r4d_emu/test_moedec.cpp` (new), `ref_host.cpp`, `tests/CMakeLists.txt` | the emulator test, `r4d_ar_max_blocks` stood in, the units and tests in both lists |
| `tests/arch_test.cpp` | the declare and step test |
| `tests/runtime_test.cpp` | two ops naming one run share its table |
| `docs/OPS.md` | the two ops |
| `mainlobe/gpu-tests.sh` | `md-selftest`, `md-ab`, `md-profile`, `moedec` |

## 8. Open risks

- Not yet run on a card. The emulator runs workgroups one at a time, so it checks the arithmetic
  and the counters' logic but not concurrency: the release/acquire on the arrival counters
  (`__threadfence` + an acq_rel agent-scope add, the router's handshake) is what makes the last
  arriver see every other item's stores. The card selftest is the first real test of that.
- The gain is small and unmeasured; the estimate rests on the launch floor and the barrier count.
- Host-tier misses are not ordered first (section 2).
- With the switch on, a step's routed block of 33+ tokens still uses the separate launches, and
  the separate ops stay declared (their buffers and tables are shared, nothing more is allocated
  but the counters and the fused shared gate_up's split partials in scratch).

## 9. Prompt reading under the switch (`mainlobe/fusefix`)

**The bug.** With `RADIANCE_MOE_FUSED=1`, prompts read 11 % slower at 2K and 13-27 % slower at
17-87K (port/pfbisect/RESULTS.md, kbisect K4 against K3), though a prompt step issues exactly the
switch-off ops (section 4's arch_test).

**The mechanism: the prefill stager's layer span** (`core/place/stager.h`). For a step of more
than 1024 tokens the stager copies each routed layer's pooled experts into a VRAM ring up to 3
layers ahead. It times that by each layer's first and last op that reads the layer's experts: at
the first it waits on the copies, behind the last it records the place free, and at the next
layer's first op it gives a place back only if that last op ran (`p.read`). It took the span from
the weights' declared uses (`MoveUnit::first_use_op`, `last_use_op`), which count every declared
op. `declare_dec` declares `moe_dec_up` and `moe_dec_down` (and `moe_dec_one` under
`RADIANCE_MOE_PERSIST=2`) after the block's GEMMs, over the same experts, so a layer's last op
became `moe_dec_down` (`moe_dec_one`), which only steps of up to 32 tokens issue. So in a prompt
step nothing was released, the ring filled with the first layers it held, and every later layer
read its pooled experts in place over the link (`stage_overflow`).

The weight-table sharing (`Ctx::ensure_weight_table`) is not involved: each weight is in one
table with the switch on or off, and staging publishes through the residency table to every table
holding the weight.

| Evidence | Switch off | Switch on (combo3) |
|---|---|---|
| place_test, 8 layers, ring for 3.5, 3 passes: layers at copies when their gate_up runs | 24 of 24 | 9 of 24 (layers 0-2 of each pass), 12 units overflowed |
| card timeline, 4096-token prompt step, rank 0 (port/fusediag): moe_gemm_q ms a layer | 2.9-3.2 in all 48 | 2.8-3.5 in layers 0-7, 7-19 in layers 8-47 |
| the same: mover-queue packets / rad_wtab_patch a step | 240-255 / 808-836 | 46-58 / 180-472 |

**The fix.** `rad_op_alternate(b, op)` (abi/rad_builder.h, additive): the op is issued in place
of earlier ops that read the same weights. The stagers (`routed_layers`) now take a layer's span
from the ops the run phase can issue (an unresolved op is never issued) that are not alternates,
and let each alternate take either end's role (wait on the copies like a first op, record the
release like a last one), so a prompt step stages exactly as with the switch off, and a step that
issues the alternates is still ordered behind the copies and ahead of their reuse. The weights'
declared uses are unchanged. `declare_dec`, `declare_dec_one` and `declare_prot_one` mark
`moe_dec_up`, `moe_dec_down`, `moe_dec_one` and `moe_prot_one`. The file stager
(`--weights-disk-tier`) takes the same spans, so a decode step under the switch now enters a layer
at its `moe_dec_up` (before, only at `moe_gemm_q`, which that step does not issue).

No kernel, buffer or launch changes; T=0 output is unchanged by construction (the staged copies
hold the pool's bytes).

**Tests.** place_test `the_stager_stages_a_prefill_pass_alike_with_decode_only_ops_declared`
(the real planner, mover and stager: with the pair or the one launch marked, every layer at copies
and the same copies, residency changes and counters as without them; unmarked, the stall above)
and `the_stager_orders_a_pass_that_issues_the_alternates`; arch_test
`flashnext_prefill_passes_issue_each_routed_layers_span_ends` (every switch combination, 1 and 2
ranks: the added ops and only they are alternates; a prompt chunk and a mixed step issue no
alternate and both span ends of every trunk layer, the same ops as switch off; fails on combo3's
plugin, 576 checks).

**Left as it is: `RADIANCE_MOE_PROT=1`'s arena.** `declare_prot_one` takes the protected experts'
per-layer `moe_prot_gu`/`moe_prot_ff` and `moe_edn` out of the sharing pool, which grows the
activation arena 1.36 → 1.73 GiB and costs 323 slab slots a rank (I6G: 9437 → 9114), in prompt
and decode steps alike. That is in production's measured PROT gain, and with staging working the
extra ~0.35 GB of pooled experts a step should hide behind compute (the OFF timeline's mover queue
waits 564 ms of a 702 ms step), but it is the one difference left between production's switches
and the switch off in a prompt step. Decode-sized buffers for `moe_prot_one` would remove it.

## 10. `moe_prot_one`'s buffers sized for decode (`RADIANCE_MOE_PROT_SMALL`, `mainlobe/next-pb`)

Section 9 left `RADIANCE_MOE_PROT=1`'s arena as it was. This is the follow-up. Opt-in, default off, no
rebuild: `RADIANCE_MOE_PROT_SMALL=1` beside `RADIANCE_MOE_FUSED=1` and `RADIANCE_MOE_PROT=1`.

**What the buffers are.** A layer with protected experts declares `blk.L.moe_prot_gu` [rows x top_k,
2 wp] and `blk.L.moe_prot_ff` [rows x top_k, wp], bf16, for the three launches (`moe_gemm`, `silu_mul`,
`moe_gemm`) that run the protected experts on every pass the pair does not take. `rows` is
`min(max_tok, 2048)` and does not grow with the budget: 20480 x 640 x 2 B = 25 MiB and 12.5 MiB at TP2
(wp 320), 37.5 MiB a layer, in 11 layers. `declare_prot_one` took both out of the sharing pool
(`rad_buf_concurrent`) so `moe_prot_one`, which runs beside `moe_dec_up`, could use them: 11 x 37.5 = 412
MiB live for the whole program, where the pool had one 37.5 MiB slot they timeshared (the layers' live
ranges are disjoint). `edn` is the third buffer; it is one buffer for the whole model and already live
across every routed layer, so keeping it out of the pool costs nothing (below).

**Why prefill shares them, and whether it could do without.** It is the other way round: prefill is why
they are whole-program. A prompt step, a mixed step and any step over 32 tokens never issue
`moe_prot_one` (`dec_takes(T, rows)`: `T <= dec_rows && rows == T`; fusefix, section 9: the decode ops are
alternates); they run the three launches, over `rows x top_k` of the pass, into these two buffers. So
they must stay whole-program-sized. `moe_prot_one` only ever runs at 1-32 tokens and never needed that.

**The change.** With the switch, a layer also declares `blk.L.moe_prot_gu_dec` and `_ff_dec`, 
`fused_rows x top_k` = 320 rows of the same widths (0.586 MiB a layer). `moe_prot_one` reads and writes
those, and only those and `edn` are concurrent. The three launches' `b_pgu` and `pff` return to the
sharing pool, as with the switch off. They are declared whether or not the op resolves, so the sizing
declare names the same buffers (`plan_level`: same names and extents, rows only smaller; a constant is
fine). Nothing else changes: same ops, same parameters, same operand rows, same kernels.

**Nothing reads or writes past a decode buffer.**
- The kernel takes every extent from its operands: `T` is the gate_up operand's rows (`rows x top_k`), the
  gate and `y` must have at least `T`, and a row index is always below the live count, itself clamped to
  `T`. The zeroing of dropped slots runs `live..T`. Padding rows of a 16-row tile are not touched (the
  stores are guarded by `row < re`).
- The operand is `rows x top_k` with `rows = T <= dec_rows`. `dec_rows` is `min(fused_rows, c.rows)` = 32 =
  `--max-num-seqs 8` x (1 + 3 drafts): the widest verify, 4n rows for n sequences up to 8, fills the buffer
  exactly (320 of 320 rows). A wider step (a larger `--max-num-seqs`, a prompt, a mixed step) fails
  `dec_takes` and runs the three launches. The MTP head's history pass has the trunk's rows, so the same
  rule applies to it; its rounds are one row a sequence.
- `pass_dec` refuses a pass over `prot_rows` (`rad_step_fail`, by name) before issuing. If it did not, the
  runtime would: core/runtime/issue.cpp aborts the step on any operand that reaches past its buffer.

**The plan, at production's flags (arch_test `perf_flashnext_moe_prot_small_production_arena`, a mirror
of rad_bufplan.cpp over the real declare: 48 layers, 512 experts, R0-I6G's 11 layers of protected
experts, two ranks).** The mirror reproduces the engine's own line: PROT=1 at 6144 is 2962.6 MiB =
2.89 GiB, as logged (`activation arena: ... of 2.89 GiB`).

| max_tok 6144, MiB | switches off | PROT=1 | PROT=1 + PROT_SMALL |
|---|---|---|---|
| plan, rank 0 / rank 1 | 2587.6 / 2581.5 | 2962.6 / 2956.5 | 2594.0 / 2588.0 |
| against PROT=1 | | | -368.6 / -368.5 |
| against switches off | | +375.0 | +6.4 (the 11 decode buffer pairs) |

The same -369 MiB at 4096. So `edn`'s exemption costs nothing: the plan with the switch is the switch-off
plan plus exactly the new buffers. A slab slot is 1.148 MiB (the engine's PROT on/off, `port/hl/sweep`:
+375.5 MiB of plan for -327 slots), so 368.6 MiB is about **321 slots a rank** back, of 7916 / 7965 at
6144 and `--host-pool-mib 22528` (+4.1 %), and the same count out of the pinned pool.

**What that buys: the prefill expert hit rate decides it, and it is small.** Every step over 1024 tokens
copies the pooled experts onto the card (the staging ring): at 6144 / 22528 a rank's pool is 17.2K
slots (19 GiB), and 321 slots resident that were not is 1.9 % less of that copy, at most. The fixval
residual (8 x 58K 4,213-4,232 against 4,486 without the three switches, 6 %) is therefore not all this:
slots alone are worth at most 1.9 % of the copy time, and the copies are partly hidden behind compute, so
expect between 0 and about 2 % on 8 x 58K and 6 x 145K, and nothing measurable on a lone prompt or on
decode (+4 % of the slab is under a point of decode hit rate). The rest of the residual is something else.

**Tests.** arch_test `flashnext_moe_prot_small_gives_moe_prot_one_decode_sized_buffers`: sizes and
concurrent sets (small buffers in, `b_pgu`/`pff` out) at 1 and 2 ranks, PERSIST 0 and 2, layers with 2 and
4 protected experts and the head's; every pass of 1, 4, 12 and 32 rows (with the head's history pass and
rounds), a 33-row mixed step, a prompt chunk and a mixed step issues the same ops with the same operands as
PROT=1 alone, the launch's two buffer operands aside, which name the small buffers at the same rows and
reach exactly the last row at 32; the lint's span check passes; the guard fails a shrunken buffer by
name; the sizing declares at 256 and 1024 line up; unknown value and no PROT declare nothing.
