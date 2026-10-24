# INT6 trunk (W6A8) for Qwen3.8-Flash-Next: design note

Branch `mainlobe/int6` (on `mainlobe/livekv`, the engine of image sd4). Nothing here ran on a GPU: the kernels ran in
the SIMT emulator (`tests/r4d_emu`) and compiled for gfx1201 in a throwaway BuildKit job. Speed and KL are estimates
until the window in §8.

**What it is.** The 96 trunk projections that dominate the trunk's bytes are stored as six-bit codes:

- the 36 delta-net layers' input (`ssm_inz` = in_proj_qkv | in_proj_z) and output (`ssm_out`) projections;
- the 12 QSA layers' q | gate (`attn_qg`) and output (`attn_output`) projections.

They are served **W6A8**, against the int8 activation the trunk already uses, by two new libr4d rows, `gemm_i6a8_nt_m16`
(1-64 rows: decode and verify) and `gemm_i6a8_tiled` (prefill). Everything else keeps its R0 format: QSA k/v, the
shared expert, the router and gates, the delta net's small tensors, norms, the indexer, the int8 lm_head and the MTP
layer (`blk.48`, its attention included).

**Numbers in one place** (per rank, per decode step, TP2):

| | int8 (R0) | INT6 | |
|---|---|---|---|
| bytes of the 96 projections (codes + scales) | 1342 MB | 1012 MB | −330 MB (−24.6 %) a rank, −661 MB both |
| est. step time, 1 user (~14.8 ms) | | −0.45 to −0.60 ms | −3 to −4 % |
| est. step time, 8 users (~34 ms) | | −0.45 to −0.60 ms | −1.3 to −1.8 % |
| VRAM | | −0.33 GB a rank | experts or ~40K KV tokens |
| weight error (rel. Frobenius, Orca, layers 0/3/24/47) | 0.73-0.93 % | 2.9-3.7 % (rtn, clamp=full) | ×4.07 |
| KL risk vs R0 (§6.3) | 0.0204 | rtn: +0.004 to +0.007; GPTQ: +0.002 to +0.004 | budget +0.003 |

The −5 % expected at the outset is about 1.5 points high: the 18-24 % "trunk" share of a step includes k/v, the
shared expert and launch/epilogue costs that INT6 does not touch, and the out projections (N = 2560, 40 blocks a rank)
run below the bandwidth ceiling (§6.2).

---

## 1. The format

### 1.1 What the container holds

The canonical affine encoding the core already defines, **`i6*bf16[1x128]`**:

| plane | dtype | block | |
|---|---|---|---|
| `codes` | `i6` (core dtype 27) | [1 x 1] | two's complement −32..31, a bit stream along the row, lowest bits first (rad_encoding.h); a 128-column group is 96 whole bytes |
| `scale` | `bf16` | [1 x 128] | value = code × scale |

No new dtype, scheme or plane: libquant writes it with `codes=i6 group=128 scale=bf16` under any algorithm (`rtn`,
`gptq`, ...), `rad-info` prints it, the core's affine decoder reads it, and tensor-parallel slicing works unchanged (a
column slice must start on a byte, i.e. a multiple of 4 columns; ours are multiples of 128). The device arrangement
is not in the container: the kernel's layout hook builds it at load (§1.2), so the tile can change without a
reconvert.

`clamp=full` (−32 is a code) rather than the int8 trunk's `clamp=sym`: under the searched scale it gives ~1.5 % less
weight error on every tensor measured (Orca layers 0, 3, 24, 47), and the kernel handles −32 like any other code.

### 1.2 The tile the kernels read (`r4d.i6.w.t128`, libr4d/r4d_i6_frag.h)

- The unit is one (16 row, 128 k) tile: a WMMA fragment row tile times one scale group, 1536 bytes, tiles in
  (row tile, K group) order. N × K × 6/8 bytes in all, no padding.
- Inside a tile, three 512-byte planes A, B, C. Lane `l` owns the 16 bytes at `plane × 512 + l × 16` of each, so a
  wave fetches a tile as three b128 loads, each one fully used, contiguous 512-byte request.
- A lane's 48 bytes are the 64 codes of its eight fragments, in the int8 fragment order (r4d_fp8_frag.h): row
  `l & 15`, k = `t·16 + (l>>4)·8 + j` for fragment t, slot j. Dword g (0..3) of the three planes carries fragments 2g
  and 2g+1:

| | bytes | bits |
|---|---|---|
| fragment 2g, slots 0-3 | A's four bytes | the code in bits 7..2 |
| fragment 2g, slots 4-7 | B's four bytes | the code in bits 7..2 |
| fragment 2g+1, slots 0-3 | C's four bytes | the code in bits 7..2 |
| fragment 2g+1, slots 4-7 | the spare bits 1..0 of A, B and C, byte by byte | code bits 5..4 in A, 3..2 in B, 1..0 in C |

- The scale plane is the int8 twin's tile-major `[N/16][K/128][16]` bf16 (one 16-byte load gives a lane its eight
  rows' scales), so the fold is the int8 kernel's.

This is not RefEngine's planar layout (`tp.int6`: offset-binary codes u = c + 32, a 4-bit plane and a 2-bit plane per
128-column group, 384-byte 16 × 32 tiles, dequantised to bf16 for a W6A16 GEMV). Only the idea, six bits a weight
with a bf16 scale per 128, is shared; no byte layout or code was taken.

### 1.3 Why this layout

**W6A8 on the existing int8 path, not a W6A16 GEMV.** The trunk already quantises its activation to int8 per
(row, 128) in the producers' epilogues (hc read, gate epilogue, delta-net output), so an int8 activation is free,
and `v_wmma_i32_16x16x16_iu8` is the instruction the int8 trunk already runs at full rate. A W6A16 path would need
the bf16 activation planes written and an f16/bf16 WMMA, and would change the arithmetic of a production path. W6A8
changes only how the weight bytes arrive.

**A byte holding a 6-bit two's-complement code in bits 7..2 (zeros below) is the int8 value 4 × code**, sign
included. So the unpack is masks and shifts with no sign extension: fragment 2g is two ANDs; fragment 2g+1 is one AND
plus three ANDs, three shifts and two ORs. The WMMA sums 4 × code × a in int32 (at most 4·32·127·128 = 2.1M, exact),
and the fold multiplies the weight scale by 1/4, which is exact (a power of two). The result is **byte-identical to
the int8 kernels over the same codes widened to int8** — tested (§5), and it is what makes W6A8 the int8 path with
only the weight's bytes changed.

**Loads.** RDNA4's widest vector load is 16 bytes a lane; every weight load here is a b128, and each wave
instruction is one contiguous 512 B (four 128 B lines, all used). The int8 tile's 32-byte lane reads are two b128 at
a 32-byte lane stride; the W6 plane order is strictly better coalesced. A staged 256-wide K tile is 24 VGPRs of
weight a buffer against the int8 tile's 32.

**The 64 MB Infinity Cache.** A decode step streams ~10 GB a rank (trunk, experts, KV), so no trunk weight survives
in the MALL from one step to the next and the format does not try to be MALL-resident. What the MALL and L2 do serve
— the activation every block re-reads, the scale plane (1/48 of the weight bytes), the prefill tile's weight re-reads
within a group of 8 activation bands — is unchanged, and the weight stream that evicts them is 25 % smaller. A
projection's six-bit weight (12-16 MB a rank) fits the MALL where a prefill re-reads it across groups.

**ALU is not the bound.** The unpack is ~36 VALU a lane per 128-k tile, serial with the WMMA on RDNA4 (they do not
co-issue): ~100 cycles a wave per 1536 bytes at NT = 1, against ~400 CU-cycles of memory time for those bytes at
~600 GB/s over 64 CUs. Decode stays memory-bound.

### 1.4 Group size

128 columns, as the int8 trunk: it is the activation's scale group, so the int8 fold (one weight scale × one
activation scale per 128-k block of int32) carries over untouched, and the tile is exactly one group. g64 would cost
+1/64 bytes (6.25 b/w instead of 6.125) and an extra fold per tile for an estimated 5-8 % less weight error; per-row
(no groups) saves 2 % of the bytes and costs ~25-40 % more error on these tensors. Neither is worth the kernel change
before g128's KL is known.

---

## 2. Kernels (libr4d/r4d_gemm_fp8a8.hip)

A template flag `W6` on the int8 narrow tile (`gemm_fp8a8_kernel`) and the int8 prefill tile
(`gemm_8a8_prefill_kernel`). Only the A operand's fetch changes; staging, split-K, the finisher, the store and the
prefill grouping are the int8 kernels'.

| row | band | tile | per-call notes |
|---|---|---|---|
| `gemm_i6a8_nt_m16` | M ≤ 64; K % 128; N % 16 | int8 narrow tile: MW waves of 16 weight rows, NT 16-token tiles, FK 256 (128 when K % 256), split-K over the caller's scratch | the int8 rules for MW, NT, split and scratch (`r4d_gemm_fp8a8_nt_m16_scratch`) |
| `gemm_i6a8_tiled` | any M; K, N % 128 | int8 128 × 128 prefill tile | each 128-k block's weight loaded once, in the previous block's second half, and unpacked as the k steps reach it |

gfx1201 resources (ROCm 10.1 clang, the hipcheck flags): every W6 instantiation without scratch or spills, at its
int8 twin's occupancy target — narrow tile 75-235 VGPRs (e.g. 105 VGPRs / 12 waves at the 1-user decode shape, MW 4 /
NT 1 / FK 256), prefill tile 213 VGPRs / 6 waves (the int8 prefill tile's own count). The prefill tile's first form
(two blocks a loop turn) spilled 28 B a lane; the shipped form rotates the buffers at the loop foot instead.

The file's 161 pre-existing kernels are instruction-identical to the base (device assembly compared kernel by kernel,
labels renumbered): the W6 paths sit in `if constexpr` branches that leave the int8 and fp8 instantiations' code as
it was, production's `gemm_i8a8_*` included. A first form that selected the fragment through a lambda left eight
GATED / ARHC kernels identical but for register names; the branches remove even that.

## 3. Plugin wiring (arch/common/rad_fp8.h, rad_block_hc.h)

- `linear_is_w6`: affine, two planes, no transform, i6 codes [1 x 1], bf16 scale [1 x 128].
- `LinearFP8`: a six-bit weight takes the int8 branch whole (`i8` set, `i6` set): the same activation pair
  (`a.q8`/`a.s8`), the same producer-fed codes or `quant_act_i8g`, a codes view of dtype `i6`, and `gemm_nt_q` at
  dtype **`i6a8`**. `probed_i8` is true for i6 as well, so qwen4exp's `trunk_i8` (activation pairs, the connections'
  int8 codes, the epilogues' int8 codes) is decided exactly as for the int8 trunk, and a container mixing i6 and i8
  linears (k/v and the shared expert stay i8) needs nothing more.
- Selection is by the container: a weight stored `i6*bf16[1x128]` is read at i6a8, anything else as before. No flag.
- `--fused-hc-ar`'s fused out projection is int8-only; an i6 out projection keeps the GEMM + `ar_hc_write` pair.
- libref serves `gemm_nt_q` at i6a8 (the codes widened to int8, then i8a8's arithmetic), so the oracle, rad-kbench and
  rad-convert's plan see the op; libavx does not (the trunk is never placed on the host).

## 4. Converter path

The INT6 rules replace R0's four int8 trunk rules; every other rule is R0's byte for byte, so
`rad-convert --reuse mainlobe-r0.rad` re-quantises only the 96 six-bit weights (`--reuse` matches encoding,
quantiser, options and shape). The MTP layer's attention keeps R0's int8 rule by two explicit `blk.48.` rules ahead of
the six-bit ones (the first matching rule decides).

```
blk.48.attn_qg.weight      rtn  codes=i8 group=128 scale=bf16 clamp=sym rule=search
blk.48.attn_output.weight  rtn  codes=i8 group=128 scale=bf16 clamp=sym rule=search
# R0-I6 (mainlobe/recipes/r0-i6.recipe): rounded to nearest against a searched scale
blk.*.attn_qg.weight       rtn  codes=i6 group=128 scale=bf16 clamp=full rule=search
blk.*.attn_output.weight   ...  (and ssm_inz, ssm_out)
# R0-I6G (mainlobe/recipes/r0-i6g.recipe): GPTQ + three coordinate-descent sweeps on the trunk's Grams
blk.*.attn_qg.weight       gptq codes=i6 group=128 scale=bf16 clamp=full rule=search cd=3 calib=$CALIB
```

Both plan cleanly against the Orca checkpoint (`rad-convert --plan-only`, host build): 51,489 weights, 96 at
`i6*bf16[1x128]`, the MTP layer's attention at `i8*bf16[1x128]`, about 112.95 GiB.

**GPTQ needs Grams R0 does not have.** R0's `grams/orca` (25,284 files: the RTN-np recording's 24,768 for layers
0-47 and the MTP layer's 516 from `mtp-r0np`) holds the routed experts' only: the pooled `ffn_gate_up_exps` /
`ffn_down_exps` and per-expert `ffn_down_exps.E`, none for a trunk projection. qwen4exp had no trunk
tap, and no existing Gram is the trunk's input (the expert gate_up input is the feed-forward's hc read, not the
mixer's; the out projections read the delta net's and attention's outputs). Without trunk Grams, the `gptq` rule
rounds to nearest, so R0-I6G needs a recording first:

- **The tap (this branch):** `RADIANCE_ML_CALIB_TRUNK=1` with `RADIANCE_CALIB_DIR` set declares, per trunk layer, a
  PERSIST f32 Gram of the mixer read (`x`, K 2560; rank 0, written once per weight that reads it: `ssm_inz`, or
  `attn_qg`, `attn_k`, `attn_v`) and of each out projection's input (K 3072 a rank; `ssm_out.part` / `attn_output.part`
  from each rank, which libquant puts on the diagonal). It sums every trunk step's rows (never a draft pass), writes
  `gram.r<rank>.blk.L.<weight>[.part].bin` at `RADIANCE_CALIB_TOKENS`, and stops. `RADIANCE_ML_CALIB_LAYERS=lo:hi`
  narrows it; `RADIANCE_ML_CALIB_MOE=0` keeps the MoE block's own tap off (it is on whenever `RADIANCE_CALIB_DIR` is
  set), so the recording serves R0's normal expert split. Accumulators: ~64 MiB a layer, 3.1 GB on rank 0.
- **libquant takes it as is:** the six-bit grid under `gptq` with a whole Gram and with two `.part` Grams reduces the
  Hessian-weighted error by 41 % and 36 % against rounding on a correlated synthetic input (relayout_parity_test,
  pinned).
- The files are linked into `grams/orca`, so `$CALIB` is R0's directory and R0's expert rule expands identically
  (otherwise `--reuse` would re-run GPTQ on every expert: 3.3 h).

---

## 5. Tests

| test | where | result |
|---|---|---|
| `r4d_emu_i6a8` (new): the device source in the emulator, the weight stored through libr4d's i6 hook | ROCm-clang job (no clang on the host) | **PASS**, 0 failures: 12 narrow shapes (every MW/NT arm, FK 128 and 256, ragged N, K 2560/3072, M 1-64) byte-identical to the dequantised reference and to `gemm_i8a8_nt_m16` over the widened codes; 7 split-K launches byte-identical to the int8 kernel and within bf16 rounding of the exact product; 6 prefill shapes (1 block, odd block counts, ragged M, M 1100) byte-identical to the reference and to `gemm_i8a8_tiled`; pack/unpack of every code; hook refusals |
| `r4d_emu_argemm` (the int8 tile's own regression) | same | PASS |
| `relayout_parity_test` (+2) | host | libquant's i6 planes through the i6 hooks, pinned and inverted; GPTQ on the i6 grid with whole and `.part` Grams, pinned |
| `ref_test` (+1) | host | libref's i6a8 == i8a8 over the same codes, bit for bit; −32/31 survive; i6 refused at other dtypes |
| `arch_test` (+2) | host | INT6 trunk: 16 i6a8 GEMMs at 8 layers, k/v/shared expert/MTP at i8a8, no fused AR for i6, steps lint clean at 1 and 2 ranks. Trunk tap: buffers, ops, issues per step, none in draft passes, layer range, refusal |
| full host suite | host build (`RAD_WITH_HIP=OFF`), `ctest -LE 'gpu|oot'` | 82/85; the 3 failures are this host's (images, videos: no libavformat; ops_doc: mawk lacks gensub) |
| gfx1201 compile | BuildKit job, ROCm 10.1 | clean; 49 W6 kernels, none with scratch or spills; the 161 pre-existing kernels instruction-identical to the base |
| `r4d_selftest` (+7 numeric cases, `--perfw8` rows) | compiles; runs in the window | i6a8 vs the planes' meaning and byte-for-byte vs the int8 twin, at the per-rank decode shapes |

## 6. Estimates

### 6.1 Bytes

Per rank per step (TP2, every trunk GEMM reads its weight once a step at decode and verify):

| tensor (a rank) | shape N × K | int8 + scales | i6 + scales | saved | calls/step |
|---|---|---|---|---|---|
| `ssm_inz` | 8192 × 2560 | 21.30 MB | 16.06 MB | 5.24 MB | 36 |
| `ssm_out` | 2560 × 3072 | 7.99 MB | 6.02 MB | 1.97 MB | 36 |
| `attn_qg` | 6144 × 2560 | 15.97 MB | 12.04 MB | 3.93 MB | 12 |
| `attn_output` | 2560 × 3072 | 7.99 MB | 6.02 MB | 1.97 MB | 12 |
| **total** | | **1342 MB** | **1012 MB** | **330 MB (24.6 %)** | |

### 6.2 Time

From the Phase 0 per-op profile at 4 rows (1 user, `prof/dec1.log`, inflated by the event pairs but not in the
bandwidth term): `ssm_inz` 41.8 µs a call (~510 GB/s), `attn_qg` 33.3 µs, `ssm_out` / `attn_output` 23.7 µs
(~340 GB/s: 40 blocks a rank, below the bandwidth ceiling); at 32 rows (8 users) 45.0 / 35.2 / 30.1 / 29.3 µs. These
four are 14.1 % of the profiled step at 1 user and 9.3 % at 8.

- Bandwidth-bound share, ~6 µs fixed a call: `ssm_inz` −8.8 µs, `attn_qg` −6.7, `ssm_out` and `attn_output` −4.4 a
  call → **−0.61 ms a step** if all four scale with bytes.
- If the N = 2560 out projections are latency-bound (fewer bytes a wave, the same K-tile iterations), they gain
  ~1-2 µs a call → **−0.47 ms**.
- **1 user:** step ~14.8 ms (162 tok/s at 2.39 tokens a step) → **−3.2 to −4.1 %**, ~+5-7 tok/s.
- **8 users:** step ~34 ms (471 tok/s at ~2.0 tokens a step a user) → **−1.4 to −1.8 %**. The weight stream is the
  same bytes at 32 rows; the experts dominate.
- Prefill: compute-bound on both formats; the W6 tile matches the int8 tile's registers and occupancy, so expect parity
  (±2 %, the extra VALU).
- Tuning left for the window: FK 512 for W6 (the narrow tile's prefetch costs 24 VGPRs where int8's costs 32, so twice
  the bytes in flight fit) and the split target for N = 2560.

### 6.3 KL risk

**What is measured.**

1. *Weight error on Orca* (`mainlobe/tools/int6_qerr.py`, a numpy copy of libquant's rule=search over the bf16
   checkpoint, layers 0, 3, 24, 47, every INT6 tensor): int8 0.73-0.93 %, INT6 2.91-3.74 % (clamp=full; sym +1.5 %,
   absmax +3 %). The ratio is 4.07 on every tensor: no outlier-dominated groups, just two bits.
2. *RefEngine on base Qwen3.8-Flash-Next* (its `trunk-int6/QUALITY.md` and `W4/QUALITY.md`; MI355 emulation, full-vocab
   KL on text + assistant positions), INT6 g128 GPTQ (4M-token Grams) on exactly these tensors against an E4M3-row
   W8A16 trunk: 0.0288 → 0.0287 free routing, 0.0135 → 0.0140 routing locked (+0.0005), top-1 93.51 → 93.52 %; a
   second base (hybrid experts) 0.0293 → 0.0306 free (+0.0013), 0.0152 → 0.0166 locked (+0.0014); long context 8-32K
   paired +0.0003 to +0.0008; their GPTQ rel. error 3.4-3.9 % per site class. Its own gate: ≤ +0.005, passed.
3. *Upstream Radiance on base Flash-Next* (docs/MOE-W4.md): E4M3 W8A8 trunk → int8 W8A8 trunk took text + assistant
   KL 0.0363 → 0.0277 (−0.0086) and all-token KL 0.1098 → 0.0841. The trunk's precision is not negligible on this
   model.
4. Web search: no per-tensor 6-bit measurement for Qwen3-Next / Gated DeltaNet projections. The nearest is NVFP4 W4A4
   over a hybrid Qwen3.8-27B GDN stack (arXiv 2609.04098), which reports the GDN gate projections among the least
   sensitive but gives no KL.

**Estimate.** KL grows with the noise energy the trunk injects. Two calibrations, both crude:

- From (3): E4M3 W8A8 (~2.7 % weight + ~2.7 % activation error) vs int8 (~0.8 % + ~1.2 %) is −0.0086 for ~12.5 %²
  of noise energy, ~0.0007 a %². INT6 adds ~9.6 %² of weight noise: **+0.0066** rounded to nearest; GPTQ's typical
  ~35-40 % cut in output error (our synthetic: 36-41 %) gives **~+0.004**.
- From (2): INT6-GPTQ vs E4M3-row-GPTQ ≈ +0.0010 with INT6's noise ~1.4× E4M3-row's puts INT6-GPTQ's whole
  contribution near +0.0035; against our int8 (1/16 of it) that is **~+0.003**, and **~+0.005** rounded to nearest.

So rounding to nearest most likely misses the +0.003 budget (central +0.005, range +0.004 to +0.007), and GPTQ lands
near it (+0.002 to +0.004). The agentic category, three times the mean KL, will carry most of it. These are
estimates to be replaced by the window's measurement, which is cheap (§7).

**If GPTQ misses too**, in order of bytes kept: INT6 only on the input projections (`ssm_inz`, `attn_qg`: 71 % of the
bytes, 18 % of the trunk saved; the out projections' inputs carry the gated outputs, likelier the sensitive half);
INT6 on the delta-net layers only (36 of 48 layers, ~80 % of the saving); g64 (§1.4); a Hadamard-rotated variant
(`i6a8h`, needs a rotated activation quantiser in front of producer-fed codes, i.e. plugin work).

---

## 7. Plan for the real container

Helper: `mainlobe/int6-pipeline.sh` (sources `$ML_DATA/pipeline/env.sh`; GPU modes refuse outside a window).
Images from this branch on the capped builder, tags not sd*/fa*:

```sh
mainlobe/build-image.sh -r mainlobe/int6 -T i6                      # runtime: the serve (+ host tests in the build)
mainlobe/build-image.sh -r mainlobe/int6 -T i6-build --target build # rad-convert, r4d_selftest, libr4d.so
```

| # | step | where | command | time |
|---|---|---|---|---|
| 0 | images | CPU (builder) | the two lines above | ~15-60 min (cache) |
| 1 | plan both recipes | CPU | `int6-pipeline.sh plan rtn; int6-pipeline.sh plan gptq` | ~1 min each |
| 2 | **R0-I6** (rtn) | CPU | `int6-pipeline.sh convert rtn` → `~/models/radiance/mainlobe-r0i6/` | ~15-40 min wall (I/O-bound copy of R0; RTN-search on 2.6G params is ~1 min), ~1-2 CPU-h |
| 3 | kernels on the cards | GPU window | `int6-pipeline.sh selftest` | ~6 min |
| 4 | **KL of R0-I6** | GPU window | `int6-pipeline.sh kl r0i6` (gates.sh kl + paired bootstrap vs out/kl/r0.json) | ~20 min |
| 5 | **trunk Grams** on R0 | GPU window | `int6-pipeline.sh record-trunk` (R0 + `RADIANCE_ML_CALIB_TRUNK=1 RADIANCE_ML_CALIB_MOE=0`, 1M-token target, a seeded stratified 1.25M-token sample of calib/q ≤ 32K, ctx 64K, wht6, no drafts) → `grams/trunk-r0`, linked into `grams/orca` | ~25-35 min (startup ~10, ~4-6K tok/s prefill) |
| 6 | **R0-I6G** (gptq) | CPU | `int6-pipeline.sh convert gptq` → `~/models/radiance/mainlobe-r0i6g/` | ~30-70 min wall, ~3-8 CPU-h (GPTQ + 3 CD sweeps on 96 weights, ~40 TFLOP, plus the copy) |
| 7 | **KL of R0-I6G** | GPU window | `int6-pipeline.sh kl r0i6g` | ~20 min |
| 8 | speed | GPU window | `int6-pipeline.sh speed r0i6g` (or r0i6 if it passed) | ~15 min |
| 9 | before production | GPU windows | `MODEL=... IMG=radiance-mainlobe:i6 gates.sh r0i6g quality needles ruler refusal agentic` | ~4 h |

Steps 3-5 fit one ~1 h window; 6 runs between windows; 7-8 fit a ~40 min window. **No Gram re-recording of the
experts**: R0's `grams/orca` is reused as is (the expert rule and its `$CALIB` are unchanged). The trunk Grams of step
5 are new and needed; they are not in R0's recording.

**The KL gate.** gates.sh's KL mode with its flags (served wire wht6, fp8 KV, 8192-token steps, no speculation) over
eval/kl's 100,405 positions against `$ML_DATA/kld/orca-bf16`, then `eval/kl/bootstrap.py --a out/kl/r0.json
--b out/kl/<label>.json`: **PASS when the paired mean difference is ≤ +0.003** (R0 0.02039 → ≤ ~0.0234), reporting
its 95 % CI and every category's difference. A PASS whose CI reaches past +0.003, or an agentic difference above
+0.006, is re-measured before promotion. For scale: R0 with the fp8_v4 KV cache measured +0.0038 [+0.0028, +0.0050].

## 8. What must be validated on the GPU

1. **Correctness on the card**: `r4d_selftest --case gemm_i6a8_nt_m16` / `gemm_i6a8_tiled` (byte-identical to the
   int8 twin over the widened codes, at the per-rank decode shapes 4 × 8192 × 2560 and 32 × 2560 × 3072, split-K, and
   prefill 2048 × 6144 × 2560) on both cards.
2. **Kernel speed**: `--perfw8 N K M` at N × K = 8192 × 2560, 6144 × 2560, 2560 × 3072 and M 1, 4, 8, 16, 32, 64,
   2048: i6a8 vs i8a8 µs. Expect ~0.75× at the large-N decode shapes, less gain at N = 2560, parity at M 2048.
3. **Engine**: the container loads (the i6 relayout runs on the loader pool; ~1-3 s a rank of host time), `--debug-graph`
   shows `gemm_i6a8_*` for the 96 weights, T=0 output is coherent, and `ms/step` drops by the §6.2 amounts at 1/4/8
   users (gates.sh speed, t0load).
4. **KL** (§7 step 4 and 7) against the +0.003 gate, then the Tier-2 quality gates before any production use.
5. **The trunk tap** (step 5): the 168 files appear (36 ssm_inz + 36 for attn_qg/k/v + 96 out-projection parts), and
   libquant reports "GPTQ quantises 'blk.L.ssm_inz' against 1 calibration file(s)" and "... 'blk.L.ssm_out' against 2"
   in the step 6 log, with no "no calibration for" line for the 96 weights.

## 9. Not done

- No GPU run of anything here; the kernel tuning (FK, split) is unmeasured.
- libavx has no i6a8 row: a host-placed six-bit linear resolves to libref (refused at startup without
  `--debug-accept-reference-kernels`). Production never places the trunk on the host.
- No rotated (`i6a8h`) or g64 variant; no fused all-reduce epilogue for i6 out projections.
