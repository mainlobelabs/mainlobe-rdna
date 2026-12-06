# The routed experts as packed work lists (MAINLOBE, branch `mainlobe/moe2`)

With `RADIANCE_MOE_FUSED=1` (production since 2026-10-25) every routed block of a decode step runs
its experts in two launches, `moe_dec_up` and `moe_dec_down` ([MOEDEC.md](MOEDEC.md)). At 4 users
the experts are 39 % of the step (7.6-8.9 of 19.6-21.0 ms, `port/hcnorm2/RESULTS.md`). This change
keeps their arithmetic and replaces how the work is laid out over the card. Byte-identical; off by
default.

**Switch:** `RADIANCE_MOE_PERSIST`, beside `RADIANCE_MOE_FUSED=1`:
- `1`: moe_dec_up's and moe_dec_down's launchers dispatch the persistent kernels below (libr4d
  reads the switch at the first launch; nothing is declared differently).
- `2`: the same, and the architecture also declares `moe_dec_one`, both halves in one launch, which a
  pass issues in place of the pair (behind the protected experts' three launches). Where it does
  not resolve, or the layer's expert count is odd, the pair runs as at `1`.
- Unset, empty or `0`: off (moe_dec's kernels, the graph unchanged). Anything else: off, one
  warning.

## 1. Roofline (rank 0)

Bytes a call, from the container's layout (`w4nl64a8h`: 4-bit codes + an E4M3 scale a 64 =
0.515625 B a weight; the shared expert int8 + a bf16 scale a 128 = 1.015625 B a weight), TP2 parity
slices (the rank's parity 384 columns of 640, the other 256; `rad_block_moe_fp8.h`):

| bytes | gate_up | down | both |
|---|---|---|---|
| routed expert, the rank's parity (384) | 1,013,760 | 506,880 | 1,520,640 |
| routed expert, the other (256) | 675,840 | 337,920 | 1,013,760 |
| average a distinct expert | 844,800 | 422,400 | 1,267,200 |
| shared expert, rank 0 (384) / rank 1 (256) | 1,996,800 / 1,331,200 | 998,400 / 665,600 | |

Activations (the block input's rotated E4M3 and int8 codes, the quantised gate_up) are tens to a few
hundred KB and stay in L2.

**Distinct experts a call (D).** The timeline does not record routing; the engine's heat engine
does: `/stats` `experts.routed` adds each dispatch's distinct experts (`HeatEngine::observe`, times
the passes a histogram stands for), `experts.dispatches` counts dispatches. Phase 0
(`port/phase0.sh`, `port/prof/*.stats.json`: ORCA's engine, T=1, 1 user an essay, 4 and 8 users
"Story number i" prompts) gives 26.4, 69.3 and 108.4 a dispatch at 1, 4 and 8 users. Taking out the
prompt steps (a few hundred a layer) and the MTP head (its three passes' union counted three times)
leaves **about 25, 65 and 101 a trunk layer** at 4, 16 and 32 verify rows. Independent top-10 picks
of 512 would give 38.8, 138.6 and 239.6: routing is skewed and a user's rows are consecutive tokens.
The fixed-prompt timelines below send every user the same text behind a per-user tag (`[u0] ...`,
`port/t0fixed.py`) at T=0, so their 4-8 users likely share more experts than phase 0's; the table
also shows a lower D. m2-ab measures it (section 7).

Per call, trunk verify passes of the 37 layers with 512 experts (`n_expert=512`), means; 1 and 8
users `$ML_DATA/timeline/kern4/KALL-u{1,8}`, 4 users `port/hcnorm2/gt/tl/hn-NAA-u4` (R0, code,
T=0; the kernels are the same in both images):

| users (rows) | D | moe_dec_up | GB/s (% of 640) | gap | moe_dec_down | GB/s (% of 640) | block | at 560 GB/s |
|---|---|---|---|---|---|---|---|---|
| 1 (4) | 25 | 53.3 µs | 434 (68 %) | 4.0 | 29.2 µs | 396 (62 %) | 86.5 µs | 61.9 µs |
| 4 (16) | 65 | 107.6 | 529 (83 %) | 4.0 | 58.4 | 487 (76 %) | 170.0 | 152.4 |
| 4 (16) | 45 | | 372 (58 %) | | | 343 (54 %) | | 107.2 |
| 8 (32) | 101 | 181.8 | 480 (75 %) | 4.2 | 100.0 | 437 (68 %) | 286.0 | 233.9 |
| 8 (32) | 80 | | 383 (60 %) | | | 348 (54 %) | | 186.4 |

(gap: moe_dec_up's end to moe_dec_down's start. 560 GB/s: about the 565 GB/s `docs/TOOLS.md` gives
for a cold weight read on this card.) Over 48 layers the routed blocks take 4.15 / 8.16 / 13.73 ms a
step against 2.97 / 7.32 (5.14 at D 45) / 11.23 (8.95 at D 80) ms at 560 GB/s. The kern4 window's
`--perfmoedec` (`port/kern4/G/perfmoedec.log`: uniform routing, each expert its own planes) prices
the pair the same way at a known D: 8 tokens cold (D ~70, 92 MB) 185.2 µs for both launches, 498
GB/s, against the 4-user cell's 170.0 µs for 85 MB at D 65 (502 GB/s); 32 tokens (D ~240, 270 MB,
beyond the 64 MB cache) 494.9 µs, 546 GB/s. So the 4-user cell's D is probably near phase 0's, the
pair approaches ~550 GB/s only when every slot has several items, and the low-D rows are a bound,
not the likely case.

**The host tier.** `--host-pool-mib 20480` keeps 20 GiB of a rank's experts in pinned host memory;
the VRAM slab holds 10.85 GiB of the rank's 29.6 GiB of experts (37 %; the engine's startup lines
and `/stats` `experts.bytes`) plus what the KV pool lends while no live request holds it. A table
entry is a VRAM or a host address and the kernels cannot tell them apart: a miss is read over the
link inside moe_dec_up and moe_dec_down, on the critical path, one link round trip a pass. Routed
picks hit VRAM 98.6 / 99.7 / 99.8 % at 1 / 4 / 8 users in phase 0 and 98.6-99.7 % below a million
live tokens in the live-KV window's decode windows (`port/livekv`, Q); at 8 x 232K 88-91 %, where
the step is link-bound (105-122 ms, 14.6-16.2 GB/s of zero-copy reads). The expert prefetch copies
two predicted experts a layer by DMA, at up to 16 rows (`core/runtime/xprefetch.h`), so at 8 users
it predicts nothing. At the A/B cells' short context a miss is a tail event: at 1 user moe_dec_up is
51.2 µs at the median, 125.1 at p99 and 465.8 at most (moe_dec_down 27.7 / 53.0 / 211.6). At long
context the misses decide the step and neither form changes that (section 8).

## 2. Causes, from the code and its gfx1201 code

- **Most workgroups are empty.** moe_dec_up's grid is the shared items (36 on rank 0: 384 columns x
  2 / 64 x 3 K slices) plus 16 ceil(T / 16) run-tile slots x 3 groups x 4 quarters; a distinct
  expert fills 10 (3 groups on its parity's rank, 2 on the other): 326 of 576 routed workgroups
  are empty at 1 user (57 %), ~1,270 of 1,920 at 4 users (D 65), ~2,830 of 3,840 at 8 (D 101).
  moe_dec_down's is (shared tiles + slots) x 2560 / 64 G column groups: 920 of 1,960 empty at 1 user,
  ~3,800 of 6,440 at 4, ~4,380 of 6,440 at 8 (G 2). Every one of them first reads the expert
  offsets and runs the two-barrier search (`md_tiles`), holding a slot of the 288 resident (nine a
  WGP) while the real items behind it wait to start.
- **moe_dec_down's items are short chains.** A routed item streams 2-3 K passes of ~4 KB (8.4-12.7
  KB; 4-6 passes at G 2) behind the offsets' round trip and two barriers, the table pointer and the
  first pass's loads, and ends with the stores, a release fence and the arrival atomic: about as
  much latency as streaming. 62 % of peak at 1 user.
- **moe_dec_up keeps one pass in flight.** The next pass's loads (4 KB of a 64-row weight tile a
  workgroup) are issued at the top of a pass and the pass ends on `s_wait_loadcnt 0` before staging
  them, so an item costs 20 round trips (K 2560 / 128). At 1 user the 286 items fit the 288 slots in
  one round: 53 µs is ~2.4 µs a pass (288 x 4 KB / 434 GB/s = 2.7 µs: the memory pipe is not full).
- **The boundary between the two launches.** moe_dec_down waits for the whole of moe_dec_up (the AQL
  barrier: it reads its codes): the up's last items and quantisers, the 4.0 µs gap (the dependent
  launch floor is 2.14 µs, `docs/KERNELS.md`) and the down's first round trips leave the memory
  mostly idle for an estimated 8-12 µs a layer, 0.4-0.6 ms a step.
- **The combine's tail.** The last arriver of a column group gathers its M x 8 G output words (16
  bytes each) alone; `r4d_ar_gather_word` keeps four slot rows in flight, so a top-10 word is three
  dependent L2 round trips, then the shared row: four.
- **Not the cause:** occupancy (134 / 123 VGPRs, nine workgroups a WGP either way, LDS-limited at
  13.5 KiB); the w4nl64 dequant (moe_dec_up's K loop is 271 instructions a wave a pass: 158 VALU of
  which 48 `v_perm` and ~56 bit operations expand the codes, 8 WMMA, 50 SALU, 27 waits; at nine
  waves a SIMD its VALU and WMMA work is about 35-50 % of the cycles the memory takes to deliver the
  pass, 1 KB a wave at 560-640 GB/s over 128 SIMDs, 2.9 GHz, 8-16 cycles a WMMA); the shared expert
  (36 items of ~55 KB on rank 0, with a K-slice sum and an int8 quantiser by the last arriver); L2
  (weights stream once, activations hit).

## 3. Design (`libr4d/r4d_moe_persist.hip`)

**Packed lists.** gate_up: the shared items first (moe_dec_up's S, unchanged; they need no routing),
then every (run tile, quantiser group, quarter) of every expert, expert by expert, a group's four
quarters adjacent so its last quarter quantises it promptly. down: the shared down's (token tile,
column chunk) items, then every (run tile, column chunk). A chunk is G 64-column tiles in one
pipeline: four up to 16 tokens (33-50 KB a routed item), two above (the chunk's combine is M x 8 G
words for one workgroup). Run tiles are moe_dec's (16 rows from a run's first row).

**Persistent grids.** P workgroups, the card's resident count (nine a WGP at this LDS, fewer where a
kernel's VGPRs allow fewer waves; `hipFuncGetAttributes`, `multiProcessorCount` = WGPs), stepped
past the full-card cliff. Each workgroup reads the expert offsets once (four experts a thread) and
finds an item with one scan of the counts (two LDS barriers). In the two launches workgroup b takes
item b, then claims P, P + 1, ... from a counter; the next ticket is drawn when an item starts and
read when it ends, and the workgroup drawing the last ticket resets the counter. When the list fits
the grid nothing is claimed.

**Two passes ahead.** The routed weight tiles' loads are issued two passes ahead in two register
sets (the loop unrolled by two, an odd pass after it so every path has the same loads in flight)
and every load is unconditional (a dead activation row reads row 0 and stages zeros), so each wait
counts exactly: `s_wait_loadcnt 6` with the next set's six loads outstanding. 8 KB of a weight
tile in flight a workgroup instead of 4. The hot path is 531 instructions a wave for two passes
(266 a pass against moe_dec_up's 271); a tile's store epilogue runs once a tile.

**The combine** reads every slot row of an output word and the shared row at once (one round trip
for top-10, `kCB` = 12), the same per-element sum.

**The one launch (`moe_dec_one`, mode 2).** Every item claimed in ticket order: shared gate_up items,
gate_up items, shared down items, down items. A shared down item waits for every shared group, a
down item for its tile's groups (a readiness word a tile, counted by each group's quantiser after
its stores, `__threadfence` + a release add). The wait is hc_read's one-launch wait: thread 0 polls a
relaxed device-scope load with `s_sleep 2`, bounded by 2^24 polls (`R4D_MP_SPIN_MAX`, then a trap),
one acquire after; every wave then fences. A wait is only on smaller tickets, which running
workgroups hold and which wait on nothing later, so there is no co-residency question. A gate_up
item draws its next ticket when it ends (nothing waits behind a held ticket); a down item when it
starts (nothing waits for a down item). The last workgroup out (an exit counter) zeroes the claim
and exit counters and the readiness words. The protected experts' launches run before it.

**Registers.** Loads through an opaque thread index (`mp_tid`) and an opaque kernarg pointer
(`mp_args`): without them the compiler hoisted every kind of item's per-thread setup and every
argument out of the persistent loop (188-228 VGPRs and SGPR spills into VGPR lanes). The second
WMMA chain's fragments are read after the first chain is issued. gfx1201: up 144 VGPRs, down 139,
one 163 (nine waves a SIMD), no scratch, no spills. Code: 6,985 / 8,211 / 11,454 instructions
against moe_dec's 3,422 / 2,519 (a workgroup runs one item kind's loop at a time).

**What stays.** moe_dec's kernels, its rows and its declared ops; the router; the protected experts'
launches; `ar_hc_write` behind the block. moe_dec_up's and moe_dec_down's argument blocks moved to
`r4d_moe_dec.h` and their launchers' parsing into fill functions moe_dec_one reuses; the instance
takes one more counter line (the claim). r4d_moe_dec.hip's device code object is byte-identical to
before, and so is every other unit's (97 of 97 libr4d code objects).

## 4. Exactness: byte-identical

Every element is computed by moe_dec's arithmetic over the same values in the same order (which is
the separate kernels'): the same fragments into the same WMMA chains, the fold `v = raw * w0; v +=
rx * w1; out += v * a` a 128 block in K order, one bf16 rounding; the quantisers' code; the shared
gate_up's slices summed from 0.0f in slice order; the combine's slot order, bf16 roundings and gate.
Only which workgroup computes an element, the order items run in and when a load is issued move.

## 5. Tests (no GPU)

| Test | Result |
|---|---|
| `r4d_emu_moedec` | **PASS, 1,501 checks**: moe_dec's pair and seven persistent forms against the seven separate launches, byte for byte, every counter word back at zero after every launch. Mode 1 at the rule's grid, at 5 workgroups with 1 column tile (most items claimed), at 7 with 4 tiles and 16 workgroups resident with jittered starts (claims racing, arrivals out of order); mode 2 at the rule's grid, at 5 / 9 / 16 workgroups with 1 / 2 / the rule's tiles, 16 resident, jittered. A case with one routed row and 48 short gate_up items behind 36 shared ones makes moe_dec_one's down items wait (a build with a zero poll bound traps there). `sweep`: **PASS, 2,691 checks** (M 1-32, four forms) |
| `arch_test` | 154/154: `flashnext_moe_persist_two_runs_the_experts_in_one_launch_at_decode` (new): `2` declares moe_dec_one in every block after the pair over the pair's weights and both halves' parameters, a 4/16/32-row pass issues it alone behind layer 1's protected pair and otherwise as the pair's pass, wide steps unchanged, `1` declares the switch-off graph, undeclared / refused / unknown fall back; every pass lints clean |
| gfx1201 (the image's flags) | 97 of 97 existing libr4d code objects byte-identical to hcnorm2-build's; new unit: up 144 / down 139 / one 163 VGPRs, 13.5 KiB LDS, no scratch |
| `r4d_isa_spin_moe_one` (new ctest) | PASS: 13 spin loops in moe_dec_one, none repeating a cache invalidate or a clock read |
| HIP tree, `ctest -LE 'gpu\|oot'` | as the base: ops_doc (moe_dec_one documented), runtime_test, arch_test, r4d_isa_spin*, every r4d_emu test (r4d_emu_hcread once over its 120 s budget at -j8, a load artefact); images/videos need FFmpeg (built without) |
| `r4d_selftest` without a card | 0 failures, 446 skipped |
| The image's test stage (capped builder, no load or tag) | at c9650bf 113 of 113 host suites (`ctest -LE 'gpu\|oot'`); at 0efb273 r4d_emu_hcread had run over its 120 s budget beside the threaded moe2 entries and a second build, so the three threaded emulator entries now hold one RESOURCE_LOCK and r4d_emu_hcread 300 s |
| `gpu-tests.sh moe2`, dry | docker and curl stubbed: every phase's shell path, the gate's counts (104 / 104), the arms' switches, the summary; m2-tl through the real `timeline.py` on a copied timeline; no container |

On a card (`mainlobe/gpu-tests.sh m2-selftest`): `r4d_selftest --case moe_dec_up_w4nl64` holds moe_dec's
pair and the four persistent forms (persistent pair at the rule's grid and 37 workgroups with one
column tile; moe_dec_one at the rule's grid and 13 workgroups with two) to the seven launches, both
ranks, 13 row counts from 1 to 32, twice each; `--perfmoe2 M [iters] [pooled%] [rank] [layers]
[wgs] [g]` times the separate launches, moe_dec's pair, the persistent pair and moe_dec_one over
`layers` blocks of their own experts and routing a pass (8: no layer finds another's experts in the
64 MB cache), and prints each arm's µs a layer, GB/s and output identity.

## 6. Estimate (a model, not a measurement)

Assumes a persistent launch streams its bytes at 560 GB/s plus 6 µs of ramp and drain, never slower
than today; mode 1 keeps the measured gap, mode 2 has one launch. Step times: production's
fixed-prompt cells on R0-I6G (13.8 / 21.7 / 27.7 ms at 1 / 4 / 8 users).

| | 1 user (D 25) | 4 users, D 65 | 4 users, D 45 | 8 users, D 101 | 8 users, D 80 |
|---|---|---|---|---|---|
| today, a layer | 86.5 µs | 170.0 | 170.0 | 286.0 | 286.0 |
| `1` | 77.9: -0.4 ms a step (-3 %) | 168.4: -0.1 (-0.4 %) | 123.2: -2.3 (-10 %) | 250.1: -1.7 (-6 %) | 202.6: -4.0 (-14 %) |
| `2` | 67.9: -0.9 ms (-6.5 %) | 158.4: -0.6 (-2.6 %) | 113.2: -2.7 (-13 %) | 239.9: -2.2 (-8 %) | 192.4: -4.5 (-16 %) |

The likely case is phase 0's D (section 1): **1 user `1` -0.4 ms a step, `2` -0.9; 4 users -0.1 /
-0.6; 8 users -1.7 / -2.2.** The gains are the empty workgroups gone, the down's items longer, two
passes in flight and, for `2`, the boundary. Where today's calls already stream near the ceiling (4
users at D 65) there is little to take. The low-D columns are the model's upper end. If the
persistent kernels stream no faster than today's (a limit this model does not see: DRAM locality of
many 4 KB tiles, instruction fetch of the larger kernels; LEARNINGS: a microbenchmark does not price
the engine's instruction fetch), `1` gains about nothing and `2` keeps the gap and a ramp, ~-0.3 ms
a step.

## 7. The window (`mainlobe/gpu-tests.sh moe2`)

Build first (capped builder): `mainlobe/build-image.sh -r mainlobe/moe2 -T moe2` and `-T moe2-build
--target build`.
1. **m2-selftest:** `--case moe_dec_up_w4nl64` must be all `ok` (104 persistent-pair and 104
   moe_dec_one output lines); a trap leaves a core in `~/moe2-cores`. Then `--perfmoe2` at M 1 4 8
   16 32, warm and `--cold 256`, rank 1, a workgroup (192/256/320) and column-tile (1/2/4) sweep,
   25 % pooled. No engine arm turns a form on unless the case passed.
2. **m2-ab:** production's flags, container (`mainlobe-r0i6g`) and switches as of 2026-10-25 22:11
   (the six of image hcnorm2's launch, `RADIANCE_HC_LATE_NORM=1` among them); arms MP MP1 MP2 MP2b
   MP1b MPb (optional P = production's image hcnorm2): T=0 texts sent alone must be IDENTICAL in
   every pair; fixed-prompt T=0 cells code/story 1/4/8u; `/stats` around each cell gives D for
   section 1 and 6 (`m2.routing.jsonl`).
3. **m2-tl:** RADIANCE_TIMELINE of MP, MP1, MP2 at 1, 4, 8 users with critpath.py (both ranks), and
   D for those runs.

Pass: identical T=0 texts; ms/step below MP at 1-8 users. If `--perfmoe2`'s sweep shows another
column-tile or grid rule faster, it is a constant in `mp_chunk` / `mp_resident`.

## 8. Risks

- Not run on a card. The emulator checks the arithmetic, the lists, the claims and the waits'
  logic with real concurrency, not the memory model: the release/acquire pairs (moe_dec's arrival,
  hc_read's one-launch wait) are reused as they are.
- The estimate hangs on D at the cells, which no timeline recorded, and on the 560 GB/s the new
  kernels are assumed to reach; `--perfmoe2` and m2-tl measure both.
- `hipFuncGetAttributes`' `numRegs` and `multiProcessorCount` (WGPs on RDNA) size the grid. A grid
  larger than the card holds only starts some static items late (no form waits on a workgroup that
  has not started); `--perfmoe2`'s sweep shows it.
- Host-tier misses still land wherever their expert falls in the list, one link round trip a pass
  (two passes now overlap); a pooled expert first would need the pool ranges from the core
  (MOEDEC.md §2's proposal).
- moe_dec_one needs an even expert count a layer (a table operand takes an equal share of the
  tables' weights); Flash-Next's layers hold 512, 510 or 508.

## 9. Round 2, after the moe2 window (`port/moe2`, 2026-10-26)

The window ran `1` and `2` on the card: `--case moe_dec_up_w4nl64` identical (104 + 104), T=0 texts
identical in every pair, `--perfmoe2` -2 to -7 %, but in the engine `1` +0.6 to +2.2 % and `2` -1.9 to
+0.5 % (fixed-prompt T=0 cells against MP). `mainlobe/moeblock.py` (new) measures what the block holds
the step for: router end to the end of its last expert launch, from the window's timelines (rank 0,
trunk passes):

| the routed blocks, ms a step | 1 user | 4 users | 8 users |
|---|---|---|---|
| MP (moe_dec) | 4.226 | 9.269 | 12.743 |
| MP1 (`1`) | 4.368 (+3.4 %) | 9.822 (+6.0 %) | 12.752 (0 %) |
| MP2 (`2`) | 4.147 (-1.9 %) | 9.347 (+0.8 %) | 12.294 (-3.5 %) |

### 9.1 The causes, corrected from the timelines and the code

- **The protected experts' GEMM is not starved, and it is on the same queue.** The timeline has one
  compute queue (36, lane 0; 30 the mover, 38 the expert prefetch). Layers with protected experts (9
  of 48 keep 2 in bf16, 2 keep 4) run five kernels between moe_dec_up and moe_dec_down: moe_gemm's
  block map and GEMM (gate_up), silu_mul, moe_gemm's block map and GEMM (down). The first block map
  reads nothing moe_dec_up writes, so the recorded pass leaves it unordered and the command
  processor dispatches it once moe_dec_up's workgroups are all dispatched: in moe_dec's long grid
  that is the up's tail (block map 18.8 µs from dispatch to end at 8 users), in the persistent grid
  of 288 that is the up's start, and the block map waits for a free slot until the grid drains (153
  µs). Its interval is dispatch to end, so "own time" reads 5x; critpath.py splits that interval
  with moe_dec_up's, so attribution moved ~0.8 ms a step from the experts to `moe_gemm` at 8 users.
  The GEMMs themselves did not slow (gate_up 1.1 µs when no row is routed to the experts, 22-26 µs
  when one is, in both arms), and the protected layers' up-end to down-start window is the same (8
  users 46.8 against 45.8 µs, 4 users 42.3 against 42.0, 1 user 31.4 against 32.1).
- **What that window is: the protected chain, serial in every form.** Each of the four kernels after
  the first block map carries the barrier bit (an op's second dispatch depends on its first, and each
  op reads the one before), and a barrier waits for everything ahead on the queue, moe_dec_up
  included. So the chain runs after the up and before the down, 27-35 µs a 510-expert layer and
  46-78 a 508-expert layer over a 512-expert layer's 4 µs: 0.34 / 0.45 / 0.47 ms a step at 1 / 4 / 8
  users, mostly launch gaps (five kernels, ~4 µs each), and at one user the experts get no row five
  times in six. Under `2` the chain runs ahead of the one launch, as long.
- **The plain layers' persistent kernels: the down regressed, from its chunk rule.** Per call (512-expert
  layers, rank 0): moe_dec_down 26.3 / 61.6 / 87.2 µs at 1 / 4 / 8 users, the persistent down 29.2 /
  69.8 / 90.5 (+11 / +13 / +4 %), a uniform shift (medians +2.3 / +8.6 / +4.2), not a tail of
  outliers. Up to 16 tokens a down item was four column tiles (33-50 KB): at the engine's 25-75
  distinct experts the list is 2-3 rounds of 288 workgroups, and its last partial round is a long item
  with most of the card idle; the window's `--perfmoe2` sweep had one tile best at 4 tokens (-0.3 %
  against +1.7 % at four) and one or two equal at 32. The persistent up is neutral (46.7 / 117.4 / 157.1
  against 46.6 / 114.0 / 158.3). `2`'s one launch is -2.8 / +0.7 / -4.1 % a plain layer.
- **Code size: possible, not shown.** The window's `--perfmoe2` ran each kernel back to back with a
  warm instruction cache; the engine runs nine other kernels between two moe_dec_up launches. The hot
  loops are small (moe_dec_up's K loop 271 instructions a wave a pass, 1,784 B; the persistent up's two
  passes 531 on the hot path, the loop with its tile epilogue 830 instructions, 5,284 B; moe_dec_down's
  375, 2,284 B; the persistent down's 419, 2,580 B), the kernels not (moe_dec_up 19,308 B, moe_dec_down
  14,208, persistent up 39,320, down 46,272, one 64,788, against what is likely a 32 KiB instruction
  cache a WGP as on RDNA3). The new `--perfmoe2 --cold-code` measures the cold fetch.

### 9.2 What to build, by expected engine gain

- **The protected experts in one launch, beside moe_dec_up** (`RADIANCE_MOE_PROT=1`, chosen). The
  chain is the largest cost the timelines show that no form touches, it is on the critical path at
  every user count, and taking it off needs nothing from the persistent kernels: production's pair
  keeps running. Expected -0.29 / -0.35 / -0.38 ms a step (-2.1 / -1.6 / -1.4 %; section 9.6).
- Folding the plain experts into the persistent work list (the first option) would also take the chain
  off, but only under `2`, and moe_dec_one cannot name them: the declaration divides a table op's
  weights equally among its table operands (core/build/rad_builder.cpp), and the protected tables hold
  2 or 4 against the quantised tables' 254-256. A launch of their own, ahead of the routed experts,
  reaches the same overlap through the recorded pass's unordered dispatch (Ctx::haz_mark).
- Capping the grid gains nothing: there is no starvation to undo (the chain waits on barriers, not on
  slots), and fewer workgroups only lower the persistent kernels' bytes in flight (the window's sweep:
  192-320 within 0.3 % of each other at 32 tokens, within 1.7 % at 4).
- Smaller code: not done. The hot loops already fit; the earlier attempt at sharing code (noinline
  items) cost 248 VGPRs and scratch. `--cold-code` says whether the window should ask again.
- The persistent forms where they win: `2` at 8 users (-3.5 % of the block). With the one-tile chunk
  rule below and `RADIANCE_MOE_PROT=1` ahead of it, `2` is the second arm (MQ2); a per-row choice can
  follow from its cells.

### 9.3 Implementation

- **`moe_prot_one` (libr4d/r4d_moe_persist.hip, row `moe_prot_one_bf16`).** One launch of 32
  workgroups (one a WGP; the experts are a few MB), a ticket-ordered list: every (16-row tile, half,
  64-column tile) of the [gate | up] product, then every (tile, 64-column tile) of the down. A tile's
  gate and up halves count on a pair counter; the second applies silu_mul to the pair's 16 x 64 and
  counts on the tile's readiness word, which the tile's down items wait for (mp_wait: relaxed poll,
  `s_sleep`, 2^24 bound, one acquire; only smaller tickets). bf16 K passes of 64 staged in LDS, three
  ahead in three register sets with every load unconditional (`s_wait_loadcnt` 14 / 13 / 12 / 11 / 10
  while staging a set's five loads, the other two sets in flight). Byte-identical: each output element
  is moe_gemm_bf16_kernel's (the same bf16 WMMA over the same fragments, one f32 accumulator over all
  of K in 16-deep steps from 0.0f, one bf16 rounding) and silu_mul's f32 expression over the stored
  gate and up; rows past the live count are zeroed as the GEMMs' block maps zero them. gfx1201: 148
  VGPRs, 13.5 KiB LDS, no scratch, no spills. Its counters are the instance's (init), zero at rest.
- **The block (arch/common/rad_block_moe_fp8.h, `RADIANCE_MOE_PROT`, rad_arch.h: moe_prot_mode).**
  With `RADIANCE_MOE_FUSED`, a block with protected experts also declares `moe_prot_one` over the three
  ops' weights (gate_up's table, then the down's) and geometry, and takes `b_pgu`, `pff.x` and `edn`
  out of the sharing pool (`rad_buf_concurrent`: the planner places transients by declared order,
  and the launch now runs beside the gate_up half, whose transients `edn` could otherwise share bytes
  with). A decode or verify pass the pair takes issues it ahead of moe_dec_up (or moe_dec_one) in
  place of the three; the recorded pass leaves moe_dec_up (or the persistent gate_up) unordered behind
  it, and orders the down behind both. Undeclared or refused: the three ops, a note once. qwen4exp
  reports `RADIANCE_MOE_PROT=1: n of the m of those with protected experts run them in one launch`.
- **The chunk rule.** A persistent down item is one 64-column tile up to 16 tokens (moe_dec_down's
  item), two above.
- **`r4d_selftest`.** `--case moe_prot_one_bf16`: moe_prot_one against moe_gemm_bf16, silu_mul_bf16 and
  moe_gemm_bf16 on a card (both ranks, M 1-32, two and four experts at the engine's routing, three grids,
  twice, every counter word back at zero). `--perfmoe2 ... --route engine` (MdBlock::route: an
  expert's popularity 2.5 N(0, 1) plus a user's four-row preference 1.5 N(0, 1), which gives ~25 / 70 /
  100 distinct experts at 4 / 16 / 32 tokens, the engine's, against ~38 / 124 / 207 uniform), `--prot
  N` (N protected experts a layer with bf16 planes: their three launches between the routed ones, or
  moe_prot_one beside the gate_up on a second stream forked before it and joined before the down, or
  ahead of moe_dec_one), `--cold-code` (a 96 KiB straight-line kernel on every WGP before each
  layer: hook `r4d_moe_code_flush`); each layer timed alone, every output checked against the first
  arm's.
- **`mainlobe/moeblock.py`**: the block's critical path by layer kind from a timeline, as above.

### 9.4 Tests (no GPU)

| Test | Result |
|---|---|
| `r4d_emu_protone` (new) | **PASS, 364 checks**: moe_prot_one against moe_gemm_bf16 (each of its three forms, which agree) + silu_mul + moe_gemm_bf16 down, byte for byte over every row, padding and guard: runs empty, one tile, two tiles, five experts, slots with no token, dropped slots, Flash-Next's shapes; at the rule's grid and 1 / 3 / 5 / 7 / 9 workgroups, 16 at once jittered; every counter back at zero; refusals. A case of two long gate_up items behind sixteen down items makes the down items wait (a zero poll bound traps there) |
| `r4d_emu_moedec` / `sweep` | PASS 1,501 / 2,691 under the one-tile chunk rule |
| `arch_test` | 155/155: `flashnext_moe_prot_one_runs_the_protected_experts_ahead_of_the_routed_launches` (new): the declaration over the three ops' weights and geometry, its buffers concurrent and disjoint from moe_dec_up's, a decode or verify pass issues it ahead of moe_dec_up (moe_dec_one under `2`) in place of the three, wide steps unchanged, fallbacks; every pass lints clean |
| gfx1201 | 97 of 97 existing libr4d code objects byte-identical to hcnorm2-build's; moe_prot_one 148 VGPRs, no scratch; `r4d_isa_spin_moe_prot` (new): 2 spin loops, clean |
| HIP tree | ops_doc (moe_prot_one documented), runtime_test, the r4d_isa and r4d_emu tests; `r4d_selftest` without a card 0 failures, 447 skipped |
| `gpu-tests.sh moe3`, dry | docker and curl stubbed: every phase's shell path, the gates (144; 104 / 104), the arms' switches, the summary, moeblock.py on a copied timeline |
| The image's test stage (capped builder, no load or tag) | at 086fe63 115 of 115 host suites |

### 9.5 The window (`mainlobe/gpu-tests.sh moe3`)

Images (capped builder): `mainlobe/build-image.sh -r mainlobe/moe2 -T moe3` and `-T moe3-build --target
build`. Production's flags, container and seven switches in every arm.
1. **m3-selftest:** `--case moe_prot_one_bf16` (144 identical down lines), then `--case moe_dec_up_w4nl64`
   (104 + 104), then `--perfmoe2` at M 4 16 32 with `--route engine --prot 2`, warm and `--cold-code`,
   and `--route engine --cold-code` without protected experts; rank 1 at 16, four protected experts at
   16, `--cold 256` at 4. No engine arm turns a form on unless both cases passed.
2. **m3-ab:** MP MQ MQ2 MQ2b MQb MPb (MQ = `RADIANCE_MOE_PROT=1`, MQ2 = + `RADIANCE_MOE_PERSIST=2`;
   optional MQ1 = + `RADIANCE_MOE_PERSIST=1`, P = production's image): T=0 texts alone IDENTICAL in every
   pair; fixed-prompt T=0 cells code/story 1/4/8u with `/stats` routing.
3. **m3-tl:** timelines of MP, MQ, MQ2 at 1, 4, 8 users with critpath.py and moeblock.py (both ranks).

Pass: identical texts; ms/step below MP. moeblock.py's protected layers (510, 508) should fall to about
a plain layer's block plus their experts' bytes.

### 9.6 Estimate (a model; the window decides)

Per protected layer today the chain holds the down back by the up-end to down-start window less a
plain layer's 4 µs. Beside the up, moe_prot_one costs a dispatch (~2 µs later start of the up) and its
experts' bytes inside the up (~4.9 MB an expert when routed, at ~550 GB/s: ~1 µs at 1 user where
they are rarely routed, ~6-9 µs at 4-8 users); if the experts take longer than the up (a routed
one at one user: ~40 µs under load against a 46 µs up), the down waits the difference.

| | 1 user | 4 users | 8 users |
|---|---|---|---|
| the chain today, a step (510 + 508 layers) | 0.34 ms | 0.45 | 0.47 |
| MQ (`RADIANCE_MOE_PROT=1`) | -0.29 ms (-2.1 %) | -0.35 (-1.6 %) | -0.38 (-1.4 %) |
| MQ2 (+ `2`) | ~-0.3 (-2.2 %) | ~-0.2 to -0.3 (-1 to -1.4 %) | ~-0.6 (-2.2 %) |

MQ2: the chain as one launch ahead of moe_dec_one (serial, ~20-25 µs saved a 510 layer) plus `2`'s
measured plain-layer effect (-2.3 / +1.2 / -9.9 µs a layer) and whatever the one-tile rule takes off its
down half at 1-4 users.

### 9.7 Risks

- moe_prot_one runs beside moe_dec_up only if the recorded pass leaves the up unordered; the hazard
  check is by address at record time, so it is safe either way, but if anything orders the two (an
  aliasing the planner was not told about, a table refresh) the gain falls to the separate launch's
  (~0.2 ms). m3-tl's moeblock.py shows which.
- Its 32 workgroups take slots from the up while they run; at one user a routed expert's items are
  long (40 passes of 8 KB weights), which the three-ahead pipeline and `--perfmoe2 --prot 2` price.
- The emulator checks the arithmetic, list, claims and waits with real concurrency, not the memory
  model (the release/acquire pairs are moe_dec's and hc_read's).
- `2`'s one launch keeps the risks of section 8; the one-tile chunk rule is chosen from the sweep and
  the engine's per-call data, not from an engine A/B.
