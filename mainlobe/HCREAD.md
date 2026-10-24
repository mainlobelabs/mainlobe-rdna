# hc_read in one launch (MAINLOBE, branch `mainlobe/hcread`)

`hc_read`, the gated residual's read, is 14-16 % of a Qwen3.8-Flash-Next decode step (Phase 0,
`--profile-ops`): about 106 reads a step, each latency-bound on a small shape. This change issues a
decode or verify read as one kernel instead of two or four. The output is byte-identical, and it's
off by default.

**Switch:** `RADIANCE_TUNE=hc_read:launch=1`. It's a tunable axis of the `hc_read_e4m3` kernel row,
default 0, which keeps the split launches.
- The second axis `upw` (`1`, `2` or `4`; `0` means 4) sets the per-row form's up-product
  workgroup width, for example `RADIANCE_TUNE=hc_read:launch=1,upw=1`.
- Every value gives the same bytes, so `rad-tune` may also pick it from measurements.

## 1. Where `hc_read` sits in the decode graph

A decode step at U users with 3 drafts is a verify step of T = 4U rows, then three MTP passes
(`arch/qwen4exp_fp8/qwen4exp_fp8.cpp` `step_serial`, `arch/common/rad_block_mtp_hc.h` `step`).

| Reads a step | Connection | Rows | Runs right before | Runs right after | Writes |
|---|---|---|---|---|---|
| 48 | `blk.l.attn_hc` (`hc_mix`) | T | l = 0: `hc_enter`, rope table. l = 1: the PLE layer, which adds into h. Otherwise layer l-1's MoE write, `ar_gather_hc_write` (gather + TP2 all-reduce + h += inj·y) | 36 GDN layers: `in_proj` int8 GEMM over x's codes. 12 QSA layers: the indexer, then q/k/v projections | x bf16 [T, 2560], inj bf16 [T, 4], int8 codes [T, 2560] + f32 scales [T, 20] |
| 48 | `blk.l.ffn_hc` | T | the mixer's write `ar_hc_write` (all-reduce of the out projection + write; `ar_gemm_hc_write` under `--fused-hc-ar`) | MoE: router, shared expert (int8 codes), routed experts (rotated codes) | x, inj, int8 codes, rotated E4M3 codes [T, 2560] + scales |
| 1 | `output_hc` (final mixer) | T | layer 47's MoE write | `gather_rows`, `logits_gemm` | x only (no gains, no codes) |
| 3 | `mtp.attn_hc` | 4U in the history pass, U in rounds 2 and 3 | `mtp_enter` | the head's QSA + attention | x, inj, int8 codes |
| 3 | `mtp.ffn_hc` | U | the head's attention write, the round-1 row select and copy | the head's MoE | x, inj, int8 + rotated codes |
| 3 | `mtp.output_hc` | U | the head's MoE write, the carry | the 2-bit draft head | x only |

Every read has the same inputs: h, the wide stream, [T, 4 × 2560] bf16 (20 KiB a row), and the
connection's weights.

| Weight | Format | Bytes |
|---|---|---|
| `hc_norm` | f32 [10240] | 40 KiB |
| `mix_down` | E4M3 [320, 10240], an f32 scale per 128 | 3.38 MB |
| `mix_up` | E4M3 [10240, 320], 4 f32 scales a row | 3.44 MB |
| `inject_w` | bf16 [4, 10240] | 80 KiB |
| **Total a read** | | **6.94 MB**: 736 MB a step, a 1.17 ms floor at 629 GB/s cold |

The read: N = grouped_rmsnorm(h); d = silu(W_down N / 4) [320]; x = mean_c(sigmoid(W_up d)[c] · N[c]);
inj = 2 · sigmoid(W_inj N / 4).

Today's kernels (`libr4d/r4d_hc_bf16.hip`):
- **T ≤ 7:** two dependent launches.
  - `hc_read_a_kernel<true>`: norm, down product, gains. 81 workgroups at 1 row, 84 at 4.
  - `hc_up_mix_kernel`: up product, mix, codes. 160 workgroups.
- **8 ≤ T ≤ 64:** four dependent launches.
  - `hc_norm_scale` (4T workgroups)
  - `hc_down_tiled` (138 workgroups, split-K 23)
  - `hc_down_reduce` (41 at T = 32)
  - `hc_up_mix_tiled` (160)

At 1 user that's 106 reads at 4 or 1 rows, all split in two. At 8 users it's 106 reads at 32 or 8
rows, all split in four.

Phase 0 profile (rank 0; times are inflated by the event pairs):

| Users | Trunk | MTP |
|---|---|---|
| 1 | 36.4 µs a read | 32-40 µs |
| 8 | 46.8 µs a read | `attn_hc` 58.5, `output_hc` 49.7, `mtp.ffn_hc` 181.6 µs (unexplained; see §6) |

## 2. Design

Batching per layer isn't possible: every read depends on the write before it (read → block →
write → read). Folding into the next projection's prologue isn't either: every output channel of x
needs all 320 of d, so each GEMM workgroup would recompute the whole up product (3.4 MB).

vLLM #60657 cut a five-launch chain to two (combine + norm + down, then up + mix). Radiance already
has that two-kernel form at T ≤ 7. Its combine (the residual write) is fused into the TP all-reduce
instead (`ar_hc_write`, `ar_gather_hc_write`). That PR's persistent single-kernel variant was faster
(78.4 vs 76.6 tok/s), but it was dropped because it needs every block co-resident, which nothing
guarantees.

**This change is that single kernel, without the co-residency requirement:**
- Each workgroup draws a ticket (an atomic) when it starts and takes the role the ticket names:
  - **Per-row form (T ≤ 7):** A is `hc_read_a_kernel`'s body. B is `hc_up_mix_kernel`'s body,
    `upw` 64-row passes a workgroup (default 4: 40 workgroups at n 2560).
  - **Tiled form (8-64 rows):** S is the norm scales, one workgroup a row. D is
    `hc_down_tiled`'s body. R is `hc_down_reduce`'s body. U is `hc_up_mix_tiled`'s body.
- A role's first thread spins until every workgroup of the role before it has counted itself done.
  The order is S → D → R → U, and A → B.
- **Why it can't deadlock:** a workgroup waits only on roles with smaller tickets. Those workgroups
  are already running, and they wait only on smaller tickets still. So no grid barrier and no
  cooperative launch are needed, and residency doesn't matter for correctness. This is
  rocPRIM's ordered-block-id argument.
- A wait polls with a relaxed device-scope load and acquires once when its count is there. A wait
  that hasn't finished after 2^24 polls (at least 2.5 s) traps. Nothing should ever reach it. Until
  2026-10-25 every poll was an acquire load plus a clock read against a 2 s deadline, and that
  trapped on the card at 8 rows (§8).
- **What the one launch buys:**
  - It removes the dependent launches: 1 a read per-row, 3 a read tiled.
  - B and U workgroups issue their whole `mix_up` slice into registers before they wait (B:
    `upw` × 5 × 16 B a thread; U: 5 k steps × 2 vectors). D workgroups load their first 4 of 7
    `mix_down` k steps before waiting for S. So weight streaming overlaps the latency-bound norm
    and down product instead of starting after a launch boundary.
  - At 1 and 4 rows, A and the 40 four-pass B workgroups total 121-124. That's within the 128 the
    kernel's 166 VGPRs and 28 KiB of LDS allow resident (4 a WGP × 32 WGPs), so all of `mix_up`
    is in flight while A runs.
- **Counters:**
  - Each stream has one block, allocated and zeroed once, as `hc_mix_ctr`'s is (with #158's sync).
  - The last workgroup of the last role zeroes the header (ticket, done counts, finish count).
  - The finishers' arrival slots reset themselves.
  - Reads on one stream never overlap: each one reads the h that the write before it produced.

**Exactness: byte-identical**, not merely within a tolerance.
- Every role runs its kernel's arithmetic over the same elements in the same order:
  - the per-thread strides, `wave_sum`, the WMMA chains, and the split and its reduce order;
  - the bf16 narrowing points, and the 128-channel scale groups and their amax.
- Only where a load is issued, and which workgroup runs a piece, differ. The order is kept even
  where the structure changed:
  - S sums a row's four streams together, but each stream in `hc_norm_scale`'s own order.
  - B's four passes are four of `hc_up_mix_kernel`'s workgroups' work, run in sequence.
- No KL gate is needed.

**The default path's machine code is unchanged.**
- All 97 existing device functions in the unit are instruction-identical to `mainlobe/livekv`'s
  (gfx1201, VOPD off, per-function assembly compared), and their resources are identical.
- Role A uses its own copies of `hc8_dot_down` and `wave_dot_lds`. A second caller of kernel A's
  instantiations changed how LLVM inlined them into kernel A: an equivalent address split
  (+12/-12 instead of +8/-8). The copies remove that difference.
- The other edits to the unit are preprocessor-only in a build:
  - `R4D_DYN_LDS` for the four `extern __shared__` declarations (identical expansion);
  - `R4D_EMU_WAVE_SYNC`, empty in a build, which lets the emulator run the staged dots, whose lanes
    read each other's LDS slots relying on wave lockstep.

## 3. Estimate: what a step saves

Launch floor: 2.14 µs a dependent launch (`docs/KERNELS.md`); the engine pays it between dependent
dispatches. The bytes don't change; they overlap instead.

| | 1 user (T = 4) | 8 users (T = 32) |
|---|---|---|
| Reads a step | 106 (98 at 4 rows, 8 at 1 row: per-row form) | 106 (98 at 32 rows, 8 at 8 rows: tiled) |
| Launches removed a read | 1 → **2.14 µs** | 3 → **6.42 µs** |
| Launch floor a step | **0.23 ms** | **0.68 ms** |
| Weight overlap a read | B's `mix_up` (3.44 MB, ≥ 5.5 µs of streaming at 629 GB/s) moves under A. A's own `mix_down` stream (3.38 MB in A's ~15 µs) leaves room, but both share DRAM: **3-5.5 µs** | D's first 4 of 7 k steps under S; U's slices for the U workgroups resident early: **1-3 µs** |
| Estimate a step | **0.55-0.81 ms** | **0.79-1.0 ms** |
| Share of the step (Phase 0 step times) | 3.4-5.5 % of 14.7-16.2 ms | 2.6-3.3 % of ~30 ms |

hc_read itself drops by roughly a quarter to a third: about 3.3 → 2.6 ms a step at 1 user. Tokens
a step are unchanged, because the output is byte-identical, so tok/s should rise by the same
percentage.

Costs not in the estimate:
- the ticket atomic at each workgroup's start (one L2 round trip, on A's and S's critical path);
- 40 B workgroups polling one counter;
- the tiled kernel's 111-133 VGPRs: 12 waves a SIMD at 32-row tiles against `hc_down_tiled`'s 16;
- if fewer than about 124 slots are free (work on the second lane), the four-pass B workgroups
  that start late run four times a thin workgroup's work. That's what `upw=1` (160 thin workgroups,
  as the split form) is for.

## 4. Files

| File | Change |
|---|---|
| `libr4d/r4d_hc_bf16.hip` | The one-launch section ("hc_read in one launch"):<br>• roles A, B, S, D, R, U, the two kernels (6 + 4 instantiations) and the counters;<br>• the launcher's dispatch on the `launch` tunable (anything it doesn't take runs the split launches);<br>• `R4D_DYN_LDS`, `R4D_EMU_WAVE_SYNC` |
| `libr4d/r4d_rows.cpp` | The `launch` and `upw` axes on `hc_read_e4m3`, and a `tune_valid` that skips `upw` without `launch` 1 |
| `libr4d/r4d_selftest.cpp` | `hc_read_one`, under `--case hc_read_e4m3`: the one launch against the split launches on a card, at 1, 2, 3, 4, 5, 7, 8, 12, 16, 24, 32, 36, 48 and 64 rows, every `upw`, three repeats, all three connection kinds.<br>`--perfhc1 M [iters]`: µs a read, split against one launch, over 24 connections' weights back to back |
| `tests/r4d_emu/test_hcread.cpp` (new) | The emulator test (§5) |
| `tests/CMakeLists.txt` | The unit and the test in the emulator lists |
| `tests/r4d_emu/emu/{emu.cpp, hip/hip_runtime.h}` | Shims:<br>• `v_cvt_pk_f32_fp8`;<br>• `__frsqrt_rn`;<br>• `multiProcessorCount`;<br>• `emu_wave_sync` / `R4D_EMU_WAVE_SYNC`;<br>• the four-wide types at 4-byte alignment (a 136-byte LDS tile pitch is only 8-byte aligned, which the card serves and an aligned x86 move faults on) |
| `mainlobe/gpu-tests.sh` | `hc-selftest`, `hc-ab`, `hc-profile`, `hcread` |

## 5. Tests (no GPU used)

| Test | Result |
|---|---|
| `r4d_emu_hcread` (new): the unit's source in the SIMT emulator, launch 1 against launch 0 on random inputs. Inputs:<br>• n 2560/1024/512, hc 4 and 2, lowrank 320;<br>• 1-7 rows (per-row; every `upw`) and 8-64 rows (both tiles);<br>• gains on/off, int8/E4M3/no codes, rotated twin on/off, pitched h and x, scratch sized for the step or a 64- or 4096-row band;<br>• three declined reads (lowrank 256, hc 3, 65 rows) | **PASS, 62 cases**:<br>• every output byte identical (x, inj, q, qs, rq, rqs, including pitch padding);<br>• each served case ran as one grid of `hc_one_*` and each declined one as the split launches;<br>• the split launches agree with an f64 host model (x relative L2 ≈ 1.6e-3);<br>• codes non-zero |
| All 16 emulator tests (`attn` … `argemm`, `hcread`) with the changed shims | PASS. 15 ran in the ROCm image. `kda` needs libref, so it ran on the host against the host build's libref.so ("4 of 4 within bounds") |
| gfx1201 compile, `r4d_hc_bf16.hip` (ROCm 10.1 clang, `-O3 -ffp-contract=off`, VOPD off) | Clean. 97/97 existing functions instruction-identical, with identical resources. New kernels: no scratch, no spills.<br>• `hc_one_row_kernel`: 166 VGPRs, 9 waves/SIMD (as kernel A), LDS 5.4-8.5 KiB + 20 KiB dynamic.<br>• `hc_one_tile_kernel<32>`: 111 VGPRs, 12 waves, 13 KiB.<br>• `hc_one_tile_kernel<64>`: 133 VGPRs, 10 waves, 17.3 KiB |
| `r4d_selftest.cpp` with HIP (`-DRAD_HAVE_HIP`) | Compiles (one existing warning, line 21408) |
| `r4d_rows.cpp` (g++ 15) | Compiles |
| Host build (gcc 15, HIP off) + `ctest -LE 'gpu\|oot\|slow'` | Same as the base. Failures are environmental: `images_test` and `videos_test` (no ffmpeg), `ops_doc` (mawk). `trigger_test` failed once under -j8 on a CPU-time ratio and passed alone |

## 6. What the GPU window must measure (`mainlobe/gpu-tests.sh hcread`)

First build `radiance-mainlobe:hc` and `radiance-mainlobe:hc-build`:
`mainlobe/build-image.sh -r mainlobe/hcread -T hc` and `... -T hc-build --target build`.

1. **`hc-selftest`, about 20 min:**
   - `r4d_selftest --case hc_read_e4m3`: every `hc_read_one` case must be `ok`, meaning
     byte-identical on gfx1201 with real concurrency, the real memory model and repeats on one
     stream. This is the first gate.
   - `--perfhc1 M` at M 1, 4, 8, 32, warm and `--cold 256`: µs a read, split against one launch at
     `upw` 1/2/4. Expect -4 to -8 µs at 4 rows and -7 to -10 at 32.
   - Then the full selftest and `ctest -L gpu`, for regressions.
2. **`hc-ab`:** arms `prod` (sd4), `hcoff` (this image, default) and `hcon` (`launch=1`), with
   production's sampled drafts and the history mask.
   - T=0 text must be IDENTICAL for prod vs hcoff and for hcoff vs hcon.
   - ms/step should fall by about 0.5-0.8 ms at 1 user and 0.8-1.0 ms at 8.
   - tok/s should rise by the same share, with acceptance unchanged.
   - Optional arms `hcon1` and `hcon2` (`upw` 1 and 2) if `hcon` disappoints at 1 user.
3. **`hc-profile`:** `--profile-ops` at 1 and 8 users, hcoff vs hcon.
   - `hc_read` µs a call should fall from about 36 to 29-31 at 1 user and from about 47 to 38-40
     at 8; its share of the step falls.
   - Also check whether `mtp.ffn_hc`'s 182 µs a call at 8 users (Phase 0) is still there. It's
     3-4× the other MTP reads at the same rows and is unexplained.
4. **Watch for:**
   - any GPU trap or a hang ("no queue has advanced"), which would mean a role waited on something
     that never came (kern1's window trapped at 8 rows; §8 has the cause and the fix);
   - the first request after start (the counter block's first use).

## 7. Next, if the window confirms

- **The norm in the producing write** (RefEngine's `OUT_HC`; vLLM's combine + norm). The all-reduce
  writes could emit each row's sums of squares, so kernel A's latency-bound norm prologue (about
  6.7 of its 18.7 µs) goes away: about 0.7 ms a step at 1 user.
  - It's not byte-identical: the write kernels' block layout can't reproduce hc_read's per-thread
    sum order, so the scale can differ in the last bit. It needs the KL gate.
  - It touches the all-reduce family: exact/wht6, 2/4-rank, host twins, `ar_gemm_hc_write`.
- **Prefetch the next connection's 6.9 MB into the 64 MB MALL** on the prefetch stream during the
  block (RefEngine's `PF_MALL`; upstream's `prefetch_beside`). Warm reads run at 1.4-1.8 TB/s against
  0.5-0.6 cold, which attacks the 1.17 ms of streaming itself. It needs the core runtime port.
- **Chained launches** (upstream ab2b3be), for the other ~1,000 dependent pairs a step.

## 8. 2026-10-25 GPU fault and fix

Branch `mainlobe/hcfix`, on `mainlobe/kern1` (5eef13f).

**Fault.** In kern1's window (`radiance-mainlobe:kern1-build`, 34fe975),
`r4d_selftest --case hc_read_e4m3` passed every per-row case (1-7 rows). Then the first tiled case
stopped with `HSA_STATUS_ERROR_EXCEPTION` (0x1016) in `hc_one_tile_kernel<32, true>`: 8 rows, int8
codes, the attention-side read. The context was poisoned for the rest of the run. ROCr returns 0x1016
for a wave trap (a memory violation has its own status, and the kernel log showed no VM fault). The
kernel's only `s_trap`s are `one_wait`'s deadline (kern1 `r4d_hc_bf16.hip:3301`), so a wait ran
past 2 s of wall clock.

**Cause (most probable; the card's side can't be observed off it): the poll.** Every iteration of
kern1's `one_wait` (`:3296-3306`) did three things:
- an acquire load: `global_load scope:SCOPE_DEV`, then `s_wait_loadcnt 0`, then `global_inv
  scope:SCOPE_DEV`, which invalidates the CU's L0 in order with the CU's memory stream;
- `s_sleep 1`;
- a clock message, `s_sendmsg_rtn_b64 MSG_RTN_GET_REALTIME`.

At 8 rows the grid is 317 workgroups (8 S, 138 D, 11 R, 160 U). 192 of them are resident, and 184 of
those wait: 138 D on the 8 S, 11 R and 35 U. The S workgroups that every wait depends on share their
WGPs with that traffic. The per-row form, which passed, has at most 47 waiters among its 128
resident.

The deadline had a second flaw: it counted time a wave spent off the card, and after the sleep it
tested the clock without polling again.

The ticket protocol itself checks out (below).

**Why no test caught it.** The emulator ran blocks one after another, so every wait found its count
already there. `wall_clock64()` was 0, `s_sleep` did nothing, and there are no caches, memory
pipeline or message path. `r4d_emu_hcread` now adds:
- guard pages after, then before, every buffer, including the unit's own counter blocks;
- a pass with 16 blocks at once on threads, with jittered starts, so roles really wait through real
  atomics;
- the 8-row attention case.

These cover bounds and the protocol, but kern1's kernel passes them too (108 of 108). The guard is
therefore static: `libr4d/isa/spin.sh`, run as ctest `r4d_isa_spin` in the image's host test stage.
It fails a spin loop in the gfx1201 code that repeats a cache invalidate or a clock read. All 22 of
kern1's poll loops fail it, and all 44 of the fix's pass.

**Fix, in `one_wait` only (`r4d_hc_bf16.hip:3305-3316`).**
- Poll with a relaxed device-scope load: still `global_load scope:SCOPE_DEV`, served by L2.
- `s_sleep 2` between polls.
- After the count is seen, one acquire fence, so the `global_inv` leaves the loop. The all-reduce
  handshakes poll this way (`r4d_ar_wide.h`).
- Trap after `R4D_ONE_SPIN_MAX` = 2^24 polls (at least 2.5 s), not after a clock deadline.

gfx1201 with VOPD off, against kern1: 97 of the unit's 107 functions are instruction-identical,
every split-launch kernel among them. The 10 that differ are the `hc_one_` kernels. Their resources
are unchanged:

| Kernel | VGPRs | SGPRs | Waves a SIMD | LDS (bytes) |
|---|---|---|---|---|
| row | 166 | 92-94 | 9 | 5424-8496 |
| tile<32> | 111 | 103 | 12 | 13320 |
| tile<64> | 133 | 104 | 10 | 17672 |

No scratch, no spills.

**GPU check, next window.** First build the image with
`mainlobe/build-image.sh -r mainlobe/hcfix -T hcfix-build --target build`. Then, with production
stopped, run the following. A trap leaves a GPU core in `~/hcfix-cores`.

    DEV=(--device /dev/kfd); for bus in 0000:4b:00.0 0000:4e:00.0; do
      DEV+=(--device "$(readlink -f /dev/dri/by-path/pci-$bus-render)" --device "$(readlink -f /dev/dri/by-path/pci-$bus-card)"); done
    GRP=(--group-add "$(getent group render | cut -d: -f3)" --group-add "$(getent group video | cut -d: -f3)")
    mkdir -p "$HOME/hcfix-cores"
    RUN=(docker run --rm "${DEV[@]}" "${GRP[@]}" --security-opt seccomp=unconfined --ulimit core=-1
         -v "$HOME/hcfix-cores:/cores" -e HSA_COREDUMP_PATTERN=/cores/gpucore.%p radiance-mainlobe:hcfix-build)
    ST='RADIANCE_HOME=/build/radiance_home /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so'
    "${RUN[@]}" sh -c "$ST --case hc_read_e4m3"
    "${RUN[@]}" sh -c "$ST --perfhc1 8 30"
    "${RUN[@]}" sh -c "$ST --perfhc1 32 30"

**Pass:**
- `--case hc_read_e4m3` exits 0 and every one-launch case is `ok`, at 8-64 rows as at 1-7. No
  `FAIL`, no `HW Exception`.
- Both `--perfhc1` runs complete, showing µs a read, split against one launch.

Only after a pass do `mainlobe/gpu-tests.sh hc-ab` and then `hc-profile` follow. Build their `hc` and
`hc-build` tags from this branch first.

A second trap would mean a wait went 2^24 polls without its count, which rules out the poll. In that
case run `rocgdb /build/bin/r4d_selftest -core /cores/gpucore.<pid>` in the same image, with the same
mount: the wave's PC names the wait, and the counter block holds the counts.
