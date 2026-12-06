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

**Fault.** In kern1's window (`radiance-mainlobe:kern1-build`, c265535),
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

## 9. hcfast: the fast per-row form (branch `mainlobe/hcfast`)

Branch `mainlobe/hcfast` on `mainlobe/kern4` (2304288). A decode or verify read of **1-7 rows** as
one kernel built around the weight stream, byte-identical to the split launches. Opt-in:
- **`RADIANCE_HC_AUTO=1`** (the window's switch): 1-7 rows the fast form, 8-64 the one launch's tiles
  (§2), wider reads unchanged. `RADIANCE_HC_AUTO=SPEC` sets another rule, `ROWS:FORM[/UPW],...` with
  FORM 0 split, 1 one launch, 2 fast (e.g. `1:1/2,2-7:2,8-64:1`). Read once a process; it logs
  `[r4d] RADIANCE_HC_AUTO=...` at the first read. Since `mainlobe/hcnorm` the built-in rule is the
  table the window measured (§9.7); the fast form is reached only through a SPEC or `launch` 2.
- The tunable `launch` 2 (`RADIANCE_TUNE=hc_read:launch=2`), `upw` 2 (default) or 4, `ugate` 1 to
  turn the weight gate off.
- Unset, nothing changes: the launcher reads the same tunables, the default path's 108 device
  functions are instruction-identical, arch_test's hashes hold.

### 9.1 Where the time goes today (split launches; timeline K-u1, perfhc1 window A)

At 1 user a step has ~97 reads at 4 rows (the verify) and ~6 at 1 row (MTP rounds). In the engine
a 4-row read is **kernel A 12.5 µs + kernel B 13.0 µs** of kernel time (timeline, rank 0), plus a
dependent launch between them; `--perfhc1` gives 33 µs a read back to back. Both kernels move their
3.4 MB at ~270 GB/s, well under the 629 GB/s the part streams cold:

| | Kernel A (norm, down, gains): 84 WGs at 4 rows | Kernel B (up, mix, codes): 160 WGs |
|---|---|---|
| Phases | 4 streams x 2 batches of `h` for the sums of squares, barrier, the scales, 4 x 2 batches of `h` and the norm weight for N, barrier, then the dot | `d` (4 x 320 bf16) from L2 into LDS, barrier, then mix_up (5 x 16 B a thread), the products, barrier, the mix (h, scale, w a stream), the group finisher (fence, atomic, the last of 8 workgroups re-reads x, codes, rotated codes) |
| Load depth | `kDotU` 4: a wave keeps 2 KB of its column in flight, so 2 columns x 5 batches = 10 dependent round trips a wave. The 4 rows' workgroups read the same columns: of the 1.4 MB in flight only ~1/4 is unique DRAM traffic | everything is requested at once, but only after the launch, `d` and a barrier |
| Latency chain | ~16 dependent L2 round trips of norm prologue (6.7 of 18.7 µs, see kernel A's note) before the first weight byte is asked for | ~6 dependent round trips (d, weights, mix inputs, fence, atomic, x re-read) around a 5.5 µs stream |
| Other | the gains block (4 waves, 10 batches of injw) is the slowest block at 1 row (14.0 µs vs 11.8 without gains) | 1.5 µs of VALU at 4 rows (80 FMAs x 4 rows a thread) |

The down → up dependency is real (every u needs all 320 of d), but nothing forces the up product's
3.4 MB to wait for it, and nothing forces mix_down to be read 4 times at 4 rows. The one-launch
per-row form (§2) overlaps them but keeps kernel A's 4-deep loads and asks for all of mix_up first,
so A's columns queue behind it: +2.6 to +6.5 µs at 4 rows. The floor: 6.94 MB at 629 GB/s is
11.0 µs; with one dependent launch ~13 µs a read; 450 GB/s is 15.4 µs.

### 9.2 Design (`r4d_hc_bf16.hip`, "hc_read, the fast per-row form")

One kernel, `hc_one_fast_kernel<rows>`, roles by ticket as the one launch's (a role waits only on
smaller tickets, so residency affects speed only; the same counter block and header reset):

| Role | Workgroups at n 2560, hc 4, lowrank 320 | Work |
|---|---|---|
| SG | one a row (smallest tickets) | kernel A's norm with all 40 `h` and 40 norm-weight loads a thread issued at once; publishes the scales and N (`[rows, 10240]` bf16 in the scratch's `u` room), counts `kOneDone0`, then the 4 gains from N in LDS (`kFastGainU` 10 loads deep) |
| D | 40: a wave owns one column of mix_down for **all rows** | loads its whole column at once (20 x 16 codes + 20 scales a lane, 100 VGPRs) before any wait, so all 3.38 MB of mix_down is in flight from the start and read once. After SG: N in 1024-element chunks per row, widened to f32 once a workgroup and lane-transposed in LDS (conflict-free 512-byte reads), prefetched up to 10 chunks ahead at 1 row; kernel A's chain per row (decode a step once, 16 fmaf per row, fmaf by the group scale), `wave_sum`, silu. Counts `kOneDone1` |
| U | 80 (`upw` 2; 40 at `upw` 4) | `hc_up_mix_kernel`'s body over 2 passes of 64 rows for all rows; its mix inputs (h, norm weight) loaded at the start, mix_up behind the **weight gate**, then waits for D; d 8 bf16 a load, the mix scales right after the wait; the group finisher as role B's |

- **Weight gate** (`ugate`, on by default): each D wave counts itself on `kOneDone2` once its
  whole column has landed; U requests mix_up only after all of them. A D wave's products can only
  start when its column is in (N's loads come after the weights, and loads land in order), so
  they are ~2.8 µs of VALU at 4 rows on the busiest WGP (2,061 VALU instructions a wave). Behind
  the gate mix_down streams alone (~5.5 µs) and D's products run under mix_up's stream; without
  it, if the two interleave, D's column lands with mix_up (~11 µs) and its products, then U's,
  follow on the critical path. The gate costs a ~0.8 µs DRAM bubble (U's poll, then its first
  bytes' latency). "Landed" is a wait for the last step's scale; the count's value depends on that
  scale (a NaN scale, which no stored row holds, counts 2 and only opens the gate early), so the
  compiler must wait for it.

  | Model at 4 rows (kernel time) | gate | no gate |
  |---|---|---|
  | mix_up and mix_down interleave in DRAM | ~13.4 µs: D lands 5.5, products to 8.3 under U's 6.3-11.8 µs stream, U's products as its bytes land, finisher | ~17.8 µs: D lands ~11, products to ~13.8, U's to ~16.6, finisher |
  | mix_down served first anyway | ~13.4 µs | ~12.6 µs (no bubble) |
- **Residency:** 176-182 VGPRs (8 waves a SIMD, 4 workgroups a WGP), LDS 24.9 KB (28.9 KB at 7
  rows), so SG + D + U = rows + 120 <= 127 workgroups are resident together on the 32 WGPs. Nothing
  else runs beside hc_read in the engine (no other kernel or copy overlaps it in K-u1/K-u8).
- **Every prefetch load is unconditional** (a clamped index past a narrower shape): a guarded load
  sits in a block of its own, and the compiler waited on each (SG's 40 `h` loads were 40 dependent
  round trips before this). U is templated on its pass and row counts for the same reason, with one
  schedule barrier a row in D's and U's products (one row's operands read while the row before
  multiplies) to keep registers at 176.

Exactness (no tolerance anywhere): the scales are kernel A's sums (a thread's elements `t + 256 j`
ascending, `wave_sum`, the waves in order, `__frsqrt_rn`); N is `f2bf(h * scale * (w + wadd))`;
d is kernel A's lane chain (each 512-code step's 16 `fmaf` from zero, then `fmaf(p, scale, acc)`, in
step order) with N staged as the f32 values kernel A widens it to; the gains are `one_dot_lds`'s
lane chains (load depth only moves when a load issues); u, x and the codes are role B's (sixteen
`fmaf` a quarter in order, the scale, two `__shfl_xor` adds, sigmoid; the mix over streams in
order; the group's amax and codes from the bf16 x). Every helper with a loop is the form's own copy.

Files:

| File | Change |
|---|---|
| `libr4d/r4d_hc_bf16.hip` | "hc_read, the fast per-row form": `HcFastArgs`, roles SG/D/U, `hc_one_fast_kernel<1..7>`, its own copies of the ticket/wait/done/finish helpers and of the dots; the launcher's `launch` 2 branch; RADIANCE_HC_AUTO (`hc_auto_rule`, `r4d_hc_read_pin_auto`) |
| `libr4d/r4d.h` | `r4d_hc_read_pin_auto`, a test hook |
| `libr4d/r4d_rows.cpp` | `launch` offers 2; axis `ugate` (0 the rule, 1 none, 2 the gate); `tune_valid` skips `upw` and `ugate` where they mean nothing |
| `libr4d/r4d_selftest.cpp` | `hc_read_one`: the fast form and RADIANCE_HC_AUTO=1 (row 6 added); `--perfhc1`: the fast form's rows and the fastest form |
| `tests/r4d_emu/test_hcread.cpp` | the fast form, the gate, the AUTO rule (`check_fast`, `check_auto`) |
| `mainlobe/gpu-tests.sh` | `hf-selftest`, `hf-ab`, `hf-tl`, `hcfast`, `hf-summary` |

### 9.3 Expected (not measured: no GPU was used)

| | split today | fast form (estimate) |
|---|---|---|
| A 4-row read, kernel time | 25.5 µs (engine) | ~13.4 µs: ~11 µs of mixing-weight stream + a ~0.8 µs gate bubble + ~1.6 µs tail (the last U wave's products, the mix, the group finisher) |
| `--perfhc1` at 4 rows | 33.0 µs | ~15 µs (~460 GB/s) |
| `--perfhc1` at 1 row | 29.6 µs (27.6 one launch, upw 2) | ~14 µs |
| 1 user, ms a step | 15.1 (hc_read 2.48 on the critical path) | **-1.0 to -1.5 ms (-7 to -10 %)**: -10 to -13 µs of kernel time on ~97 four-row reads, ~-9 µs on ~6 one-row reads, one dependent launch fewer a read (~0.7 µs in the engine, where the step's ~1,190 kernels leave ~0.8 ms of gaps) |
| 8 users | 30.7 (hc_read ~3.6) | no read below 8 rows (verify 32, MTP passes 8); AUTO's tiles there gave -0.5 % in window A: **~-0.15 ms** |
| 4 users | 23.6 | the MTP rounds' 4-row reads take the fast form, the verify (16 rows) the tiles: small |

The gain is kernel time, which should carry into the engine: window A's one-launch tiles saved 5-6 µs a
read in `--perfhc1` but ~0.2 ms a step, because 3 of those µs a launch are `--perfhc1`'s dependent-launch
floor (2.14 µs) against the engine's ~0.7 µs.

### 9.4 Exactness evidence (no GPU)

- `r4d_emu_hcread`: **253 cases PASS** (108 before): the fast form at every row count 1-7 it serves
  and every `upw` (2, 4; 1 is not offered: 160 U workgroups cannot be resident beside D), the gate
  on and off, all three connection kinds, hc 2 and 4, pitched h and x, scratch sized for a wider
  band, E4M3 and int8 codes, the rotated twin, 1-, 2-, 4-, 6- and 10-chunk widths (n 512-2560); guard
  pages before and after every buffer and counter block; 16 blocks at once on threads with
  jittered starts, gate on and off; declines (8 rows, lowrank 256, hc 3, a stream past 20 steps) run
  the split launches; RADIANCE_HC_AUTO's choices (built-in rule at 1, 4, 7, 8, 32, 65 rows, a rule
  of the caller's, a malformed one) each byte-identical in the form it names.
- gfx1201 (ROCm 10.1 clang, `-O3 -ffp-contract=off`, VOPD off), per-function assembly against
  2304288 with block labels renumbered: **108 of 108 existing functions instruction-identical** with
  identical resources; 7 new kernels, no scratch, no VGPR spills, 1 SGPR spill (17 at 7 rows, at
  role entries and the poll).
- `r4d_isa_spin` PASS: the new kernels' polls (D on SG, U on the gate and on D) are relaxed
  device-scope loads with `s_sleep 2`, bounded by `R4D_ONE_SPIN_MAX`, one acquire after; no cache
  invalidate or clock read inside any loop.
- Full tree with HIP in BuildKit: the 18 emulator tests, `r4d_isa_spin`, arch_test, runtime_test
  PASS; `r4d_selftest` without a card 0 failures. The image's test stage (`build-image.sh`'s command
  with `--target test`): 112 of 112. Host build (gcc 15, HIP off), `ctest -LE 'gpu|oot|slow'`: 83
  of 86, as the base (images, videos: no FFmpeg; ops_doc: mawk).
- On the card (next window): `r4d_selftest --case hc_read_e4m3` now also holds the fast form to
  the split launches at 1-7 rows (upw 2 and 4 with the gate, 2 without, three repeats on one
  stream) and RADIANCE_HC_AUTO=1 at every row count 1-64 (one dispatch, same bytes).

### 9.5 The GPU window (`mainlobe/gpu-tests.sh hcfast`)

Build the images first (off-GPU): `mainlobe/build-image.sh -r mainlobe/hcfast -T hcfast` and
`mainlobe/build-image.sh -r mainlobe/hcfast -T hcfast-build --target build`. Then, production
stopped:

    OUT=~/hcfast-window mainlobe/gpu-tests.sh hcfast      # all three below, end marker HCFAST-FINISHED
    mainlobe/gpu-tests.sh hf-selftest   # ~25 min: --case hc_read_e4m3 (stops on any FAIL or fault; a trap
                                        # leaves a core in ~/hcfast-cores), --perfhc1 at M 1 2 4 6 8 32 warm
                                        # and --cold 256 (the last line of each names the fastest form),
                                        # then the catalogue and ctest -L gpu
    mainlobe/gpu-tests.sh hf-ab         # ~60 min: K KF KF2 K2 (production's flags and R0; K = kern4's defaults
                                        # on this image, KF = K + RADIANCE_HC_AUTO=1), T=0 texts of three prompts
                                        # sent alone, fixed-prompt T=0 cells code u1/u4/u8, story u1/u8 (512
                                        # tokens); optional arms P (production's kern4 image), KA / KAF
                                        # (production's switches without / with AUTO), KF0 (no gate), KF4 (upw 4)
    mainlobe/gpu-tests.sh hf-tl         # ~25 min: RADIANCE_TIMELINE of K and KF at 1 and 8 users, critpath.py

The same by hand, as HCREAD §8's commands (DEV, GRP as there):

    RUN=(docker run --rm "${DEV[@]}" "${GRP[@]}" --security-opt seccomp=unconfined --ulimit core=-1
         -v "$HOME/hcfast-cores:/cores" -e HSA_COREDUMP_PATTERN=/cores/gpucore.%p radiance-mainlobe:hcfast-build)
    ST='RADIANCE_HOME=/build/radiance_home /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so'
    "${RUN[@]}" sh -c "$ST --case hc_read_e4m3"
    for m in 1 2 4 6 8 32; do for c in '' '--cold 256'; do "${RUN[@]}" sh -c "$ST --perfhc1 $m 30 $c"; done; done

**Pass, in order:**
1. `--case hc_read_e4m3` exits 0: every "fast per-row form" line (16) and "RADIANCE_HC_AUTO=1" line
   (33) `ok`, no `FAIL`, no `HW Exception`. Nothing below runs otherwise.
2. `--perfhc1`: the fast form under the split launches at 1-7 rows; the expectation is ~15 µs at 4
   rows (>= 450 GB/s). Set the AUTO rule from the "fastest at M" lines if they disagree with the
   built-in one (a different `upw`, or the split launches at some M).
3. hf-ab: T=0 texts K vs KF IDENTICAL (and P vs K, KA vs KAF with those arms); KF's ms/step below K's at 1 user by
   ~1.0-1.5 ms (code-u1, story-u1), not above K's at 4 and 8 users (within 0.3 %). KF2 and K2 repeat
   them within 0.3 %.
4. hf-tl: hc_read's attributed ms/step at 1 user falls from ~2.5 to ~1.3.

### 9.6 Risks

- **Not measured.** The estimate rests on the DRAM stream staying full and on VALU estimates from
  instruction counts. KF0 (no gate) against KF shows what the gate's ordering is worth; without it
  the model gives 12.6 µs (mix_down first anyway) to 17.8 µs (interleaved).
- **D waits for its whole column before its first chunk:** loads return in order and N is loaded
  after the weights, so a wave's products start when its column has landed (~2.8 µs of products at
  4 rows on the busiest WGP, ~5 µs at 7 rows). The gate hides them under mix_up's stream; at 7 rows
  they outlast it. A loader wave (7 columns + 1 wave loading N, 46 D workgroups) would overlap them
  with the column's arrival; not built.
- **Residency:** the overlap needs the ~124 workgroups resident together (4 a WGP). Another kernel
  beside the read (none in the engine today) would delay U's loads, not break anything.
- **Code size:** 55-123 KB a row count (the existing one-launch kernels are 26-58 KB); a role's
  path is straight-line and runs once a wave.
- **A new kernel faulting on the card** (as kern1's did at 8 rows): the first window step is the
  byte-identity selftest, with a core-dump mount, before any engine arm.

### 9.7 The measured table: RADIANCE_HC_AUTO=1 since `mainlobe/hcnorm`

Window hcfast measured every form on the card (2026-10-25,
`$ML_RESULTS/hcfast/gt/run.log`; `--perfhc1`, 24 connections back to
back, µs a read, warm / `--cold 256`). The fast form was slower than the split launches at every row
count it serves, and its design model (~15 µs at 4 rows) was off by 3x:

| M | split launches | one launch, upw 1 | upw 2 | upw 4 | fast form, upw 2 | fastest (item) |
|---|---|---|---|---|---|---|
| 1 | 29.6 / 29.6 | 28.6 / 28.5 | **27.3 / 27.9** | 29.7 / 30.4 | 30.0 / 30.7 | one launch upw 2 (`1:1/2`) |
| 2 | 31.2 / **31.0** | 31.5 / 31.4 | **30.7** / 31.3 | 33.5 / 34.3 | 36.5 / 37.4 | level (`2:1/2` warm, `2:0/0` cold) |
| 4 | **33.2 / 32.9** | 35.9 / 35.6 | 35.6 / 36.2 | 38.7 / 39.4 | 45.7 / 46.9 | split (`4:0/0`) |
| 6 | **40.0 / 39.7** | 41.6 / 41.4 | 43.2 / 43.8 | 52.3 / 53.8 | 57.1 / 58.4 | split (`6:0/0`) |
| 8 | 44.8 / 43.0 | **37.1 / 37.8** (tiles) | | | | one launch (`8:1/0`) |
| 32 | 48.4 / 46.2 | **41.5 / 41.9** (tiles) | | | | one launch (`32:1/0`) |

In the engine (hf-ab, production's switches) the fast form cost +22 % ms/step at 1 user (KA 14.63
-> KAF 17.89 at code-u1, story-u1 alike): the microbenchmark understated the loss, as it overstated
the one launch's gains in window A.

`RADIANCE_HC_AUTO=1` is now that table, `1-2:1/2,3-7:0,8-64:1`: the one launch at `upw` 2 at 1-2 rows
(2 is level; the one launch keeps the 1-row MTP reads' form), the split launches at 3-7 (measured at 4
and 6, so at the 1-user verify's 4 rows nothing changes), the one launch's tiles at 8-64 (as window A).
Byte-identical either way, so T=0 text cannot move. Expected: ~0 at 1 user (only the ~6 one-row MTP
reads change, ~-2 µs each) and window A's ~-0.5 % at 8 users. Its value is a default with no slower
form in it: `RADIANCE_HC_AUTO=1` is the base the late norm's arms add to (§10.6).

Code: `hc_auto_parse` (`r4d_hc_bf16.hip`); `tests/r4d_emu/test_hcread.cpp` `check_auto` (1 and 2 rows
`hc_one_row_kernel<2, ...>`, 3/4/7 the split launches, 8 and 32 `hc_one_tile_kernel`, 65 the prefill
form; `1-7:2` still reaches the fast form); `r4d_selftest` expects one dispatch at 1-2 and 8-64 rows and
two at 3-7.

## 10. hcnorm: the norm off the critical path (branch `mainlobe/hcnorm`)

Branch `mainlobe/hcnorm` on `mainlobe/hcfast` (3b54bfe). **Switch:** `RADIANCE_HC_LATE_NORM=1` (every
decode-band read), or `=A-B` (reads of A to B rows only, 1 <= A <= B <= 64; §10.8), read once a
process, logged at the first read (`[r4d] RADIANCE_HC_LATE_NORM=1-7: ... in decode reads of 1-7
rows ...`); unset, empty or 0 off, anything else off with one warning. Test hooks
`r4d_hc_read_pin_late(1 | 0 | -1)` and `r4d_hc_read_pin_late_spec("1-7")` (`r4d.h`). It is **not
byte-identical**, so it is a switch and not a tunable axis (`rad-tune` must not pick it).

### 10.1 What is on the critical path today

| Form | Before the first `mix_down` byte is asked for |
|---|---|
| kernel A (split launches, 1-7 rows; AUTO 3-7) and role A of the one launch (AUTO 1-2) | the norm prologue, a loop over the 4 streams: the sums of squares (a batch of 8 loads, then the tail one at a time), barrier, scales, barrier, then N (a batch of 8 `h` + 8 norm-weight loads, then the tail), barrier. In base 3b54bfe's gfx1201 code that is ~24 dependent load waits a workgroup and three barriers (§9.1's "~16 round trips, 6.7 of 18.7 µs") |
| split tiles (8-64 rows) | `hc_norm_scale` is a launch of its own, one workgroup a (row, stream), each thread 10 dependent loads; `hc_down_tiled` follows it |
| one-launch tiles (AUTO 8-64) | D asks for its first 4 of 7 k steps of `mix_down`, then waits for S (one workgroup a row: ~3 dependent batches, its count, D's poll and acquire) |

### 10.2 Design

The scale is one scalar a (row, stream), so W_down N = sum_g s_g (W_down[:, g] . (h_g * (w_g +
wadd))): the down product and the gains can run on the unscaled h * (w + wadd), a partial a stream,
while the sums of squares are formed, each partial multiplied by its stream's scale at the end.

| Form | Kernel | Change |
|---|---|---|
| split, 1-7 rows | `hc_read_a_late_kernel` (kernel A's grid, LDS, 9 waves a SIMD) | each wave asks for its first column's first 4 steps (codes and group scales) first; the gains block's waves their first 8 vectors of `inject_w`. Then ONE pass over `h` and the norm weight, 40 + 40 loads a thread at once: HW = bf16(h (w + wadd)) into LDS and each stream's sum of squares from the same loads, in kernel A's order. One barrier. Every wave forms the scales itself (no second barrier); the dot keeps a partial a stream, folded into the total by `fmaf(partial, scale, total)` when the next stream begins. The gains keep 8 loads in flight instead of 4 (the gains block was the slowest at 1 row, §9.1) |
| one launch, 1-7 rows | `hc_one_row_late_kernel<P, I8>` | role A = the same body; role B unchanged (same grid, tickets, counters) |
| split, 8-64 rows | `hc_down_late_kernel<RT>` + `hc_down_reduce_late_kernel`, then `hc_up_mix_tiled` as before | the down tiles stage bf16(h (w + wadd)) with no scale (no `hc_norm_scale` in front: 3 launches, not 4) and write their accumulator a stream at a time; one workgroup a row at the end of the tiles' grid forms the scales (role S's arithmetic, `hc_norm_scale`'s bits). The reduce sums each stream's partials in K order and applies its scale |
| one launch, 8-64 rows | `hc_one_tile_late_kernel<RT, I8>` | S as before; D no longer waits for it (its first 4 steps of `mix_down` still asked for first); R waits for S and D and applies the scales (so R always runs); U as before |

A K chunk of the split-K down product (448 of a 2560 stream here) may cross a stream boundary. It
then writes its first stream's part where the split-K form writes its chunk, starts again from zero,
and writes the rest to a slot a boundary in the scratch's `u` room (`[hc - 1][rows][ncol]` f32, unused
by the decode tiles). The launcher takes the late tiles when every chunk crosses at most one boundary
(`kc <= n`) and both regions fit, which the scratch hook already guarantees at this shape.

Not changed: the fast form (`launch` 2; it ignores the switch), prefill (65 rows and more), bf16
mixing matrices, and reads with `n` not whole 512-code steps or (per-row forms) `hc * n > 10240`: all
keep the default bytes. The fast form, the prefill forms and every default kernel are untouched.

**Exact as before:** the scales (each stream's sum in kernel A's / `hc_norm_scale`'s order, the same
bits), so N in the mix (rebuilt from `h`, the published scales and `w`) and every step after d keep
today's arithmetic. **Changed by rounding:** d and the gains: the narrowing of h (w + wadd) instead
of h s (w + wadd), and a stream's scale applied to its partial sum instead of to each element. The
late forms are byte-identical to one another (split and one launch, every `upw`, under
RADIANCE_HC_AUTO=1), as the default forms are.

**Machine code.** gfx1201 (ROCm 10.1 clang, `-O3 -ffp-contract=off`, VOPD off), per-function assembly
against 3b54bfe: all 115 existing functions instruction-identical, same resources; 14 new kernels,
no scratch, no spills. The one launch's ticket/done/wait/finish helpers and its roles B, S and U carry
a copy tag (`template <int C = 0>`): the late kernels take them at C = 1. Without it, sharing them
changed the register allocation of the existing one-launch kernels (10 functions: equivalent code,
different instructions), whose speed the AUTO table rests on.

| Kernel | VGPRs | Waves a SIMD | LDS (bytes) | Default counterpart: VGPRs, waves |
|---|---|---|---|---|
| `hc_read_a_late_kernel` | 133 | 9 | 4352 + HN·2 | `hc_read_a_kernel<true>`: 166, 9 |
| `hc_one_row_late_kernel<1, 2, 4>` | 133 | 9 | 5392-8464 + dyn | `hc_one_row_kernel`: 166, 9 |
| `hc_down_late_kernel<32>` / `<64>` | 81 / 112 | 16 / 12 | 13312 / 17664 | `hc_down_tiled_kernel<.., true>`: 59 / 81, 16 / 14 |
| `hc_down_reduce_late_kernel` | 44 | 16 | 0 | `hc_down_reduce_kernel`: 16, 16 |
| `hc_one_tile_late_kernel<32>` / `<64>` | 111 / 152 | 12 / 9 | 13320 / 17672 | `hc_one_tile_kernel`: 111 / 133, 12 / 10 |

### 10.3 Numerical bound and evidence

`libr4d/r4d_hc_bound.h` models the read in f64 with nothing narrowed (s_c, N* = h s (w + wadd), z* =
W N* / hc, d* = silu(z*), gains* = 2 sigmoid(W_inj N* / hc), u* = W_up d*, x* = mean_c sigmoid(u*) N*;
W and W_up exact from their codes and scales) and bounds every element v of d, the gains and x:

    |v_kernel - v*| <= 6 sigma_v + omega_v

- sigma_v: each bf16 narrowing of a value a errs evenly within half an ulp, <= 2^-8 |a|, so with a
  deviation <= 2^-8 |a| / sqrt(3); the deviations are carried through the read's linear maps (root sum
  of squares) and the slopes |silu'| <= 1.1, sigmoid' <= 1/4 (2 sigmoid' <= 1/2). The down product's
  input is narrowed once in the per-row forms (N today, h (w + wadd) late) and its operands twice in
  the tiles (plus `mix_down` staged as bf16); `mix_up` once in the tiles; d, sigmoid(u), N in the mix,
  x and the gains on the way out.
- omega_v: what is not random: f32 sums, 2^-14 of the summed magnitudes (the longest chain is a few
  hundred roundings), and the curvature of silu and sigmoid (second order).
- The same bound holds for the default forms and the late ones, which may therefore differ by up to
  twice it; a worst case with no cancellation (sums of magnitudes) is also computed and must hold.

Evidence, `r4d_emu_hcread` (`check_late`; inputs with the streams' magnitudes 1/8, 2, 1/2, 8, row r
x(1 + r/2), so the four scales differ 64-fold, and inject weights large enough that the gains span
most of (0, 2)): 487 cases PASS (the whole test; 253 before). At every per-row count 1-7, the 8- and
32-row tiles, both connection kinds, the final mixer, hc 2, pitched rows, a wider band, a shape whose
chunks cross a stream boundary (n 1024 hc 4, chunks of 192) and Flash-Next's own (chunks of 448 cross
three):

| | default | late |
|---|---|---|
| largest error / bound: d | 0.24-0.42 | 0.27-0.40 |
| largest error / bound: x | 0.04-0.13 | 0.04-0.19 |
| largest error / bound: gains | 0.08-0.25 | 0.08-0.29 |
| relative L2 error: d | 2.1-3.0e-3 | 2.1-3.0e-3 |
| relative L2 error: x | 3.6-5.4e-3 | 3.8-5.5e-3 |

Late against default: d differs in 56-65 % of elements, by at most 1-2 bf16 ulps of the largest |d|
(max 0.031-0.125 at |d| up to ~16; relative L2 2.8-3.7e-3); x in 35-44 % of elements, max
0.012-0.024 (relative L2 3.9-5.4e-3). That is the size of today's own rounding: the late form is as
far from the exact read as the default is (relative L2 of the late error / the default's: d
0.95-1.08, x 0.88-1.05), not further.

The late forms agree with one another byte for byte (x, gains, codes, rotated codes, d) at every
`upw` and under RADIANCE_HC_AUTO=1, with the guard pages before every buffer and with 16 blocks at once,
jittered; a read the late forms do not take (n 640) keeps the default's kernels and bytes, and the
fast form under the switch keeps the default's bytes.

On the card, `r4d_selftest --case hc_read_e4m3` holds the same (`hc_read_one`, 33 "late norm" lines:
the late forms byte-identical to one another three times on one stream, d / x / gains of the late and
the default within the bound, the numbers printed under each line).

### 10.4 What it removes and what to expect (not measured)

- **Per-row (kernel A, role A):** ~24 dependent load waits and three barriers become one batch of
  loads and one barrier, and the first `mix_down` steps are in flight during it. Loads land in order, so the
  prologue's first use still waits for that weight batch (one DRAM round trip that today follows the
  prologue); what goes is the prologue's own chain. §9.1 puts it at 6.7 µs of kernel A's 18.7 in
  isolation; kernel A is 12.5 µs at 4 rows in the engine. Conservatively **-2 to -4 µs a 4-row
  read**: `--perfhc1` at M=4 split 33.2 -> ~29-31 µs, at M=1 one launch upw 2 27.3 -> ~24-26.
- **Tiles:** split, `hc_norm_scale`'s launch and its chain go (-2 to -4 µs: 44.8 / 48.4 -> ~41-43 /
  ~45-46 at 8 / 32 rows); one launch, D's wait for S goes (-1 to -2 µs: 37.1 / 41.5 -> ~35-36 /
  ~39.5-40.5).
- **A step:** 1 user, ~97 reads at 4 rows: **-0.2 to -0.4 ms (-1.3 to -2.6 % of 15.1 ms)**; 8 users,
  ~106 reads at 32 and 8 rows: -0.1 to -0.2 ms (-0.3 to -0.7 % of ~30 ms). Window A's lesson stands:
  `--perfhc1` µs do not carry 1:1 into the engine (the fast form lost more there than in it).

### 10.5 Tests (no GPU)

| Test | Result |
|---|---|
| `r4d_emu_hcread` (ROCm image's clang, BuildKit) | 634 cases PASS (487 at 427c67b, 253 before hcnorm): §10.3, the AUTO table (§9.7), the row ranges and malformed values (§10.8). The 23 late cases' outputs hash the same before and after the late reduce's fix |
| gfx1201 compile of `r4d_hc_bf16.hip` | clean; 115 of 115 existing functions instruction-identical (VOPD off), 14 new, no scratch or spills (§10.2; the late kernels' sizes after the fix in §10.8) |
| `libr4d/isa/spin.sh` (`r4d_isa_spin`) | PASS, VOPD on and off: 27 `hc_one_` kernels (10 new), 150 spin loops (36 new; 158 / 44 before R's two waits became one), none with a cache invalidate or clock read |
| `r4d_selftest.cpp` with HIP (`-Wall -Wextra`) | compiles; its 10 warnings are the existing ones (missing-field initializers and an unused capture in other ops' checks) |
| host build (gcc 15, HIP off), `ctest -LE 'gpu\|oot\|slow'` | 83 of 86, as the base (images, videos: no FFmpeg; ops_doc: mawk); arch_test PASS (pinned graph and step hashes) |
| the image's test stage (`build-image.sh`'s command with `--target test`, no load or tag) | 112 of 112 at 427c67b and again at e877205 (`ctest -LE 'gpu\|oot'` on the patched LLVM's build; arch_test, `r4d_emu_hcread` and `r4d_isa_spin` among them) |

### 10.6 The GPU window (`mainlobe/gpu-tests.sh hcnorm`)

Build the images first (off-GPU): `mainlobe/build-image.sh -r mainlobe/hcnorm -T hcnorm` and
`mainlobe/build-image.sh -r mainlobe/hcnorm -T hcnorm-build --target build`. Then, production stopped:

    OUT=~/hcnorm-window mainlobe/gpu-tests.sh hcnorm   # all three below, end marker HCNORM-FINISHED (~2.5-3 h)
    mainlobe/gpu-tests.sh hn-selftest   # ~25 min: --case hc_read_e4m3 first (seconds; stops on any FAIL or
                                        # fault, a trap leaves a core in ~/hcnorm-cores), then --perfhc1 at
                                        # M 1 2 4 6 8 32 warm and --cold 256: every form, the late ones against
                                        # the same form without the switch, "fastest" lines without and with it
    mainlobe/gpu-tests.sh hn-ab         # ~60 min: NA NAA NAL NAL2 NAA2 NA2 on production's flags, R0 and switches
                                        # (RADIANCE_DRAFT_SELECT=1 RADIANCE_VERIFY_FAST=1
                                        # RADIANCE_TUNE=sample_topk:sel=1 RADIANCE_MOE_FUSED=1, HIST_MASK as always);
                                        # NAA = + RADIANCE_HC_AUTO=1, NAL = + RADIANCE_HC_AUTO=1 RADIANCE_HC_LATE_NORM=1;
                                        # T=0 texts of three prompts sent alone, fixed-prompt T=0 cells
                                        # (port/t0fixed.py) code and story at 1/4/8 users, 512 tokens.
                                        # Optional arms: NL (switches + LATE, no AUTO), P (kern4, NA's reference)
    mainlobe/gpu-tests.sh hn-kl         # ~60-70 min: the KL gate, two KL-mode runs of R0 (below)

The same by hand, as §8's commands (DEV, GRP as there):

    RUN=(docker run --rm "${DEV[@]}" "${GRP[@]}" --security-opt seccomp=unconfined --ulimit core=-1
         -v "$HOME/hcnorm-cores:/cores" -e HSA_COREDUMP_PATTERN=/cores/gpucore.%p radiance-mainlobe:hcnorm-build)
    ST='RADIANCE_HOME=/build/radiance_home /build/bin/r4d_selftest /build/radiance_home/kernels/libr4d.so'
    "${RUN[@]}" sh -c "$ST --case hc_read_e4m3"
    for m in 1 2 4 6 8 32; do for c in '' '--cold 256'; do "${RUN[@]}" sh -c "$ST --perfhc1 $m 30 $c"; done; done

**The KL gate.** `$ML_DATA/pipeline/gates.sh` has no environment passthrough: its `gpu_start`
takes `ENV=VAL` words before `--`, but `kl()` passes none, so `MODEL=... IMG=radiance-mainlobe:hcnorm
gates.sh r0-late kl` would score the default. Its KL step also could not see the change: with an
8192-token budget the steps are 2048-token chunks, which take hc_read's prefill forms. The scheduler's
least budget is the chunk quantum, 64 (attention block 4, GDN state chunk 64: "chunk geometry: quantum
64" in every server log), and 64-row steps are decode-band reads (the tiles' late form; the per-row
form appears only at documents' last chunks and is covered by the bound). `hn-kl` runs gates.sh's
`kl()` command line with the environment and that budget, twice, then the paired bootstrap; by hand:

    D=$ML_DATA/; KLREF=$D/kld/orca-bf16; M=$HOME/models/radiance/mainlobe-r0/mainlobe-r0.rad
    O=~/hcnorm-window/kl; mkdir -p $O
    SW=(-e RADIANCE_DRAFT_SELECT=1 -e RADIANCE_VERIFY_FAST=1 -e RADIANCE_TUNE=sample_topk:sel=1 -e RADIANCE_MOE_FUSED=1)
    for arm in base late; do
      E=(-e RADIANCE_HC_AUTO=1 "${SW[@]}"); [ $arm = late ] && E+=(-e RADIANCE_HC_LATE_NORM=1)
      docker run --rm --name mainlobe-ab --init --network host --user "$(id -u):$(id -g)" "${GRP[@]}" "${DEV[@]}" \
        --security-opt seccomp=unconfined --ulimit memlock=-1 -v "$HOME/models:$HOME/models:ro" -v "$D:$D:ro" \
        -v "$O:$O" "${E[@]}" radiance-mainlobe:hcnorm --model "$M" --tp 2 --tp-wire wht6 --kv-cache-dtype fp8 \
        --placement expert_tiered --host-pool-mib 12288 --gpu-headroom-mib 768 --ngram-placement ram \
        --max-model-len 131072 --max-num-seqs 8 --max-num-batched-tokens 64 --num-speculative-tokens 0 \
        --p2p off --kld-ref "$KLREF" --kld-out "$O/r0-hn$arm-m64.json"
    done
    python3 -I $D/eval/kl/bootstrap.py --ref $KLREF --a $O/r0-hnbase-m64.json --b $O/r0-hnlate-m64.json

A passthrough for gates.sh, for its owner (not applied here: `$ML_DATA/` is not this branch's):
`KL_ENV="RADIANCE_HC_AUTO=1 RADIANCE_HC_LATE_NORM=1"` read once, and `gpu_start "$IMG" $KL_ENV --
...` in `kl()` (and in `serve()` for the other steps), with `KL_MNBT=64` for this switch.

**Pass, in order:**
1. `--case hc_read_e4m3` exits 0, no `FAIL`, no `HW Exception`: 33 "late norm" lines `ok` (the late
   forms byte-identical to one another on the card, d / x / gains within the bound; the printed error
   / bound near the emulator's 0.3-0.4), 33 AUTO lines and 33 one-launch lines `ok`. Nothing below
   runs otherwise.
2. `--perfhc1`: each late form below the same form without it (the "against the same form without"
   column), by about §10.4's -2 to -4 µs at 1-6 rows and -1 to -4 µs at 8 and 32. If a late form is
   not faster, stop: the switch has nothing to offer there.
3. hn-ab: T=0 texts P = NA = NAA (= NA2 = NAA2) IDENTICAL, NAL = NAL2 IDENTICAL; NAL differs from NAA
   (expected; the summary prints the common prefixes). ms/step NAL below NAA at 1 user by ~0.2-0.4
   ms (code-u1, story-u1), not above it at 4 and 8. The late arms decode other tokens after the
   texts part, so read tokens/step/user beside ms/step: a drop in acceptance would show there.
4. hn-kl: B - A (late - base) mean KL with its 95 % CI's upper end <= +0.0005 (R0 is 0.0204; INT6's
   budget was +0.003, and this change is rounding-sized: expected |dKL| ~1e-4), and no category's
   mean worse beyond its CI.

### 10.7 Risks

- **Not byte-identical.** T=0 output changes; batched T=0 was never reproducible, and now a lone
  prompt's text parts from the default's too. Judge speed by ms/step at fixed prompts with
  tokens/step/user beside it, quality by the KL gate.
- **The KL gate sees the tiles' late form only** (64-row steps). The per-row form shares its error
  model and bound (one narrowing of the down product's input, as today's kernel A) and is held to
  it in the emulator and on the card, not by KL.
- **Loads land in order:** the late prologue's first use waits for the weight batch asked for before
  it. If that DRAM round trip under load outlasts the old prologue's L2 chain, the per-row gain
  shrinks (the dot then starts with its first batch in registers, so it is not lost entirely).
- **The 64-row tiles' occupancy** (33-64 rows): `hc_one_tile_late_kernel<64>` 152 VGPRs, 9 waves a
  SIMD (the default's 133, 10), `hc_down_late_kernel<64>` 12 (14). The decode verify is 32 rows at 8
  users, where the late tiles match the default's occupancy; 33-64 are rare in decode, but the KL
  gate's 64-row steps run them (speed does not matter there).
- **Element 0 is loaded last:** the compiler issues each thread's first `h` / norm-weight pair near
  the end of the prologue's batch, so the processing starts when the batch has landed rather than
  as it lands (~0.1 µs; the batch is one round trip either way).
- **The split tiles' scale workgroups** share the down product's grid (at its end); if the grid
  outgrows residency they wait for slots the tiles leave, which only the reduce waits on.

### 10.8 Window combo (2026-10-25): what it measured, the late tiles, the row range

Images hcnorm / hcnorm-build @427c67b, `$ML_RESULTS/combo/RESULTS.md`
(`gt/` R0 two passes, `gt-i6g/` R0-I6G one pass; production's flags and switches in every arm).

- **On the card:** 33 / 33 / 33 ok. `--perfhc1`, µs a read, warm: the late split launches 22.9, 24.5,
  27.3 and 34.3 at 1, 2, 4 and 6 rows, **-5.1 to -6.6** against the fastest plain form (§10.4 expected
  -2 to -4); the one launch's late tiles -0.2 / +0.1 (warm / cold) at 8 rows and -0.1 / +0.5 at 32:
  neutral.
- **In the engine:** NAL (AUTO + LATE) **-1.4 to -1.9 %** ms/step at 1 user on both models, every run
  within 0.1 %. At 4-8 users, where every verify read is 16-32 rows and takes the one launch's late
  tiles, R0 -0.9 to +2.0 % against NAA and I6G +3.5 % at code 4u (all four runs 22.58-22.65 against
  21.48-22.39) and +3.8 % at code 8u; one slow run each at story 4u (r1: R0 25.62 against ~22.1, I6G
  28.13 against ~21.4; NAL2 had none).

**Why the late tiles gain nothing, and lose in the engine (from the code).**
1. *Nothing to win.* The default one launch's D asks for its first 4 of 7 k steps of `mix_down`
   before it waits for S, and S (one workgroup a row, ~3 dependent batches) ends inside that time:
   D's wait was already hidden. Taking it away is worth ~0 (the -0.2 to +0.5 µs above).
2. *What the late form added sat on the critical path.* R, between the last D and every U, found
   each K chunk's stream as `kz / n`: a 64-bit division a chunk (23 at n 2560, hc 4), wave-uniform,
   so scalar code, unrolled eight times. The split launches' late reduce was 2744 instructions (2290
   scalar) against the default reduce's 389; the late tile kernel (RT 32) 8871 against the default's
   6989, +1905 of them scalar. Every wave of the 21 / 41 R workgroups (16 / 32 rows) ran it. And R
   waited twice (S's count, then D's): two barriers and two device-scope fences where the default R
   has one. Alone, that cost about what item 1 saved.
3. *Why the engine sees more of it than `--perfhc1`.* `--perfhc1` never times a cold instruction
   cache: warm runs the same kernel 24 times back to back, and `--cold` sweeps data with a copy
   between reads, whose own code is small. In the engine each hc_read follows a layer of other
   kernels, so its code is fetched again at every read; R's path was ~12 KB of scalar code that
   branches over each division's slow path, so its fetches follow one another, on the critical path.
   The same direction as the fast form and kernel A, which lost more in the engine than alone.
4. *Not the cause.*
   - Role scheduling and workgroup order: roles go by ticket and a role waits only on smaller
     tickets, so every workgroup R waits for (S and D) has started; S's tickets are the smallest, so
     R's wait for S is met long before D's. Nothing in the late form waits on a workgroup that is not
     running, whatever the residency (335 / 371 workgroups at 16 / 32 rows: 16 / 32 S, 138 D, 21 / 41
     R, 160 U).
   - Poll bounds: the same loop (a relaxed load and `s_sleep 2` a poll, one acquire after) and the same
     `R4D_ONE_SPIN_MAX` (2^24 polls, >= 2.5 s, then a trap that would have ended the server; none
     did). The slow runs lost 0.8 and 1.7 s over ~220 steps, all four requests alike (tok/s 88-92
     against ~106 at R0), first tokens on time.
   - Waves per SIMD: 16-32 rows take RT 32, where the late tile kernel has the default's 111 VGPRs
     and 12 waves a SIMD (33-64 rows: RT 64, 152 / 9 against 133 / 10).
   - Spinning while other queues run: the late form spins less, not more (D no longer waits; R and
     U wait as in the default). The other queues a card has in decode are the mover's and the
     expert prefetch's AQL queues (few kernels) and the SDMA copy queues (no compute units).
5. *The single slow runs* are run-level: the default arms have slow runs too (the first 8-user run,
   a warm-up: NA +26 %, NA2 +14 %, NAA +7 % over the next), and the late norm changes the tokens (the
   texts part), so expert routing, the heat engine's moves (up to 64 a step) and the expert
   prefetch's re-measure (every 8192 passes) fall on other runs. `hn-tl` (below) times them per
   kernel.

**Fix (late kernels only; the same bytes).** `late_r_body` walks the chunks' starts against the next
stream's start (`nb += n`: with kc <= n a chunk start moves on one stream at most), `late_d_body`
finds its chunk's first stream by comparison, and R's two waits are one poll loop (`late_wait_sd`:
one acquire, one barrier, one fence). Late reduce 2744 -> 1064 instructions (656 scalar), late tile
kernel RT 32 8871 -> 7034 (the default 6989), RT 64 9601 -> 7765, late down tiles 1988 -> 1846; VGPRs
and waves unchanged; the 115 existing functions instruction-identical. The emulator hashes every late
case's outputs (x, gains, codes, rotated codes, d) before and after: identical (§10.5). So the KL
gate's result on hcnorm holds for the fixed kernels.

**Row range.** `RADIANCE_HC_LATE_NORM=A-B` takes the late norm in decode-band reads of A to B rows only
(`hc_late_parse`: `1` = 1-64, `0` / empty / unset off; anything else, as `7-1`, `0-7`, `1-65`, `4`,
`1-7x`, off with one warning). `1-7` gives every per-row read the split launches' late form and keeps
the plain one launch from 8 rows: the window's 1-user gain without the tiles.

**RADIANCE_HC_AUTO under the late norm.** The built-in table (`1`) takes the split launches at 1-2
rows when the late norm takes the read (the late split launches were the fastest form at 1, 2, 4 and
6 rows; the one launch's late form +5.4 to +7.2 µs at 1-2); an explicit AUTO SPEC is followed as
written. Late forms are byte-identical to one another, so this moves no byte.

**Tests.** Emulator: `check_late` expects AUTO's split launches below 8 rows; a mixed table (`1-7` and
`8-64`) at every late case: inside its range each form (split, one launch, AUTO) gives the late bytes,
outside it the plain bytes and no late kernel; `check_late_malformed`: nine malformed values, plain
bytes. `r4d_selftest` `hc_read_one`: the same mixed table on the card (`r4d_hc_read_pin_late_spec`).

### 10.9 The next window (`mainlobe/gpu-tests.sh hcnorm` on hcnorm2)

Build off-GPU from the branch's head: `mainlobe/build-image.sh -r mainlobe/hcnorm -T hcnorm2` and
`mainlobe/build-image.sh -r mainlobe/hcnorm -T hcnorm2-build --target build` (hcnorm and hcnorm-build,
427c67b, stay as the before-the-fix reference). Then, production stopped:

    OUT=~/hcnorm2-window mainlobe/gpu-tests.sh hcnorm   # hn-selftest hn-ab hn-tl, HCNORM-FINISHED (~2 h)
    mainlobe/gpu-tests.sh hn-selftest   # --case hc_read_e4m3 (stops on a FAIL or fault), --perfhc1 at
                                        # M 1 2 4 6 8 16 32 warm and --cold 256 (M=16: the one launch with
                                        # and without the late norm), then M 16 and 32 on hcnorm-build
                                        # (the late tiles before the fix, hn.perf1.log)
    mainlobe/gpu-tests.sh hn-ab         # NAA NAL7 NALF NALF2 NAL72 NAA2 (~60 min): NAL7 = NAA +
                                        # RADIANCE_HC_LATE_NORM=1-7, NALF = NAA + RADIANCE_HC_LATE_NORM=1
                                        # (the fixed late tiles); optional NA NL P NAL1 (hcnorm, window
                                        # combo's NAL)
    mainlobe/gpu-tests.sh hn-tl         # RADIANCE_TIMELINE=32,400 at 4 users, two fixed-prompt code runs
                                        # of 1024 tokens each, of NAA NAL1 NALF NAL7 (~25 min), then
                                        # mainlobe/timeline.py and port/critpath.py on each (tl/hn-*.crit)
    mainlobe/gpu-tests.sh hn-kl         # if not already run on hcnorm: the late bytes are the same

By hand, the M=16 timing: `"${RUN[@]}" sh -c "$ST --perfhc1 16 30"` and `... --perfhc1 16 30 --cold 256`
(§10.6's RUN and ST, image radiance-mainlobe:hcnorm2-build).

**Pass, in order:**
1. As §10.6 item 1 (33 / 33 / 33 `ok`; the late lines now also hold the row ranges on the card).
2. `--perfhc1`: the late split launches as in window combo (-5 to -7 µs at 1-6 rows); at 16 and 32
   rows the one launch's late form not slower than without it, and not slower than hcnorm-build's.
3. hn-ab: T=0 texts NAA = NAA2, NAL7 = NAL72, NALF = NALF2 IDENTICAL (NAL7 and NALF differ from NAA,
   and may differ from each other: a short prompt's prefill is one 25-53-row read). NAL7 -1.4 to -1.9 %
   at 1 user as NAL was, and within ±0.5 % of NAA at 4 and 8 users (the plain tiles). NALF: at 1 user
   as NAL7; at 4 and 8 users not above NAL7, or the late tiles stay out (deploy `1-7`).
4. hn-tl: per call, hc_read's attributed and own ms under NALF against NAA and NAL1; where a slow
   stretch shows, the kernels it lands in.
