# MAINLOBE arpf2: why the weight reads slowed decode, and what to try next

Branch `mainlobe/arpf2` (from `mainlobe/kern1` @5eef13f). The measurements are in
`$ML_RESULTS/kern1/RESULTS.md`, and the profiles in `port/kern1/prof/`. Nothing here ran on a
card. File:line references are to this branch. Where the task quoted a line on kern1, both are given.

## The diagnosis in one paragraph

The reads do not slow the all-reduces. The *second hardware queue* that carries them does, and the
cross-rank wait inside every all-reduce turns that into the 30x number.

- **The trigger.** For most of a decode step, lane 1 holds a barrier packet waiting for an event that lane 0 has not
  reached yet. While it does, every lane-0 kernel on one of the two cards starts ~25-28 µs late. A kernel that runs next
  to a read also runs ~1.5x longer.
- **The amplifier.** The other card's lane-0 kernels are unaffected. That card then sits in each all-reduce kernel,
  spinning on its peer's flag, for the ~400 µs its peer lost since the previous all-reduce. `--profile-ops` charges that
  wait to `ar_hc_write` / `ar_gather_hc_write`.
- **Is it the read?** The reads themselves are fast and do warm the cache. The cost is the same whether a step takes
  147 reads or 6.
- **Confidence: high** that the second queue's pending work is the trigger and the peer wait is the amplifier. Both
  are read straight off the per-op profile, below.
- **Confidence: medium** on *why* that queue delays the other one on one card and not the other. The candidates are
  queue placement on the command processor and the number of queues with pending work. The microbenchmark's arms
  tell these apart.
- **The fix that follows.** Put the read on lane 0, started beside the all-reduce without the AQL barrier bit:
  `RADIANCE_PREFETCH_LANE=0`. No second queue is involved.

## What --profile-ops does to an op

The answer decides how to read the 14 → 439 µs.

- **Serialised, yes.** Each device op is bracketed on its own lane by two card-local event records
  (`core/runtime/issue.cpp:965-967`).
  - A record is an AQL barrier-AND packet with the barrier bit set and a completion signal (`core/device/aql.cpp:1658`,
    `a_event_record`).
  - So an op starts only after everything in front of it on its queue has finished.
  - Its time is `end(b) − end(a)` of the two packets' timestamps (`aql.cpp:1966`, `a_event_elapsed_ms`): launch plus
    run.
  - Recorded passes are off while profiling (`core/runtime/ctx.cpp`, `prepare`, `tape_on_ = … && !profiling_`). Every
    pass is therefore issued live, and each lane-1 join is a packet of its own on lane 0.
- **The peer wait, included.** `r4d_ar_hc_write_kernel` pushes its rows and stores its flag, then spins on the peer's
  flag (`libr4d/r4d_ar_oneshot_2rank_exact.hip:186`). It then re-reads the slot until the push check agrees
  (`libr4d/r4d_ar_seq.h`, `r4d_archk_wait`). All of that is inside the kernel. An all-reduce's profiled time is
  therefore its own work plus however late the other rank arrives.
- **Lane joins: the profiler adds none.**
  - Lane 1's ops are bracketed on lane 1.
  - Each pass ends with `lane_join(1, 0)` (`ctx.cpp:1367`), then `profile_collect` syncs lane 0 (`ctx.cpp:790`).
  - The table's `wait us` is the lane's idle gap before the op. For `prefetch` that gap is lane 1 blocked on its join:
    352-376 µs a call.
  - Because of that sync at every pass's end, the profiled host runs at most one pass ahead. The unprofiled host issues
    the whole step at once (`core/engine_draft.cpp:78`).

## The evidence: the per-op profile, by rank

The figures are µs a call, from `prof-K0-u1.log` and `prof-KPa-u1.log`, table 0 for rank 0 and table 1 for rank 1. Each
log holds 12 cumulative dumps, and every dump shows the same pattern, so this is not a startup transient.

| op | rank 0, K0 | rank 0, KPa | rank 1, K0 | rank 1, KPa |
|---|---|---|---|---|
| ar_hc_write | 19.4 | **423.7** | 49.0 | 67.1 |
| ar_gather_hc_write | 31.0 | **410.5** | 67.6 | 108.5 |
| all_reduce (embedding and MTP head; **no read** beside the MTP head's) | 56.6 | **284.7** | 217.4 | 111.1 |
| all_gather (the sampler's; **no read** beside it) | 20.1 | **67.5** | 55.0 | 18.9 |
| gated_quant_fp8 | 7.0 | 7.2 | 6.3 | **34.1** |
| qsa_work / qsa_select | 11.8 / 14.7 | 9.0 / 12.3 | 9.5 / 14.2 | **35.9 / 37.2** |
| gemm_nt (bf16, small) | 13.1 | 11.3 | 11.6 | **38.2** |
| hc_read | 37.2 | 32.8 | 34.0 | **84.7** |
| moe_gemm_q | 66.2 | 110.8 | 55.2 | **107.6** |
| gemm_nt_q N=8192 (in_proj: read ahead) | 45.3 | **29.6** | 46.1 | 44.9 |
| gemm_nt_q N=6144 (q\|gate: read ahead) | 36.4 | **22.4** | 35.1 | 40.4 |
| logits_gemm, draft head N=124160, row_topk, logit_rerank (run after a pass's last read, **lane 1 empty**) | 535 / 158 / 55 / 35 | 535 / 163 / 45 / 27 | 534 / 153 / 49 / 30 | **535 / 158 / 47 / 27** |
| prefetch (its own time; wait before it) | - | 51.8 (376) | - | 77.8 (353) |

Reading the table:

1. **Rank 1's lane-0 kernels are each ~25-28 µs late**, and a long one is ~1.5x slower on top. A fit gives roughly
   24.6 µs + 1.5 × t.
   - A 6 µs quantiser goes to 34 µs, a 10 µs QSA kernel to 36 µs, and the 55 µs expert GEMM to 108 µs.
   - Rank 0 runs the same kernels, the same reads and the same queues with none of this.
2. **The kernels that run while lane 1 is empty are not late, even on rank 1.**
   - The logits GEMM, the draft head and the sampler run after a pass's last read. Each pass ends with lane 1 drained,
     so they run with nothing pending on it. They match K0 within noise.
   - So the trigger is *lane 1 holding work*, not the read's bytes or its grid.
3. **Rank 0's all-reduces absorb rank 1's lateness.**
   - Between two all-reduces a decode pass at one user runs ~11 lane-0 kernels: 97 all-reduces in ~1,100 dispatches.
   - At ~27 µs each, plus the 1.5x on the long ones, rank 1 falls ~400 µs behind per interval. That is rank 0's
     410-424 µs a call.
   - Collectives with no read beside them, the MTP head's `all_reduce` and the sampler's `all_gather`, inflate on
     rank 0 the same way. A read next to the all-reduce is therefore not the cause.
4. **The reads themselves work.**
   - On the unaffected rank a read of up to 20 MiB takes 29 µs (`prefetch` in the later dumps): VRAM speed.
   - The GEMMs it feeds drop 15 µs (in_proj) and 14 µs (q|gate), and hc_read drops 4 µs.
5. **The penalty does not scale with the reads.**
   - 1 user, story: +23 ms a step (15 → 38) with 147 reads a step on the trunk's 4-row passes.
   - 8 x 58K: +16 ms (36.9 → 52.7) with **6** reads a step, only the MTP head's rounds at 8 rows.
   - The host issues the whole step without waiting (`engine_draft.cpp:78`). So round 2's first wait sits on lane 1
     from the start of the 32-row verify until lane 0 reaches it: lane 1 holds a blocked barrier through the verify and
     the history pass.
   - In the 1-user runs it holds one through almost every trunk pass.
6. **Power.**
   - In the slow cells both cards drew 175-205 W against 225-240 W normally, with the clock at its maximum
     (`port/kern1/KPa-2/cells.jsonl`).
   - They waited rather than computed. That fits queue switches and spin-waits, and does not fit memory contention.

## Why a queue that holds work can slow another: the code's own record

- **The queues a card has during decode.** All are AQL compute queues at normal priority.
  - The compute stream, lane 0 (`ctx.cpp:44`).
  - The mover's (`core/place/mover.cpp:319`), which TierExec borrows (`core/runtime/tierexec.cpp:160`).
  - The expert prefetch's (`core/runtime/xprefetch.cpp:99`).
  - Lane 1, made on first use (`ctx.cpp:869`). At TP2 only the reads make it: a pipelined prefill would too, but
    `pipe_on` is off at two ranks (`qwen4exp_fp8.cpp:931`). So with `RADIANCE_PREFETCH` it is a **fourth** queue that
    P and K0 never have.
  - The budget's startup line counts "hardware queues 4 a card"; it plans for a second lane in advance.
- **The `KFD_MAX_QUEUE_PRIORITY` queue** (kern1 `aql.cpp:2298`, here `aql.cpp:2329`, in `dma_open`) is not a compute
  queue.
  - It is the user-mode **SDMA** queue: engine 0 carries the copy lists (`dma_queue`, `aql.cpp:2383`, which yield to
    the collectives through the link hold); engine 1 carries the expert prefetch's copies (`xp_queue`, `aql.cpp:2469`).
  - SDMA queues take no compute unit and no compute pipe, so this queue cannot starve lane 0.
- **The tree already records the effect we see.**
  - `tierexec.cpp:161`: "a fourth hardware queue costs about 13 ms per decode step". That is why TierExec borrows the
    mover's stream.
  - `aql.cpp:2959`, on HIP's VMM calls making a queue: "Past a card's concurrent-queue limit it time-slices queues,
    every kernel pays for the switch, and a rank's two lanes stop overlapping".
  - `aql.cpp:3607`, on `hipMemset`: the same, "every kernel pays a switch".
  - The kernel's MES documentation says the same: with more queues than hardware slots, the firmware preempts user
    queues "to make sure each queues get a time slice". On the 7.0 kernel the compute HQD mask leaves MES 6 slots on
    each of MEC1's pipes, so a plain count overflow is unlikely. Which queues share a pipe, and how a pipe services two
    HQDs when one is blocked in a barrier, is the firmware's business and not visible from here.
- **The other queues wait on lane 0 the same way, but briefly.**
  - The mover waits on lane 0's gate event before each move (`mover.cpp:526`). The expert prefetch rides on lane 0's
    next dispatch (`xprefetch.cpp:342-343`).
  - Their waits sit at lane 0's present. Lane 1's sit as far ahead as the host has issued: most of a step.
- **What this explains.**
  - The slow first ~45 s with `hc` would be the mover moving experts after a start. That puts a third queue with
    pending waits beside lane 0 and lane 1.
  - The "one card" and "one of two passes" pattern would be where the firmware put the queues at that start.
  - The model predicts both shapes. It cannot prove them without the microbenchmark.

## The hypotheses, ranked

| # | Hypothesis | Verdict from the code and the profile |
|---|---|---|
| 1 | **A second queue holding pending work (lane 1's blocked joins) makes the other queue's kernels late, on the card where the firmware places them badly; the ranks then convoy through each all-reduce's peer wait** (task hypothesis 3's convoy, with the queue as its cause) | **Most likely.** Accounts for every row above: per-kernel lateness on one rank, none while lane 1 is empty, the amplification in every collective with or without a read, a cost independent of the read count, and the low power. |
| 2 | Queue count alone: a fourth queue past what the card runs well, whether or not it holds work (tierexec.cpp:161) | **A close variant of 1, not ruled out.** At two ranks lane 1 exists only because of the reads: `pipe_on` is off at TP2 (`qwen4exp_fp8.cpp:931`, the fused write takes every step's all-reduce), so P and K0 never make it, and with the reads it is the card's fourth AQL queue, the case tierexec.cpp:161 measured at ~13 ms a step. Against count *alone*: the kernels that run while lane 1 is empty are not late (row 2 above). The microbenchmark's `l1-idle` and `x-base` arms decide. Either way the lane-0 form removes the queue. |
| 3 | The read's grid fills every CU, so the all-reduce or its spin cannot start (task 2) | **Unlikely.** 64 workgroups of 256 lanes is 512 waves of the card's 2048 slots (`libr4d/r4d_rows.cpp:4926`, `r4d_prefetch.hip:137`). The decode all-reduce launches 4 blocks (`nb_for`, `libr4d/r4d_ar_entry.hip:702`: 1280 words, floor 4). The lateness hits kernels that never overlap a read. At most this would cost a read's 29 µs once, not 400 µs every interval. Kept as a control arm. |
| 4 | Cross-rank ordering convoy through the lane joins, the barrier bits or a_tape_play (task 3) | **As ordering, no.** Lane 0 never waits for lane 1 inside a pass, only at the pass's end join (`ctx.cpp:1367`). In a played pass the join's record rides the GEMM's completion signal (`aql.cpp:1871`), so it adds no lane-0 packet. The convoy is real, but its cause is #1's lateness, not an ordering edge. |
| 5 | The reads touch host-resident memory and fight the all-reduce's PCIe traffic (task 1) | **Refuted.** `expert_tiered` puts every non-routed unit in VRAM (`core/place/planner.cpp:625-634`). Every target is non-routed: the connections' norms and gains and E4M3 mixing matrices, the routers, in_proj / ssm_ab / q_proj / the indexer projection, and the out projections of the trunk and of the MTP head (`declare_prefetch`). The pinned pool holds experts, the embedding and the vision tower. And 20 MiB in 29 µs is VRAM speed: over PCIe at 14-28 GB/s it would take 0.7-1.4 ms. So fix (d) is not needed. |
| 6 | The expert mover's copies (task 4) | **Not alone.** Its copies run on an SDMA engine. K0's first cell was not slow (6.82 s, as P), so the mover alone costs nothing. Its pending waits may be what makes the first ~45 s of the lane-1 form worse (#1). Tested by the `x-` arms. |

## What each GPU measurement would show, by hypothesis

| Measurement | 1: pending work on a second queue | 2: queue count | 3: CU occupancy | 4: ordering convoy | 5: host memory | 6: mover |
|---|---|---|---|---|---|---|
| `--perfarpf` l1-read vs base | slower, ~+25 µs per short kernel an iteration | slower | slower by at most the read's time | no change | no change (VRAM read) | no change |
| l1-wait (waits, no read) | **as slow as l1-read** | slow | fast | fast | fast | fast |
| l1-idle (lane 1 made, unused) | fast | **slow** | fast | fast | fast | fast |
| l1-free (reads, no wait) | some cost (a queue with work) | slow | slower | fast | - | - |
| l1-nb16 / l1-nb4 | as l1-read | as l1-read | **fast** | as l1-read | - | - |
| l1-low | maybe faster | maybe faster | faster | no change | - | - |
| l0-after (read on lane 0, ordered) | +the read's time (~10 µs) | as base | +the read's time | - | - | - |
| l0-beside (lane 0, no barrier bit) | **as base or faster** (cache gain) | as base | slower | - | - | - |
| x-base / x-l1-read (2 more queues waiting on lane 0) | x-l1-read worse than l1-read | x-base slow | - | - | - | x-base slow |
| engine `RADIANCE_PREFETCH_LANE=0` | step ≤ K0; `ar_hc_write` per call ≈ K0's in the profile | ≤ K0 | as the lane-1 form, minus the event | as the lane-1 form | as the lane-1 form | as the lane-1 form |
| engine `RADIANCE_PREFETCH_LANE=wait` | **as slow as KPh** | as slow as KPh | as K0 | as K0 | as K0 | as K0 |
| engine `RADIANCE_LANE1_PRIORITY=low` | maybe nearer K0 | maybe | nearer K0 | no change | no change | - |
| engine `RADIANCE_TUNE=prefetch:nb=4` | as KPh | as KPh | **near K0** | as KPh | as KPh | - |

## What was built

Every switch is off by default. With `RADIANCE_PREFETCH` unset no `prefetch` op is declared, so none is issued:
- the default dispatch path writes the same packets;
- the replay's new branch is never taken;
- arch_test's pinned graph and step hashes hold;
- output is byte-identical.

With the switches on, the reads still write nothing and every other op keeps its order. So the text should match K0's
at T=0, which the window checks.

| Switch (with RADIANCE_PREFETCH) | What it does | Where |
|---|---|---|
| `RADIANCE_PREFETCH_LANE=0` | **The fix the diagnosis supports.** Each read goes on lane 0 right after the all-reduce or core it sits beside. The core launches a lane-0 `prefetch` without the AQL barrier bit, so the packet processor starts it as soon as the all-reduce has launched, and the next kernel, ordered as always, waits for both. No second queue, no event between queues. A read longer than its all-reduce delays the next kernel by the difference: `RADIANCE_PREFETCH_MB` caps it. | `arch/common/rad_arch.h` `prefetch_lane` / `prefetch_after` (684, 742); call sites in `qwen4exp_fp8.cpp` `step_serial`, `rad_block_gdn_fp8.h`, `rad_block_attn_gated_fp8.h`, `rad_block_mtp_hc.h`; `core/runtime/issue.cpp` (the beside launch); `core/device/aql.cpp` `dispatch` (the bit, with guards) and `kFenceBeside`; `core/runtime/ctx.cpp` `haz_mark` (a played pass keeps it beside) |
| `RADIANCE_PREFETCH_LANE=wait` | Diagnostic: lane 1 takes each read's join and no read. If this is as slow as `hc`, the queue's waits are the cause, not the reads. | `prefetch_beside` |
| `RADIANCE_LANE1_PRIORITY=low` | Fix (a) as a priority, not a third lane. Under the diagnosis a third queue would be worse. Lane 1 is made at `HSA_AMD_QUEUE_PRIORITY_LOW`, which the runtime documents as dispatch and wavefront scheduling priority. It also covers a pipelined prefill's all-reduces on that lane. | `ctx.cpp` `lane_init` (869-878), `aql.cpp` `a_stream_create` |
| `RADIANCE_TUNE=prefetch:nb=16` / `nb=4` | Fix (b) as a control for hypothesis 3. The `nb` axis gains 8 and 4. | `libr4d/r4d_rows.cpp:4926` |
| (d) skip non-VRAM reads | **Not built**: every target is VRAM-resident by placement (hypothesis 5). | - |

**How the lane-0 read stays correct.** It is new core behaviour, so it is guarded three ways.

- **Live.** `rad_dev_dispatch_beside(1)` before the launch and `(0)` after it. The AQL backend turns the request into
  `kFenceBeside` on that one dispatch. It keeps the barrier bit whenever:
  - a ride needs the dispatch's completion to cover everything before it;
  - the packet takes a system-scope acquire;
  - the packet before it is a barrier (an event);
  - or more than `kTapeOverlapRun` such dispatches would sit in a row, which `kReserveMargin` bounds.
- **Played.** `haz_mark` lets the read's dispatch join whatever is in flight, opaque or not, without reordering anything.
  The next dispatch is judged against the all-reduce as before, so it stays ordered.
- **Tape audits.** The tape keeps the flag in the record, so recordings that disagree on it differ.
- **Tests.**
  - `runtime_test`'s new case runs a late writer, a lane-0 `prefetch` and a reader of the writer's output, recorded and
    played. The reader must see the written value every round, and on a card the played pass must leave exactly the
    read unordered. It runs on a card as `runtime_test_card`.
  - arch_test pins where every read goes.

## The microbenchmark: `r4d_selftest --perfarpf [iters] [MB] [short] [extra]`

Two cards, one thread per card, HIP streams. Each iteration is shaped like the decode chain at one user:
- `short` short kernels, 8 by default;
- a cold 8 MiB weight stream, from a 192 MiB pool, standing in for the GEMM;
- `ar_hc_write_host` at M 4, n 2560, hc 4, through pinned host memory (`--p2p off`);
- the read: `MB` of the next iteration's weight, 6.7 MB by default.

The arms are those in the table above. Each runs on both cards at once. It reports:
- each rank's iteration time and its change against `base`;
- the spread of the run's tenths, which shows a mode switching mid-run;
- a bracketed run's all-reduce, GEMM, short-kernel and read times, which is how `--profile-ops` sees them;
- a `RESULT arpf REPRODUCED` line when the lane-1 reads cost more than 10 %.

It skips cleanly with fewer than two gfx1201 devices. The `l0-beside` arm uses
`r4d_selftest_prefetch_any_order` (`libr4d/r4d_prefetch.hip`), the same read launched through HIP with
`hipExtAnyOrderLaunch`. The engine never calls it.

Caveats:
- HIP's runtime is not the engine's backend. Its waits are its own barrier packets.
- It multiplexes streams onto `GPU_MAX_HW_QUEUES` (4 by default) beside the null stream's queue, so run it with
  `GPU_MAX_HW_QUEUES=8`, and once with it unset.
- The engine arms below are the decisive test.

## The GPU window

Off-GPU first. Build the images:
- `mainlobe/build-image.sh -r mainlobe/arpf2 -T arpf2` for the runtime;
- `mainlobe/build-image.sh -r mainlobe/arpf2 -T arpf2-build --target build` for r4d_selftest and the card tests.

The window commands are listed at the end of WORKLOG.md's arpf2 section and run as `mainlobe/gpu-tests.sh pf2-bench`
and `pf2-ab` (then `pf2-profile`). Pass criteria:

1. **The microbenchmark.**
   - `l1-read` reproduces: more than +10 %, with the short kernels late on at least one rank.
   - `l1-wait` versus `l1-idle` versus `l1-nb4` separates hypotheses 1, 2 and 3.
   - `l0-beside` is at or below `base`. If `l0-beside` matches `l0-after`, the any-order dispatch is not overlapping on
     this firmware, and the engine's lane-0 form would only add the reads' time.
2. **The card tests.** `runtime_test_card` passes, including the new case. `device_test_card` passes.
3. **The engine.** Every arm's T=0 texts match K0's. Then:
   - `RADIANCE_PREFETCH=hc RADIANCE_PREFETCH_LANE=0` and `=1 …LANE=0` run at or below K0's step time at 1-4 users,
     with the gain expected at 1 user being ~1 ms a step from the cache;
   - 8 x 58K is at K0's;
   - under `--profile-ops`, `ar_hc_write` is near K0's ~14-20 µs a call on both ranks and no rank's small kernels are
     late.
   - The `wait` arm should be as slow as `hc` was, which confirms the mechanism.

## Risks

- **The any-order dispatch may not overlap on this firmware.** If the CP serialises it anyway, the lane-0 form costs
  the reads' time, ~10 µs for `hc` × 97 a step ≈ 1 ms, roughly what they save. The microbenchmark's `l0-after` /
  `l0-beside` pair measures exactly this, before any engine arm.
- **Longer reads.** `in` reads 20 MiB, ~30 µs, against an all-reduce of ~15-30 µs, so it delays the next kernel. The
  arm with `RADIANCE_PREFETCH_MB=8` bounds that.
- **The replay's new branch is new core logic.** It cannot change values, since the read writes nothing. The real risk
  is a *later* op starting early, which the runtime case targets. It runs only where a lane-0 `prefetch` is issued:
  only under `RADIANCE_PREFETCH_LANE=0`.
- **The mode variability is not understood.** Arms can land in either mode at a start. Run two passes, reversed, and
  read the tenths' spread.
- **`RADIANCE_LANE1_PRIORITY=low`** also slows a pipelined prefill's all-reduces on lane 1 if the priority bites. It is
  opt-in and read only when the lane is made.
