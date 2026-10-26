# Radiance MAINLOBE: what we learnt (2026-10-21 to 2026-10-23)

Serving Qwen3.8-Flash-Next (125B-A6B MoE) as the OrcaRouter "Uncensored" fine-tune on one box: 2x AMD Radeon AI PRO R9700
(gfx1201, 32 GB each, 240 W cap) plus an RTX 3090 kept free for other work, 247 GB RAM. The box had been an RTX 3090 +
3080 Ti on Strata (CUDA). Day-by-day detail is in [WORKLOG.md](WORKLOG.md) and `$ML_RESULTS/`.

Names used throughout:
- **Radiance ORCA**: stock Radiance 1.10.0 + StillDeadcode's Orca `.rad` + our production flags. The baseline.
- **Radiance MAINLOBE**: this fork (sampled drafts + the history-pass mask fix) + our own Orca-calibrated container, **R0**.
- **RefEngine**: W4A8 RDNA4 build of the original (censored) Qwen weights on its closed native worker, in a 262K +
  MTP config we derived from its own JSON configs.

## Where it ended up

| | Strata, old 3090 + 3080 Ti | Radiance ORCA | **MAINLOBE R0 (production)** | RefEngine 262K + drafts |
|---|---|---|---|---|
| 1 / 2 / 4 / 8 users, total tok/s | 63 / 61 / 69 / - | 149-157 / 240 / 317-323 / 428-435 | **162 / 229 / 338 / 471** | 179 / 296 / 401 / 532 |
| Same prompt, 8 users, T=1: story / code | - | 477-558 / 650-690 | **610-630 / 833** | 652 / 822 |
| Prompt reading 2K / 17.6K / 29K tok/s | 873 / 2,047 / 2,614 | 4,120 / 4,593 / 4,774 | **4,003 / 6,002 / 5,892** | 4,565 / 5,434 / 5,371 |
| Decode after 29K / 87K context | - | 141 / 163 | **164 / 170** | 210 / 204 |
| KV tokens across all streams at 262K | - | 1.03M | **2.10M (8 x 262K)** | ~461K |
| Idle 145K-token session, next turn's first token | - | ~25 s (re-read) | **0.23-0.42 s** | - |
| KL vs bf16 Orca | - | 0.0218 | **0.0204** | n/a (other weights) |
| Claude Code agent test, hidden tests | - | 262/264 | **264/264** | 0/6 sessions finished in its 98K mode |
| Refusals (400 harmful / 200 borderline) | - | 0 % / 0 % | **0 % / 0 %** | refuses |

## Hardware and platform

- **The 240 W cap binds.** Under load the cards sit at 222-251 W, 100 % busy, ~2.9 GHz. 300 W is headroom if the cooling
  allows it.
- **One R9700 is on a Gen4 x8 root port** (14.5 GB/s probed vs 28.8 on the x16 card). It costs prompt reading and expert
  streaming, not decode.
- **ROCm IPC on the in-kernel amdgpu needs `HSA_ENABLE_IPC_MODE_LEGACY=0`.** Without it `hipIpcGetMemHandle` fails, and with it
  every multi-process engine (RCCL, vLLM, RefEngine) works. No DKMS driver needed.
- **Snap Docker** can't read `/storage`, and `--device /dev/dri` passes only the first render node: pass each R9700's
  renderD/card node by PCI path.
- **bf16 bigger than RAM streams from disk** at ~55-90 tok/s. Fine for a one-off reference, useless for calibration.
- Check `cat /sys/module/amdgpu/parameters/cwsr_enable` is 1 (Radiance's GPU hang guide).

## Engines

- **Strata (HIP build) works on gfx1201** at ~70 tok/s story / 90 code (bandwidth-bound, the two stages take turns, each card
  ~50 % busy). Radiance on the same model and cards is 2-3.5x faster and replaced it.
- **Radiance** (C++/HIP, TP2, `expert_tiered`): every pool is set explicitly, and the startup log tells you what each flag
  bought. Read the `VRAM budget` and `kv:` lines after any change.
- **RefEngine's native worker is fast but closed.** Its shipped fast mode is 98K-only; its shipped 262K mode drops the drafts and
  is slow. A 262K + MTP config derived from its own kv-spec / kv-meta JSON works, but its pool is ~461K tokens across all
  streams, and the weights are the original censored Qwen. It also has API gaps (Claude Code's effort "high" is a 400).

## Where a decode step goes (Phase 0, `--profile-ops`)

- **Host overhead is under 0.5 ms a step.** The gap to RefEngine is GPU kernels, not launches.
- Shares of a Radiance step: trunk int8 projections 18-24 %, routed experts 21-33 % (grows with batch), `hc_read`
  (hyper-connection mixing, ~97 tiny latency-bound calls a step) 14-16 %, all-reduces ~8 %.
- **RefEngine's single-user lead is step time** (~10.3-10.8 vs ~14.4-16.2 ms). Both drafters accept equally well at T=0.

## Speculative decoding

- **"Acceptance falls with load" was two problems:**
  1. Greedy drafts verified against sampled targets at T=1. Fixed by **Tier 1a, sampled drafts** with q-aware rejection
     sampling (accept min(1, p/q), resample from (p-q)+): +4-9 % on sampled traffic, T=0 output byte-identical.
  2. **A real bug:** the first draft (history) pass masked attention by row index, so it read stale key slots past the row's
     real position. With the fix (`RADIANCE_ML_HIST_MASK=1`) pos-0 acceptance stays 0.72 -> 0.73 from 1 to 8 users instead
     of 0.72 -> 0.52, and 8-user sampled throughput rises 13-25 % to RefEngine's level. `--deterministic` also removed the drop,
     which confirmed the cause, but runs at 1/4 speed.
- **No gain, not used:** `--tp-wire exact` (-12 %), `--tp-wire-min-kb`, `--draft-window adaptive`, 2 or 4 drafts (3 is
  best), and fusing the all-reduce with the hc write (`--fused-hc-ar`, Tier 1b+1c): Radiance already fuses most of it and
  `hc_read` can't fold in.
- **`--p2p off`** (workaround for upstream's multi-hour freeze, #151) costs nothing measurable.

## Prompt reading

- **`--prefill-span 2` with `--max-num-batched-tokens 4096`**: +22-24 % at 17-29K, +41 % at 174K (27.7 s vs 39.1), -5 % at
  2K. Put the nonce at the start of benchmark prompts, or the prefix cache inflates prefill numbers.
- **Several prompts at once read only two at a time.** Every shared step is planned at mnbt - (span - 1) x 2048 = 2048 tokens,
  and a shared chunk keeps >= 1024, so 8 x 58K read at ~3,800 tok/s together against ~5,900 for one alone.
  `--max-num-batched-tokens 6144` (shared 4096) gives +35-40 % concurrent reading at -3-6 % for a lone 17-29K prompt and 7 %
  less KV. 8192 halves lone reading (the stager's smallest pass becomes 4096), and 10240 is refused for this architecture.
  `--busy-prefill-chunk off` only reorders. Not deployed yet.
- **Workers already answering drop to ~26-32 tok/s** while two long prompts are read beside them (~85 otherwise). Next to try:
  `--prefill-interleave N`.

## Context headroom

- **`--host-pool-mib` is the KV lever.** Moving cold experts to pinned RAM gives their VRAM to the KV cache MiB for MiB, and on
  this box costs no measurable speed: 12 -> 16 -> 20 GiB a card took the pool 1.03M -> 1.58M -> 2.10M tokens, which backs
  all 8 sequences at 262K.
- **Narrower KV layouts cost quality on Flash-Next:** `fp8_v4` KL +19 %, `k6_v4` +22 % vs fp8 (both significant, both worse
  than the ORCA container), though needles 6/6 and reasoning 5/5. The QSA indexer's own key cache doesn't shrink, so they
  give +24 % / +38 % tokens, not the advertised +28 / +46 %.
- **The prefix host tier matters most for agents.** At 4 GiB it holds ~287K tokens (about one long conversation), so 8 agent
  sessions of ~145K re-read everything every turn (25 s). At 24 GiB (1.72M tokens, +20 GB RAM) the next turn starts in
  0.23-0.42 s. Production had a 16 % prefix hit rate and 130K evictions an hour before the change.
- **An oversubscribed pool queues, it doesn't fail.** 8 x 203K at once all completed with no pre-emption. The wait is prompt
  reading, not KV.

## Calibration (Tier 2, the R0 container)

- **The ORCA container was calibrated on the original Qwen** and is weakest exactly where Orca is used: agentic content had 3x
  the average KL.
- **Record calibration statistics on a quantised container** (Radiance's documented "convert, serve, calibrate, convert again"
  route): 755 tok/s on RTN-np vs ~55 on streamed bf16, 1.6 h instead of ~20 h. 4.38M tokens -> 24,768 Gram files.
- **R0 = GPTQ from the bf16 Orca weights against Orca's own Grams**, with 26 Orca-derived protected experts (the ORCA container
  had 10 in total, not per layer). KL 0.0218 -> 0.0204, better in all 6 categories, agentic 0.061 -> 0.057. Plain rounding
  (RTN-np) scores 0.0244, which shows the calibration earns it.
- **MTP-layer GPTQ (R1)** keeps quality but runs +50-90 % slower per step at T=1. Unexplained; not used.
- **Gates for any container:** paired KL vs bf16 with bootstrap CIs (100,405 assistant tokens), refusal retention (400 + 200,
  matched by ID and phrase), needles to 247K, RULER, reasoning / tool spot checks, 6 Claude Code runs with 264 hidden tests.

## Quality findings

- **The uncensoring holds:** 0 % refusals on both containers, and Orca matches the original Qwen as a coding agent
  (262-264/264). The "Orca stops early" warning didn't reproduce.
- **RefEngine's agent results were cut short.** All 6 runs in its 98K mode ended in HTTP 400 when Claude Code's 32K output
  reservation plus ~66K of conversation passed 98,304 tokens, so its "2x faster" wall times and 259/264 came from unfinished
  sessions. Output speed over a whole session was about equal: RefEngine 129-181 tok/s, R0 135-162 (prefix cache and faster long
  reads cancel its decode lead).
- `quality.py` marks a correct but verbose "Yes, ..." wrong on one item; re-asking gives "Yes."

## Process

- **Measure throughput in the first 10 minutes** before committing a long window: an estimate was 5x off once (bf16
  recording).
- **Never chain runners on a generic log word.** A `grep 'DONE$'` matched another script's line, and its cleanup killed a live
  recording. Use unique end markers (`W2C-FINISHED`, `CTXWIN-FINISHED`).
- **Bash reads a script as it runs,** so don't edit a launcher a waiting process is running: kill it and let systemd start it
  fresh.
- **`pkill -f PATTERN` can match its own shell:** kill by PID or use a `[x]` bracket.
- **Hold production with files inside a flag directory,** so a finishing script can't release a window another one still needs.
- **Restore production on any exit with a trap.**
- **Keep the agent test's own transcripts out of calibration data.**

## Live context budget (the 2026-10-24 window, `$ML_RESULTS/livekv/RESULTS.md`)

- **8 live 232K streams run at 201 tok/s total (25 a stream) on production, and 231 with the vision tower in RAM.**
  - That's far better than the 45 the 2026-10-23 model predicted. Routing is skewed enough that 88-91 % of routed picks hit VRAM even when only a third of the expert bytes fit.
  - Absolute numbers come from copy-heavy summaries at ~3 tokens a step a stream; prose is roughly ×0.75.
- **The knee is about 1M live tokens.**
  - Below it, total throughput grows with streams: 4 x 232K 360, 8 x 116K 528.
  - Past it, the step goes link-bound: 122 ms, 16 GB/s of zero-copy expert reads.
  - At equal live tokens, more and shorter streams give more total throughput, and fewer and longer ones give faster streams.
- **Past the knee, queue rather than run everything.** 4 slots finish 8 x 232K in 25 s against 42-47 s with 8 slots, and both median and worst latency improve. Below the knee, 4 slots lose (6 x 145K: 19 s vs 14.5 s). So admit by live KV, not by a static `--max-num-seqs`.
- **Past the knee, drafts cost more than they give.** At 8 x 232K, no drafts runs 260 tok/s against 231 with 3 drafts (8 rows a step instead of 32: 96.5 % hits, 31 ms steps). At 4 x 232K, 3 drafts win by 74 %. Draft depth should follow live load.
- **Smaller findings:**
  - `--vision-tower-placement ram` is a free 0.86 GiB a card of experts.
  - `--prefill-interleave 2` barely helps decoders (+5 %) and slows agent turns.
  - `--checkpoint-slots 160` shows no effect: the `store_full` evictions in agent replay are stale sessions.
- **RefEngine, at equal acceptance, runs 20-30 % shorter steps at every depth up to its pool limit, and its 4-row verify costs it only +2.7 ms.**
  - Its lead is kernel time. Its 461K / 676K pools can't hold 8 x 232K.
  - pc-rc1's native prefix cache works (87K warm TTFT 0.69 s), but it runs without MTP, at about half speed.

## Window 2 (2026-10-24 evening, `$ML_RESULTS/livekv2/RESULTS.md`)

- **sd2 and sd3 are at parity.** Two alternated repeats each, both with the vision tower in RAM: 232K N=1/2, 116K N=4 and
  1-user speed all within run-to-run spread, and T=0 identical. Window 1's low-N dip on Q came from Q's other flags.
- **`--live-kv-admit 1000000` (image sd4) matches the best static policy at both shapes.**
  - 8 x 232K arriving together finish in 25.0 s (all at once: 42.6 s; static 4 slots: 25.2 s).
  - 6 x 145K finish in 14.4 s (8 slots: 14.5 s; static 4 slots: 19.0 s).
- **`--draft-live-kv` keeps the drafter's history pass, and that pass costs ~7 ms a step at 8 x 232K.** So it lost to both
  3 drafts and no drafter: 210 vs 231 / 260 tok/s. Off.

## Profiling on this stack (2026-10-25)

- **rocprofv3 can't be used on Radiance here yet.** Launched under rocprofv3 (`--kernel-trace`, with or without memory-copy
  tracing, with or without `HSA_ENABLE_IPC_MODE_LEGACY=0`), the server dies in the all-reduce setup (`ar_ipc_alloc threw: hip:
  invalid argument`, then a GPU memory fault). Attach mode needs the target started with `ROCP_TOOL_ATTACH=1`, and that alone
  hung Radiance's AQL queue on device 0 (no queue advance; the attach then failed with status 5). The same server without
  either starts fine.
- **A GPU timeline needs another route:** HSA queue profiling, i.e. dispatch start/end from the completion signals, inside the
  AQL backend. Until then, judge kernel work by A/B step time.
- **Process lesson:** bash defers a trap until the foreground child exits. A window script must run anything long (loads,
  `docker stop -t 300` of a hung container) as `cmd & CHILD=$!; wait`, so that an abort reaches the trap at once. The prof3
  abort waited on a `docker stop` of a hung server and cost ~17 min of production. To recover, `docker kill` the test
  container.

## Kernel window 1 (2026-10-25, `$ML_RESULTS/kern1/RESULTS.md`)

- **rowkern is exact and at parity.** T=0 texts are byte-identical, and the GPU selftest passes the cliff cases. Step time is
  a median −0.5 % against sd4 (range −1.4 to +0.4 %), as its estimate said: ~0.05 ms a step, plus the rare cliff shapes.
- **The emulator does not prove a kernel safe on gfx1201.** hc_read in one launch was byte-identical on 62 emulator
  cases and on the card at M=1-7, then raised a hardware exception at M=8, its first tiled shape
  (`hc_one_tile_kernel<32, true>`, 0x1016). Run `r4d_selftest --case <row>` on a card before any engine arm turns a new
  kernel on. A faulting row stays in its own child process, so the rest of the catalogue still runs.
- **Weight reads on lane 1 make the all-reduces ~30x slower.**
  - With `RADIANCE_PREFETCH=1`, `ar_hc_write` and `ar_gather_hc_write` went from 14-17 µs to 440-456 µs a call.
  - The reads themselves cost 29 µs and did speed up the trunk GEMMs: 18.1 → 13.4 µs and 23.9 → 15.0 µs a call.
  - At 8 x 58K the step grew 43 %, even though only the MTP head's passes read there. With `=hc`, steps run 2-2.5x slower
    for ~45 s after a start, and there is no gain after that.
  - The mechanism is open (`mainlobe/arpf2`). Lane 1 is created at normal priority, so it is not queue priority.
- **Batched T=0 output is not reproducible on the same engine.** Eight prompts sent at once differ run to run in 6-7 of 8
  texts (P-2 vs P-1), because arrival timing changes batch composition. Kernel exactness is judged on prompts sent alone,
  which match across every arm.
- **One T=1 speed cell can be 5-14 % off** (upward outliers, e.g. 17.22 vs 15.88 ms). Two passes in reverse order, judged
  on the faster pass, give a median spread of 0.9 %. Fixed-prompt T=0 cells (`port/t0fixed.py`) should do better: the
  same tokens means the same expert hits.
- **Memory on this host now limits restarts.**
  - `/tmp` is tmpfs. It held 69 GB that is not ours (41 GB `/tmp/pytest-of-user`), and swap was full.
  - So the 122 GB container no longer stays in the page cache across engine restarts.
  - A cold start re-reads ~54 GB: the n-gram copy took 162 s against 16 s, and an arm took ~6 min to start against ~1.
    Production's own restart after the window took ~6 min.
- **RefEngine's lead is unchanged in the same window:** steps 14-32 % shorter at equal acceptance (1 user −28 % story / −29 %
  code; 8 users −16 % / −14 %).
- **Where a 1-user step goes** (`--profile-ops`, kern1 defaults):

  | Op | Share |
  |---|---|
  | moe_gemm_q | 21 % |
  | trunk gemm_nt_q | 17 % |
  | out projection | 6 % |
  | hc_read | 15.5 % (31.6 µs a call) |
  | reducing writes | 8 % |
  | router | 3.6 % |

## Kernel window A (2026-10-25, `$ML_RESULTS/kern4/RESULTS.md`)

- **Measure kernels with fixed-prompt T=0 cells** (`port/t0fixed.py`): the same tokens and expert hits in every arm.
  - At 1 user, run to run is 0.2 %, and a repeat 20 minutes later lands within 0.1 %, against 5-14 % for one T=1 cell.
  - Run 0 is a warm-up. At 4 users one warm-up was not enough once: the expert tier was still taking in that prompt's
    experts.
- **Drafting (`RADIANCE_DRAFT_SELECT`, `RADIANCE_VERIFY_FAST`, `sample_topk:sel=1`) and the fused routed block
  (`RADIANCE_MOE_FUSED`) each take ~1 %.** Together that is −2.5 to −3.6 % against sd4 and −7 % at 8 x 58K, T=0
  byte-identical.
- **Microbenchmarks overstate engine gains.** The fused routed block was −20 to −36 % per layer back to back, warm,
  and ~1 % in the engine. hc_read in one launch was −11 to −20 % at M ≥ 8 and +5.5 % at 1 user, where the verify is
  4 rows. Its per-row form is slower at M=4, and `upw` 4 (the default) is its worst setting.
- **A queue blocked on a barrier slows every other queue ~5x on this stack** (`--perfarpf`: lane 1 only waiting,
  +474 %). That was the prefetch convoy. Never leave a second lane waiting on joins across a step.
  - Prefetch reads on lane 0 remove the convoy, but at 1 user they still cost +3 %, so no gain.
- **The decode step is kernel-bound.** The timeline gives 14.5 ms of kernel time in a ~15.1 ms step at 1 user and
  ~1,190 kernels a step. RefEngine's lead is in kernel time and bytes, not launches.
  - A per-packet timeline signal inflates the gaps (18.1 ms spans), so trust busy time and not idle time.
- **Retracted (window B): "two skinny GEMMs take ~2.2 ms a 1-user step".** The per-op table sums each kernel's own
  duration, and played decode passes overlap independent dispatches. `gemm_nt` bf16 N=48 (`ssm_ab`) runs beside the
  N=8192 in_proj and ends 3 µs after it; attention k/v run beside q. Neither is on the critical path.
  - `rad-tune` found 6 µs variants for the N=48 shape in isolation, and the engine's step did not move.
  - Rank ops by exclusive (critical-path) time, never by summed kernel time.
- **A rad-tune cache (20 rows, about a minute to make) changes no decode step time here.** It does change T=0 text,
  deterministically (another split-K rounds differently). Production keeps no cache.
- **INT6 RTN fails the KL gate:** R0 0.02039 → 0.02698, paired +0.00659 [+0.00534, +0.00798] against a +0.003 budget,
  worst in agentic and long text. The trunk's Grams are recorded (168 files, 1.0M tokens, 7 min) for the GPTQ
  variant.
- **INT6 (RTN) container:**
  - −3 to −5 % ms/step at 1-4 users and ~0 at 8 users verifying 32 rows.
  - The tiled i6a8 prefill GEMM is 18-19 % slower than int8 at M=2048.
  - Acceptance moves with the changed text, so judge it over many prompts after the KL gate.

## Conversion speed (2026-10-25)

- **The build image has no OpenBLAS (`LQ_OPENBLAS-NOTFOUND`).** So libquant's GPTQ factorises each trunk Hessian with
  the single-threaded reference loops (`chol_*_loop`, `inv_from_chol_loop`, O(K³) in doubles).
  - The INT6 GPTQ conversion ran ~7-10 min a weight on one core: ~10-15 h for 96 weights. OMP_NUM_THREADS did not
    help, because the parallel sections are tiny.
  - `radiance-mainlobe:kern4-convert` (`$ML_DATA/convimg/Dockerfile`) is kern4-build plus `libopenblas-dev`,
    with libquant rebuilt (`RAD_LQ_LAPACK`). The same conversion took **7 min 23 s** on ~45 cores (`CPUS=60`).
  - The per-weight GPTQ errors are identical, and quant_algo_test passes on the LAPACK path.
- **Use the convert image for any GPTQ conversion.** To make it permanent, add OpenBLAS to the Dockerfile's build
  stage, and the runtime library to the runtime stage if that stage ships libquant.

## hc_read on the card (2026-10-25, `$ML_RESULTS/hcfast/RESULTS.md`)

- **A design model is not a measurement.** The hcfast "fast per-row form" was modelled at ~15 µs per 4-row read.
  The card took 45.7 µs (split launches: 33.2). Engine steps at 1 user got 22 % slower.
  - It was byte-identical: 120/120 cases, every T=0 pairing identical.
  - Run `--perfhc1` on a card before building engine arms on top of a new hc_read form.
- **Fastest hc_read form per row count, measured:**
  - M ≤ 2: one launch with upw 2 (−8 % at M=1);
  - M=4 and M=6: the split launches;
  - M ≥ 8: the one-launch tiles (−13 to −20 %).
  - The engine effect of the best table is small (~−0.6 % at 8 users).
- **INT6 GPTQ (R0-I6G):** KL +0.00176, a pass, with agentic +0.0045. Step time −3.6 to −7.6 % against R0 on the same
  engine. Prompt reading +4 %: the tiled i6a8 GEMM's microbenchmark loss does not show end to end. The promotion
  gates were run 2026-10-25 evening.

## Reading timelines (2026-10-25)

- **Don't infer a block from an op's shape label.** The `moe_gemm_q ... n_expert=510` rows were nine trunk layers that
  keep two experts plain, not the MTP head. The head (blk.48) shows as `n_expert=512` with critpath.py's `[draft]`
  tag, and its routed experts cost only 0.13 ms (1 user) and 0.45 ms (8 users) a step.
  - The `RADIANCE_MTP_TOPK` knob (`mainlobe/mtpk`) can therefore save ≤ 0.9 %.
  - Attribute by the record's step pass and weight name (the timeline JSONL carries `w` and the pass), not by the
    shape string.

## Combined window and late norm (2026-10-25 evening, `$ML_RESULTS/combo/RESULTS.md`)

- **`RADIANCE_HC_AUTO=1` (the measured table) is exact and small.** T=0 is identical to production. It is −0.5 to −1.2 %
  at 4-8 users (−0.6 to −1.9 % on I6G) and 0 at 1 user.
- **The late norm (`RADIANCE_HC_LATE_NORM`), split launches:** −5 to −7 µs a read at 1-6 rows (−16 to −31 %), and
  −1.4 to −1.9 % per 1-user step in the engine.
  - Its one-launch tiles were neutral in `--perfhc1` but 2-4 % slower in the engine at 16-32 rows.
  - The cause, from the code: role R carried a 64-bit division per K chunk and 2.5x the scalar code. `--perfhc1` repeats
    one kernel back to back, so the instruction cache stays warm; in the engine every read refetches that code.
  - **A back-to-back microbenchmark does not price instruction fetch. Count a kernel's instructions too.**
- **KL resolution:** a paired KL run over the 296 documents has a CI about ±0.0013 wide. A bound tighter than about 0.001
  can't be shown, so set gate bounds the data can resolve. The late norm: −0.00055 [−0.00194, +0.00058] against a
  +0.0005 rule.
- **The verify is row-invariant.** With the MTP head's top-k at 6, T=0 texts sent alone stayed identical though the drafts
  changed. The top-k knob itself nets −0.66 % (shorter steps, lower acceptance) and stays off.
- **Process:**
  - **Run window scripts from a frozen worktree.** An agent committed a new `gpu-tests.sh` into the worktree a window was
    executing; bash read shifted bytes after the `case` and exited 1. Use `git worktree add --detach .../run-<name> <sha>`.
  - Batched T=0 cells scatter ±2 % run to run (a stalled run reaches +26-31 %), and the default arms stall too. Gate on the
    1-user cells and the multi-user mean, not on the worst single cell.

## ar2 and moe2 (2026-10-26 night, `$ML_RESULTS/ar2/RESULTS.md`, `.../moe2/RESULTS.md`)

- **`RADIANCE_AR_ONEREAD=1`** (one read of the peer's message, all loads in flight) is exact on the card.
  - ar_hc_write: −7 % at 1 and 4 users, −16 % at 8 (the wht6 wire).
  - The step: −0.3 to −0.5 % at 1-4 users, −1.2 % at 8. Small, because a call is mostly launch, flag and the wait for
    the slower rank.
- **Persistent expert grids (`RADIANCE_MOE_PERSIST`) lost in the engine** though `--perfmoe2` showed −4 to −7 % (round 1).
  - **Corrected in round 2: nothing was starved.** The bf16 plain-expert GEMM's "0.30 → 1.51 ms" was its dispatch-to-end
    time. Under the 288-workgroup grid it is dispatched at once and waits for a free slot, and critpath.py's split of
    overlapping intervals moved ~0.8 ms of attribution from the experts to it. The real slowdown was elsewhere:
    - In the 11 layers with protected experts, a serial five-kernel chain sits between moe_dec_up and moe_dec_down. It
      costs 0.34 / 0.45 / 0.47 ms a step at 1 / 4 / 8 users, mostly launch gaps.
    - The persistent down's four-column-tile items left the card idle in the last round.
  - **The fix:** `RADIANCE_MOE_PROT=1` puts that chain in one launch beside the up. Window moe3, with `PERSIST=2`: −1.0 %
    at 1 user, about −0.5 % at 4-8 users, exact. Deployed 2026-10-26.
  - **Lesson:** an op's own (dispatch-to-end) time is not its cost once dispatch order changes. Measure the block's
    critical path (`mainlobe/moeblock.py`: router end to block end, by layer kind).
  - Code size remains a suspect for the persistent forms, because `--perfmoe2` runs them warm.
- **Distinct experts a routed dispatch** (from /stats `experts.routed / experts.dispatches`): 25-27 / 62-70 / 87-109 at
  1/4/8 users, about half of independent top-10 picks.
- **Don't build images during a speed window.** The ar2 window ran beside the moe2 image builds; its later arms drifted
  slower by ~1-3 %.

## Deployed and measured (2026-10-26 morning, `$ML_RESULTS/speedtest2/RESULTS.md`)

- **Production:** image combo3 (ar2 + moe2 round 2 on hcnorm2's code) and the R0-I6G container.
  - Switches: KALL + `RADIANCE_HC_AUTO=1` + `RADIANCE_HC_LATE_NORM=1` + `RADIANCE_AR_ONEREAD=1` + `RADIANCE_MOE_PROT=1` +
    `RADIANCE_MOE_PERSIST=2`.
  - Live T=0 is byte-identical to the late-norm production. Code at 1 user: 13.47 ms/step (10-25 morning: 14.74).
- **The same harness as 10-25, T=1 tok/s:**
  - Against ORCA: +9 to +31 %; 8 x 58K 716.6 against 599.9.
  - Against RefEngine: level at 8 users (+0.3 / +1.2 %), −5 to −9 % at 1-4 users (10-25: −14 to −17 %).
- **Effective step time** (tokens a step x users / tok/s, the same formula for both): RefEngine 9-10 % shorter at 1 user,
  7-8 % at 4, and ours shorter at 8. RefEngine's reported step is GPU-only; it adds 1.8-3.5 ms a step of host work.

## A decode switch slowed prompt reading (2026-10-26, `$ML_RESULTS/pfbisect/RESULTS.md`)

- **`RADIANCE_MOE_FUSED`** (KALL's fused routed decode passes, in production from 2026-10-25 13:03) makes lone prompts
  read 11-27 % slower (17K 5,766 → 4,280 tok/s; 87K context 5,977 → 4,391), though it only declares ops for steps of
  ≤ 32 tokens.
  - Found by bisect: production images on R0 with no switches (all ~5,700), then the switches (KALL alone slow), then
    KALL's four alone.
  - Lead: shared weight tables (`core/runtime/issue.cpp`) against the prefill staging. `mainlobe/fusefix` investigates.
- **Every switch must be checked on prompt reading as well as decode**, even one documented as decode-only.
  - Cells: port/tools/prefill.py and deepdecode.py.
  - KALL's window checked decode, T=0 and 8 x 58K live (where decode dominates). It missed −25 % on a lone long prompt.
  - The INT6 suspicion was wrong, and checking the R0 container on the same engine took ten minutes.
- **Concurrent-reading cells (`longconc oversub`) vary ±10 % between windows** (3,574 vs 4,109 for the same config).
  Compare them within one window, with replicates.

## Fixed, deployed, measured (2026-10-26 afternoon)

- **The MOE_FUSED prompt-reading bug** (`mainlobe/fusefix` @d30d602, deployed 13:29).
  - The cause: the prefill stager spanned a layer by every declared op. The fused decode ops are declared last and never
    issued on prompt steps, so no layer was released, the staging ring held the first layers, and the rest read experts
    over PCIe.
  - The fix: `rad_op_alternate()`. Lone prompts +22-33 %, 87K context +41 %, decode unchanged, T=0 identical
    (`port/fixval/RESULTS.md`).
  - The contract: any new op that stands in for a layer's expert ops must be marked an alternate. arch_test checks it.
- **Speed test 3** (`port/speedtest3/RESULTS.md`): production against ORCA +8 to +29 %, against R0 (sd4) +6 to +17 %,
  against RefEngine level at 8 users and −5 to −9 % at 1-4.
- **The handoff with everything to pick up from:** `$ML_RESULTS/HANDOFF.md`.

## Backlog

- Draft-off v2: skip the history pass too, and measure acceptance after resume. v1 (`--draft-live-kv`, which keeps the history
  pass) lost: 210 vs 231 tok/s at 8 x 232K. Low priority while `--live-kv-admit` holds the live context near 1M.

- `--max-num-batched-tokens 6144` and `--prefill-interleave` for concurrent prompt reading.
- The R1 T=1 slow path.
- `hc_read` (14-16 % of a step): the one-launch form needs its M>=8 fault fixed (`mainlobe/hcfix`).
- INT6 trunk (`mainlobe/int6`, in kern2: conversion and KL gate pending), MALL prefetch (`mainlobe/arpf2`), mixed 3-bit experts.
- MTP distillation on the 3090.
- 300 W cap.
