# A GPU kernel timeline (MAINLOBE, branch `mainlobe/timeline`)

The question: how much of a decode step is the card idle between dependent kernel launches, and how
much is kernel time? Our step is about 20-30 % longer than RefEngine's at equal speculative acceptance.
A step issues ~1,100 kernels a card, and RDNA4 has a measured 2.14 µs floor per dependent launch
(docs/KERNELS.md, "launch floor"), so launches alone could be 2-3 ms of a 15-30 ms step.

Neither tool we have can answer it:
- `--profile-ops` brackets each op with two event packets and syncs every step, so it times ops in
  isolation and never sees the gap between one kernel's end and the next one's start.
- rocprofv3 can't run on this stack (LEARNINGS.md, 2026-10-25): launched under it, the all-reduce's
  IPC allocation fails; its attach mode needs `ROCP_TOOL_ATTACH=1`, which hangs the AQL queues.

So the AQL backend times its own packets.

**Switch:** `RADIANCE_TIMELINE=N[,SKIP]` records N steps after SKIP warm steps (default 64), and
writes one JSONL file a rank to `RADIANCE_TIMELINE_DIR` (default the working directory).
`RADIANCE_TIMELINE_CAP` overrides the packets a card can hold. Unset, nothing changes. A value the
engine cannot serve (malformed, or on the host backend, which times no packets) stops startup, by
name, before anything loads.

## 1. How a packet is timed

Every queue the backend makes already has profiling on (`a_stream_create`,
`hsa_amd_profiling_set_profiler_enabled`). With it, the packet processor writes a start and an end
timestamp into the completion signal of any packet that has one. Event records use this today
(`rad_event_elapsed_ms`, kbench's timer). Most packets carry no completion signal, so most are never
timed. The timeline gives every packet one, for the steps it records:

| Packet | Today's completion signal | In the window |
|---|---|---|
| Kernel or blit, issued (`dispatch`) | none, or a ride (the expert prefetch's mark) | a timeline signal; a ride is kept and noted |
| Kernel or blit, played from a tape (`PlayRun::put`) | none, a ride, or the event record riding on it | a timeline signal; a riding record's or ride's signal is kept and noted |
| Event record (barrier-AND) | the event's pool signal | kept and noted |
| Event wait, ride wait, the DMA lane's wait, gate (barrier-AND) | none | a timeline signal: begin..end is how long the queue waited |
| The DMA lane's first barrier | its pool signal `in` | kept and noted |
| Host drain (`stream_drain`) | the thread's wait signal | kept; its timestamps are copied as the wait returns |
| Link hold (staged prefill only) | the link gate, a counter | not timed (noted, `b`/`e` null) |

- **Timeline signals** are created at startup, `cap` per card, GPU-only (no interrupt, no driver
  event), each used once. `cap` defaults to max(65536, N × 4096). A step at 8 users should be about
  1,500 packets a card (verify, three draft passes, sampler, glue; an estimate from the graph).
- **Read back once, after the window**, not a ring reused step by step: reading a step back means
  host work on the issuing threads (or a wait for its last packets) while later steps are issued,
  which is what the timeline must not disturb. Used once, the signals cost memory instead.
- **Order is untouched.** A timeline signal is attached after the tape copied the packet (a tape
  never holds one) and, in a play, after the barrier bit was decided. A record riding on a played
  dispatch still forces the bit as today; a timeline signal never does. No packet is added.
- **Noted pool signals** come back to the event pool and are reused. A reused signal gets new
  timestamps (the runtime's rule for `hsa_amd_profiling_get_dispatch_time`), so the pool copies a
  noted signal's raw timestamps (`amd_signal_t::start_ts`, `end_ts`) into its record when it
  recycles it (`sig_get`); signals still out at the end are read then.
- **Begin and end are the packet processor's**: begin when it launches the packet (after the
  barrier bit's wait and the acquire fence), end after the release fence. So a kernel's interval
  includes its launch latency and fences, and a gap between two dependent kernels is the processor's
  turnaround between them. Both parts make up the launch floor. The self-check tests the first
  claim: a dependent packet must not begin before the one ahead of it ended.
- **Clock:** after the window, a signal still holding its packet's times is read through the runtime
  (`hsa_amd_profiling_get_dispatch_time`, the GPU counter put on the system clock). A copy taken at
  recycle holds raw GPU ticks, converted the same way (`hsa_amd_profiling_convert_tick_to_system_domain`);
  every runtime reading also converts its own raw ticks and counts a disagreement over 1 µs
  (`raw_mismatch` in the header, expected 0). Then ns with `HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY`.
  Within a card the times are exact to the counter's resolution; across the two cards both land on
  the same system clock, good to the runtime's calibration (about a microsecond).

## 2. What each packet records

Each host thread carries a context: the step, the pass kind, the draft pass, rows and sequences.
- The rank threads set it in `Ctx::run_step` from the pass's batch: `prompt` (prefill), `mixed`,
  `decode`, `verify` (decode with drafts), `draft` (a draft pass; `draft` -1 is the history pass,
  2.. the rounds). The sampler chain behind a pass is issued under that pass's context.
- The scheduler thread sets `glue` for the step it handles: the advances, read-backs, the step's end
  event, state clears and the next step's batch upload.

The op is the declared op being issued (`Ctx::issue_body`, the handle around the launch). A tape
keeps it per dispatch (`TapeRec::tl_op`), so played passes are labelled too. The file names the op as
`--profile-ops` prints it: name, shape (the declared geometry), index and first weight. A packet from
no op (advances, table patches, copies) is named by its kernel.

## 3. Queues, lanes and ranks

TP2 is one process: a thread per rank, each owning one card. Each card has these queues:

| Queue | Role | Carries |
|---|---|---|
| lane 0 | `lane0` | the compute stream: every pass, sampler and glue |
| lane 1 | `lane1` | the second lane: RADIANCE_PREFETCH reads, prefill overlap; joined to lane 0 by events |
| the mover's | `mover` | expert swaps (copy kernels, or barriers around the DMA engine's copy lists) |
| the expert prefetch's | `xp` | its prediction kernels, behind rides on lane 0 |
| others | `q<id>` | the tier copies' queue, short-lived queues |

There's one capture buffer a card and one file a rank. Not visible:
- **The DMA engines' copies** (copy lists, the expert prefetch) aren't AQL packets. A queue waiting on
  them shows a `dma-wait` barrier.
- **The all-reduce handshake.** Under `--p2p off` both cards push into pinned host memory and spin on
  a flag inside the kernel. No host thread takes part, so a handshake is all-reduce kernel time, not
  a gap. `timeline.py` estimates the spin from the two ranks' begin times of the same all-reduce.
- **Host work between packets** (a host-site op, the scheduler's commit) shows as a long gap on the
  queue; the gap's neighbours name it.

## 4. The window

1. A packet is recorded when its thread's step is in [SKIP, SKIP + N), or its thread has no step.
   The window opens at the first pass of step SKIP (the trunk is issued ahead, during step SKIP - 1).
2. After the scheduler commits step SKIP + N - 1 it stops recording, waits up to 3 s for the recorded
   packets to complete (the next step, issued ahead, keeps the cards busy meanwhile), converts the
   ticks, writes the files and logs one line: `MAINLOBE timeline: steps 200..231, 51234 and 51190
   packets (0 untimed), written to DIR/timeline-<stamp>-rank0.jsonl, DIR/timeline-<stamp>-rank1.jsonl
   in 0.62 s`.
3. A card whose buffer fills ends the window at that step; the header says so. An engine stopped
   inside the window writes what it has, marked partial.

## 5. The format

One JSON object a line. The first line of each file is the header:

```json
{"format":"radiance-timeline/1","rank":0,"world":2,"card":0,"pid":12,"window":[200,232],"requested":[200,232],"steps":[200,231],"partial":false,"full_at":null,"packets":49210,"untimed":3,"dropped":0,"raw_mismatch":0,"ts_freq":1000000000,"queues":[{"q":2,"lane":0,"role":"lane0"},{"q":7,"lane":1,"role":"lane1"}]}
```

`window` is the steps recorded whole ([first, end)); `full_at` the step a full buffer ended it at;
`dropped` the packets past the buffer.

Then one line a packet, in issue order a queue:

```json
{"step":128,"kind":"verify","draft":0,"rows":4,"seqs":1,"rank":0,"q":2,"lane":0,"role":"lane0","idx":918233,"pk":"kernel","what":null,"op":"gemm_nt_q","shape":"N=2560 K=3072 group=128 dtype=fp8a8","opi":1191,"w":"blk.0.attn_output.weight","kern":"gemm_fp8a8_kernel<4, 1, true, false>","ord":1,"sys":0,"b":51870123456789,"e":51870123468800}
```

- `pk`: `kernel`, `blit` (the backend's copies and fills) or `barrier`; `what` names a barrier's job:
  `record`, `wait`, `drain`, `gate`, `hold`, `dma-in`, `dma-wait`, `ride-wait`.
- `ord`: the packet's barrier bit (0 for a played dispatch the tape left unordered). `sys`: bit 0 a
  system-scope acquire (an L2 invalidate), bit 1 a system-scope release.
- `b`, `e`: GPU begin and end in ns on the system clock; null when not timed.
- `idx`: the packet's index on its queue; consecutive indices are consecutive packets.

## 6. What it costs

**Off** (`RADIANCE_TIMELINE` unset): every hook is behind one relaxed load of a flag that stays 0.
No signal is created or attached, no packet or record is written, and the tapes, the declared graph
and every packet are as before; arch_test's pinned hashes hold, and so does the output. The fields
added on the way change no decision: `TapeRec::tl_op` stays -1 and tape comparison ignores it,
`Stream::ride_sig` only follows `ride`, and `Sig::tl` stays -1, so its test when the pool recycles a
signal is never taken.

**On, outside the window:** a thread-local store per issue (the op), the flag test per packet, and
the capture's memory: at the default cap, 131,072 records of 72 bytes (9 MB) and as many runtime
signals a card, made at startup (the log line says how long that took).

**On, inside the window**, per packet that had no completion signal:
- The packet processor decrements one more signal and writes its two timestamps, three 8-byte writes
  into pinned host memory. Posted writes; whether the processor waits on them before the next
  dependent launch is what the self-check measures (§8).
- The host fills a 72-byte record inside the queue lock it already holds (tens of ns).
- A noted pool signal costs two loads when recycled.

**After the window:** one stall of the scheduler thread while ticks are converted and the files
written (estimated 0.3-1 s for 2 × 50K packets). The engine then serves as before.

## 7. Reading it: `mainlobe/timeline.py`

`mainlobe/timeline.py FILE|DIR... [--json]` takes one file a rank, or a directory (its newest
capture). Markdown by default, in prof-analyze.py's style. A step's period on a card runs from the
first packet of that step to the first packet of the next; every packet on the card's queues that
starts in the period belongs to it. Steps are grouped by their trunk pass's kind and rows (`verify
4` is one user with three drafts, `verify 32` eight). Per group, rank and lane it reports:
- kernels a step, span, busy (the union of kernel intervals) and idle (span minus busy);
- the gaps between consecutive dependent kernels on a queue: a histogram, the median, and the sums
  split into launch gaps (< 20 µs), long waits (≥ 20 µs) and barrier waits (a lane join, a DMA wait,
  a drain);
- the passes' shares (verify, draft history, rounds, glue);
- the top ops by kernel time;
- the long gaps' neighbours, and each rank's estimated all-reduce spin.

How to read the launch cost: a gap is only the part of a dependent launch between two packets. The
rest (dispatch, wave launch, fences) sits inside each packet's interval, so inside busy time. The
self-check splits the 2.14 µs floor into the two for a 16-byte fill; kernels a step times its
in-packet part estimates the launch cost hidden in busy time.

## 8. Tests

- `tests/timeline_test.cpp` (host): the switch's parsing, the window, the capture buffer under
  concurrent writers and when full, the kernel names, and the record format, line for line.
- `tests/timeline_script_test.py` (host): `timeline.py` on synthetic files with known answers.
- `tests/engine_e2e_test.cpp` (host): the engine refuses `RADIANCE_TIMELINE` by name on the host
  backend, and a malformed value, before anything loads.
- `tests/device_test.cpp`, on a card only (`device_test_card`, `ctest -L gpu`): a chain of known
  kernels on one card, timed, in order, with positive durations, and a join to a second queue; the
  cost of a timeline signal per dependent launch; whether unordered played dispatches still overlap
  with signals attached.
- `arch_test` and the default path unchanged.

## 9. In the GPU window

Not run yet: nothing here has touched a card.

**Before the window (off-GPU, on the capped builder, when you decide):**

```sh
cd $ML_REPO/timeline
mainlobe/build-image.sh -r mainlobe/timeline -T tl                    # the engine
mainlobe/build-image.sh -r mainlobe/timeline -T tl-build --target build   # device_test for the self-check
```

**In the window** (production stopped; the script refuses otherwise; results in
`mainlobe/results/<date>/`):

```sh
mainlobe/gpu-tests.sh tl-selftest   # ~1 min: device_test's timeline cases on card 4b:00.0
mainlobe/gpu-tests.sh tl-capture    # ~10 min: 1 and 8 users, RADIANCE_TIMELINE=32,200, then timeline.py
mainlobe/gpu-tests.sh timeline      # both
```

`TL_USERS`, `TL_N` and `TL_SKIP` change the cells. Read `tl.selftest.log` (three `timeline:` lines:
order, cost a launch, overlap), then `tl/u1.md` and `tl/u8.md`; `tl/load.jsonl` has t0load's own
ms/step for the same runs, which the timeline's step period should match if the signals cost little.

**The same capture by hand**, one user count (8 here), production's flags (kern1's `F`):

```sh
D=$ML_REPO/timeline/mainlobe/results/tl-manual/u8; mkdir -p $D
R=(); for b in 0000:4b:00.0 0000:4e:00.0; do
  R+=(--device $(readlink -f /dev/dri/by-path/pci-$b-render) --device $(readlink -f /dev/dri/by-path/pci-$b-card)); done
docker run -d --name mainlobe-ab --init --network host --user $(id -u):$(id -g) \
  --group-add $(getent group render | cut -d: -f3) --group-add $(getent group video | cut -d: -f3) \
  --device /dev/kfd "${R[@]}" --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -v ~/models/radiance/mainlobe-r0:/models:ro -v $D:/tl \
  -e RADIANCE_ML_HIST_MASK=1 -e RADIANCE_TIMELINE=32,200 -e RADIANCE_TIMELINE_DIR=/tl \
  radiance-mainlobe:tl --model /models/mainlobe-r0.rad --served-model-name tl --host 127.0.0.1 --port 8092 \
  --tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 262144 \
  --placement expert_tiered --host-pool-mib 20480 --gpu-headroom-mib 96 --vision-tower-placement ram \
  --kv-cache-dtype fp8 --prefix-cache-mib 24576 \
  --num-speculative-tokens 3 --max-num-batched-tokens 4096 --prefill-span 2 --ngram-placement ram \
  --temp 1.0 --top-p 0.95 --top-k 20 \
  --reasoning-effort medium --reasoning-effort-map high=xhigh --thinking-token-budget 32768 \
  --p2p off --draft-sampling sampled --live-kv-admit 1000000
until curl -sf -m 3 127.0.0.1:8092/health >/dev/null; do sleep 5; done
python3 $ML_HARNESS/runner/t0load.py http://127.0.0.1:8092 tl 1 1.0 story 128 warmup >/dev/null
python3 $ML_HARNESS/runner/t0load.py http://127.0.0.1:8092 tl 8 1.0 story 1024 tl-u8
docker logs mainlobe-ab 2>&1 | grep 'MAINLOBE timeline'    # "... written to /tl/timeline-<stamp>-rank0.jsonl, ..."
docker stop -t 60 mainlobe-ab; docker rm mainlobe-ab
python3 mainlobe/timeline.py $D            # markdown; --json for the numbers
```

The self-check by hand: `docker run --rm --device /dev/kfd --device <4b:00.0 render> --device <4b:00.0
card> --group-add ... --security-opt seccomp=unconfined radiance-mainlobe:tl-build sh -c 'cd
/build/tests && ./device_test timeline'`.

## 10. Open risks

1. **Does a completion signal on every packet change scheduling?** The processor may wait for the
   signal's write before launching the next dependent packet, which would add to the very gaps we
   measure. The self-check measures the cost per dependent launch with and without signals; if it
   is not small against 2.14 µs, subtract it per gap or time a sample of packets instead.
2. **Overlapped dispatches.** A played tape leaves up to six independent dispatches without the
   barrier bit. If an end timestamp serialises them, busy time rises and gaps vanish. The self-check
   plays such a tape with and without signals.
3. **Start-timestamp semantics** are the firmware's: if begin is taken before the acquire fence
   rather than after, a system-scope acquire's L2 invalidate counts as kernel time. `sys` marks those
   packets, so the analysis can split them.
4. **Cross-card alignment** rests on each card's clock calibration (about a microsecond). The
   all-reduce spin estimate is only as good as that.
