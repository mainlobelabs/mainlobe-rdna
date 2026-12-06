# mainlobe/: design notes and tools

Each note describes one change: what was measured, what was built, and what the measurements on 2x R9700 showed.
Source files cite these notes by name.

| Note | Subject |
|---|---|
| [LEARNINGS.md](LEARNINGS.md) | What the October 2026 work found: where a decode step goes, speculative decoding, prompt reading, context headroom, calibration, quality gates |
| [HCREAD.md](HCREAD.md) | `hc_read` in one launch, its fast per-row form and the dispatch table |
| [MOEDEC.md](MOEDEC.md) | The routed block of a decode step in two launches |
| [MOE2.md](MOE2.md) | The routed experts as packed work lists in persistent launches; protected experts in one launch |
| [DRAFT.md](DRAFT.md) | Cheaper drafting and verify |
| [ARPF2.md](ARPF2.md) | Why weight prefetch beside the all-reduce slowed decode |
| [INT6.md](INT6.md) | The six-bit trunk (W6A8) for Qwen3.8-Flash-Next |
| [TIMELINE.md](TIMELINE.md) | The GPU kernel timeline (`RADIANCE_TIMELINE`) |

Tools: [timeline.py](timeline.py) reads a kernel timeline capture; [moeblock.py](moeblock.py) models the MoE
block's cost; [tools/](tools/) has the all-reduce rank analysis and the INT6 quantisation-error check;
[gpu/](gpu/) has on-card test programs; [recipes/](recipes/) the INT6 container recipes; [build-image.sh](build-image.sh)
builds an image from a commit.

## Reading the notes

- Paths written as `$ML_RESULTS/...`, `$ML_DATA/...` or `$ML_HARNESS/...` refer to the measurement archive, the
  calibration data and the agentic test harness used during development. They are not part of this repository;
  the numbers the notes quote come from them.
- "RefEngine" is a closed-source engine we measured against for reference.
- Most short commit hashes in the notes resolve in this repository; branch names written `mainlobe/<name>` are
  `experiments/<name>` here.
- The test suites are published as
  [mainlobe-model-benchmark](https://github.com/mainlobelabs/mainlobe-model-benchmark).
