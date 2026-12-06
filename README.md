# mainlobe-rdna

A fast inference server for large mixture-of-experts models on two AMD Radeon AI PRO R9700 cards (RDNA 4,
gfx1201), with tensor parallelism across both.

mainlobe-rdna is an unofficial fork of [Radiance](https://codeberg.org/StillDeadcode/radiance) 1.10.0 by Deadcode
and the Radiance contributors. It adds decode-path kernels, MoE scheduling, speculative-decoding improvements, a
six-bit trunk format and Qwen4 support. It is not affiliated with or endorsed by the Radiance project; please report
problems with this fork here, not upstream.

## Models

| Model | Container | Tested build | In production |
|---|---|---|---|
| Qwen4-35B-A3B (35B total, about 3B active) | [5-bit GPTQ, 46.3 GB](https://huggingface.co/mainlobelabs/Qwen4-35B-A3B-Uncensored-mainlobe-W5) | tag `qwen4-35b-a3b-2026-12` | since 2026-12-05 |
| Qwen3.8-Flash-Next (125B total, about 6B active) | [4-bit GPTQ experts + INT6 trunk, 121.4 GB](https://huggingface.co/mainlobelabs/Qwen3.8-Flash-Next-Uncensored-mainlobe-W4I6) | tag `qwen3.8-fn-2026-11` | 2026-10 to 2026-12-05 |

Each tag is the exact code that model ran in production. `main` serves both: it is the Qwen3.8-Flash-Next build plus
the Qwen4 port (a model-type alias, one attention kernel unit and diagnostics), but Qwen3.8-Flash-Next has not been
re-measured on it. Everything Radiance 1.10.0 serves still works; see
[docs/RADIANCE-README.md](docs/RADIANCE-README.md).

## Performance

Each production container on 2x R9700 at a 210 W power cap, tensor parallel 2, temperature 1.0, 1,024-token
generations, total tokens per second at 1 / 4 / 8 concurrent users:

| Model | Prose | Code |
|---|---|---|
| Qwen4-35B-A3B | 207 / 565 / 869 | 263 / 684 / 1,064 |
| Qwen3.8-Flash-Next | 148 / 420 / 637 | 226 / 565 / 877 |

- **Qwen4-35B-A3B, long context:** 57 s to the first token at 510K tokens of prompt, then about 200 tok/s decode;
  RULER 1.00 at 500K.
- **Qwen3.8-Flash-Next at 240 W:** 171 / 434 / 655 (prose) and 243 / 581 / 870 (code). Against stock Radiance 1.10.0
  with the public container of the same model (October 2026): prose +27 / +15 / +29 % and code +16 / +8 / +16 %.
- **Qwen3.8-Flash-Next, prompt reading:** 5,670 tok/s for one 17K-token prompt; 5,482 tok/s for eight 58K-token
  prompts at once.

Method, suites and raw results are in
[mainlobe-model-benchmark](https://github.com/mainlobelabs/mainlobe-model-benchmark); quality results are on each model
card.

## What is different from Radiance 1.10.0

- **Qwen4-35B-A3B.** The `qwen4exp` plugin serves `model_type qwen4_moe`, with a paged-attention unit for GQA 8 at
  the 4-token QSA page.
- **Speculative decoding.** Sampled drafts (`--draft-sampling sampled`) with the draft-history mask fixed, a draft
  round's candidates in one launch (`RADIANCE_DRAFT_SELECT`), a faster verify (`RADIANCE_VERIFY_FAST`).
- **MoE decode.** The routed block in two launches (`RADIANCE_MOE_FUSED`), persistent work-list launches
  (`RADIANCE_MOE_PERSIST`), a layer's protected experts in one launch (`RADIANCE_MOE_PROT`).
- **Hyper-connections.** A fast per-row `hc_read` with a measured dispatch table (`RADIANCE_HC_AUTO`) and its norm off
  the critical path (`RADIANCE_HC_LATE_NORM`).
- **Collectives.** A one-read all-reduce write on the rotated wire (`RADIANCE_AR_ONEREAD`); the host mailbox read once
  at `--p2p off` (backport of upstream #323).
- **Six-bit trunk (W6A8).** `gemm_i6a8` kernels and a GPTQ calibration tap for six-bit trunk linears.
- **Scheduling.** Live KV admission (`--live-kv-admit`) and a learned prefill allowance for mixed steps
  (`--mixed-step-target-ms`).
- **Tooling.** A GPU kernel timeline (`RADIANCE_TIMELINE`, [mainlobe/timeline.py](mainlobe/timeline.py)), host
  emulator coverage and `r4d_selftest` cases for every new kernel.

The design notes behind each change are in [mainlobe/](mainlobe/README.md); every modified file is listed in
[MODIFICATIONS.md](MODIFICATIONS.md).

## Quick start

Build the image (the Dockerfile is upstream's):

```sh
docker buildx build --build-arg GPU_TARGETS=gfx1201 -t mainlobe-rdna .
```

Serve Qwen4-35B-A3B on both cards with the settings we run in production:

```sh
docker run --rm --network host --device /dev/kfd --device /dev/dri \
  --group-add video --group-add render --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -e RADIANCE_ML_HIST_MASK=1 -e RADIANCE_ML_NO_XPREFETCH=1 -e RADIANCE_DRAFT_SELECT=1 -e RADIANCE_VERIFY_FAST=1 \
  -e RADIANCE_TUNE=sample_topk:sel=1 -e RADIANCE_MOE_FUSED=1 -e RADIANCE_MOE_PERSIST=2 -e RADIANCE_MOE_PROT=1 \
  -e RADIANCE_HC_AUTO=1 -e RADIANCE_HC_LATE_NORM=1 -e RADIANCE_AR_ONEREAD=1 \
  -v /path/to/models:/models:ro mainlobe-rdna \
  --model /models/qwen4-35b-a3b.rad --served-model-name qwen4-35b-a3b --host 0.0.0.0 --port 8088 \
  --tp 2 --tp-wire wht6 --max-num-seqs 8 --max-model-len 524288 --max-num-batched-tokens 4096 \
  --placement expert_tiered --host-pool-mib 64 --gpu-headroom-mib 96 --vision-tower-placement ram \
  --kv-cache-dtype fp8 --prefix-cache-mib 24576 --ngram-placement ram --p2p off \
  --num-speculative-tokens 3 --draft-window adaptive --draft-sampling sampled \
  --prefill-span 2 --prefill-interleave 2 --live-kv-admit 2700000 \
  --temp 1.0 --top-p 0.95 --top-k 20 --reasoning-effort-map medium=high,off=none --thinking-token-budget 65536
```

The production command for Qwen3.8-Flash-Next is on its model card:
[Qwen3.8-Flash-Next-Uncensored-mainlobe-W4I6](https://huggingface.co/mainlobelabs/Qwen3.8-Flash-Next-Uncensored-mainlobe-W4I6).
The server speaks the OpenAI chat and completions APIs and the Anthropic messages API.

## Branches and tags

- `main`: current code; serves both models.
- Tags `qwen4-35b-a3b-2026-12` and `qwen3.8-fn-2026-11`: the exact builds each model ran in production.
- `experiments/*`: one branch per experiment (kernels, MoE, drafting, INT6, scheduling), most of them merged into
  `main`; `experiments/pr396-*` are A/B arms of upstream PR #396.
- Tag `upstream-v1.10.0`: the Radiance release this fork starts from.

## Licence

Apache-2.0, as upstream: see [LICENSE](LICENSE) and [NOTICE](NOTICE). Radiance is by Deadcode and the Radiance
contributors listed in NOTICE; the vendored libraries keep their own (MIT) licences, and
`core/server/systemone.cpp` carries Liquid AI text under the LFM Open License (`core/server/LICENSE.lfm`).

The model weights are licensed separately: Qwen4-35B-A3B under Apache-2.0, Qwen3.8-Flash-Next under the Qwen
Community License 1.0. See each model card.
