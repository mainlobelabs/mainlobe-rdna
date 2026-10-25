#!/usr/bin/env python3
"""moeblock.py -- the routed MoE block's critical path from a RADIANCE_TIMELINE directory.

    mainlobe/moeblock.py DIR [RANK]

For every trunk verify pass of every recorded step and every layer: the time from the router's end
(router_gemm_topk_scatter) to the end of the block's last expert launch (moe_dec_down, moe_dec_one),
by the layer's routed expert count (Qwen3.8-Flash-Next: 512, or 510 / 508 where two / four experts
are protected), its mean a layer and its sum a step; the window from moe_dec_up's end to
moe_dec_down's start; and the protected experts' launches (moe_gemm bf16, silu_mul, moe_prot_one),
each its own duration and count a step.

critpath.py's attributed time splits an interval between the kernels that overlap in it, so a
kernel dispatched behind a running one (a block map waiting for a free slot beside a persistent grid,
moe_prot_one beside moe_dec_up) takes time from it on paper without lengthening the step. This
measures what the block holds the step for. (mainlobe/MOE2.md, round 2.)
"""
import collections
import glob
import json
import statistics
import sys


def ne_of(r):
    for t in (r.get("shape") or "").split():
        if t.startswith("n_expert="):
            return t.split("=", 1)[1]
    return "?"


def blk_of(r):
    w = r.get("w") or ""
    parts = w.split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "blk" else None


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip().split("\n\n")[1])
        return 2
    d, rank = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    files = sorted(glob.glob(f"{d}/*rank{rank}.jsonl"))
    if not files:
        print(f"moeblock.py: no timeline-*-rank{rank}.jsonl in {d}")
        return 1
    steps = collections.defaultdict(list)
    with open(files[0]) as fh:
        next(fh)
        for line in fh:
            r = json.loads(line)
            if r.get("pk") != "kernel" or r.get("b") is None:
                continue
            if r.get("kind") != "verify" or r.get("draft"):
                continue
            steps[r["step"]].append(r)
    block = collections.defaultdict(list)     # n_expert -> router end -> block end (us)
    window = collections.defaultdict(list)    # n_expert -> moe_dec_up end -> moe_dec_down start
    prot = collections.defaultdict(list)      # (op, kern) -> durations
    per_step = []
    for s, ks in sorted(steps.items()):
        ks.sort(key=lambda r: r["idx"])
        total = 0.0
        for i, r in enumerate(ks):
            if r["op"] in ("moe_gemm", "silu_mul", "moe_prot_one"):
                prot[(r["op"], r.get("kern", "")[:40])].append((r["e"] - r["b"]) / 1000)
            if r["op"] != "router_gemm_topk_scatter":
                continue
            b = blk_of(r)
            end = up_end = None
            ne = None
            for r2 in ks[i + 1:]:
                if blk_of(r2) != b:
                    continue
                if r2["op"] == "moe_dec_up":
                    up_end = r2["e"]
                if r2["op"] in ("moe_dec_down", "moe_dec_one"):
                    end, ne = r2["e"], ne_of(r2)
                    if r2["op"] == "moe_dec_down" and up_end is not None:
                        window[ne].append((r2["b"] - up_end) / 1000)
                    break
            if end is None:
                continue
            v = (end - r["e"]) / 1000
            block[ne].append(v)
            total += v
        per_step.append(total)
    n = max(1, len(per_step))
    print(f"{d} rank {rank}: {len(per_step)} trunk passes")
    for ne in sorted(block):
        v = block[ne]
        w = window.get(ne, [])
        ws = f", up end -> down start {statistics.mean(w):6.1f} us" if w else ""
        print(f"  n_expert={ne}: router end -> block end {statistics.mean(v):7.1f} us "
              f"(median {statistics.median(v):7.1f}) x{len(v) / n:4.1f} a pass{ws}")
    if per_step:
        print(f"  the routed blocks a pass: {statistics.mean(per_step) / 1000:7.3f} ms "
              f"(median {statistics.median(per_step) / 1000:7.3f})")
    for k in sorted(prot):
        v = prot[k]
        print(f"  {k[0]:13} {k[1]:40} {statistics.mean(v):7.1f} us (median {statistics.median(v):6.1f}) "
              f"x{len(v) / n:4.1f} a pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
