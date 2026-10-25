#!/usr/bin/env python3
"""The two ranks' view of every collective in a RADIANCE_TIMELINE capture (mainlobe/TIMELINE.md).

    python3 mainlobe/tools/ar_ranks.py DIR [--steps-from N]

DIR holds one capture: timeline-<stamp>-rank0.jsonl and -rank1.jsonl. A collective (ar_*,
all_reduce, all_gather) is matched across the ranks by its pass (step, kind, draft round) and its
place among that pass's lane-0 kernels; a pass whose kernel sequences differ between the ranks is
skipped and counted. For each matched call, with b/e the packet's begin and end on each card's
system clock (aligned to about a microsecond, TIMELINE.md §1):

    late rank         the rank whose kernel began later. Its time in the kernel has nothing to
                      wait for that the peer had not already started: launch, push, flag, the
                      peer's bytes, the reduce and the write. Its median is the no-wait cost.
    wait              the early rank's time minus the late rank's: the early rank waiting for the
                      later arrival (the skew, plus the difference of the two ends).
    end skew          the late rank's end minus the early rank's.

Reported per (pass kind, rows, op, wire): calls a step, each rank's mean time, the no-wait cost
(median and mean), the wait (mean), the skew, how often rank 0 is the late one, and the same split
by the kernel in front of the collective (the out projection's or the experts' write). Then the
ops whose time differs most between the ranks, summed a step (what drifts the ranks apart between
two collectives), and the gaps' difference. A step's collective time on each rank is split into
the no-wait part and the wait.

Kernel time inside a packet includes its launch and fences (TIMELINE.md §1); per-packet signals
inflate the gaps between kernels, not the kernels' own times.
"""
import argparse
import collections
import glob
import json
import statistics as st
import sys


def load(path):
    with open(path) as fh:
        head = json.loads(next(fh))
        return head, [json.loads(line) for line in fh]


def is_coll(x):
    op = x.get("op") or ""
    return op.startswith("ar_") or op in ("all_reduce", "all_gather")


def label(x):
    op = x.get("op") or x.get("kern") or "?"
    keep = [t for t in (x.get("shape") or "").split()
            if t.split("=")[0] in ("N", "K", "n_expert", "rotate", "wire")]
    return " ".join([op] + keep)


def pct(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--steps-from", type=int, default=None, help="ignore steps before this one")
    a = ap.parse_args()

    ranks = {}
    for f in sorted(glob.glob(f"{a.dir}/timeline-*-rank*.jsonl")):
        head, recs = load(f)
        ranks[head["rank"]] = recs
    if set(ranks) != {0, 1}:
        sys.exit(f"{a.dir}: need rank0 and rank1 captures, found ranks {sorted(ranks)}")

    seqs = {}
    for r, recs in ranks.items():
        passes = collections.defaultdict(list)
        for x in recs:
            if x.get("role") != "lane0" or x.get("pk") != "kernel":
                continue
            if x.get("b") is None or x.get("e") is None:
                continue
            if a.steps_from is not None and x["step"] < a.steps_from:
                continue
            passes[(x["step"], x.get("kind"), x.get("draft"))].append(x)
        for k in passes:
            passes[k].sort(key=lambda x: x["idx"])
        seqs[r] = passes

    calls, skipped = [], 0
    drift = collections.defaultdict(lambda: [0.0, 0, 0.0, 0.0])
    gaps = [0.0, 0]
    for pk in sorted(set(seqs[0]) & set(seqs[1])):
        k0, k1 = seqs[0][pk], seqs[1][pk]
        if len(k0) != len(k1) or any((x.get("op") or x.get("kern")) != (y.get("op") or y.get("kern"))
                                     for x, y in zip(k0, k1)):
            skipped += 1
            continue
        for i, (x, y) in enumerate(zip(k0, k1)):
            if is_coll(x):
                calls.append(dict(kind=pk[1], rows=x.get("rows"), op=label(x),
                                  prev=label(k0[i - 1]) if i else "-",
                                  b0=x["b"], e0=x["e"], b1=y["b"], e1=y["e"]))
            else:
                d = drift[label(x)]
                d[0] += (y["e"] - y["b"]) - (x["e"] - x["b"])
                d[1] += 1
                d[2] += x["e"] - x["b"]
                d[3] += y["e"] - y["b"]
                if i:
                    gaps[0] += (y["b"] - k1[i - 1]["e"]) - (x["b"] - k0[i - 1]["e"])
                    gaps[1] += 1
    steps = len({c for c in (p[0] for p in set(seqs[0]) & set(seqs[1]))})
    if not calls or not steps:
        sys.exit(f"{a.dir}: no matched collectives")

    print(f"# Collectives on both ranks: {a.dir}\n")
    print(f"{len(calls)} collectives matched over {steps} steps; {skipped} passes skipped "
          "(their kernel sequences differ between the ranks). Times in µs.\n")
    print("| pass | rows | op | a step | rank 0 | rank 1 | no-wait med | no-wait mean | wait mean "
          "| \\|skew\\| med | rank 0 late | end skew med |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    groups = collections.defaultdict(list)
    for c in calls:
        groups[(c["kind"], c["rows"], c["op"])].append(c)
    order = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    budget = collections.Counter()
    for (kind, rows, op), g in order:
        d0 = [c["e0"] - c["b0"] for c in g]
        d1 = [c["e1"] - c["b1"] for c in g]
        late = [(c["e1"] - c["b1"]) if c["b1"] >= c["b0"] else (c["e0"] - c["b0"]) for c in g]
        early = [(c["e0"] - c["b0"]) if c["b1"] >= c["b0"] else (c["e1"] - c["b1"]) for c in g]
        wait = [e - l for e, l in zip(early, late)]
        skew = [abs(c["b1"] - c["b0"]) for c in g]
        endk = [((c["e1"] - c["e0"]) if c["b1"] >= c["b0"] else (c["e0"] - c["e1"])) for c in g]
        r0late = sum(1 for c in g if c["b0"] > c["b1"]) / len(g)
        print(f"| {kind} | {rows} | {op} | {len(g) / steps:.1f} | {st.mean(d0) / 1e3:.2f} | "
              f"{st.mean(d1) / 1e3:.2f} | {st.median(late) / 1e3:.2f} | {st.mean(late) / 1e3:.2f} | "
              f"{st.mean(wait) / 1e3:.2f} | {st.median(skew) / 1e3:.2f} | {100 * r0late:.0f} % | "
              f"{st.median(endk) / 1e3:+.2f} |")
        budget["rank 0"] += sum(d0)
        budget["rank 1"] += sum(d1)
        budget["no-wait"] += sum(late)
        budget["wait"] += sum(wait)

    print("\n## By the kernel in front (the busiest groups)\n")
    print("| pass | rows | op | after | a step | no-wait med | wait mean | skew b1-b0 mean | rank 0 late |")
    print("|---|---|---|---|---|---|---|---|---|")
    for (kind, rows, op), g in order[:4]:
        byprev = collections.defaultdict(list)
        for c in g:
            byprev[c["prev"]].append(c)
        for prev, h in sorted(byprev.items(), key=lambda kv: -len(kv[1]))[:4]:
            late = [(c["e1"] - c["b1"]) if c["b1"] >= c["b0"] else (c["e0"] - c["b0"]) for c in h]
            early = [(c["e0"] - c["b0"]) if c["b1"] >= c["b0"] else (c["e1"] - c["b1"]) for c in h]
            print(f"| {kind} | {rows} | {op} | {prev[:60]} | {len(h) / steps:.1f} | "
                  f"{st.median(late) / 1e3:.2f} | {st.mean([e - l for e, l in zip(early, late)]) / 1e3:.2f} | "
                  f"{st.mean([c['b1'] - c['b0'] for c in h]) / 1e3:+.2f} | "
                  f"{100 * sum(1 for c in h if c['b0'] > c['b1']) / len(h):.0f} % |")

    print("\n## A step's collective time\n")
    print(f"- rank 0 {budget['rank 0'] / steps / 1e3:.0f} µs, rank 1 {budget['rank 1'] / steps / 1e3:.0f} µs "
          f"in collectives a step;")
    print(f"- of it, the late rank's no-wait time {budget['no-wait'] / steps / 1e3:.0f} µs a step (both "
          f"ranks spend it), and the early rank's wait {budget['wait'] / steps / 1e3:.0f} µs a step "
          f"(one rank: {budget['wait'] / (budget['rank 0'] + budget['rank 1']) * 100:.0f} % of the two "
          "ranks' collective time).")

    print("\n## What drifts the ranks apart: time rank 1 - rank 0, a step\n")
    print("| op | µs a step | calls a step | rank 0 µs/call | rank 1 µs/call |")
    print("|---|---|---|---|---|")
    for op, d in sorted(drift.items(), key=lambda kv: -abs(kv[1][0]))[:12]:
        print(f"| {op[:80]} | {d[0] / steps / 1e3:+.1f} | {d[1] / steps:.1f} | {d[2] / d[1] / 1e3:.2f} | "
              f"{d[3] / d[1] / 1e3:.2f} |")
    print(f"| gaps between dependent kernels | {gaps[0] / steps / 1e3:+.1f} | {gaps[1] / steps:.0f} | | |")


if __name__ == "__main__":
    main()
