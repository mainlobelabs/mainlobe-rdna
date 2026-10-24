#!/usr/bin/env python3
"""Decode-step GPU timeline from RADIANCE_TIMELINE files (MAINLOBE; mainlobe/TIMELINE.md).

  timeline.py FILE|DIR...     one JSONL file a rank (timeline-<stamp>-rank<r>.jsonl); a directory
                              means the newest capture in it -> markdown on stdout
  timeline.py --json ...      the same numbers as one JSON object

A step's period on a card runs from the first packet of that step to the first packet of the next
(the last step ends with its last packet). Every packet on the card's queues that starts in the
period belongs to it. Steps are grouped by their trunk pass's kind and rows: `verify 4` is one user
with three drafts, `verify 32` eight users.

Per group, rank and lane: kernels a step; busy time (the union of kernel intervals) and idle time
(period minus busy); the gaps between consecutive dependent kernels on a queue (the later one has
the barrier bit, and every packet between was recorded) as a histogram and a median, summed as
launch gaps (< 20 us), long waits (>= 20 us) and barrier waits (a lane join, a DMA wait, a drain);
the passes' kernel time; the top ops by kernel time; the long waits' neighbours; and, with both
ranks, each rank's estimated all-reduce spin: the time from its own begin of an all-reduce to the
later rank's begin of the same one (cross-card clocks agree to about a microsecond).
"""
import argparse
import bisect
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

FORMAT = "radiance-timeline/1"
LAUNCH_NS = 20_000                      # a gap under this is the launch path's, at or above it a wait
WAITS = ("wait", "dma-wait", "drain", "ride-wait", "gate")
BINS_US = (0, 1, 2, 3, 4, 6, 8, 12, 20, 50, 100, 500)
KERNEL = ("kernel", "blit")


def files_of(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            found = sorted(glob.glob(os.path.join(p, "timeline-*-rank*.jsonl")))
            if not found:
                sys.exit(f"timeline.py: no timeline-*-rank*.jsonl in {p}")
            stamps = sorted({os.path.basename(f).rsplit("-rank", 1)[0] for f in found})
            out += [f for f in found if os.path.basename(f).rsplit("-rank", 1)[0] == stamps[-1]]
        else:
            out.append(p)
    return out


def load(paths):
    ranks = {}
    for f in files_of(paths):
        with open(f) as fh:
            head = json.loads(fh.readline())
            if head.get("format") != FORMAT:
                sys.exit(f"timeline.py: {f} is not a {FORMAT} file")
            pkts = [json.loads(line) for line in fh if line.strip()]
        if head["rank"] in ranks:
            sys.exit(f"timeline.py: two files for rank {head['rank']}")
        ranks[head["rank"]] = (head, pkts)
    if not ranks:
        sys.exit("timeline.py: no files")
    return ranks


def label(p):
    """An op as --profile-ops names it (name and shape), else the packet's kind and kernel."""
    if p.get("op"):
        return f"{p['op']} {p['shape']}".strip()
    if p["pk"] == "barrier":
        return f"barrier {p['what']}"
    return f"{p['pk']} {p.get('kern') or '?'}"


def pass_of(p):
    if p["kind"] == "glue":
        return "glue"
    if p["draft"] < 0:
        return "draft history"
    if p["draft"] > 0:
        return f"draft round {p['draft']}"
    return "trunk" if p["kind"] != "none" else "other"


def collective(op):
    """A cross-rank op: all_reduce, all_gather, or a fused all-reduce (ar_hc_write, ar_rmsnorm_*...)."""
    return bool(op) and (op in ("all_reduce", "all_gather") or op.startswith("ar_"))


def lane_of(p):
    return p["role"] if p["lane"] < 0 else f"lane{p['lane']}"


def union(ivs):
    tot, cs, ce = 0, None, None
    for b, e in sorted(ivs):
        if cs is None or b > ce:
            if cs is not None:
                tot += ce - cs
            cs, ce = b, e
        elif e > ce:
            ce = e
    return tot + (ce - cs if cs is not None else 0)


def window(ranks):
    """Steps every rank recorded whole: the headers' window, less a partial capture's last step."""
    lo = max(h["window"][0] for h, _ in ranks.values())
    hi = min(h["window"][1] for h, _ in ranks.values())
    for h, pk in ranks.values():
        if h.get("partial"):
            seen = [p["step"] for p in pk if lo <= p["step"] < hi]
            if seen:
                hi = min(hi, max(seen))
    return lo, hi


def periods(pkts, lo, hi):
    """[(step, start, end)] in time order, from the timed packets labelled with each step."""
    first, last = {}, {}
    for p in pkts:
        s = p["step"]
        if p["b"] is None or not (lo <= s < hi):
            continue
        first[s] = min(first.get(s, p["b"]), p["b"])
        last[s] = max(last.get(s, p["e"]), p["e"])
    order = sorted(first, key=lambda s: first[s])
    out = []
    for i, s in enumerate(order):
        end = first[order[i + 1]] if i + 1 < len(order) else last[s]
        out.append((s, first[s], end))
    return out


def step_kinds(pkts, lo, hi):
    """Each step's trunk pass: (kind, rows) of its earliest trunk packet."""
    best = {}
    for p in pkts:
        s = p["step"]
        if p["b"] is None or not (lo <= s < hi) or p["draft"] != 0 or p["kind"] in ("glue", "none"):
            continue
        if s not in best or p["b"] < best[s][0]:
            best[s] = (p["b"], p["kind"], p["rows"])
    return {s: (k, r) for s, (_, k, r) in best.items()}


def gaps(pkts):
    """(packet, gap ns, class) for each dependent kernel: the gap from the previous kernel's end on
    its queue, when the later kernel has the barrier bit and every packet between them was
    recorded and timed. A wait-type barrier between them makes the gap a barrier wait."""
    by_q = defaultdict(list)
    for p in pkts:
        by_q[p["q"]].append(p)
    out = []
    for lst in by_q.values():
        lst.sort(key=lambda p: p["idx"])
        prev, between = None, []
        for p in lst:
            if p["pk"] == "barrier":
                between.append(p)
                continue
            if (prev is not None and p["ord"] == 1 and p["b"] is not None and prev["e"] is not None
                    and p["idx"] - prev["idx"] == 1 + len(between)):
                g = p["b"] - prev["e"]
                if g >= 0:
                    waits = [x["what"] for x in between if x["what"] in WAITS]
                    cls = f"barrier {waits[0]}" if waits else "launch" if g < LAUNCH_NS else "long"
                    out.append((p, g, cls, prev))
            prev, between = p, []
    return out


def hist(gs_ns):
    h = [0] * len(BINS_US)
    for g in gs_ns:
        h[bisect.bisect_right(BINS_US, g / 1e3) - 1] += 1
    return h


def ar_spin(ranks, lo, hi):
    """{rank: {step: (calls, kernel ns, spin ns)}} over all-reduces both ranks ran. The n-th run of
    one declared op in a step is the same all-reduce on every rank."""
    runs = {}
    for r, (_, pk) in ranks.items():
        seq = defaultdict(list)
        for p in pk:
            if p["pk"] in KERNEL and p["b"] is not None and collective(p.get("op")) and lo <= p["step"] < hi:
                seq[(p["step"], p["opi"])].append(p)
        runs[r] = {}
        for k, lst in seq.items():
            lst.sort(key=lambda p: p["idx"])
            for n, p in enumerate(lst):
                runs[r][k + (n,)] = p
    out = {r: defaultdict(lambda: [0, 0, 0]) for r in ranks}
    if len(ranks) < 2:
        return out
    common = set.intersection(*(set(v) for v in runs.values()))
    for k in common:
        late = max(runs[r][k]["b"] for r in ranks)
        for r in ranks:
            p = runs[r][k]
            c = out[r][k[0]]
            c[0] += 1
            c[1] += p["e"] - p["b"]
            c[2] += max(0, min(late, p["e"]) - p["b"])
    return out


def analyse(ranks):
    lo, hi = window(ranks)
    ar = ar_spin(ranks, lo, hi)
    groups = defaultdict(lambda: {"steps": set(), "ranks": {}})
    for r, (head, pk) in sorted(ranks.items()):
        per = periods(pk, lo, hi)
        if not per:
            continue
        kinds = step_kinds(pk, lo, hi)
        starts = [s for _, s, _ in per]
        where = {}                          # packet id -> period index

        def period(b):
            i = bisect.bisect_right(starts, b) - 1
            return i if i >= 0 and b < per[i][2] else None

        for p in pk:
            if p["b"] is not None:
                i = period(p["b"])
                if i is not None:
                    where[id(p)] = i
        acc = [defaultdict(float) for _ in per]
        ivs = [defaultdict(list) for _ in per]
        tops = [defaultdict(lambda: [0, 0]) for _ in per]
        for p in pk:
            i = where.get(id(p))
            if i is None or p["pk"] not in KERNEL:
                continue
            _, s0, s1 = per[i]
            b, e = max(p["b"], s0), min(p["e"], s1)
            ivs[i]["all"].append((b, e))
            ivs[i][lane_of(p)].append((b, e))
            acc[i]["kernels"] += 1
            acc[i]["kernels " + lane_of(p)] += 1
            acc[i]["pass " + pass_of(p)] += p["e"] - p["b"]
            t = tops[i][label(p)]
            t[0] += 1
            t[1] += p["e"] - p["b"]
        gap_rows = [[] for _ in per]
        for p, g, cls, prev in gaps(pk):
            i = where.get(id(p))
            if i is not None:
                gap_rows[i].append((lane_of(p), g, cls, label(prev), label(p)))
        for i, (s, s0, s1) in enumerate(per):
            kind, rows = kinds.get(s, ("other", 0))
            grp = groups[(kind, rows)]
            grp["steps"].add(s)
            g = grp["ranks"].setdefault(r, {"steps": 0, "span": 0, "busy": 0, "lanes": defaultdict(lambda: defaultdict(float)),
                                            "kernels": 0, "passes": defaultdict(float), "gaps": defaultdict(list),
                                            "tops": defaultdict(lambda: [0, 0]), "sites": defaultdict(lambda: [0, 0]),
                                            "ar": [0, 0, 0]})
            g["steps"] += 1
            g["span"] += s1 - s0
            g["busy"] += union(ivs[i]["all"])
            g["kernels"] += acc[i]["kernels"]
            for k, v in acc[i].items():
                if k.startswith("pass "):
                    g["passes"][k[5:]] += v
            for ln, lv in ivs[i].items():
                if ln != "all":
                    g["lanes"][ln]["busy"] += union(lv)
                    g["lanes"][ln]["kernels"] += acc[i]["kernels " + ln]
            for ln, gap, cls, a, b in gap_rows[i]:
                g["gaps"][ln].append((gap, cls))
                if cls == "long":
                    site = g["sites"][f"{a} -> {b}"]
                    site[0] += 1
                    site[1] += gap
            for k, (n, t) in tops[i].items():
                g["tops"][k][0] += n
                g["tops"][k][1] += t
            c = ar[r].get(s)
            if c:
                for j in range(3):
                    g["ar"][j] += c[j]
    return lo, hi, groups


def summary(ranks):
    lo, hi, groups = analyse(ranks)
    out = {"window": [lo, hi], "ranks": sorted(ranks),
           "untimed": {r: h["untimed"] for r, (h, _) in ranks.items()},
           "full_at": {r: h.get("full_at") for r, (h, _) in ranks.items()}, "groups": []}
    for (kind, rows), grp in sorted(groups.items(), key=lambda kv: (-len(kv[1]["steps"]), kv[0])):
        gout = {"kind": kind, "rows": rows, "steps": len(grp["steps"]), "ranks": {}}
        for r, g in sorted(grp["ranks"].items()):
            n = g["steps"]
            ms = lambda ns: ns / n / 1e6
            lanes = {}
            for ln in sorted(set(g["lanes"]) | set(g["gaps"])):
                gl = g["gaps"].get(ln, [])
                vals = [x for x, _ in gl]
                by = defaultdict(float)
                for x, cls in gl:
                    by["barrier" if cls.startswith("barrier") else cls] += x
                lanes[ln] = {
                    "kernels": g["lanes"][ln]["kernels"] / n, "busy_ms": ms(g["lanes"][ln]["busy"]),
                    "gaps": len(vals) / n, "median_gap_us": statistics.median(vals) / 1e3 if vals else None,
                    "launch_ms": ms(by["launch"]), "long_ms": ms(by["long"]), "barrier_ms": ms(by["barrier"]),
                    "hist": hist(vals)}
            allg = [x for gl in g["gaps"].values() for x in gl]
            launch = sum(x for x, c in allg if c == "launch")
            longw = sum(x for x, c in allg if c == "long")
            barrier = sum(x for x, c in allg if c.startswith("barrier"))
            busy = g["busy"]
            top = sorted(g["tops"].items(), key=lambda kv: -kv[1][1])[:20]
            sites = sorted(g["sites"].items(), key=lambda kv: -kv[1][1])[:10]
            gout["ranks"][r] = {
                "kernels": g["kernels"] / n, "span_ms": ms(g["span"]), "busy_ms": ms(busy),
                "idle_ms": ms(g["span"] - busy), "idle_pct": 100 * (g["span"] - busy) / g["span"] if g["span"] else 0,
                "launch_ms": ms(launch), "long_ms": ms(longw), "barrier_ms": ms(barrier),
                "median_gap_us": statistics.median([x for x, _ in allg]) / 1e3 if allg else None,
                "lanes": lanes,
                "passes": {k: ms(v) for k, v in sorted(g["passes"].items(), key=lambda kv: -kv[1])},
                "top": [{"op": k, "calls": c / n, "us": t / n / 1e3, "share": 100 * t / busy if busy else 0,
                         "us_call": t / c / 1e3} for k, (c, t) in top],
                "long_sites": [{"site": k, "count": c / n, "us": t / n / 1e3} for k, (c, t) in sites],
                "ar": {"calls": g["ar"][0] / n, "ms": ms(g["ar"][1]), "spin_ms": ms(g["ar"][2])},
            }
        out["groups"].append(gout)
    return out


def fmt(v, f="{:.2f}"):
    return "-" if v is None else f.format(v)


def markdown(s, ranks):
    lo, hi = s["window"]
    heads = [h for h, _ in ranks.values()]
    print(f"# Decode-step GPU timeline: steps {lo}..{hi - 1}, rank(s) {', '.join(map(str, s['ranks']))}\n")
    print("Busy is the union of kernel intervals on a card (all its queues); idle = the step's period "
          "minus busy. A gap is a dependent kernel's start minus the end of the kernel before it on its "
          "queue: launch (< 20 µs), long (≥ 20 µs: host work, the scheduler, a host-site op) or barrier "
          "(a lane join, DMA or drain wait between them). A gap is only the part of a launch between "
          "two packets; the rest is inside each kernel's interval (TIMELINE.md §7). All-reduce spin: "
          "time inside all-reduce kernels before the later rank arrived.\n")
    for h in heads:
        note = []
        if h.get("full_at") is not None:
            note.append(f"buffer full at step {h['full_at']}")
        if h.get("partial"):
            note.append("partial")
        print(f"- rank {h['rank']}: {h['packets']:,} packets, {h['untimed']} untimed, {h['dropped']} dropped"
              f"{'; ' + ', '.join(note) if note else ''}")
    print()
    print("| step | rank | steps | kernels/step | span ms | busy ms | idle ms | idle % | launch gaps ms | "
          "long waits ms | barrier waits ms | median gap µs | AR spin ms |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in s["groups"]:
        for r, x in g["ranks"].items():
            print(f"| {g['kind']} {g['rows']} | {r} | {g['steps']} | {x['kernels']:.0f} | {x['span_ms']:.2f} | "
                  f"{x['busy_ms']:.2f} | {x['idle_ms']:.2f} | {x['idle_pct']:.1f} | {x['launch_ms']:.2f} | "
                  f"{x['long_ms']:.2f} | {x['barrier_ms']:.2f} | {fmt(x['median_gap_us'])} | {x['ar']['spin_ms']:.2f} |")
    print()
    print("## By lane\n")
    print("| step | rank | lane | kernels/step | busy ms | gaps/step | median gap µs | launch ms | long ms | barrier ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for g in s["groups"]:
        for r, x in g["ranks"].items():
            for ln, y in x["lanes"].items():
                print(f"| {g['kind']} {g['rows']} | {r} | {ln} | {y['kernels']:.1f} | {y['busy_ms']:.2f} | {y['gaps']:.0f} | "
                      f"{fmt(y['median_gap_us'])} | {y['launch_ms']:.2f} | {y['long_ms']:.2f} | {y['barrier_ms']:.2f} |")
    print()
    labels = [f"{a}-{b}" for a, b in zip(BINS_US, BINS_US[1:])] + [f"{BINS_US[-1]}+"]
    print("## Gaps between dependent kernels, lane 0 (count a step, µs bins)\n")
    print("| step | rank | " + " | ".join(labels) + " |")
    print("|---|---|" + "---|" * len(labels))
    for g in s["groups"]:
        for r, x in g["ranks"].items():
            y = x["lanes"].get("lane0")
            if y:
                print(f"| {g['kind']} {g['rows']} | {r} | " + " | ".join(f"{c / g['steps']:.1f}" for c in y["hist"]) + " |")
    print()
    for g in s["groups"][:3]:
        for r, x in g["ranks"].items():
            print(f"## {g['kind']} {g['rows']}, rank {r}: passes (kernel ms a step)\n")
            print(" | ".join(f"{k} {v:.2f}" for k, v in x["passes"].items()) + "\n")
            print(f"## {g['kind']} {g['rows']}, rank {r}: top ops by kernel time (a step)\n")
            print("| op | calls/step | µs/step | share of busy | µs/call |")
            print("|---|---|---|---|---|")
            for t in x["top"]:
                print(f"| {t['op']} | {t['calls']:.1f} | {t['us']:.0f} | {t['share']:.1f} % | {t['us_call']:.1f} |")
            print()
            if x["long_sites"]:
                print(f"Long waits (≥ 20 µs), by the kernels on either side (a step):\n")
                print("| before -> after | count | µs |")
                print("|---|---|---|")
                for t in x["long_sites"]:
                    print(f"| {t['site']} | {t['count']:.2f} | {t['us']:.0f} |")
                print()
            a = x["ar"]
            if a["calls"]:
                print(f"All-reduces: {a['calls']:.0f} a step, {a['ms']:.2f} ms of kernel time, of which "
                      f"~{a['spin_ms']:.2f} ms waiting for the other rank.\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", action="store_true", help="print the numbers as JSON")
    a = ap.parse_args()
    ranks = load(a.paths)
    s = summary(ranks)
    if a.json:
        json.dump(s, sys.stdout, indent=1, sort_keys=True)
        print()
    else:
        markdown(s, ranks)


if __name__ == "__main__":
    main()
