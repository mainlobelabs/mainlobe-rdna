#!/usr/bin/env python3
"""MAINLOBE: mainlobe/timeline.py on a synthetic two-rank capture with known answers.

Each of steps 10..12 is the same 1 ms period on both ranks. Lane 0, in queue order (offsets in us):
  K1 gemm 0-10 | K2 hc_read 12-22 | AR ar_hc_write 25-40 (rank 1 starts it at 30) | W barrier wait
  40-60 | K3 gemm 62-70 | K4 embed_lookup_q 170-175 | K5 draft gemm 180-190 | R record 190.5-191 |
  B blit 192-193 | E record 999-1000
Lane 1: one unordered prefetch kernel 30-50. So per step: 8 kernels; busy 69 us on rank 0 (64 on
rank 1, whose all-reduce starts later and is covered by the prefetch); gaps K1-K2 2, K2-AR 3 (8),
AR-K3 22 across a wait (a barrier wait), K3-K4 100 (long), K4-K5 5, K5-B 2 across a record
(launch), and from B to the next step's K1 807 (long; none before step 10's K1). Rank 0 spins 5 us
in each all-reduce waiting for rank 1.

The record format is tests/timeline_test.cpp's: the line it pins is parsed here too.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "mainlobe", "timeline.py")
spec = importlib.util.spec_from_file_location("timeline", SCRIPT)
timeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timeline)

failures = 0


def check(cond, what):
    global failures
    if not cond:
        failures += 1
        print(f"  FAIL {what}")


def near(a, b, tol=1e-6):
    return a is not None and abs(a - b) <= tol


def pkt(step, q, lane, role, idx, pk, b, e, op=None, shape=None, opi=None, kern=None, what=None,
        kind="verify", draft=0, ordered=1, rank=0):
    return {"step": step, "kind": kind, "draft": draft, "rows": 4, "seqs": 1, "rank": rank, "q": q,
            "lane": lane, "role": role, "idx": idx, "pk": pk, "what": what, "op": op, "shape": shape,
            "opi": opi, "w": "-" if op else None, "kern": kern, "ord": ordered, "sys": 0, "b": b, "e": e}


def capture(rank):
    us = 1000
    out = []
    for k in (10, 11, 12):
        t = 1_000_000_000 + (k - 10) * 1_000_000
        i0 = (k - 10) * 10
        ar0 = 25 * us + (5 * us if rank == 1 else 0)
        L0 = lambda i, pk, b, e, **kw: out.append(pkt(k, 2, 0, "lane0", i0 + i, pk, t + b, t + e, rank=rank, **kw))
        L0(0, "kernel", 0, 10 * us, op="gemm_nt_q", shape="N=2560 K=3072", opi=10, kern="g")
        L0(1, "kernel", 12 * us, 22 * us, op="hc_read", shape="hc=4", opi=11, kern="h")
        L0(2, "kernel", ar0, 40 * us, op="ar_hc_write", shape="n=2560", opi=50, kern="a")
        L0(3, "barrier", 40 * us, 60 * us, what="wait")
        L0(4, "kernel", 62 * us, 70 * us, op="gemm_nt_q", shape="N=2560 K=3072", opi=12, kern="g")
        L0(5, "kernel", 170 * us, 175 * us, op="embed_lookup_q", shape="n=2560", opi=13, kern="e")
        L0(6, "kernel", 180 * us, 190 * us, op="gemm_nt_q", shape="N=256 K=2560", opi=60, kern="g",
           kind="draft", draft=-1)
        L0(7, "barrier", 190_500, 191 * us, what="record", kind="glue")
        L0(8, "blit", 192 * us, 193 * us, kern="aql_copy16", kind="glue")
        L0(9, "barrier", 999 * us, 1000 * us, what="record", kind="glue")
        out.append(pkt(k, 7, 1, "lane1", k - 10, "kernel", t + 30 * us, t + 50 * us, op="prefetch",
                       shape="bytes=1", opi=70, kern="p", ordered=0, rank=rank))
    out.append(pkt(10, 9, -1, "mover", 0, "barrier", None, None, what="hold", rank=rank))
    t13 = 1_000_000_000 + 3_000_000
    out.append(pkt(13, 2, 0, "lane0", 30, "kernel", t13, t13 + 10 * us, op="gemm_nt_q",
                   shape="N=2560 K=3072", opi=10, kern="g", rank=rank))
    return out


def write(d, stamp, rank, pkts):
    head = {"format": "radiance-timeline/1", "rank": rank, "world": 2, "card": rank, "pid": 1,
            "window": [10, 13], "requested": [10, 13], "steps": [10, 13], "partial": False,
            "full_at": None, "packets": len(pkts), "untimed": 1, "dropped": 0, "ts_freq": 1000000000,
            "queues": [{"q": 2, "lane": 0, "role": "lane0"}, {"q": 7, "lane": 1, "role": "lane1"}]}
    with open(os.path.join(d, f"timeline-{stamp}-rank{rank}.jsonl"), "w") as f:
        f.write(json.dumps(head) + "\n")
        for p in pkts:
            f.write(json.dumps(p) + "\n")


def main():
    # The line tests/timeline_test.cpp pins (a_record_is_one_line_of_json).
    golden = json.loads('{"step":128,"kind":"verify","draft":0,"rows":4,"seqs":1,"rank":0,"q":2,"lane":0,'
                        '"role":"lane0","idx":918233,"pk":"kernel","what":null,"op":"gemm_nt_q",'
                        '"shape":"N=2560 K=3072 group=128 dtype=fp8a8","opi":1191,'
                        '"w":"blk.0.attn_output.weight","kern":"gemm_fp8a8_kernel<4, 1, true, false>",'
                        '"ord":1,"sys":0,"b":51870123456789,"e":51870123468800}')
    check(timeline.label(golden) == "gemm_nt_q N=2560 K=3072 group=128 dtype=fp8a8", "label of the pinned line")
    check(timeline.pass_of(golden) == "trunk", "pass of the pinned line")
    check(timeline.lane_of(golden) == "lane0", "lane of the pinned line")
    check(all(timeline.collective(o) for o in ("all_reduce", "all_gather", "ar_gather_hc_write",
                                               "ar_rmsnorm_quant_i8")), "collectives")
    check(not any(timeline.collective(o) for o in ("gather_rows", "moe_gather", None, "")), "not collectives")

    with tempfile.TemporaryDirectory() as d:
        for r in (0, 1):
            write(d, "20261025-000000", r, capture(r))
        write(d, "20261024-000000", 0, [])          # an older capture: a directory means the newest
        s = timeline.summary(timeline.load([d]))
        check(s["window"] == [10, 13], f"window {s['window']}")
        check(len(s["groups"]) == 1, f"{len(s['groups'])} groups")
        g = s["groups"][0]
        check((g["kind"], g["rows"], g["steps"]) == ("verify", 4, 3), f"group {g['kind']} {g['rows']} {g['steps']}")
        for r, busy, launch, med in ((0, 0.069, 0.012, 5.0), (1, 0.064, 0.017, 8.0)):
            x = g["ranks"][r]
            check(near(x["kernels"], 8), f"rank {r} kernels {x['kernels']}")
            check(near(x["span_ms"], 1.0), f"rank {r} span {x['span_ms']}")
            check(near(x["busy_ms"], busy), f"rank {r} busy {x['busy_ms']}")
            check(near(x["idle_ms"], 1.0 - busy), f"rank {r} idle {x['idle_ms']}")
            check(near(x["launch_ms"], launch), f"rank {r} launch {x['launch_ms']}")
            check(near(x["long_ms"], (3 * 100 + 2 * 807) / 3 / 1000), f"rank {r} long {x['long_ms']}")
            check(near(x["barrier_ms"], 0.022), f"rank {r} barrier {x['barrier_ms']}")
            check(near(x["median_gap_us"], med), f"rank {r} median {x['median_gap_us']}")
            l0, l1 = x["lanes"]["lane0"], x["lanes"]["lane1"]
            check(near(l0["kernels"], 7) and near(l1["kernels"], 1), f"rank {r} lane kernels")
            check(near(l0["busy_ms"], busy - 0.010 if r == 0 else 0.054), f"rank {r} lane0 busy {l0['busy_ms']}")
            check(near(l1["busy_ms"], 0.020), f"rank {r} lane1 busy {l1['busy_ms']}")
            check(near(l0["gaps"], 20 / 3), f"rank {r} lane0 gaps {l0['gaps']}")
            check(l1["gaps"] == 0, f"rank {r} lane1: unordered kernels have no dependent gap")
            want = [0, 0, 6, 3, 3, 0, 0, 0, 3, 0, 3, 2] if r == 0 else [0, 0, 6, 0, 3, 0, 3, 0, 3, 0, 3, 2]
            check(l0["hist"] == want, f"rank {r} histogram {l0['hist']}")
            check(x["top"][0]["op"] == "prefetch bytes=1" and near(x["top"][0]["us"], 20.0),
                  f"rank {r} top op {x['top'][0]}")
            gemm = [t for t in x["top"] if t["op"] == "gemm_nt_q N=2560 K=3072"][0]
            check(near(gemm["calls"], 2) and near(gemm["us"], 18.0), f"rank {r} gemm {gemm}")
            check(near(x["passes"]["trunk"], 0.068 if r == 0 else 0.063), f"rank {r} trunk {x['passes']}")
            check(near(x["passes"]["draft history"], 0.010) and near(x["passes"]["glue"], 0.001),
                  f"rank {r} passes {x['passes']}")
            top_site = x["long_sites"][0]
            check(top_site["site"] == "blit aql_copy16 -> gemm_nt_q N=2560 K=3072" and near(top_site["us"], 538.0),
                  f"rank {r} long site {top_site}")
            check(near(x["ar"]["calls"], 1), f"rank {r} AR calls {x['ar']}")
            check(near(x["ar"]["ms"], 0.015 if r == 0 else 0.010), f"rank {r} AR ms {x['ar']}")
            check(near(x["ar"]["spin_ms"], 0.005 if r == 0 else 0.0), f"rank {r} AR spin {x['ar']}")
        check(s["untimed"] == {0: 1, 1: 1}, f"untimed {s['untimed']}")
        # The script itself, both outputs.
        md = subprocess.run([sys.executable, "-I", SCRIPT, d], capture_output=True, text=True)
        check(md.returncode == 0, f"markdown run: {md.stderr}")
        check("| verify 4 | 0 | 3 | 8 | 1.00 | 0.07 | 0.93 |" in md.stdout, "markdown step row")
        js = subprocess.run([sys.executable, "-I", SCRIPT, "--json",
                             os.path.join(d, "timeline-20261025-000000-rank0.jsonl")],
                            capture_output=True, text=True)
        check(js.returncode == 0 and json.loads(js.stdout)["ranks"] == [0], f"one rank alone: {js.stderr}")
        one = json.loads(js.stdout)["groups"][0]["ranks"]["0"]
        check(near(one["ar"]["spin_ms"], 0.0), "no spin estimate from one rank")

    print(f"timeline_script_test: {'FAILED' if failures else 'ok'} ({failures} failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
