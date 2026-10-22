#!/usr/bin/env python3
"""MAINLOBE load + measurement for the batch-acceptance diagnosis (a superset of t0load.py's protocol).

usage: mlload.py URL MODEL USERS TEMP KIND MAXTOK LABEL [--prompts nonce|same|distinct] [--seed N|perrow]
                 [--texts FILE]

  --prompts nonce     t0load's: the same prompt with a per-user nonce at the very start (default)
            same      byte-identical prompts (no nonce): every row is the same sequence
            distinct  a different prompt per user (8 per kind), so even T=0 rows diverge
  --seed N            every user sends seed N (with --prompts same at T>0, rows are then identical,
                      draw for draw, which is the control for a defect that needs rows to differ)
  --seed perrow       user i sends seed 1000+i (reproducible but different rows)
  --texts FILE        append each completion as a JSON line (label, users, temp, kind, i, text)

Prints one JSON line like t0load.py: wall tok/s, decode steps, ms/step, tokens/step/user, per-position acceptance
from /stats + /metrics deltas; plus `tsu_from_accept` = 1 + a0 + a0*a1 + ... from the conditional acceptances,
which has no ramp/tail effect (t0load's tokens/step/user divides by every decode step, including those with fewer
than USERS rows; RefEngine's figure counts full-batch steps only), and `distinct_texts`.
"""
import json, re, sys, threading, time, urllib.request

STORY = "Write a long adventure story about a lighthouse keeper who finds a message in a bottle."
CODE = ("Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, type hints, "
        "docstrings and a full pytest test suite.")
DISTINCT = {
    "story": [STORY,
              "Write a long science-fiction story about a botanist stranded on a tidally locked moon.",
              "Write a long mystery story set in a snowed-in mountain observatory in 1923.",
              "Write a long fantasy story about a cartographer whose maps change the land they describe.",
              "Write a long story about two rival bakers in a small coastal town during a storm.",
              "Write a long heist story about a crew robbing a museum of clocks.",
              "Write a long story about a deep-sea welder who hears music through the hull.",
              "Write a long story about a retired detective teaching chess in a prison."],
    "code": [CODE,
             "Write a complete Python module implementing a token-bucket rate limiter with asyncio support, type "
             "hints, docstrings and a full pytest test suite.",
             "Write a complete Python module implementing a trie with prefix search, deletion and serialization, "
             "with type hints, docstrings and a full pytest test suite.",
             "Write a complete Python module implementing a priority task scheduler with retries and backoff, "
             "with type hints, docstrings and a full pytest test suite.",
             "Write a complete Python module implementing a CSV-to-SQLite importer with schema inference, with "
             "type hints, docstrings and a full pytest test suite.",
             "Write a complete Python module implementing an interval tree with overlap queries, with type hints, "
             "docstrings and a full pytest test suite.",
             "Write a complete Python module implementing a simple JSON-RPC 2.0 server over TCP, with type hints, "
             "docstrings and a full pytest test suite.",
             "Write a complete Python module implementing a consistent-hashing ring with virtual nodes, with type "
             "hints, docstrings and a full pytest test suite."],
}
SAME = {"story": STORY, "code": CODE}


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


def metrics(base):
    try:
        st = json.loads(get(base + "/stats"))
        m = get(base + "/metrics")
    except Exception:
        return None
    pos = {}
    for kind in ("reached", "accepted"):
        for p, v in re.findall(r'radiance:draft_position_%s_total\{[^}]*position="(\d+)"\} ([\d.e+]+)' % kind, m):
            pos.setdefault(int(p), {})[kind] = float(v)
    return {"steps": st.get("steps_decode", 0), "ns": st.get("step_ns_decode", 0), "pos": pos}


def prompt_for(kind, mode, i):
    if mode == "same":
        return SAME[kind]
    if mode == "distinct":
        lst = DISTINCT[kind]
        return lst[i % len(lst)]
    return f"[{i}-{time.time_ns()}] {SAME[kind]}"


def one(base, model, prompt, temp, maxtok, seed, out, i):
    body = {"model": model, "max_tokens": maxtok, "temperature": temp, "top_p": 0.95, "top_k": 20,
            "ignore_eos": True, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}]}
    if temp == 0:
        body.pop("top_p"); body.pop("top_k")
    if seed is not None:
        body["seed"] = seed
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    out[i] = (d["usage"]["completion_tokens"], time.time() - t0, d["choices"][0]["message"].get("content", ""))


def main():
    a = sys.argv[1:]
    opts = {"--prompts": "nonce", "--seed": None, "--texts": None}
    for k in list(opts):
        if k in a:
            j = a.index(k); opts[k] = a[j + 1]; del a[j:j + 2]
    base, model, users, temp, kind, maxtok = a[0], a[1], int(a[2]), float(a[3]), a[4], int(a[5])
    label = a[6] if len(a) > 6 else ""
    mode = opts["--prompts"]
    seed_opt = opts["--seed"]
    before = metrics(base)
    t_start = time.time()
    out = {}
    th = []
    for i in range(users):
        seed = None if seed_opt is None else (1000 + i if seed_opt == "perrow" else int(seed_opt))
        th.append(threading.Thread(target=one, args=(base, model, prompt_for(kind, mode, i), temp, maxtok, seed,
                                                     out, i)))
    for t in th: t.start()
    for t in th: t.join()
    wall = time.time() - t_start
    toks = sum(v[0] for v in out.values())
    res = {"label": label, "users": users, "temp": temp, "kind": kind, "prompts": mode, "seed": seed_opt,
           "tokens": toks, "wall_s": round(wall, 2), "total_tps": round(toks / wall, 1),
           "per_req_tps": round(sum(v[0] / v[1] for v in out.values()) / users, 1)}
    after = metrics(base)
    if before and after:
        ds = after["steps"] - before["steps"]; dns = after["ns"] - before["ns"]
        res["steps"] = ds
        res["ms_step"] = round(dns / ds / 1e6, 2) if ds else None
        res["tok_step_user"] = round(toks / ds / users, 3) if ds else None
        acc = {}
        for p in after["pos"]:
            r = after["pos"][p].get("reached", 0) - before["pos"].get(p, {}).get("reached", 0)
            c = after["pos"][p].get("accepted", 0) - before["pos"].get(p, {}).get("accepted", 0)
            if r > 0: acc[p] = round(c / r, 3)
        res["pos_accept"] = acc
        # Expected tokens a verify from the conditional acceptances (no tail effect).
        e, run = 1.0, 1.0
        for p in sorted(acc):
            run *= acc[p]; e += run
        res["tsu_from_accept"] = round(e, 3)
    if opts["--texts"]:
        with open(opts["--texts"], "a") as f:
            for i in sorted(out):
                f.write(json.dumps({"label": label, "users": users, "temp": temp, "kind": kind, "prompts": mode,
                                    "seed": seed_opt, "i": i, "text": out[i][2]}) + "\n")
    texts = [out[i][2] for i in sorted(out)]
    res["distinct_texts"] = len(set(texts))
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
