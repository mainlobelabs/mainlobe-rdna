#!/usr/bin/env python3
"""Weight-space error of the trunk projections of the bf16 Orca checkpoint under libquant-like
round-to-nearest grids (a numpy re-implementation of lq_grid.cpp's symmetric int path):
codes clamp-sym or full, a bf16 scale per (row, 128), rule=absmax or rule=search (21 multiples of
the absmax scale from 0.70 to 1.10 plus their least-squares refits, each rounded to bf16, the least
squared error kept). Reports rel_fro = ||W_hat - W|| / ||W|| per tensor and grid.

Usage: python3 -I mainlobe/tools/int6_qerr.py CHECKPOINT_DIR LAYER [LAYER...]   (mainlobe/INT6.md §6.3; numpy, CPU)"""
import json
import os
import struct
import sys

import numpy as np


def bf16_round(x):
    """f32 -> bf16 -> f32, round to nearest even."""
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def load(ckpt, name, index):
    shard = os.path.join(ckpt, index[name])
    with open(shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr[name]
        assert meta["dtype"] == "BF16", meta["dtype"]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        raw = np.frombuffer(f.read(b - a), dtype=np.uint16)
    w = (raw.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
    return w


def codes(x, s, qmin, qmax):
    q = x / s
    r = np.where(q < 0, np.ceil(q - 0.5), np.floor(q + 0.5))   # half away from zero
    return np.clip(r, qmin, qmax)


def rtn(w, bits, clamp, rule):
    """Fake-quantise w [N, K] on the symmetric int grid; returns the decoded weight."""
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax if clamp == "sym" else -(1 << (bits - 1))
    N, K = w.shape
    g = w.reshape(N, K // 128, 128).astype(np.float64)
    amax = np.abs(g).max(axis=2, keepdims=True)
    s0 = amax / qmax
    s0 = np.where(s0 == 0, 1e-12, s0)
    if rule == "absmax":
        s = bf16_round(s0).astype(np.float64)
        s = np.where(s == 0, 1e-12, s)
        return (codes(g, s, qmin, qmax) * s).reshape(N, K)
    best_s = bf16_round(s0).astype(np.float64)
    best_s = np.where(best_s == 0, 1e-12, best_s)
    best_e = ((codes(g, best_s, qmin, qmax) * best_s - g) ** 2).sum(axis=2, keepdims=True)
    for k in range(-15, 6):
        s = bf16_round(s0 * (1.0 + 0.02 * k)).astype(np.float64)
        s = np.where(s == 0, 1e-12, s)
        d = codes(g, s, qmin, qmax)
        e = ((d * s - g) ** 2).sum(axis=2, keepdims=True)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_s = np.where(m, s, best_s)
        sxd = (g * d).sum(axis=2, keepdims=True)
        sdd = (d * d).sum(axis=2, keepdims=True)
        ok = (sdd > 0) & (sxd != 0)
        t = bf16_round(np.where(ok, sxd / np.where(sdd > 0, sdd, 1), s0)).astype(np.float64)
        t = np.where(t == 0, 1e-12, t)
        e2 = ((codes(g, t, qmin, qmax) * t - g) ** 2).sum(axis=2, keepdims=True)
        m2 = ok & (e2 < best_e)
        best_e = np.where(m2, e2, best_e)
        best_s = np.where(m2, t, best_s)
    return (codes(g, best_s, qmin, qmax) * best_s).reshape(N, K)


def main():
    ckpt = sys.argv[1]
    index = json.load(open(os.path.join(ckpt, "model.safetensors.index.json")))["weight_map"]
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    cfg = cfg.get("text_config", cfg)
    types = cfg["layer_types"]
    pre = "model.language_model.layers"
    grids = [("i8 sym search", 8, "sym", "search"), ("i6 sym search", 6, "sym", "search"),
             ("i6 full search", 6, "full", "search"), ("i6 sym absmax", 6, "sym", "absmax")]
    print("tensor".ljust(44), "".join(g[0].rjust(16) for g in grids), "  i6/i8", flush=True)
    for layer in map(int, sys.argv[2:]):
        names = (["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"]
                 if types[layer] == "linear_attention" else ["self_attn.q_proj", "self_attn.o_proj"])
        for nm in names:
            full = f"{pre}.{layer}.{nm}.weight"
            w = load(ckpt, full, index).astype(np.float64)
            nw = np.linalg.norm(w)
            rel = [np.linalg.norm(rtn(w, b, c, r) - w) / nw for _, b, c, r in grids]
            print(f"L{layer}.{nm} {list(w.shape)}".ljust(44),
                  "".join(f"{x:16.4e}" for x in rel), f"  {rel[1] / rel[0]:5.2f}", flush=True)


main()
