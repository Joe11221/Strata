"""tools/gemma4/g4_hitrate.py - Phase 0 (docs/GEMMA4_PORT_PLAN.md): the decode hit rate an expert cache would get, from
strata-gemma4 --dump-routing logs (int16 [row][layer][K]) and the --tokens-file "gen[i]:" lines that say which rows are
whose (an answer of g tokens fed g - 1 rows).

    python g4_hitrate.py --log ROUTING --gen GEN_TXT [--layers 30 --experts 128 --k 8]

The prompts are split in two halves (even / odd): the resident set is ranked on one half's counts and scored on the other's
rows (held-out), and the other way round; the two are averaged.  Also printed: the oracle (ranked on the rows it is scored
on), and a per-layer split (every layer the same number of resident experts) against the global ranking (pairs across all
layers, as an STRP profile ranks them).
"""
from __future__ import annotations

import argparse

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--layers", type=int, default=30)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--profile", default="", help="score this STRP ranking on every row of the log instead (held out)")
    a = ap.parse_args()
    L, E, K = a.layers, a.experts, a.k
    r = np.fromfile(a.log, dtype=np.int16).reshape(-1, L, K).astype(np.int64)
    lens = []
    for ln in open(a.gen, encoding="utf-8"):
        if ln.startswith("gen[") and "]:" in ln:
            lens.append(max(0, len(ln.split(":", 1)[1].split()) - 1))
    if sum(lens) != len(r):
        raise SystemExit(f"{len(r)} logged rows, but the gen lines account for {sum(lens)}")
    owner = np.repeat(np.arange(len(lens)), lens)
    flat = r + (np.arange(L)[None, :, None] * E)          # (layer, expert) -> layer * E + expert
    if a.profile:
        import struct
        raw = open(a.profile, "rb").read()
        n = struct.unpack("<5I", raw[4:24])[4]
        rank = [l * E + e for l, e in struct.iter_unpack("<2H", raw[24:24 + 4 * n])]
        seen = set(rank)
        rank += [i for i in range(L * E) if i not in seen]
        score = np.bincount(flat.ravel(), minlength=L * E)
        print(f"{a.profile} scored on {len(r)} decode rows of {len(lens)} answers")
        print(f"{'resident':>9} {'hit rate':>9}")
        for frac in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
            res = np.zeros(L * E, bool)
            res[rank[:int(round(L * E * frac))]] = True
            print(f"{100 * frac:8.0f}% {100 * score[res].sum() / score.sum():8.1f}%")
        return 0
    def counts(mask):
        return np.bincount(flat[mask].ravel(), minlength=L * E)
    halves = [owner % 2 == 0, owner % 2 == 1]
    c = [counts(h) for h in halves]
    print(f"{len(r)} decode rows from {len(lens)} answers; {L * E} (layer, expert) pairs")
    tot = c[0] + c[1]
    used = int((tot > 0).sum())
    print(f"pairs ever picked: {used} of {L * E} ({100.0 * used / (L * E):.1f}%)")
    srt = np.sort(tot)[::-1]
    cum = np.cumsum(srt) / srt.sum()
    print("share of picks on the most-used pairs: " + ", ".join(f"top {p}% {100.0 * cum[int(L * E * p / 100) - 1]:.1f}%" for p in (10, 25, 50, 75)))
    print(f"{'resident':>9} {'held-out':>9} {'oracle':>8} {'per-layer':>10}")
    for frac in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0):
        n = int(round(L * E * frac))
        held, orc, per = [], [], []
        for i in (0, 1):
            rank_on, score = c[i], c[1 - i]
            res = np.zeros(L * E, bool)
            res[np.argsort(-rank_on, kind="stable")[:n]] = True
            held.append(score[res].sum() / max(1, score.sum()))
            reso = np.zeros(L * E, bool)
            reso[np.argsort(-score, kind="stable")[:n]] = True
            orc.append(score[reso].sum() / max(1, score.sum()))
            per_l = int(round(E * frac))
            resl = np.zeros(L * E, bool)
            for l in range(L):
                blk = rank_on[l * E:(l + 1) * E]
                resl[l * E + np.argsort(-blk, kind="stable")[:per_l]] = True
            per.append(score[resl].sum() / max(1, score.sum()))
        print(f"{100 * frac:8.0f}% {100 * np.mean(held):8.1f}% {100 * np.mean(orc):7.1f}% {100 * np.mean(per):9.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
