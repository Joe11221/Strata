"""tools/gemma4/g4_profile.py - Gemma 4's expert profile from strata-gemma4 --dump-expert-profile counts (decision 28).

    python g4_profile.py --counts A.counts [B.counts ...] --out PROFILE.strp [--provenance JSON-STRING]

Sums the decode counts of every file (the prompt counts break ties), ranks the (layer, expert) pairs by them and writes
an STRP v1 profile (tools/make_profile.py's format: "STRP", version 1, n_layers, n_expert, slots, n_ranked, then the
ranked (layer, expert) pairs as uint16), plus PROFILE.strp.json: the inputs, their row counts and the provenance given.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provenance", default="{}")
    a = ap.parse_args()
    dec, pro = {}, {}
    L = E = 0
    per_file = []
    for f in a.counts:
        n = 0
        for ln in open(f, encoding="utf-8"):
            p = ln.split()
            if len(p) != 4 or not p[0].isdigit():
                continue
            l, e, d, q = (int(x) for x in p)
            dec[(l, e)] = dec.get((l, e), 0) + d
            pro[(l, e)] = pro.get((l, e), 0) + q
            L, E = max(L, l + 1), max(E, e + 1)
            n += d
        per_file.append({"file": f, "decode_picks": n})
    pairs = sorted(dec, key=lambda k: (-dec[k], -pro.get(k, 0), k))
    with open(a.out, "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, L, E, L * E, len(pairs)))
        for l, e in pairs:
            f.write(struct.pack("<2H", l, e))
    sha = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    meta = {"format": "STRP v1", "layers": L, "experts": E, "pairs": len(pairs), "sha256": sha, "inputs": per_file,
            "decode_picks": sum(dec.values()), "prompt_picks": sum(pro.values()), **json.loads(a.provenance)}
    open(a.out + ".json", "w", encoding="utf-8").write(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: meta[k] for k in ("pairs", "decode_picks", "prompt_picks", "sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
