"""tools/gemma4/g4_check.py - strata-gemma4 against llama.cpp (docs/GEMMA4.md, M2/M3).

    tokenize --tok LLAMA_TOKENIZE --model GGUF --out DIR [--long-only] [--extra FILE]
        the fixed prompts (g4_prompts.py) in the chat format -> DIR/prompts.ids (one per line) and DIR/prompts.json
    ref --url URL --out DIR [--n 64]
        llama-server's greedy answer to each prompt (temperature 0, n_probs 3), idle-gated on /slots -> DIR/ref.json
    cmp --out DIR --gen FILE
        strata-gemma4 --tokens-file's "gen[i]:" lines against ref.json: same tokens, or the first difference with the
        reference's top probabilities at that step
    kl --out DIR --strata BIN --dump BIN --model GGUF [--which 0,1,2]
        teacher-forced on prompt + the reference answer: llama.cpp CPU's full logits (the dump tool, --ngl 0) against
        strata-gemma4's; mean KL(cpu || strata), top-1 agreement
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import g4_prompts  # noqa: E402

V = 262144
EOG = {1, 106, 50}


def tokenize(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.set == "m3":
        texts = [g4_prompts.chat(p) for p in g4_prompts.m3_prompts()]
    elif a.set == "m5":
        texts = [g4_prompts.chat(p) for p in g4_prompts.m5_prompts()]
    elif a.set == "p0":
        texts = [g4_prompts.chat(p) for p in g4_prompts.P0]
    else:
        texts = [] if a.long_only else [g4_prompts.chat(p) for p in g4_prompts.SHORT]
        texts += [g4_prompts.chat(p) for p in g4_prompts.long_prompts()]
    if a.extra:
        texts += [g4_prompts.chat(Path(a.extra).read_text(encoding="utf-8"))]
    rows = []
    for i, t in enumerate(texts):
        f = out / f"prompt{i}.txt"
        f.write_text(t, encoding="utf-8")
        r = subprocess.run([a.tok, "-m", a.model, "-f", str(f), "--ids", "--no-bos", "--log-disable"], capture_output=True,
                           text=True, timeout=600)
        line = [ln for ln in r.stdout.splitlines() if ln.startswith("[")]
        if r.returncode != 0 or not line:
            raise SystemExit(f"tokenize failed: {r.stderr[-2000:]}")
        ids = json.loads(line[-1])
        rows.append({"text": t, "ids": ids})
        print(f"prompt {i}: {len(ids)} tokens, starts {ids[:8]}")
    (out / "prompts.json").write_text(json.dumps(rows), encoding="utf-8")
    (out / "prompts.ids").write_text("\n".join(",".join(map(str, r["ids"])) for r in rows) + "\n", encoding="utf-8")
    return 0


def get(url: str):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


def post(url: str, body: dict):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.loads(r.read())


def idle(url: str, quiet_s: float) -> None:
    """Waits until no slot of the llama-server has been processing for quiet_s seconds."""
    since = None
    while True:
        busy = any(s.get("is_processing") for s in get(url + "/slots"))
        now = time.time()
        if busy:
            since = None
        elif since is None:
            since = now
        elif now - since >= quiet_s:
            return
        time.sleep(5)


def ref(a) -> int:
    out = Path(a.out)
    rows = json.loads((out / "prompts.json").read_text(encoding="utf-8"))
    res = []
    for i, r in enumerate(rows):
        idle(a.url, a.quiet)
        body = {"prompt": r["ids"], "n_predict": a.n, "timings_per_token": False, "temperature": 0.0, "top_k": 1, "n_probs": 3, "cache_prompt": False,
                "return_tokens": True, "post_sampling_probs": False}
        t0 = time.time()
        j = post(a.url + "/completion", body)
        toks = j.get("tokens") or [p["id"] for p in j.get("completion_probabilities", [])]
        probs = []
        for p in j.get("completion_probabilities", []):
            top = p.get("top_logprobs") or p.get("top_probs") or []
            probs.append([(t.get("id"), t.get("logprob", t.get("prob"))) for t in top])
        res.append({"tokens": toks, "top": probs, "text": j.get("content", ""), "ms": (time.time() - t0) * 1000.0})
        print(f"ref {i}: {len(toks)} tokens: {j.get('content', '')[:80]!r}")
    (out / "ref.json").write_text(json.dumps(res), encoding="utf-8")
    return 0


def gen_lines(path: Path) -> dict[int, list[int]]:
    g = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("gen[") and "]:" in ln:
            i = int(ln[4:ln.index("]")])
            g[i] = [int(x) for x in ln.split(":", 1)[1].split()]
    return g


def cmp(a) -> int:
    out = Path(a.out)
    refs = json.loads((out / "ref.json").read_text(encoding="utf-8"))
    g = gen_lines(Path(a.gen))
    same = 0
    for i, r in enumerate(refs):
        rt = r["tokens"]
        st = g.get(i, [])
        n = len(rt)
        k = 0
        while k < n and k < len(st) and st[k] == rt[k]:
            k += 1
        if k == n:
            same += 1
            print(f"prompt {i}: identical ({n} tokens{', to the end of the answer' if rt and rt[-1] in EOG else ''})")
        else:
            top = r["top"][k] if k < len(r["top"]) else []
            print(f"prompt {i}: first difference at token {k} of {n}: reference {rt[k]}, strata {st[k] if k < len(st) else None}; "
                  f"reference top logprobs there {top}")
    print(f"{same} of {len(refs)} identical")
    return 0


def log_softmax(x):
    import numpy as np
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def kl(a) -> int:
    import numpy as np
    out = Path(a.out)
    rows = json.loads((out / "prompts.json").read_text(encoding="utf-8"))
    refs = json.loads((out / "ref.json").read_text(encoding="utf-8"))
    which = [int(x) for x in a.which.split(",")] if a.which else range(len(rows))
    tot_kl, tot_top1, tot_n = 0.0, 0, 0
    for i in which:
        prompt, ans = rows[i]["ids"], refs[i]["tokens"]
        toks, force = ",".join(map(str, prompt)), ",".join(map(str, ans))
        fc, fs = out / f"p{i}.cpu.full", out / f"p{i}.strata.full"
        if not fc.exists():
            r = subprocess.run([a.dump, "--model", a.model, "--tokens", toks, "--force", force, "--ngl", "0",
                                "--dump-full-logits", str(fc)], capture_output=True, text=True, timeout=7200)
            (out / f"p{i}.cpu.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-20000:], encoding="utf-8")
            if r.returncode != 0:
                raise SystemExit(f"dump failed, see {out / f'p{i}.cpu.log'}")
        if a.strata:
            r = subprocess.run([a.strata, "--model", a.model, "--tokens", toks, "--force", force, "--dump-full-logits", str(fs),
                                *a.strata_args.split()], capture_output=True, text=True, timeout=3600)
            (out / f"p{i}.strata.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-20000:], encoding="utf-8")
            if r.returncode != 0:
                raise SystemExit(f"strata failed, see {out / f'p{i}.strata.log'}")
        if not fs.exists():
            continue
        P = log_softmax(np.fromfile(fc, dtype=np.float32).reshape(-1, V))
        Q = log_softmax(np.fromfile(fs, dtype=np.float32).reshape(-1, V))
        n = min(len(P), len(Q))
        P, Q = P[:n], Q[:n]
        k = (np.exp(P) * (P - Q)).sum(axis=1)
        t1 = int((P.argmax(axis=1) == Q.argmax(axis=1)).sum())
        print(f"prompt {i}: {n} steps, mean KL(cpu || strata) {k.mean():.5f} (max {k.max():.5f}), top-1 {t1}/{n}")
        tot_kl += float(k.sum())
        tot_top1 += t1
        tot_n += n
    if tot_n:
        print(f"all: {tot_n} steps, mean KL {tot_kl / tot_n:.5f}, top-1 {tot_top1}/{tot_n} ({100.0 * tot_top1 / tot_n:.1f}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    t = sp.add_parser("tokenize")
    t.add_argument("--tok", required=True)
    t.add_argument("--model", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--long-only", action="store_true")
    t.add_argument("--set", default="m2", choices=["m2", "m3", "m5", "p0"])
    t.add_argument("--extra", default="")
    r = sp.add_parser("ref")
    r.add_argument("--url", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=64)
    r.add_argument("--quiet", type=float, default=120.0)
    c = sp.add_parser("cmp")
    c.add_argument("--out", required=True)
    c.add_argument("--gen", required=True)
    k = sp.add_parser("kl")
    k.add_argument("--out", required=True)
    k.add_argument("--strata", default="")
    k.add_argument("--strata-args", default="")
    k.add_argument("--dump", required=True)
    k.add_argument("--model", required=True)
    k.add_argument("--which", default="")
    a = ap.parse_args()
    return {"tokenize": tokenize, "ref": ref, "cmp": cmp, "kl": kl}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
