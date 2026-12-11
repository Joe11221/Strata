"""tools/gemma4/g4_serve_test.py - strata-gemma4 --serve end to end (M3 conversation cache, M4 protocol), on the engine's
own line protocol (the lines serve/server.py writes and reads: GEN / T / DONE / PP / STOP, BGEN / BT / BDONE / BADM).

    python g4_serve_test.py --bin BIN --model GGUF --prompts DIR/prompts.json --which 0 [--batch 2 --ctx 16384] [--out F]

Conversation test on prompt `which`: (1) the prompt alone; (2) its continuation as a chat client re-renders it (the
previous answer as history WITHOUT the thinking channel the generation prompt carried, plus a new user turn): it diverges
just before the first prompt's end, so the engine resumes from the checkpoint it left there; (3) the exact continuation
(prompt + answer + new turn): a pure extension of the held tokens; (4) an unrelated prompt (the state is read afresh);
(5) request 2 again from a fresh state: its answer must match (2)'s.  With --batch 2 also two BGEN requests side by side
and their BT streams, checked against the same prompts answered one at a time.
"""
from __future__ import annotations

import argparse
import json
import queue
import subprocess
import threading
import time

TURN_END, TURN, CHAN, CHAN_END = 106, 105, 100, 101


class Engine:
    def __init__(self, cmd: list[str], log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        self.q: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for ln in self.p.stdout:
            self.q.put(ln.rstrip("\n"))
        self.q.put("EOF")

    def line(self, timeout=600.0) -> str:
        return self.q.get(timeout=timeout)

    def send(self, s: str):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def ready(self) -> str:
        while True:
            ln = self.line(1800)
            if ln.startswith("READY") or ln == "EOF":
                return ln

    def gen(self, ids: list[int], max_new: int, extra: str = "") -> dict:
        self.send(f"GEN {max_new} {extra}{','.join(map(str, ids))}".replace("  ", " "))
        toks, pp = [], []
        while True:
            ln = self.line()
            if ln.startswith("T "):
                toks.append(int(ln[2:]))
            elif ln.startswith("PP "):
                pp.append(ln)
            elif ln.startswith("DONE") or ln.startswith("ERR") or ln == "EOF":
                f = ln.split()
                d = {"tokens": toks, "done": ln, "pp_lines": len(pp)}
                if ln.startswith("DONE"):
                    d.update(produced=int(f[1]), prompt=int(f[2]), prompt_ms=float(f[3]), decode_ms=float(f[4]), finish=f[5],
                             reuse=int(f[8]), fresh=int(f[14]))
                return d


def chat_user(text_ids: list[int]) -> list[int]:
    return text_ids


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--which", type=int, default=0)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--follow", default="", help="the new user turn's ids (comma list), already tokenized")
    ap.add_argument("--kv-int8", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = json.load(open(a.prompts, encoding="utf-8"))
    P = rows[a.which]["ids"]
    other = rows[(a.which + 1) % len(rows)]["ids"]
    follow = [int(x) for x in a.follow.split(",")] if a.follow else [107]   # the new user turn's text ids
    log = open((a.out or "/tmp/g4serve") + ".engine.log", "w")
    cmd = [a.bin, "--model", a.model, "--max-context", str(a.ctx), "--serve"] + (["--batch", str(a.batch)] if a.batch else []) + (["--kv", "int8"] if a.kv_int8 else [])
    e = Engine(cmd, log)
    res = {"ready": e.ready()}
    print(res["ready"], flush=True)
    r1 = e.gen(P, a.n)
    A = r1["tokens"]
    body = A[:-1] if A and A[-1] == TURN_END else A
    new_turn = [TURN_END, 107, TURN, 2364, 107] + follow + [TURN_END, 107, TURN, 4368, 107, CHAN, 45518, 107, CHAN_END]
    # the generation prompt ended <|turn>model\n<|channel>thought\n<channel|>: a client's history keeps <|turn>model\n
    # and the answer only (the template strips the thinking channel), so the re-rendered conversation leaves P 4 tokens
    # before its end
    assert P[-4:] == [CHAN, 45518, 107, CHAN_END], P[-6:]
    rerender = P[:-4] + body + new_turn
    exact = P + body + new_turn
    r2 = e.gen(rerender, a.n)
    r3 = e.gen(exact, a.n)
    r4 = e.gen(other, 8)
    r5 = e.gen(rerender, a.n)
    # (6) the exact continuation of what the session now holds (r5's prompt and every answer token it fed back): a pure
    # extension, so every held token is reused
    A5 = r5["tokens"]
    held = rerender + A5[:-1]
    r6 = e.gen(held + ([TURN_END] if A5[-1] != TURN_END else [A5[-1]]) + new_turn[1:], a.n)
    res.update(r1=r1, r2=r2, r3=r3, r4=r4, r5=r5, r6=r6)
    print(f"pure extension (r6): reused {r6.get('reuse')} of {len(held)} held tokens")
    for k in ("r1", "r2", "r3", "r4", "r5", "r6"):
        r = res[k]
        print(f"{k}: {r['done']}  (prompt {r.get('prompt')}, reused {r.get('reuse')}, read {r.get('fresh')}, PP lines {r['pp_lines']})")
    same = r2["tokens"] == r5["tokens"]
    k = 0
    while k < min(len(r2["tokens"]), len(r5["tokens"])) and r2["tokens"][k] == r5["tokens"][k]:
        k += 1
    print(f"resumed answer (r2) vs fresh answer (r5): {'identical' if same else f'first difference at token {k}'}")
    res["resume_identical"] = same
    if a.batch >= 2:
        # two BGEN side by side: slot 0 gets P, slot 1 the other prompt; each stream against the same prompt alone
        solo = {0: e.gen(P, a.n)["tokens"], 1: e.gen(other, a.n)["tokens"]}
        e.send(f"BGEN 0 {a.n} " + ",".join(map(str, P)))
        e.send(f"BGEN 1 {a.n} " + ",".join(map(str, other)))
        streams = {0: [], 1: []}
        done = set()
        adm = 0
        t0 = time.time()
        while len(done) < 2 and time.time() - t0 < 600:
            ln = e.line()
            f = ln.split()
            if ln.startswith("T "):
                streams[adm].append(int(f[1]))   # a BGEN's first token comes as T before its BADM
            elif ln.startswith("BADM"):
                if f[2] == "0":
                    done.add(int(f[1]))
                adm = 1
            elif ln.startswith("BT "):
                streams[int(f[1])].append(int(f[2]))
            elif ln.startswith("BDONE"):
                done.add(int(f[1]))
                print(ln)
            elif ln.startswith("ERR") or ln == "EOF":
                print(ln)
                break
        for s in (0, 1):
            print(f"slot {s}: batched {'identical to' if streams[s] == solo[s] else 'differs from'} the request alone "
                  f"({len(streams[s])} / {len(solo[s])} tokens)")
        res["batch"] = {"streams": streams, "solo": solo}
    e.p.stdin.close()
    e.p.wait(timeout=120)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
