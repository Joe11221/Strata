"""tools/gemma4/g4_slots.py - Phase 0 slot checks on the engine's own protocol (strata-gemma4 --serve --batch N):

    smoke --bin B --model M --prompts P.json --slots 4 [--kv fp8] [--ctx 32768]
        N BGEN requests at once (different prompts), every BT stream to its BDONE; the start line and the free memory
    reader --bin B --model M --prompts P.json --reader R.json:IDX [--kv fp8] [--ctx 32768] [--windows 1]
        slot 0 decodes a long answer; 5 s in, slot 1 reads a long prompt (R.json's prompt IDX).  Reported: slot 0's decode
        rate before, during and after the read (time-stamped BT lines), and the read's own prompt time (its DONE / PP lines).
        STRATA_G4_READ_WINDOWS = --windows (decode windows of the other slots between two chunks of a read)
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
import time


class Eng:
    def __init__(self, cmd, env, log):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=env)
        self.q: queue.Queue = queue.Queue()
        threading.Thread(target=self._rd, daemon=True).start()

    def _rd(self):
        for ln in self.p.stdout:
            self.q.put((time.monotonic(), ln.rstrip("\n")))
        self.q.put((time.monotonic(), "EOF"))

    def get(self, t=900):
        return self.q.get(timeout=t)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def quit(self):
        """QUIT, then wait for the engine to exit (its VRAM is free for the next start only then)."""
        try:
            self.send("QUIT")
            self.p.stdin.close()
        except OSError:
            pass
        self.p.wait(timeout=120)

    def ready(self):
        while True:
            _, ln = self.get(1800)
            if ln.startswith("READY") or ln == "EOF":
                return ln


def start(a, slots, windows=None):
    env = dict(os.environ)
    if windows is not None:
        env["STRATA_G4_READ_WINDOWS"] = str(windows)
    cmd = [a.bin, "--model", a.model, "--max-context", str(a.ctx), "--kv", a.kv, "--batch", str(slots), "--serve"]
    log = open(a.out + ".engine.log", "w")
    e = Eng(cmd, env, log)
    rd = e.ready()
    print("start:", " ".join(cmd[1:]), "->", rd, flush=True)
    return e


def smoke(a):
    rows = json.load(open(a.prompts, encoding="utf-8"))
    e = start(a, a.slots)
    if e.p.poll() is not None:
        print("the engine exited at start (see its log)"); return 1
    t0 = time.monotonic()
    for s in range(a.slots):
        e.send(f"BGEN {s} {a.n} " + ",".join(map(str, rows[s % len(rows)]["ids"])))
    toks = {s: 0 for s in range(a.slots)}
    done = {}
    while len(done) < a.slots:
        t, ln = e.get()
        f = ln.split()
        if ln.startswith("BT "):
            toks[int(f[1])] += 1
        elif ln.startswith("BDONE"):
            done[int(f[1])] = (ln, t - t0)
        elif ln.startswith("BADM") and f[2] == "0":
            done[int(f[1])] = (ln, t - t0)
        elif ln.startswith("ERR") or ln == "EOF":
            print(ln); break
    wall = time.monotonic() - t0
    for s in sorted(done):
        print(f"slot {s}: {toks[s]} BT tokens, {done[s][0]} at {done[s][1]:.1f} s")
    print(f"{sum(toks.values())} tokens in {wall:.1f} s: {sum(toks.values()) / wall:.1f} tok/s in all")
    e.quit()
    return 0


def reader(a):
    rows = json.load(open(a.prompts, encoding="utf-8"))
    rpath, ridx = a.reader.rsplit(":", 1)
    rprompt = json.load(open(rpath, encoding="utf-8"))[int(ridx)]["ids"]
    e = start(a, 2, a.windows)
    if e.p.poll() is not None:
        print("the engine exited at start (see its log)"); return 1
    e.send(f"BGEN 0 3000 " + ",".join(map(str, rows[0]["ids"])))
    bt = []
    t_read0 = t_read1 = None
    sent = False
    t0 = time.monotonic()
    while True:
        t, ln = e.get()
        f = ln.split()
        if ln.startswith("BT 0 "):
            bt.append(t)
        if not sent and t - t0 > 5.0 and len(bt) > 20:
            e.send(f"BGEN 1 16 " + ",".join(map(str, rprompt)))
            t_read0 = time.monotonic()
            sent = True
        if sent and t_read1 is None and ln.startswith("DONE"):
            t_read1 = t
            print("reader:", ln, flush=True)
        if ln.startswith("BDONE 0") or ln == "EOF" or (t_read1 is not None and t - t_read1 > 8.0):
            break
    def rate(lo, hi):
        n = sum(1 for x in bt if lo <= x < hi)
        return n / max(1e-9, hi - lo)
    print(f"windows {a.windows}: slot 0 decode before {rate(t0 + 1, t_read0):.1f} tok/s, during the read {rate(t_read0, t_read1):.1f} "
          f"tok/s, after {rate(t_read1, bt[-1]):.1f} tok/s; the read ({len(rprompt)} tokens) took {t_read1 - t_read0:.1f} s "
          f"({len(rprompt) / (t_read1 - t_read0):.0f} tok/s)", flush=True)
    e.send("BSTOP 0")
    e.quit()
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["smoke", "reader"])
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--reader", default="")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--kv", default="fp8")
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--windows", type=int, default=1)
    ap.add_argument("--out", default="/tmp/g4slots")
    a = ap.parse_args()
    return smoke(a) if a.mode == "smoke" else reader(a)


if __name__ == "__main__":
    raise SystemExit(main())
