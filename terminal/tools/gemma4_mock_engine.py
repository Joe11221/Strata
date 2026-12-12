"""A stand-in for `strata-gemma4 --serve`: strata-q36's engine line protocol (serve/gemma4_kind.py has it), answering with canned token ids.

For tests of serve and the Terminal against the Gemma 4 engine's protocol before (and beside) the real engine.  It takes strata-q36's flags
(an unknown one is said on stderr and skipped, as strata-q36 does in serve mode), records every flag set and every GEN line in --record FILE,
and replays --script FILE: a JSON list of token-id lists, one per request in turn (the last one repeating), or a fixture written by
tools/gemma4_capture.py ({"cases": [{"tokens": [...]}, ...]}, with --case NAME choosing cases by name, comma-separated, in turn).

    gemma4_mock_engine.py --serve --model F.gguf --max-context 32768 --kv fp16 --script ids.json --record gens.txt [--delay 0.01]
    (GEMMA4_MOCK_SCRIPT, GEMMA4_MOCK_CASE and GEMMA4_MOCK_RECORD stand in for --script, --case and --record)

stdout is the engine's: [INFO batch_slots=N slot_cache=1] READY <ctx> stop; per request PP <done> <total> <ms> <tok/s>, T <id> ..., and
DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel> 0 0 <reused> 0 0 0 0 0.0 <fresh> 0 (strata-q36's 15 fields).  A token
id in GEMMA4_MOCK_END_IDS (default 1,106,50: <eos>, <turn|>, <|tool_response>) is sent as T and ends the reply with "stop", as the engine does.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

#: strata-q36's flags (q36_engine.cu run()) -> number of values; serve mode skips any other flag with its value
KNOWN = {"--serve": 0, "--model": 1, "--native": 1, "--max-context": 1, "--ctx": 1, "--chunk": 1, "--prefill": 1, "--kv": 1, "--batch": 1,
         "--slots": 1, "--no-graph": 0, "--no-warmup": 0, "--pool-workers": 1, "--cpu-threads": 1, "--gpu": 1, "--max-new": 1,
         "--script": 1, "--record": 1, "--delay": 1, "--case": 1,
         "--expert-profile": 1, "--expert-cache": 1, "--expert-adapt": 1, "--vram-reserve-mib": 1}
#: strata-q36's GEN keys; any other key is ignored by the engine (recorded here so a test can see what serve sends)
GEN_KEYS = {"temperature", "top_p", "top_k", "min_p", "penalty_last_n", "penalty_repeat", "penalty_freq", "penalty_present", "seed", "img_keys"}
END_IDS = tuple(int(x) for x in (os.environ.get("GEMMA4_MOCK_END_IDS") or "1,106,50").split(",") if x.strip())


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv):
    opts, ignored, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a not in KNOWN:
            has_val = i + 1 < len(argv) and not str(argv[i + 1]).startswith("--")
            sys.stderr.write(f"strata-gemma4 (mock): ignoring {a}{' ' + argv[i + 1] if has_val else ''} (not an option of this engine)\n")
            ignored.append(a)
            i += 2 if has_val else 1
            continue
        if KNOWN[a]:
            if i + 1 >= len(argv):
                sys.stderr.write(f"strata-gemma4 (mock): {a} needs a value\n")
                sys.exit(2)
            opts[a] = argv[i + 1]
            i += 2
        else:
            opts[a] = True
            i += 1
    return opts, ignored


def load_scripts(path: str, cases: str | None) -> list[list[int]]:
    data = json.loads(open(path, encoding="utf-8").read())
    if isinstance(data, dict) and "cases" in data:
        by = {c["name"]: [int(t) for t in c["tokens"]] for c in data["cases"]}
        names = [n for n in (cases or "").split(",") if n] or list(by)
        return [by[n] for n in names]
    if data and isinstance(data[0], list):
        return [[int(t) for t in s] for s in data]
    return [[int(t) for t in data]]


def main(argv=None) -> int:
    opts, ignored = parse_args(list(sys.argv[1:] if argv is None else argv))
    if "--serve" not in opts:
        say("ERR this mock only serves")
        return 2
    if "--model" not in opts and "--native" not in opts:
        sys.stderr.write("strata-gemma4 (mock): --model is required\n")
        return 2
    ctx = int(opts.get("--max-context", opts.get("--ctx", 32768)))
    chunk = int(opts.get("--chunk", 512) or 512) or 512
    delay = float(opts.get("--delay", 0))
    kv = str(opts.get("--kv", "fp16"))
    if kv not in ("fp16", "f16", "half", "fp8", "int8", "q8", "q8_0"):
        sys.stderr.write(f"strata-gemma4 (mock): --kv takes fp16 or fp8 (not {kv})\n")
        return 2
    batch = int(opts.get("--batch", opts.get("--slots", 0)) or 0)
    script_file = opts.get("--script") or os.environ.get("GEMMA4_MOCK_SCRIPT")      # (the environment: a start whose arguments a launcher wrote)
    scripts = load_scripts(script_file, opts.get("--case") or os.environ.get("GEMMA4_MOCK_CASE")) if script_file else []
    record_file = opts.get("--record") or os.environ.get("GEMMA4_MOCK_RECORD")
    record = open(record_file, "a", encoding="utf-8") if record_file else None
    if record:
        record.write("ARGS " + json.dumps({"opts": {k: v for k, v in opts.items() if k not in ("--script", "--record", "--case", "--delay")},
                                           "ignored": ignored}) + "\n")
        record.flush()
    if batch > 1:
        say(f"INFO batch_slots={batch} slot_cache=1")
    say(f"READY {ctx} stop")
    stop = threading.Event()
    lines: list[str] = []
    cv = threading.Condition()
    eof: list[bool] = []

    def reader():
        for line in sys.stdin:
            if line.startswith("STOP"):
                stop.set()
                continue
            with cv:
                lines.append(line)
                cv.notify()
        with cv:
            eof.append(True)
            cv.notify()

    threading.Thread(target=reader, daemon=True).start()
    n_req = 0
    previous: list[int] = []
    while True:
        with cv:
            while not lines and not eof:
                cv.wait()
            if not lines:
                return 0
            line = lines.pop(0)
        if line.startswith("QUIT"):
            return 0
        if not line.startswith("GEN "):
            say("ERR expected: GEN <max_new> [key=value ...] <id,id,...>")
            continue
        stop.clear()
        if record:
            record.write(line if line.endswith("\n") else line + "\n")
            record.flush()
        parts = line.split()
        try:
            max_new = int(parts[1])
            ids = [int(x) for x in parts[-1].split(",")]
            _keys = dict(p.split("=", 1) for p in parts[2:-1] if "=" in p)
        except (ValueError, IndexError):
            say("ERR bad request: max_new or the ids")
            continue
        if max_new < 1 or not ids:
            say("ERR bad request: max_new or the ids")
            continue
        if len(ids) + max_new > ctx and len(ids) >= ctx:
            say(f"ERR prompt ({len(ids)} tokens) + max_new ({max_new}) exceeds the context ({ctx})")
            continue
        reuse = 0
        while reuse < min(len(ids) - 1, len(previous)) and ids[reuse] == previous[reuse]:
            reuse += 1
        previous = ids
        fresh = len(ids) - reuse
        script = scripts[min(n_req, len(scripts) - 1)] if scripts else [END_IDS[0]]
        n_req += 1
        t0 = time.monotonic()
        done = 0
        while done < fresh:
            done = min(fresh, done + chunk)
            ms = (time.monotonic() - t0) * 1000
            say(f"PP {done} {fresh} {ms:.0f} {done / max(1e-9, ms / 1000):.1f}")
        prompt_ms = (time.monotonic() - t0) * 1000
        d0 = time.monotonic()
        made, finish = 0, "length"
        for tok in script:
            if stop.is_set():
                finish = "cancel"
                break
            if made >= max_new:
                break
            say(f"T {tok}")
            made += 1
            if tok in END_IDS:
                finish = "stop"
                break
            if delay:
                time.sleep(delay)
        say(f"DONE {made} {len(ids)} {prompt_ms:.1f} {(time.monotonic() - d0) * 1000:.1f} {finish} 0 0 {reuse} 0 0 0 0 0.0 {fresh} 0")


if __name__ == "__main__":
    raise SystemExit(main())
