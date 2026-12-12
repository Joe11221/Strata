"""tools/gemma4/g4_p2_client.py - Phase 2 checks through the real server (strata launch --parallel 4, the gemma4 kind):

    slots PORT    a request's greedy answer alone, then the same request beside 3 others: the same text (run the engine with
                  STRATA_G4_NO_REUSE=1 so both read their prompts afresh)
    streams PORT  4 requests at once, ~600 tokens each, streamed: each stream's decode rate (tokens after the first / time)
    reader PORT   3 streams decoding, then a ~24K-token request: the decoders' rate before / during / after the read (streamed
                  token times), the reader's time to first token and prompt rate
"""
import json
import sys
import threading
import time
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import g4_prompts  # noqa: E402

PORT = int(sys.argv[2])
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
TOPICS = ["how a B-tree insertion works", "how TCP congestion control works", "how a mark-and-sweep garbage collector works",
          "how Raft leader election works", "how a hash map resizes", "how a CPU branch predictor works"]


def stream(body, times, out):
    body = dict(body, stream=True, stream_options={"include_usage": True})
    rq = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(rq, timeout=3600) as r:
        for raw in r:
            ln = raw.decode().strip()
            if not ln.startswith("data:") or ln == "data: [DONE]":
                continue
            d = json.loads(ln[5:])
            for ch in d.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    times.append(time.monotonic())
                    text += piece
            if d.get("usage"):
                out["usage"] = d["usage"]
            if d.get("timings"):
                out["timings"] = d["timings"]
    out["text"] = text


def ask(content, n, temperature=0):
    return {"messages": [{"role": "user", "content": content}], "max_tokens": n, "temperature": temperature}


def rate(ts, lo=None, hi=None):
    ts = [t for t in ts if (lo is None or t >= lo) and (hi is None or t < hi)]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 else 0.0


def slots():
    qs = [f"Explain {t}, step by step, in about 150 words." for t in TOPICS[:4]]
    solo = []
    for q in qs:
        o = {}
        stream(ask(q, 200), [], o)
        solo.append(o["text"])
    outs = [{} for _ in qs]
    ths = [threading.Thread(target=stream, args=(ask(q, 200), [], outs[i])) for i, q in enumerate(qs)]
    for t in ths: t.start()
    for t in ths: t.join()
    same = [outs[i]["text"] == solo[i] for i in range(4)]
    for i in range(4):
        print(f"slot request {i}: {'identical to' if same[i] else 'DIFFERS from'} its answer alone ({len(solo[i])} characters)")
    print("SLOTS", "PASS" if all(same) else "FAIL")


def streams():
    outs = [{} for _ in range(4)]
    tss = [[] for _ in range(4)]
    ths = [threading.Thread(target=stream, args=(ask(f"[{i}] Explain {TOPICS[i]}, step by step, in about 500 words.", 600),
                                                 tss[i], outs[i])) for i in range(4)]
    t0 = time.monotonic()
    for t in ths: t.start()
    for t in ths: t.join()
    wall = time.monotonic() - t0
    rates = [rate(ts) for ts in tss]
    toks = [o.get("usage", {}).get("completion_tokens") for o in outs]
    print(f"4 streams: per-stream decode {', '.join(f'{r:.1f}' for r in rates)} tok/s (median {sorted(rates)[1]:.1f}); "
          f"completion tokens {toks}; {sum(t or 0 for t in toks) / wall:.1f} tok/s in all over {wall:.1f} s")


def reader():
    tss = [[] for _ in range(3)]
    outs = [{} for _ in range(3)]
    ths = [threading.Thread(target=stream, args=(ask(f"[{i}] Explain {TOPICS[i]} in great detail, in about 2000 words.", 3000),
                                                 tss[i], outs[i])) for i in range(3)]
    for t in ths: t.start()
    time.sleep(8.0)
    long_q = g4_prompts.long_text(1260) + "\n\nWhat are the code words of box 21 and box 1000?"
    rts, ro = [], {}
    t_send = time.monotonic()
    rt = threading.Thread(target=stream, args=(ask(long_q, 32), rts, ro))
    rt.start()
    rt.join()
    t_first = rts[0] if rts else time.monotonic()
    for t in ths: t.join()
    for i in range(3):
        print(f"decoder {i}: before the read {rate(tss[i], None, t_send):.1f} tok/s, during it {rate(tss[i], t_send, t_first):.1f} tok/s, "
              f"after {rate(tss[i], t_first + 1.0, None):.1f} tok/s")
    pt = ro.get("usage", {}).get("prompt_tokens")
    print(f"reader: {pt} prompt tokens, first token after {t_first - t_send:.1f} s ({(pt or 0) / max(1e-9, t_first - t_send):.0f} tok/s); "
          f"answer {ro.get('text', '')[:80]!r}")


if __name__ == "__main__":
    {"slots": slots, "streams": streams, "reader": reader}[sys.argv[1]]()
