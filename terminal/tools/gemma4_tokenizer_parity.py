"""tools/gemma4_tokenizer_parity.py - tools/gemma4_tokenizer.py against llama.cpp's own tokenizer for the same GGUF.

A llama-server with the Gemma 4 GGUF loaded answers POST /tokenize (`with_pieces`) and POST /detokenize.  This script sends it a corpus in a
few big requests (the strings joined by a separator token, so one request carries hundreds of them; a special token ends a text piece in
both tokenizers, so the joined text encodes as the pieces would alone) and compares every id and every piece.  It is light on the server on
purpose: it waits until /slots shows no request running before each request, and the whole run is a few dozen requests.

    python tools/gemma4_tokenizer_parity.py --gguf gemma-4-26B_q4_0-it.gguf --url http://host:11666 --out parity.json [--fixture f.json]

Corpus: English prose, code, Chinese / Japanese / Korean, emoji (with ZWJ sequences and flags), whitespace runs (spaces, tabs, newlines,
CR, mixed), the special tokens in and around text, the repository's own documents and sources, seeded random Unicode, and long texts.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import json
import pathlib
import random
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gemma4_tokenizer as G4  # noqa: E402

SEP_SPECIAL = "<eos>"          # CONTROL: matched with parse_special only
SEP_PLAIN = '<|"|>'            # USER_DEFINED: matched either way


# ------------------------------------------------------------------ the server, gently
def _post(url: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Gate:
    """Sends a request only when no slot is processing; counts what it sent."""

    def __init__(self, base: str, wait_max: float = 1800.0):
        self.base, self.wait_max, self.sent, self.waited = base.rstrip("/"), wait_max, 0, 0.0

    def idle(self) -> None:
        t0 = time.monotonic()
        while True:
            try:
                slots = _get(self.base + "/slots")
                busy = [s.get("id") for s in slots if s.get("is_processing")]
            except Exception as e:                      # noqa: BLE001
                busy = ["unreadable: %s" % e]
            if not busy:
                self.waited += time.monotonic() - t0
                return
            if time.monotonic() - t0 > self.wait_max:
                raise SystemExit("gemma-p100 stayed busy for %.0f s (slots %s); stopping without sending" % (self.wait_max, busy))
            time.sleep(5.0)

    def post(self, path: str, body: dict) -> dict:
        self.idle()
        self.sent += 1
        return _post(self.base + path, body)


# ------------------------------------------------------------------ the corpus
def corpus(repo: pathlib.Path, seed: int = 20261211, n_random: int = 600, repo_chars: int = 30000) -> list[tuple[str, str]]:
    """[(category, text)]."""
    rnd = random.Random(seed)
    out: list[tuple[str, str]] = []
    add = lambda cat, items: out.extend((cat, s) for s in items)        # noqa: E731
    add("english", [
        "Hello, world!", "The quick brown fox jumps over the lazy dog.", "  leading and trailing  ", "a  b   c    d",
        "It's a dog's life; isn't it? We'll see, they'd say.", "UPPER lower MiXeD CamelCase snake_case kebab-case",
        "Numbers: 0 1 12 123 1234 12345 3.14159 -42 1e10 0x1F 1,000,000", "e-mail: someone@example.com, URL: https://example.org/a?b=c&d=e#f",
        "Dr. Smith's 3rd-floor office (Room 301-B) opens at 9:30 a.m.", "\"Quoted\" 'single' `back` «guillemets» „low“ ‘curly’",
        "word", " word", "word ", " ", "  ", "", "a", "A", ".", "...", "—", "–", "…",
    ])
    add("code", [
        "def f(x):\n\treturn x  # comment\n", "for (int i = 0; i < n; ++i) {\n    sum += a[i];\n}\n",
        "#include <stdio.h>\nint main(void) { printf(\"%d\\n\", 42); return 0; }\n",
        "SELECT id, name FROM users WHERE age >= 18 ORDER BY name DESC;", "const f = async (a, b) => { await g(a ?? b); };",
        "<div class=\"x\"><span>hi</span></div>", "{\"key\": [1, 2, {\"nested\": null}], \"b\": true}",
        "    indented four\n        eight\n\t\ttwo tabs\n", "x = [i**2 for i in range(10) if i % 2 == 0]",
        "fn main() -> Result<(), Box<dyn Error>> { Ok(()) }", "$ ls -la | grep '^d' && echo done", "a<b>c</b>",
    ])
    add("cjk", [
        "你好，世界", "我们今天去公园散步吧。", "東京は日本の首都です。", "ひらがな カタカナ 漢字", "안녕하세요 세계", "한국어 텍스트입니다.",
        "中文English混合text", "半角ｶﾀｶﾅ と 全角ＡＢＣ１２３", "繁體中文：臺灣", "一二三四五六七八九十百千万亿",
    ])
    add("other_scripts", [
        "Привет, мир!", "مرحبا بالعالم", "שלום עולם", "नमस्ते दुनिया", "สวัสดีชาวโลก", "Γειά σου Κόσμε", "Ünïcödé çàñ bë fün",
        "é́ combining", " non-breaking space", "   separators", "zero​width‍joiner", "﻿BOM",
    ])
    add("emoji", [
        "😀🚀🇺🇸", "👨‍👩‍👧‍👦 family", "👍🏽 thumbs", "🏳️‍🌈", "❤️ red heart", "1️⃣ keycap", "emoji at end 🎉", "🎉🎉🎉🎉🎉",
        "mixed 😀 text 中文 and code `x=1` 🚀",
    ])
    add("whitespace", [
        "\n", "\n\n", "\n\n\n", "\n" * 31, "\n" * 32, "\n" * 33, "\n" * 100, "\t", "\t\t\t\t", "\r\n", "\r\n\r\n", "\r", " \n ", "a\n\n\nb",
        " " * 1, " " * 2, " " * 7, " " * 31, " " * 64, " " * 200, "\t \t \n \n", "line1\nline2\n\nline4\n", "trailing spaces   \n",
        "\x00\x01\x7f control", "\x0b\x0c vertical", "tab\tseparated\tvalues", " \n" * 20,
    ])
    specials = ["<bos>", "<eos>", "<pad>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|think|>", "<|tool>", "<tool|>", "<|channel>",
                "<channel|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>", '<|"|>', "<|image|>", "<|audio|>",
                "<|video|>", "<|image>", "<image|>"]
    add("special", specials)
    add("special_mix", [
        "<|turn>user\nHello<turn|>\n<|turn>model\n", "<bos><|turn>system\n<|think|>\nYou are helpful.<turn|>\n",
        "<|channel>thought\nLet me think.<channel|>The answer is 4.", "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>",
        "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>", "a<eos>b", "<<|turn>>", "<|turn|>", "<|turn",
        "turn|>", "<| turn>", "text<|\"|>quoted<|\"|>text", " <|turn> ", "<turn|><turn|>", "x<|channel>y<channel|>z", "<|tool_respons",
        "<unused0><unused1>", "[multimodal]", "<0x41><0xFF>", "▁▁word▁", "▁", "▁▁",
    ])
    # the repository's own text: documents and sources, cut into pieces of a few KB
    for rel in ("README.md", "AGENTS.md", "docs/GEMMA4.md", "docs/INSTALL.md", "terminal/serve/toolformat.py", "terminal/tools/gguf_reader.py",
                "terminal/serve/chat_template.jinja", "terminal/tools/strata_tokenizer.py", "app/host/package.json"):
        p = repo / rel
        try:
            text = p.read_text(encoding="utf-8")
        except OSError:
            continue
        pieces = [text[i:i + 3000] for i in range(0, min(len(text), repo_chars), 3000)]
        add("repo:" + rel, pieces)
    # seeded random Unicode: letters, marks, symbols, CJK, emoji, whitespace, controls (no surrogates)
    pools = [(0x20, 0x7E), (0xA0, 0x24F), (0x300, 0x36F), (0x370, 0x3FF), (0x400, 0x4FF), (0x590, 0x6FF), (0x900, 0x97F),
             (0x2000, 0x206F), (0x2190, 0x23FF), (0x3040, 0x30FF), (0x4E00, 0x9FFF), (0xAC00, 0xD7A3), (0xFF00, 0xFFEF),
             (0x1F300, 0x1FAFF), (0x10000, 0x1007F), (0xE000, 0xE0FF), (0x0, 0x1F)]
    rand = []
    for _ in range(n_random):
        n = rnd.randint(1, 60)
        chars = []
        for _ in range(n):
            r = rnd.random()
            if r < 0.15:
                chars.append(rnd.choice([" ", "  ", "\n", "\t", "\n\n", " \n"]))
            else:
                lo, hi = rnd.choice(pools)
                chars.append(chr(rnd.randint(lo, hi)))
        rand.append("".join(chars))
    add("random", rand)
    # random words from the vocabulary's own pieces glued together (exercises the merges near their boundaries)
    words = ["the", "token", "ization", "un", "believ", "able", "▁", "ing", "Strata", "Gemma", "model", "中", "文", "😀", "ed", "s", "'"]
    add("glue", ["".join(rnd.choice(words) for _ in range(rnd.randint(2, 25))).replace("▁", " ") for _ in range(200)])
    # long texts
    lorem = ("Strata runs a large model on the graphics card you already have. It reads the prompt, then writes the answer one "
             "token at a time, and it keeps the conversation so the next turn is fast. ")
    add("long", [lorem * 40, ("def f%d(x):\n    return x + %d\n\n" % (1, 1)) * 300, "长文本测试。" * 800, "a" * 5000, "ab " * 3000,
                 "😀" * 1000, " ".join(str(i) for i in range(3000))])
    return out


# ------------------------------------------------------------------ comparison
def _pieces_bytes(piece) -> bytes:
    return bytes(piece) if isinstance(piece, list) else str(piece).encode("utf-8")


def _batches(items, sep: str, limit: int = 120_000):
    cur, size = [], 0
    for it in items:
        if cur and size + len(it[1]) > limit:
            yield cur
            cur, size = [], 0
        cur.append(it)
        size += len(it[1]) + len(sep)
    if cur:
        yield cur


def run(args) -> dict:
    tk = G4.Gemma4Tokenizer.from_gguf(args.gguf)
    gate = Gate(args.url, args.wait_max)
    repo = pathlib.Path(args.repo).resolve()
    items = corpus(repo, args.seed, args.random, args.repo_chars)
    sep_id = {SEP_SPECIAL: tk.ids[SEP_SPECIAL], SEP_PLAIN: tk.ids[SEP_PLAIN]}
    report = {"corpus_strings": len(items), "corpus_chars": sum(len(s) for _, s in items), "modes": {}, "mismatches": [],
              "fixture": []}
    piece_bad = 0
    for parse_special, sep in ((True, SEP_SPECIAL), (False, SEP_PLAIN)):
        usable = [it for it in items if sep not in it[1]]
        n_ok = n_bad = 0
        ids_total = 0
        for batch in _batches(usable, sep):
            text = sep.join(s for _, s in batch)
            got = gate.post("/tokenize", {"content": text, "add_special": False, "parse_special": parse_special, "with_pieces": True})["tokens"]
            ref = [t["id"] for t in got]
            mine = tk.encode(text, parse_special=parse_special)
            ids_total += len(ref)
            byte_ids = sum(1 for i in ref if tk.token_types[i] == G4.BYTE)
            report.setdefault('byte_fallback_tokens', 0)
            report['byte_fallback_tokens'] += byte_ids
            # pieces: every token's bytes as llama.cpp gives them
            for t in got:
                if _pieces_bytes(t["piece"]) != tk.token_bytes(t["id"]):
                    piece_bad += 1
                    if piece_bad <= 20:
                        report["mismatches"].append({"kind": "piece", "id": t["id"], "llama": t["piece"], "mine": tk.token_bytes(t["id"]).decode("utf-8", "replace")})
            # split both at the separator id and compare string by string
            def split(ids):
                parts, cur = [], []
                for i in ids:
                    if i == sep_id[sep]:
                        parts.append(cur)
                        cur = []
                    else:
                        cur.append(i)
                parts.append(cur)
                return parts
            rp, mp = split(ref), split(mine)
            if len(rp) != len(batch) or len(mp) != len(batch):
                # a string that contains the separator's text: compare the batch whole
                same = ref == mine
                n_ok += len(batch) if same else 0
                n_bad += 0 if same else len(batch)
                if not same:
                    report["mismatches"].append({"kind": "batch", "parse_special": parse_special, "n": len(batch)})
                continue
            for (cat, s), r, m in zip(batch, rp, mp):
                if r == m:
                    n_ok += 1
                else:
                    n_bad += 1
                    k = next((j for j in range(min(len(r), len(m))) if r[j] != m[j]), min(len(r), len(m)))
                    report["mismatches"].append({"kind": "ids", "parse_special": parse_special, "category": cat, "text": s[:200],
                                                 "first_diff": k, "llama": r[max(0, k - 3):k + 8], "mine": m[max(0, k - 3):k + 8]})
                if args.fixture and len(s) <= 400 and (cat != "random" or len(report["fixture"]) % 3 == 0):
                    report["fixture"].append({"text": s, "parse_special": parse_special, "ids": r})
        report["modes"]["parse_special" if parse_special else "plain"] = {"strings": n_ok + n_bad, "match": n_ok, "mismatch": n_bad,
                                                                           "tokens": ids_total, "requests": None}
    # add_special: llama.cpp adds <bos> (Gemma 4 forces add_bos)
    got = gate.post("/tokenize", {"content": "Hello", "add_special": True})["tokens"]
    report["add_special"] = {"llama": got, "mine": [tk.special_ids.get("bos")] + tk.encode("Hello")}
    # every token's piece: /detokenize of [token, <|"|>] pairs, a whole slice of the vocabulary per request (byte tokens are checked
    # through /tokenize's pieces above: a lone 0x80..0xFF is no UTF-8 string to send back)
    vocab_bad = 0
    checked = 0
    ids = [i for i in range(len(tk.tokens)) if tk.token_types[i] != G4.BYTE]
    quote = tk.ids[SEP_PLAIN]
    step = args.detok_slice
    for a in (range(0, len(ids), step) if not args.no_detok else ()):
        chunk = ids[a:a + step]
        seq = []
        for i in chunk:
            seq += [i, quote]
        text = gate.post("/detokenize", {"tokens": seq})["content"]
        parts = text.split(SEP_PLAIN)
        mine_parts = [tk.decode([i]) for i in chunk]
        # a piece containing <|"|> itself splits differently: compare the whole text then
        if len(parts) != len(chunk) + 1:
            if text != tk.decode(seq):
                vocab_bad += len(chunk)
                report["mismatches"].append({"kind": "detok_slice", "from": chunk[0], "to": chunk[-1]})
            checked += len(chunk)
            continue
        for i, p, m in zip(chunk, parts, mine_parts):
            checked += 1
            if p != m:
                vocab_bad += 1
                if vocab_bad <= 20:
                    report["mismatches"].append({"kind": "detok", "id": i, "llama": p, "mine": m})
    report["detokenize"] = {"tokens_checked": checked, "mismatch": vocab_bad, "byte_tokens_via_pieces": True}
    report["piece_mismatch"] = piece_bad
    report["requests_sent"] = gate.sent
    report["seconds_waited_for_idle"] = round(gate.waited, 1)
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--repo", default=str(HERE.parents[1]))
    ap.add_argument("--out", required=True)
    ap.add_argument("--fixture", help="also write the short strings and llama.cpp's ids here (a test fixture)")
    ap.add_argument("--wait-max", type=float, default=1800.0)
    ap.add_argument("--detok-slice", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--random", type=int, default=600, help="seeded random Unicode strings")
    ap.add_argument("--repo-chars", type=int, default=30000, help="characters taken from each repository file")
    ap.add_argument("--no-detok", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rep = run(a)
    rep["seconds"] = round(time.time() - t0, 1)
    fixture = rep.pop("fixture")
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    if a.fixture:
        pathlib.Path(a.fixture).write_text(json.dumps(fixture, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "mismatches"}, indent=1, ensure_ascii=False))
    print("mismatches listed:", len(rep["mismatches"]))
    for m in rep["mismatches"][:15]:
        print(" ", json.dumps(m, ensure_ascii=False)[:400])
    bad = sum(v["mismatch"] for v in rep["modes"].values()) + rep["detokenize"]["mismatch"] + rep["piece_mismatch"]
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
