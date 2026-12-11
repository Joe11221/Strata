"""tools/gemma4_tokenizer.py - Gemma 4's tokenizer (GGUF `tokenizer.ggml.model` = "gemma4"), in the form serve/server.py reads.

WHAT IT IS.  Gemma 4 ships a SentencePiece-style BPE: a space is the character U+2581 ("▁") inside a token, a byte the vocabulary has no
piece for is one of 256 byte tokens `<0x00>`..`<0xFF>`, and the merges run on the raw UTF-8 characters (no GPT-2 byte alphabet).  It is not
the byte-level BPE `strata_tokenizer.Tokenizer` reads (that one refuses a GGUF whose model is not "gpt2"), so it has a module of its own; no
other family's tokenizer changes.

THE REFERENCE.  llama.cpp's reading of the same metadata (src/llama-vocab.cpp, the b12843 line), transcribed step by step:

  * special tokens: every token whose type is CONTROL (3), USER_DEFINED (4) or UNKNOWN (2) is a literal.  They are matched one token at a
    time, LONGEST TEXT FIRST, each over the text pieces the earlier ones left (`tokenizer_st_partition`), not by a left-to-right scan.
    Without parse_special only the USER_DEFINED ones are matched.  llama.cpp also marks the end-of-generation tokens CONTROL (`<eos>`,
    `<turn|>`, `<|tool_response>`): `<|tool_response>` is USER_DEFINED in the file, so without parse_special it is NOT matched (reproduced).
  * the text between them: every space becomes "▁" (`escape_whitespaces`), then it is cut into runs of newlines and runs of anything else
    (`[^\\n]+|[\\n]+`, LLAMA_VOCAB_PRE_TYPE_GEMMA4); there is no other pre-split.
  * a run of newlines that is a token is that token (the "fix for gemma 4", llama.cpp PR 21343); any other run starts as its characters and
    the merges are applied lowest rank first, ties to the leftmost pair (llm_bigram_bpe's comparator).
  * a piece that ends up outside the vocabulary is written as its bytes' `<0xXX>` tokens.
  * merges are split at the first space after position 0; the first rank of a pair wins (`bpe_ranks.emplace`).

DECODING.  A NORMAL token's text with "▁" back to a space; a BYTE token its one byte; a special token its literal text (the reply parser
needs `<|channel>`, `<|tool_call>` ... as text).  Bytes split across tokens are joined by the server's incremental decoder (core.Detokenizer
uses `token_bytes`).

FILES.  `extract(gguf, out_dir)` writes `<out_dir>/tokenizer/`: vocab.json, merges.json (a JSON list: Gemma's merges contain newlines, so
the one-merge-per-line merges.txt of the other families cannot hold them), token_type.json, tokenizer.json ({"model": "gemma4", ...}) and
the GGUF's chat_template.jinja.  `load_dir(dir)` reads them back.
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None                  # (the same CPython 3.12 WMI guard as tools/strata_tokenizer.py)

import heapq
import json
import pathlib
import re

MODEL = "gemma4"
SPACE = "▁"
#: GGUF token types
NORMAL, UNKNOWN, CONTROL, USER_DEFINED, UNUSED, BYTE = 1, 2, 3, 4, 5, 6
#: the tokens llama.cpp makes end-of-generation for this model, and so CONTROL (llama-vocab.cpp special_eog_ids)
EOG_TEXTS = ("<eos>", "<turn|>", "<|tool_response>")
_WORDS = re.compile(r"[^\n]+|\n+")
_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")


class NotGemma4Tokenizer(ValueError):
    """The metadata does not describe Gemma 4's tokenizer."""


class Gemma4Tokenizer:
    """encode / decode with llama.cpp's ids for Gemma 4.  The same surface serve uses on strata_tokenizer.Tokenizer: `tokens`, `token_types`,
    `ids`, `special_tokens`, `control_tokens`, `special_ids`, `max_special_len`, `encode`, `encode_marked`, `token_bytes`, `decode`."""

    pre = MODEL
    WORD_CACHE_MAX = 1 << 16
    WORD_CACHE_MAX_LEN = 256

    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int], special_ids: dict | None = None):
        if len(token_types) != len(tokens):
            raise NotGemma4Tokenizer("token_type has %d entries for %d tokens" % (len(token_types), len(tokens)))
        self.tokens = list(tokens)
        self.token_types = [int(t) for t in token_types]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        if len(self.ids) != len(self.tokens):
            raise NotGemma4Tokenizer("vocabulary has duplicate tokens: %d entries, %d unique" % (len(self.tokens), len(self.ids)))
        # merge "A B" -> rank; the key is the line itself, split at the first space after position 0 (no Gemma token contains a space:
        # spaces are "▁"), and the first rank of a pair wins
        self.ranks: dict[str, int] = {}
        for i, m in enumerate(merges):
            p = m.find(" ", 1)
            if p < 0:
                continue                        # llama.cpp ranks it under ("", ""): a pair that never forms
            self.ranks.setdefault(m, i)
        self.special_ids = dict(special_ids or {})
        self.n_merges = len(merges)
        # attributes as llama.cpp sets them: the type's, plus CONTROL for the end-of-generation tokens
        self._control = set()
        self._literal = set()                   # matched as one token (CONTROL / USER_DEFINED / UNKNOWN)
        for i, ty in enumerate(self.token_types):
            if ty in (CONTROL, UNKNOWN):
                self._control.add(i)
            if ty in (CONTROL, USER_DEFINED, UNKNOWN):
                self._literal.add(i)
        for text in EOG_TEXTS:
            i = self.ids.get(text)
            if i is not None:
                self._control.add(i)
                self._literal.add(i)
        # the partition order: longest text first (std::sort on the size; ties by id here)
        self._order = sorted(self._literal, key=lambda i: (-len(self.tokens[i]), i))
        self.special_tokens = {self.tokens[i]: i for i in self._literal}
        self.control_tokens = [self.tokens[i] for i in sorted(self._literal) if self.token_types[i] == CONTROL]
        self.max_special_len = max((len(t) for t in self.special_tokens), default=1)
        self._byte_ids = {}
        for i, ty in enumerate(self.token_types):
            if ty == BYTE:
                m = _BYTE_TOKEN.fullmatch(self.tokens[i])
                if m:
                    self._byte_ids[int(m.group(1), 16)] = i
        self._words: dict[str, list[int]] = {}
        self._bytes_cache: dict[int, bytes] = {}

    # -------------------------------------------------------------- constructors
    @classmethod
    def from_metadata(cls, md: dict) -> "Gemma4Tokenizer":
        model = md.get("tokenizer.ggml.model")
        if model != MODEL:
            raise NotGemma4Tokenizer("expected tokenizer.ggml.model %r, got %r" % (MODEL, model))
        for key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
            if key not in md:
                raise NotGemma4Tokenizer("the GGUF has no %s" % key)
        special = {}
        for short in ("bos", "eos", "unknown", "padding", "mask"):
            v = md.get("tokenizer.ggml.%s_token_id" % short)
            if v is not None:
                special[{"unknown": "unk", "padding": "pad"}.get(short, short)] = int(v)
        return cls(list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.merges"]), list(md["tokenizer.ggml.token_type"]), special)

    @classmethod
    def from_gguf(cls, path) -> "Gemma4Tokenizer":
        return cls.from_metadata(read_metadata(path))

    # -------------------------------------------------------------- encode
    def clear_caches(self) -> None:
        self._words.clear()

    def _bpe_word(self, word: str) -> list[int]:
        """One newline run or one run without newlines (spaces already "▁"): llm_tokenizer_bpe_session::tokenize."""
        ids = self.ids
        if word[0] == "\n" and word in ids and not word.strip("\n"):
            return [ids[word]]
        texts = list(word)
        n = len(texts)
        if n > 1:
            ranks = self.ranks
            nxt = list(range(1, n + 1))
            nxt[-1] = -1
            prev = list(range(-1, n - 1))
            heap: list = []

            def push(left: int, right: int) -> None:
                if left < 0 or right < 0:
                    return
                t = texts[left] + " " + texts[right]
                r = ranks.get(t)
                if r is not None:
                    heap.append((r, left, right, texts[left] + texts[right]))

            for i in range(n - 1):
                push(i, i + 1)
            heapq.heapify(heap)

            def push_h(left: int, right: int) -> None:
                if left < 0 or right < 0:
                    return
                r = ranks.get(texts[left] + " " + texts[right])
                if r is not None:
                    heapq.heappush(heap, (r, left, right, texts[left] + texts[right]))

            while heap:
                _r, left, right, joined = heapq.heappop(heap)
                lt, rt = texts[left], texts[right]
                if not lt or not rt or lt + rt != joined:
                    continue                    # outdated
                texts[left], texts[right] = joined, ""
                nx = nxt[right]
                nxt[left] = nx
                if nx >= 0:
                    prev[nx] = left
                push_h(prev[left], left)
                push_h(left, nx)
        out: list[int] = []
        for t in texts:
            if not t:
                continue
            i = ids.get(t)
            if i is not None:
                out.append(i)
                continue
            for b in t.encode("utf-8"):         # byte fallback: <0xXX> (a byte the vocabulary lacks is dropped, as llama.cpp does)
                j = self._byte_ids.get(b)
                if j is not None:
                    out.append(j)
        return out

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._words
        for word in _WORDS.findall(text.replace(" ", SPACE)):
            got = cache.get(word)
            if got is None:
                got = self._bpe_word(word)
                if len(word) <= self.WORD_CACHE_MAX_LEN and len(cache) < self.WORD_CACHE_MAX:
                    cache[word] = got
            out.extend(got)
        return out

    def _partition(self, text: str, parse_special: bool, plain=()) -> list:
        """llama.cpp's tokenizer_st_partition: [(start, end, token id or None for text)], in text order.  A match that starts inside one of the
        `plain` (start, end) spans is left to the text around it (a literal quoted in a message, #537)."""
        spans = sorted(plain) if plain else ()
        frags = [(0, len(text), None)]
        for tid in self._order:
            if not parse_special and tid in self._control:
                continue
            lit = self.tokens[tid]
            if lit not in text:
                continue
            new = []
            for s, e, tok in frags:
                if tok is not None or e - s < len(lit):
                    new.append((s, e, tok))
                    continue
                pos = s
                while True:
                    m = text.find(lit, pos, e)
                    if m < 0:
                        break
                    if spans and any(a <= m < b for a, b in spans):
                        pos = m + 1
                        continue
                    if m > s:
                        new.append((s, m, None))
                    new.append((m, m + len(lit), tid))
                    s = pos = m + len(lit)
                if s < e:
                    new.append((s, e, None))
            frags = new
        return frags

    def _encode(self, text: str, parse_special: bool, plain=(), marks: list | None = None) -> list[int]:
        out: list[int] = []
        for s, e, tok in self._partition(text, parse_special, plain):
            if tok is None:
                out.extend(self._encode_plain(text[s:e]))
            else:
                out.append(tok)
                if marks is not None:
                    marks.append((e, len(out)))
        return out

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        """Tokenize `text` (no BOS: the chat template writes `<bos>`).  `parse_special` matches the CONTROL tokens too; the USER_DEFINED ones
        (`<|channel>`, `<|tool_call>`, `<|"|>` ...) are matched either way."""
        return self._encode(text, parse_special, plain)

    def encode_marked(self, text: str, parse_special: bool = False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        """encode() and its resume points: (end offset in `text`, ids so far) after every special-token match (strata_tokenizer.PromptEncoder)."""
        marks: list[tuple[int, int]] = []
        return self._encode(text, parse_special, plain, marks), marks

    # -------------------------------------------------------------- decode
    def token_bytes(self, i: int) -> bytes:
        b = self._bytes_cache.get(i)
        if b is not None:
            return b
        if i < 0 or i >= len(self.tokens):
            raise IndexError("token id %d is outside the vocabulary (%d)" % (i, len(self.tokens)))
        ty, text = self.token_types[i], self.tokens[i]
        if ty == BYTE:
            m = _BYTE_TOKEN.fullmatch(text)
            b = bytes([int(m.group(1), 16)]) if m else text.encode("utf-8")
        elif i in self._literal:
            b = text.encode("utf-8")
        elif ty == UNUSED:
            b = b""
        else:
            b = text.replace(SPACE, " ").encode("utf-8")
        self._bytes_cache[i] = b
        return b

    def decode(self, ids, errors: str = "replace") -> str:
        return b"".join(self.token_bytes(int(i)) for i in ids).decode("utf-8", errors=errors)

    def is_special(self, i: int) -> bool:
        return i in self._literal


# ------------------------------------------------------------------ files
def read_metadata(path) -> dict:
    """The GGUF's metadata (the header only; tensor data is never read)."""
    here = str(pathlib.Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    from gguf_reader import GGUFFile
    return GGUFFile(pathlib.Path(path)).metadata


def extract(gguf_path, out_dir) -> dict:
    """Write `<out_dir>/tokenizer/` from the GGUF (vocab.json, merges.json, token_type.json, tokenizer.json, chat_template.jinja)."""
    return export_dir(gguf_path, pathlib.Path(out_dir) / "tokenizer")


def export_dir(gguf_path, tok_dir) -> dict:
    """extract() into `tok_dir` itself.  vocab.json is written last: the server takes a folder with vocab.json as complete."""
    md = read_metadata(gguf_path)
    tk = Gemma4Tokenizer.from_metadata(md)
    out = pathlib.Path(tok_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model": MODEL,
        "pre": MODEL,
        "vocab_size": len(tk.tokens),
        "n_merges": tk.n_merges,
        "special_ids": tk.special_ids,
        "add_bos_token": bool(md.get("tokenizer.ggml.add_bos_token", True)),
        "merges_file": "merges.json",
        "source": "GGUF tokenizer.ggml.* (llama.cpp LLAMA_VOCAB_PRE_TYPE_GEMMA4)",
    }
    (out / "merges.json").write_text(json.dumps(list(md["tokenizer.ggml.merges"]), ensure_ascii=False), encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(tk.token_types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    tpl = md.get("tokenizer.chat_template")
    if tpl:
        (out / "chat_template.jinja").write_text(tpl, encoding="utf-8", newline="\n")
    (out / "vocab.json").write_text(json.dumps(tk.ids, ensure_ascii=False), encoding="utf-8")
    return cfg


def is_gemma4_dir(path) -> bool:
    """A tokenizer directory written by extract(): its tokenizer.json says model "gemma4"."""
    try:
        cfg = json.loads((pathlib.Path(path) / "tokenizer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(cfg, dict) and cfg.get("model") == MODEL


def load_dir(path) -> Gemma4Tokenizer:
    """The tokenizer from a directory extract() wrote."""
    p = pathlib.Path(path)
    cfg = json.loads((p / "tokenizer.json").read_text(encoding="utf-8"))
    if cfg.get("model") != MODEL:
        raise NotGemma4Tokenizer("%s is not a Gemma 4 tokenizer directory" % p)
    vocab = json.loads((p / "vocab.json").read_text(encoding="utf-8"))
    tokens: list = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    if any(t is None for t in tokens):
        raise NotGemma4Tokenizer("vocab.json does not number its tokens 0..%d" % (len(tokens) - 1))
    merges = json.loads((p / (cfg.get("merges_file") or "merges.json")).read_text(encoding="utf-8"))
    types = json.loads((p / "token_type.json").read_text(encoding="utf-8"))
    return Gemma4Tokenizer(tokens, merges, types, cfg.get("special_ids") or {})


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Export Gemma 4's tokenizer from its GGUF into the directory serve reads.")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True, help="the folder that gets tokenizer/")
    a = ap.parse_args()
    cfg = extract(a.gguf, a.out)
    print("tokenizer/: vocab %d, merges %d, specials %s" % (cfg["vocab_size"], cfg["n_merges"], cfg["special_ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
