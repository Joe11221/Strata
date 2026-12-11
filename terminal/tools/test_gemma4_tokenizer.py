"""Tests for tools/gemma4_tokenizer.py: llama.cpp's Gemma 4 tokenizer rules on a small vocabulary built for each rule (merge order and ties,
the "▁" spaces, newline runs, <0xXX> byte fallback, special tokens matched longest first, the end-of-generation tokens made CONTROL, plain spans,
resume points, decoding), the export / load round trip through a small GGUF, and - with GEMMA4_GGUF=<gemma-4-26B_q4_0-it.gguf> - the ids of
llama.cpp b12843 for 670 strings (gemma4_fixtures/llama_ids.json, from tools/gemma4_tokenizer_parity.py against the same file).

    python -m pytest tools/test_gemma4_tokenizer.py -q
"""
from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gemma4_tokenizer as G  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "gemma4_fixtures" / "llama_ids.json"
SPECIALS = [("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<|turn>", 3), ("<turn|>", 3), ("<|tool_call>", 4), ("<tool_call|>", 4),
            ("<|tool_response>", 4), ('<|"|>', 4), ("<|channel>", 4), ("<channel|>", 4)]


def small(normals=(), merges=(), extra_specials=()):
    """A tokenizer with Gemma's special tokens, the 256 byte tokens and the given normal tokens / merges."""
    tokens, types = [], []
    for t, ty in [*SPECIALS, *extra_specials]:
        tokens.append(t)
        types.append(ty)
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        types.append(G.BYTE)
    for t in normals:
        tokens.append(t)
        types.append(G.NORMAL)
    ids = {t: i for i, t in enumerate(tokens)}
    return G.Gemma4Tokenizer(tokens, list(merges), types, {"bos": ids["<bos>"], "eos": ids["<eos>"]}), ids


class Rules(unittest.TestCase):
    def test_merges_lowest_rank_first(self):
        tk, ids = small(["a", "b", "c", "ab", "bc"], ["b c", "a b"])
        self.assertEqual(tk.encode("abc"), [ids["a"], ids["bc"]])            # "b c" has rank 0
        tk, ids = small(["a", "b", "c", "ab", "bc"], ["a b", "b c"])
        self.assertEqual(tk.encode("abc"), [ids["ab"], ids["c"]])

    def test_a_tie_goes_to_the_leftmost_pair(self):
        tk, ids = small(["a", "aa"], ["a a"])
        self.assertEqual(tk.encode("aaa"), [ids["aa"], ids["a"]])

    def test_the_first_rank_of_a_pair_wins(self):
        tk, ids = small(["a", "b", "c", "ab", "bc"], ["a b", "b c", "a b"])
        self.assertEqual(tk.ranks["a b"], 0)

    def test_spaces_are_the_line_character_and_no_word_split(self):
        tk, ids = small(["▁", "a", "b", "▁a", "▁a▁b", "a▁b"], ["▁ a", "▁a ▁", "▁a▁ b"])
        self.assertEqual(tk.encode(" a b"), [ids["▁a▁b"]])                  # one piece across the space: no pre-split on spaces
        self.assertEqual(tk.decode(tk.encode(" a b")), " a b")

    def test_newline_runs(self):
        tk, ids = small(["\n", "\n\n", "x"], [])
        self.assertEqual(tk.encode("\n\n"), [ids["\n\n"]])                   # a run that is a token is that token
        self.assertEqual(tk.encode("\n\n\n"), [ids["\n"]] * 3)               # one that is not starts as its characters
        self.assertEqual(tk.encode("x\n\nx"), [ids["x"], ids["\n\n"], ids["x"]])   # a run ends a piece: no merge crosses it

    def test_byte_fallback(self):
        tk, ids = small(["a"], [])
        got = tk.encode("aé\U0001f600")
        self.assertEqual(got[0], ids["a"])
        self.assertEqual([tk.tokens[i] for i in got[1:]], ["<0xC3>", "<0xA9>", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>"])
        self.assertEqual(tk.decode(got), "aé\U0001f600")
        self.assertEqual(tk.token_bytes(ids["<0xC3>"]), b"\xc3")

    def test_special_tokens_longest_first_not_left_to_right(self):
        # llama.cpp matches each special token in turn, the longest first: "bcd" (3) is taken before "ab" (2) though "ab" starts earlier
        tk, ids = small(["a", "c", "d"], [], extra_specials=[("ab", 4), ("bcd", 4)])
        self.assertEqual(tk.encode("abcd"), [ids["a"], ids["bcd"]])

    def test_parse_special_and_the_end_tokens(self):
        tk, ids = small(list("<|>_aeinorsptulcwh\"/"), [])
        self.assertEqual(tk.encode("<|turn>", parse_special=True), [ids["<|turn>"]])
        self.assertNotIn(ids["<|turn>"], tk.encode("<|turn>"))                   # CONTROL: only with parse_special
        self.assertEqual(tk.encode("<|channel>"), [ids["<|channel>"]])           # USER_DEFINED: always
        # llama.cpp makes <|tool_response> (USER_DEFINED in the file) an end-of-generation token and so CONTROL: not matched without parse_special
        self.assertNotIn(ids["<|tool_response>"], tk.encode("<|tool_response>"))
        self.assertEqual(tk.encode("<|tool_response>", parse_special=True), [ids["<|tool_response>"]])
        self.assertIn("<|turn>", tk.control_tokens)
        self.assertNotIn("<|channel>", tk.control_tokens)

    def test_plain_spans_and_resume_points(self):
        tk, ids = small(list("<|>turnhi"), [])
        text = "<|turn>hi<|turn>"
        got = tk.encode(text, parse_special=True, plain=[(9, 16)])
        self.assertEqual(got[0], ids["<|turn>"])
        self.assertNotIn(ids["<|turn>"], got[1:])
        out, marks = tk.encode_marked("<|turn>hi<turn|>x", parse_special=True)
        self.assertEqual(marks, [(7, 1), (16, 4)])
        self.assertEqual(out, tk.encode("<|turn>hi<turn|>x", parse_special=True))

    def test_decoding_special_tokens_as_text(self):
        tk, ids = small(["▁hi"], [])
        self.assertEqual(tk.decode([ids["<|channel>"], ids["▁hi"], ids["<channel|>"]]), "<|channel> hi<channel|>")


def _s(v: str) -> bytes:
    r = v.encode("utf-8")
    return struct.pack("<Q", len(r)) + r


def write_gguf(path: Path, tokens, types, merges, template="{{ bos_token }}") -> None:
    def arr_str(items):
        return struct.pack("<IQ", 8, len(items)) + b"".join(_s(x) for x in items)
    pairs = [("general.architecture", 8, _s("gemma4")), ("tokenizer.ggml.model", 8, _s("gemma4")),
             ("tokenizer.ggml.tokens", 9, arr_str(tokens)), ("tokenizer.ggml.merges", 9, arr_str(merges)),
             ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(types)) + struct.pack(f"<{len(types)}i", *types)),
             ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 2)), ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
             ("tokenizer.ggml.add_bos_token", 7, b"\x01"), ("tokenizer.chat_template", 8, _s(template))]
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, len(pairs)) + b"".join(_s(k) + struct.pack("<I", t) + v for k, t, v in pairs)
    path.write_bytes(head)


class Files(unittest.TestCase):
    def test_export_and_load(self):
        tokens = ["<pad>", "<eos>", "<bos>", "<|channel>", "a", "b", "ab", "\n", "\n\n"] + [f"<0x{b:02X}>" for b in range(256)]
        types = [3, 3, 3, 4, 1, 1, 1, 1, 1] + [6] * 256
        merges = ["a b", "\n \n"]                                     # a merge holding newlines: why the merges are JSON, not merges.txt
        with tempfile.TemporaryDirectory() as td:
            gguf = Path(td) / "m.gguf"
            write_gguf(gguf, tokens, types, merges, template="T\n")
            cfg = G.export_dir(gguf, Path(td) / "tok")
            self.assertEqual(cfg["model"], "gemma4")
            self.assertTrue(G.is_gemma4_dir(Path(td) / "tok"))
            tk = G.load_dir(Path(td) / "tok")
            direct = G.Gemma4Tokenizer.from_gguf(gguf)
            self.assertEqual(tk.tokens, direct.tokens)
            self.assertEqual(tk.ranks, direct.ranks)
            self.assertEqual(tk.special_ids, {"bos": 2, "eos": 1})
            self.assertEqual(tk.encode("ab\n\n"), [6, 8])
            self.assertEqual((Path(td) / "tok" / "chat_template.jinja").read_bytes(), b"T\n")
            self.assertEqual(json.loads((Path(td) / "tok" / "merges.json").read_text(encoding="utf-8")), merges)

    def test_refuses_another_tokenizer(self):
        with self.assertRaises(G.NotGemma4Tokenizer):
            G.Gemma4Tokenizer.from_metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": [], "tokenizer.ggml.merges": [],
                                             "tokenizer.ggml.token_type": []})


@unittest.skipUnless(os.environ.get("GEMMA4_GGUF"), "set GEMMA4_GGUF=<gemma-4-26B_q4_0-it.gguf> to compare with llama.cpp's ids for the real file")
class RealFile(unittest.TestCase):
    def test_llama_cpp_ids(self):
        tk = G.Gemma4Tokenizer.from_gguf(os.environ["GEMMA4_GGUF"])
        cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
        bad = [(c["text"][:60], c["parse_special"]) for c in cases if tk.encode(c["text"], parse_special=c["parse_special"]) != c["ids"]]
        self.assertEqual(bad, [])
        self.assertGreater(len(cases), 600)


if __name__ == "__main__":
    unittest.main()
