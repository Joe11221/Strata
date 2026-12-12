"""Gemma 4 26B-A4B on the Terminal side: a local GGUF is recognised (strata_control/models.plan_import, no longer unsupported_architecture), its
header is checked, the GGUF preflight reads its 514,906-item merge list, the memory estimate for one card, the run config, and `strata launch
--plan --model-path <file>` (strata_cli/launch/{cmd,runner,settings}.py)."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import runner as R  # noqa: E402
from strata_cli.launch import settings as S  # noqa: E402
from strata_control import gemma4_family as F  # noqa: E402
from strata_control import gguf_preflight, models, tune_knobs  # noqa: E402


def _s(v: str) -> bytes:
    r = v.encode("utf-8")
    return struct.pack("<Q", len(r)) + r


def gemma4_gguf(path: Path, *, blocks: int = 30, tokenizer: str = "gemma4", merges: int = 1, arch: str = "gemma4") -> Path:
    """A small GGUF with Gemma 4's header keys, a tokenizer and three tensors (Q4_0 experts, a Q6_K embedding)."""
    def arr_str(items):
        return struct.pack("<IQ", 8, len(items)) + b"".join(_s(x) for x in items)
    pairs = [("general.architecture", 8, _s(arch)), ("general.name", 8, _s("Hf")),
             (f"{arch}.block_count", 4, struct.pack("<I", blocks)), (f"{arch}.expert_count", 4, struct.pack("<I", 128)),
             (f"{arch}.embedding_length", 4, struct.pack("<I", 2816)),
             ("tokenizer.ggml.model", 8, _s(tokenizer)), ("tokenizer.ggml.tokens", 9, arr_str(["<pad>", "<eos>", "<bos>", "a", "b", "ab"])),
             ("tokenizer.ggml.merges", 9, arr_str(["a b"] * merges)),
             ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, 6) + struct.pack("<6i", 3, 3, 3, 1, 1, 1)),
             ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 2)), ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
             ("tokenizer.chat_template", 8, _s("{{ bos_token }}<|tool_call>call:<|channel>"))]
    tensors = [("blk.0.ffn_gate_up_exps.weight", 2, 32, 18), ("blk.0.ffn_down_exps.weight", 2, 32, 18), ("token_embd.weight", 14, 256, 210)]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(pairs)) + b"".join(_s(k) + struct.pack("<I", t) + v for k, t, v in pairs)
    off = 0
    for name, ty, el, by in tensors:
        head += _s(name) + struct.pack("<IQIQ", 1, el, ty, off)
        off += by + (-by % 32)
    path.write_bytes(head + b"\x00" * (-len(head) % 32) + b"\x00" * off)
    return path


class Recognition(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_the_file_is_gemma4(self):
        plan = models.plan_import(str(gemma4_gguf(self.root / "gemma-4-26B_q4_0-it.gguf")))
        self.assertEqual(plan["issues"], [])
        sel = plan["candidate_selection"]
        self.assertEqual((sel["family"], sel["model"], sel["basis"], sel["launch_only"]), ("gemma4", "Q4_0", "gemma4_gguf", True))
        self.assertFalse(sel["custom"])
        self.assertTrue(any("strata launch --model-path" in m for m in plan["messages"]))
        self.assertEqual(plan["file_set_status"], "plausible")

    def test_another_gemma4_size_is_said(self):
        plan = models.plan_import(str(gemma4_gguf(self.root / "g.gguf", blocks=48)))
        self.assertIsNone(plan["candidate_selection"])
        self.assertIn("unrecognized_or_unsupported_model_variant", plan["issues"])
        self.assertTrue(any("block_count is 48" in m for m in plan["messages"]))

    def test_a_gemma4_file_without_its_tokenizer(self):
        plan = models.plan_import(str(gemma4_gguf(self.root / "g.gguf", tokenizer="gpt2")))
        self.assertIn("unsupported_or_incomplete_tokenizer_metadata", plan["issues"])
        self.assertIsNone(plan["candidate_selection"])

    def test_other_architectures_are_unchanged(self):
        plan = models.plan_import(str(gemma4_gguf(self.root / "g.gguf", arch="gemma3")))
        self.assertTrue(any(i.endswith("unsupported_architecture") for i in plan["issues"]))

    def test_the_merge_list_may_be_longer_than_other_arrays(self):
        path = gemma4_gguf(self.root / "big.gguf", merges=gguf_preflight.MAX_ARRAY_ITEMS + 1)
        got = gguf_preflight.inspect_metadata(path)
        self.assertTrue(got["tokenizer_merges_present"])
        self.assertEqual(gguf_preflight.general_name(path), "Hf")
        self.assertIn("token_embd.weight", gguf_preflight.tensor_types(path))
        # every other array keeps the old bound
        key = b"tokenizer.ggml.tokens"
        bad = self.root / "bad.gguf"
        bad.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", len(key)) + key + struct.pack("<IIQ", 9, 8, gguf_preflight.MAX_ARRAY_ITEMS + 1))
        with self.assertRaises(Exception) as ctx:
            gguf_preflight.inspect_metadata(bad)
        self.assertIn("inspection limit", str(ctx.exception))

    def test_header_check(self):
        md = {"general.architecture": "gemma4", "tokenizer.ggml.model": "gemma4", "gemma4.block_count": 30, "gemma4.expert_count": 128,
              "gemma4.embedding_length": 2816}
        self.assertEqual(F.check_header(md), [])
        self.assertTrue(F.check_header({**md, "gemma4.expert_count": 64}))
        self.assertTrue(F.check_header({**md, "general.architecture": "llama"}))
        self.assertTrue(F.is_gemma4_gguf(gemma4_gguf(self.root / "g.gguf")))


class Memory(unittest.TestCase):
    def test_kv_figures_from_the_shape(self):
        # docs/GEMMA4.md: global layers 20 KiB per token at fp16; sliding layers 200 KiB per token over a 1,024-token window
        kv = F.kv_gib(32768, 1, "fp16")
        self.assertAlmostEqual(kv["global"], 32768 * 20 * 1024 / 2 ** 30, places=3)
        self.assertAlmostEqual(kv["sliding"], 1024 * 200 * 1024 / 2 ** 30, places=3)
        self.assertAlmostEqual(F.kv_gib(32768, 2, "fp16")["total"], 2 * kv["total"], places=2)

    def test_one_p100(self):
        f = F.fit(16.0, 32768, 1, "fp16")
        self.assertTrue(f["fits"])
        self.assertEqual(f["largest_context"], 65536)
        self.assertEqual(F.fit(16.0, 32768, 1, "fp8")["largest_context"], 131072)
        self.assertEqual(F.default_context(16.0), 32768)
        self.assertFalse(F.fit(12.0)["fits"])
        self.assertIsNone(F.fit(12.0)["largest_context"])
        self.assertIsNone(F.fit(None)["fits"])

    def test_run_config(self):
        cfg = F.run_config("/m/g.gguf", "/data", context=65536, kv="fp8", parallel=2, exe="/e/strata-gemma4", thinking="on")
        self.assertEqual(cfg["args"], ["--model", "/m/g.gguf", "--max-context", "65536", "--kv", "fp8"])
        self.assertEqual((cfg["arch"], cfg["exe"], cfg["parallel"], cfg["thinking"], cfg["model_name"]), ("gemma4", "/e/strata-gemma4", 2, "on", "gemma-4-26b-a4b"))
        self.assertEqual(Path(cfg["tokenizer"]), Path("/data") / "gemma4" / "tokenizer")
        self.assertEqual(F.run_config("/m/g.gguf", "/d")["exe"], "component:strata-gemma4")
        with self.assertRaises(ValueError):
            F.run_config("/m/g.gguf", "/d", kv="int8")
        for word in ("fp32", "fp4"):                 # strata-gemma4 refuses these at start: serve never offers them
            with self.assertRaises(ValueError):
                F.run_config("/m/g.gguf", "/d", kv=word)

    def test_one_card_only(self):
        # 2026-12-11: a launch that saw two cards wrote a layer split, and serve then exposed both cards to the one-card engine,
        # which loaded on the first (a card holding another program). A Gemma 4 config never gets a layer split.
        for gpus in ([2, 3], {"gpu": [2, 3]}):
            cfg = F.run_config("/m/g.gguf", "/d")
            R.apply_cards(cfg, gpus)
            self.assertNotIn("layer_split", cfg)
        cfg = F.run_config("/m/g.gguf", "/d")
        R.apply_cards(cfg, [3])
        self.assertEqual(cfg["gpu"], 3)
        with self.assertRaises(ValueError):
            F.run_config("/m/g.gguf", "/d", context=10 ** 7)


class Launch(unittest.TestCase):
    def runner(self, **kw) -> R.Runner:
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="gemma4", model="Q4_0", **kw)
        return r

    def test_the_runner_steps(self):
        r = self.runner()
        self.assertTrue(S.is_gemma4(r.s))
        self.assertIsNone(r.model_shape())
        self.assertTrue(r.is_native_strata_family())
        self.assertFalse(r.tuning_applies())
        self.assertIn("off", r.drafting_plan_line())
        self.assertEqual(r.resolved_vision(), "off")
        self.assertFalse(S.is_gemma4(S.LaunchSettings(family="qwen", model="iq3_s")))

    def test_derive_config(self):
        base = F.run_config("/m/g.gguf", "/data", exe="/e/strata-gemma4")
        cfg = R.derive_config(base, S.LaunchSettings(family="gemma4", model="Q4_0", port=8123, thinking="on"), bool_flags=tune_knobs.BOOL_FLAGS, log="x.log")
        self.assertEqual(cfg["thinking"], "on")
        self.assertEqual(cfg["args"], ["--model", "/m/g.gguf", "--max-context", "32768", "--kv", "fp16"])
        self.assertNotIn("mtp", cfg)
        self.assertEqual(cfg["port"], 8123)

    def test_apply_choices(self):
        base = F.run_config("/m/g.gguf", "/data")
        got = R.apply_choices(base, S.LaunchSettings(family="gemma4", model="Q4_0", context=131072, kv="int8"))
        self.assertEqual(got["args"], ["--model", "/m/g.gguf", "--max-context", "131072", "--kv", "fp8"])

    def test_plan_from_the_command_line(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = gemma4_gguf(root / "gemma-4-26B_q4_0-it.gguf")
            env = {**os.environ, "PYTHONPATH": str(ROOT), "LOCALAPPDATA": str(root / "state"), "XDG_STATE_HOME": str(root / "state"),
                   "HOME": str(root / "home"), "USERPROFILE": str(root / "home"), "STRATA_GEMMA4_ENGINE": ""}
            (root / "home").mkdir()
            done = subprocess.run([sys.executable, str(ROOT / "strata.py"), "launch", "--plan", "--model-path", str(model), "--no-tui", "--data-dir",
                                   str(root / "data"), "--kv", "int8", "--thinking", "on", "--output", "json"],
                                  capture_output=True, text=True, env=env, timeout=120)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            plan = json.loads(done.stdout.strip().splitlines()[-1])["plan"]
            self.assertEqual((plan["model"]["family"], plan["model"]["model"]), ("gemma4", "Q4_0"))
            self.assertTrue(plan["model"]["title"].startswith("Gemma 4 26B-A4B"))
            g4 = plan["gemma4"]
            self.assertEqual(g4["run_config"]["args"][-2:], ["--kv", "fp8"])
            self.assertEqual(g4["thinking"], "on")
            self.assertEqual(plan["download"]["gb"], 0)
            self.assertFalse(any("Ling-3.2-Air only" in w for w in plan["warnings"]))
            self.assertFalse((root / "data").exists())                  # a plan changes nothing


if __name__ == "__main__":
    unittest.main()
