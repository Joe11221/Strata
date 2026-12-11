"""End-to-end tests of serve/server.py driving tools/gemma4_mock_engine.py (strata-q36's --serve protocol, which strata-gemma4 shares), with Gemma 4's
REAL chat template (the GGUF's own, tests/data/gemma4/chat_template.jinja) and REAL replies: the token streams in serve/fixtures/gemma4_streams.json
were captured from llama.cpp b12843 running gemma-4-26B_q4_0-it.gguf at temperature 0 on prompts built by Strata (tools/gemma4_capture.py).

The test tokenizer is the real one's shape on a compact vocabulary: Gemma's 24 special tokens with their GGUF types, the 256 byte tokens, and
every token the captured replies use (ids renumbered; the replies are renumbered with them).  No merges: a prompt encodes as characters and bytes,
which is all the mock needs (it replays the reply whatever the prompt).

- the plain answer, non-streaming and SSE; Anthropic /v1/messages
- thinking: off by default (the prompt ends with the empty thought channel), on per request (<|think|>, reasoning_content), on from the config
- tool calls: Gemma's spelling to OpenAI tool_calls / Anthropic tool_use, finish_reason tool_calls; with thinking; after a tool result with thinking
  on, the reply that starts INSIDE the thought channel
- the engine's arguments and GEN keys, the 400s (logprobs, logit_bias), the model name
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))
if str(TERMINAL / "tools") not in sys.path:
    sys.path.insert(0, str(TERMINAL / "tools"))

TEMPLATE = TERMINAL / "tests" / "data" / "gemma4" / "chat_template.jinja"
STREAMS = TERMINAL / "serve" / "fixtures" / "gemma4_streams.json"
#: Gemma 4's special tokens and their GGUF types (the GGUF header: 17 CONTROL, 7 USER_DEFINED)
SPECIALS = [("<pad>", 3), ("<eos>", 3), ("<bos>", 3), ("<unk>", 3), ("<mask>", 3), ("<|tool>", 3), ("<tool|>", 3), ("<|think|>", 3), ("<|turn>", 3),
            ("<turn|>", 3), ("<|image>", 3), ("<|audio>", 3), ("<|image|>", 3), ("<|audio|>", 3), ("<image|>", 3), ("<audio|>", 3), ("<|video|>", 3),
            ("<|tool_call>", 4), ("<tool_call|>", 4), ("<|tool_response>", 4), ("<tool_response|>", 4), ('<|"|>', 4), ("<|channel>", 4), ("<channel|>", 4)]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city.",
                                          "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                         "required": ["city"]}}}]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def compact_tokenizer(tok_dir: Path) -> tuple[dict, dict]:
    """Write a tokenizer directory (tools/gemma4_tokenizer.py's form) -> (captured replies by case name in the new ids, {token text: new id})."""
    data = json.loads(STREAMS.read_text(encoding="utf-8"))
    tokens, types = [], []
    for t, ty in SPECIALS:
        tokens.append(t)
        types.append(ty)
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        types.append(6)
    index = {t: i for i, t in enumerate(tokens)}
    for case in data["cases"]:
        for old, (text, ty) in case["vocab"].items():
            if text not in index:
                index[text] = len(tokens)
                tokens.append(text)
                types.append(ty)
    streams = {c["name"]: [index[c["vocab"][str(t)][0]] for t in c["tokens"]] for c in data["cases"]}
    tok_dir.mkdir(parents=True, exist_ok=True)
    (tok_dir / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (tok_dir / "merges.json").write_text("[]", encoding="utf-8")
    (tok_dir / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (tok_dir / "tokenizer.json").write_text(json.dumps({"model": "gemma4", "pre": "gemma4", "merges_file": "merges.json",
                                                        "special_ids": {"pad": index["<pad>"], "eos": index["<eos>"], "bos": index["<bos>"]}}), encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_bytes(TEMPLATE.read_bytes())
    return streams, index


def post_json(url, body, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_error(url, body):
    try:
        post_json(url, body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))
    raise AssertionError("expected an HTTP error")


def post_sse(url, body, timeout=30.0):
    req = urllib.request.Request(url, data=json.dumps({**body, "stream": True}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
    events, name = [], None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                ev = json.loads(payload)
                if name:
                    ev["_event"] = name
                events.append(ev)
    return events


class Harness:
    def __init__(self, tmp: Path, cases: list[str], *, cfg_extra: dict | None = None, extra_args: list | None = None):
        import gemma4_tokenizer
        self.tmp = tmp
        self.tok_dir = tmp / "tok"
        streams, self.ids = compact_tokenizer(self.tok_dir)
        self.tok = gemma4_tokenizer.load_dir(self.tok_dir)
        self.record_path = tmp / "gens.log"
        script = tmp / "scripts.json"
        script.write_text(json.dumps([streams[c] for c in cases]), encoding="utf-8")
        mock = TERMINAL / "tools" / "gemma4_mock_engine.py"
        if os.name == "nt":
            self.exe = tmp / "strata-gemma4.bat"
            self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{mock}" %*\r\n', encoding="utf-8")
        else:
            self.exe = tmp / "strata-gemma4"
            self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{mock}" "$@"\n', encoding="utf-8")
            self.exe.chmod(0o755)
        self.port = _free_port()
        model = tmp / "gemma-4-26B_q4_0-it.gguf"
        model.write_bytes(b"GGUF")
        cfg = {"exe": str(self.exe), "arch": "gemma4", "tokenizer": str(self.tok_dir),
               "args": ["--model", str(model), "--max-context", "32768", "--kv", "fp16", "--script", str(script), "--record", str(self.record_path),
                        *(extra_args or [])],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        cfg.update(cfg_extra or {})
        self.cfg_path = tmp / "run.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc = None
        self.output = ""

    def __enter__(self):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TERMINAL)
        env["STRATA_DATA_DIR"] = str(self.tmp / "data")
        env["GEMMA4_MOCK_END_IDS"] = ",".join(str(self.ids[t]) for t in ("<eos>", "<turn|>", "<|tool_response>"))
        self.proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config", str(self.cfg_path),
                                      "--host", "127.0.0.1", "--port", str(self.port), "--no-api-key"],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        deadline = time.time() + 60.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200 and json.loads(r.read().decode("utf-8")).get("loaded", True):
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{self.proc.stdout.read() if self.proc.stdout else ''}")
                time.sleep(0.1)
        raise RuntimeError("server did not become healthy in time")

    def __exit__(self, *_exc):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.output = self.proc.communicate(timeout=5)[0] or ""
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gens(self):
        """The GEN lines the engine got: [(head words, prompt text)]."""
        out = []
        for line in self.record_path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("GEN "):
                continue
            parts = line.split()
            out.append((parts[:-1], self.tok.decode([int(x) for x in parts[-1].split(",")])))
        return out

    def engine_args(self) -> dict:
        line = next(x for x in self.record_path.read_text(encoding="utf-8").splitlines() if x.startswith("ARGS "))
        return json.loads(line[5:])


def chat(h, body, path="/v1/chat/completions"):
    return post_json(h.base + path, {"model": "gemma-4-26b-a4b", **body})


class Gemma4ServeE2E(unittest.TestCase):
    def test_plain_answer_thinking_off_by_default(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["plain", "plain"]) as h:
            r = chat(h, {"messages": [{"role": "system", "content": "You are a concise assistant."},
                                      {"role": "user", "content": "What is the capital of France? Answer in one sentence."}]})
            msg = r["choices"][0]["message"]
            self.assertEqual(msg["content"], "The capital of France is Paris.")
            self.assertFalse(msg.get("reasoning_content"))
            self.assertEqual(r["choices"][0]["finish_reason"], "stop")
            self.assertEqual(r["model"], "gemma-4-26b-a4b")
            head, prompt = h.gens()[0]
            self.assertTrue(prompt.startswith("<bos><|turn>system\nYou are a concise assistant.<turn|>\n<|turn>user\n"), prompt[:80])
            self.assertTrue(prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>"), prompt[-60:])     # the template's empty thought channel: thinking off
            self.assertNotIn("<|think|>", prompt)
            self.assertEqual(head[0], "GEN")
            keys = dict(p.split("=", 1) for p in head[2:])
            self.assertEqual((float(keys["temperature"]), float(keys["top_p"]), int(keys["top_k"])), (1.0, 0.95, 64))     # the GGUF's own sampling
            args = h.engine_args()
            self.assertEqual(args["ignored"], [])                                                   # serve passes no flag strata-q36 does not take
            self.assertEqual(args["opts"].get("--kv"), "fp16")
            # streamed: the same text in deltas, no reasoning
            events = post_sse(h.base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Capital of France?"}]})
            text = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
            self.assertEqual(text, "The capital of France is Paris.")

    def test_thinking_on_per_request(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["thinking", "thinking"]) as h:
            r = chat(h, {"messages": [{"role": "user", "content": "What is 17 * 23? Show the result."}], "reasoning_effort": "high"})
            msg = r["choices"][0]["message"]
            self.assertEqual(msg["content"].strip(), "17 * 23 = 391")
            self.assertIn("product of 17 and 23", msg["reasoning_content"])
            self.assertTrue(msg["reasoning_content"].rstrip().endswith("The result is 391."))
            self.assertNotIn("<|channel>", msg["reasoning_content"] + msg["content"])
            _, prompt = h.gens()[0]
            self.assertTrue(prompt.startswith("<bos><|turn>system\n<|think|>\n"), prompt[:60])
            self.assertTrue(prompt.endswith("<|turn>model\n"), prompt[-40:])
            # streamed: reasoning deltas first, then the answer
            events = post_sse(h.base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 17 * 23?"}],
                                                                 "chat_template_kwargs": {"enable_thinking": True}})
            reasoning = "".join((e["choices"][0]["delta"].get("reasoning_content") or "") for e in events if e.get("choices"))
            content = "".join((e["choices"][0]["delta"].get("content") or "") for e in events if e.get("choices"))
            self.assertIn("product of 17 and 23", reasoning)
            self.assertEqual(content.strip(), "17 * 23 = 391")

    def test_thinking_on_from_the_config(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["thinking", "plain"], cfg_extra={"thinking": "on"}) as h:
            r = chat(h, {"messages": [{"role": "user", "content": "What is 17 * 23?"}]})
            self.assertIn("391", r["choices"][0]["message"]["reasoning_content"])
            self.assertIn("<|think|>", h.gens()[0][1])
            chat(h, {"messages": [{"role": "user", "content": "Capital?"}], "reasoning_effort": "none"})       # the request wins over the config
            self.assertNotIn("<|think|>", h.gens()[1][1])
            self.assertTrue(h.gens()[1][1].endswith("<|channel>thought\n<channel|>"))

    def test_tool_call(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["tool_call", "tool_call", "tool_call"]) as h:
            r = chat(h, {"messages": [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"}], "tools": TOOLS})
            choice = r["choices"][0]
            self.assertEqual(choice["finish_reason"], "tool_calls")
            calls = choice["message"]["tool_calls"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["function"]["name"], "get_weather")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Paris", "days": 3})
            self.assertFalse((choice["message"].get("content") or "").strip())
            _, prompt = h.gens()[0]
            self.assertIn("<|tool>declaration:get_weather{", prompt)
            # streamed
            events = post_sse(h.base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS})
            args = "".join(tc["function"].get("arguments") or "" for e in events if e.get("choices")
                           for tc in (e["choices"][0]["delta"].get("tool_calls") or []))
            self.assertEqual(json.loads(args), {"city": "Paris", "days": 3})
            self.assertEqual([e["choices"][0]["finish_reason"] for e in events if e.get("choices") and e["choices"][0].get("finish_reason")], ["tool_calls"])
            # Anthropic
            a = post_json(h.base + "/v1/messages", {"model": "gemma-4-26b-a4b", "max_tokens": 512,
                                                   "messages": [{"role": "user", "content": "Weather in Paris?"}],
                                                   "tools": [{"name": "get_weather", "description": "Weather", "input_schema": TOOLS[0]["function"]["parameters"]}]})
            uses = [b for b in a["content"] if b["type"] == "tool_use"]
            self.assertEqual([(u["name"], u["input"]) for u in uses], [("get_weather", {"city": "Paris", "days": 3})])
            self.assertEqual(a["stop_reason"], "tool_use")

    def test_tool_call_with_thinking(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["tool_call_thinking"]) as h:
            r = chat(h, {"messages": [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"}], "tools": TOOLS,
                         "reasoning_effort": "medium"})
            msg = r["choices"][0]["message"]
            self.assertIn("I should use the `get_weather` tool", msg["reasoning_content"])
            self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in msg["tool_calls"]],
                             [("get_weather", {"city": "Paris", "days": 3})])

    def test_answer_after_a_tool_result_starts_inside_the_thought_channel(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["after_result_thinking"]) as h:
            history = [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"},
                       {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                                            "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}}]},
                       {"role": "tool", "tool_call_id": "call_1", "content": "{\"forecast\": [\"sunny\", \"cloudy\", \"rain\"]}"}]
            r = chat(h, {"messages": history, "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": True}})
            msg = r["choices"][0]["message"]
            _, prompt = h.gens()[0]
            self.assertTrue(prompt.endswith("<tool_response|><|channel>thought\n"), prompt[-60:])
            self.assertIn('<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:3}<tool_call|>', prompt)
            self.assertIn("<|tool_response>response:get_weather{value:", prompt)       # the result is named after its call
            self.assertTrue(msg["reasoning_content"].startswith("The user is asking for the weather in Paris"))
            self.assertTrue(msg["content"].startswith("The weather forecast for Paris over the next 3 days is:"))
            self.assertIn("21°C", msg["content"])
            self.assertNotIn("<channel|>", msg["content"])
            self.assertEqual(r["choices"][0]["finish_reason"], "stop")

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as td, Harness(Path(td), ["plain"]) as h:
            code, body = post_error(h.base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "logprobs": True, "top_logprobs": 2})
            self.assertEqual(code, 400)
            self.assertIn("logprobs", json.dumps(body))
            code, body = post_error(h.base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "logit_bias": {"5": 10}})
            self.assertEqual(code, 400)
            self.assertIn("logit_bias", json.dumps(body))
            self.assertEqual(h.gens(), [])                                  # nothing reached the engine


if __name__ == "__main__":
    unittest.main()
