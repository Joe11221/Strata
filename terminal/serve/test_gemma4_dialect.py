"""Tests for serve/gemma4_dialect.py and serve/gemma4_kind.py: the reply side (thought channel, tool calls in Gemma's spelling, streamed at every
split point, cut replies, values), the prompt side (tool list, call ids, thinking switch, llama.cpp's open-model-turn rule, the GGUF's template
rendered through serve's ChatTemplate), the parser serve picks, and the kind (engine arguments, end ids, refusals).  The captured replies of
serve/fixtures/gemma4_streams.json are replayed through the parser token by token."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import gemma4_dialect as G  # noqa: E402
from serve import gemma4_kind as K  # noqa: E402
from serve import toolformat  # noqa: E402
from serve.frontend import ChatTemplate, Gemma4OutputParser, parser_for_template  # noqa: E402

TEMPLATE = TERMINAL / "tests" / "data" / "gemma4" / "chat_template.jinja"
STREAMS = TERMINAL / "serve" / "fixtures" / "gemma4_streams.json"
WEATHER = {"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                                       "days": {"type": "integer"}}}}
Q = G.QUOTE


def streamed(text, in_thought=False, step=1):
    d = G.Gemma4Dialect(in_thought)
    r, t = [], []
    for i in range(0, len(text), step):
        for kind, chunk in d.feed(text[i:i + step]):
            (r if kind == "reasoning" else t).append(chunk)
    for kind, chunk in d.feed("", final=True):
        (r if kind == "reasoning" else t).append(chunk)
    return "".join(r), "".join(t)


class Reply(unittest.TestCase):
    def test_thought_channel(self):
        self.assertEqual(G.translate("<|channel>thought\nStep one.<channel|>Four."), ("Step one.", "Four."))
        self.assertEqual(G.translate("<|channel>thought\n<channel|>Hi"), ("", "Hi"))
        self.assertEqual(G.translate("Reasoning.<channel|>Answer", in_thought=True), ("Reasoning.", "Answer"))
        # a channel that is not the thought channel: the tag alone is dropped (llama.cpp's consume_empty_channels); a stray close too
        self.assertEqual(G.translate("<|channel>final text<channel|> more"), ("", "final text more"))

    def test_tool_calls(self):
        call = f"<|tool_call>call:get_weather{{city:{Q}Paris{Q},days:3}}<tool_call|>"
        self.assertEqual(G.translate(call)[1], "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                                               "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")
        nested = f"<|tool_call>call:f{{opts:{{a:{Q}x, y{Q},b:[1,2.5,true,null]}},n:-4}}<tool_call|>"
        text = G.translate(nested)[1]
        self.assertIn('<parameter=opts>\n{"a": "x, y", "b": [1, 2.5, true, null]}\n</parameter>', text)
        self.assertIn("<parameter=n>\n-4\n</parameter>", text)
        self.assertEqual(G.translate("<|tool_call>call:ping{}<tool_call|>")[1], "<tool_call>\n<function=ping>\n</function>\n</tool_call>")
        two = G.translate(call + call)[1]
        self.assertEqual(two.count("<function=get_weather>"), 2)
        # a string value with newlines, braces and colons streams as it is
        w = G.translate(f"<|tool_call>call:write{{path:{Q}a.py{Q},content:{Q}def f():\n    return {{'a': 1}}\n{Q}}}<tool_call|>")[1]
        self.assertIn("<parameter=content>\ndef f():\n    return {'a': 1}\n\n</parameter>", w)

    def test_every_split_point_gives_the_same(self):
        text = (f"<|channel>thought\nI'll call it.<channel|>Sure.<|tool_call>call:get_weather{{city:{Q}Par is{Q},days:3,"
                f"o:{{k:[{Q}a{Q},{Q}b{Q}]}}}}<tool_call|>")
        whole = G.translate(text)
        for step in (1, 2, 3, 5, 7):
            self.assertEqual(streamed(text, step=step), whole, step)

    def test_cut_replies(self):
        self.assertEqual(G.translate(f"<|tool_call>call:f{{a:{Q}par")[1], "<tool_call>\n<function=f>\n<parameter=a>\npar")
        self.assertEqual(G.translate("<|tool_call>call:f{n:12")[1], "<tool_call>\n<function=f>\n<parameter=n>\n12\n</parameter>\n")
        self.assertEqual(G.translate("<|channel>thought\nhalf"), ("half", ""))
        self.assertEqual(G.translate("Text <|chan"), ("", "Text <|chan"))

    def test_literal_values(self):
        self.assertEqual(G.literal_to_python(f"{{a:{Q}x{Q},b:[1,{{c:false}}]}}"), {"a": "x", "b": [1, {"c": False}]})
        self.assertEqual(G.literal_to_python(f"{{{Q}quoted{Q}:1}}"), {"quoted": 1})
        with self.assertRaises(ValueError):
            G.literal_to_python("{a:}")
        v = {"city": "Paris", "n": 3, "o": {"k": [True, None]}}
        self.assertEqual(G.literal_to_python(G.python_to_literal(v)), v)

    def test_force_text(self):
        self.assertEqual(G.force_text("<tool_call>\n<function=f>\n"), "<|tool_call>call:f{")
        self.assertEqual(G.force_text("<tool_call>\n"), "<|tool_call>call:")
        self.assertEqual(G.force_text("other"), "other")


class Parser(unittest.TestCase):
    def test_template_form(self):
        src = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(toolformat.tool_format(src), "gemma4")
        self.assertIs(parser_for_template(src), Gemma4OutputParser)
        self.assertTrue(G.is_gemma4_template(src))

    def test_captured_replies(self):
        data = json.loads(STREAMS.read_text(encoding="utf-8"))
        want = {"plain": (None, "The capital of France is Paris.", None), "thinking": ("product of 17 and 23", "17 * 23 = 391", None),
                "tool_call": (None, "", {"city": "Paris", "days": 3}), "tool_call_thinking": ("get_weather", "", {"city": "Paris", "days": 3}),
                "after_result_thinking": ("present this information", "The weather forecast for Paris", None)}
        for case in data["cases"]:
            ids = case["tokens"]
            self.assertIn(case["vocab"][str(ids[-1])][0], G.END_TEXTS)          # every reply ended on an end token
            p = Gemma4OutputParser(thinking=case["prompt_tail"].endswith(G.THOUGHT_PROMPT), tools=[WEATHER], stream_tools=True, recover=True)
            events = []
            for t in ids[:-1]:                                                    # serve stops at the end id: the parser never sees it
                events += p.feed(case["vocab"][str(t)][0].replace("\u2581", " "))
            events += p.finish("stop")
            reasoning = "".join(e.text or "" for e in events if e.kind == "reasoning")
            content = "".join(e.text or "" for e in events if e.kind == "content")
            calls = [e.call for e in events if e.kind == "tool_call"]
            r_want, c_want, args = want[case["name"]]
            if r_want:
                self.assertIn(r_want, reasoning, case["name"])
            else:
                self.assertEqual(reasoning, "", case["name"])
            self.assertTrue(content.strip().startswith(c_want), (case["name"], content[:80]))
            self.assertNotIn("<|", content + reasoning)
            self.assertEqual([c.arguments for c in calls], [args] if args else [], case["name"])
            self.assertFalse(p.reasoning_now)


class Prompt(unittest.TestCase):
    def setUp(self):
        self.tpl = ChatTemplate(TEMPLATE)

    def test_tools_and_result_names(self):
        msgs = [{"role": "user", "content": "Do both."},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}},
                                                                   {"function": {"name": "write_file", "arguments": {"path": "a"}}}]},
                {"role": "tool", "content": "sunny"}, {"role": "tool", "content": "written"}]
        prompt = self.tpl.render(msgs, tools=[WEATHER], enable_thinking=False)
        self.assertTrue(prompt.startswith("<bos><|turn>system\n<|tool>declaration:get_weather{"), prompt[:60])
        self.assertIn(f"response:get_weather{{value:{Q}sunny{Q}}}", prompt)              # each result named after its own call
        self.assertIn(f"response:write_file{{value:{Q}written{Q}}}", prompt)
        self.assertTrue(prompt.endswith("<tool_response|>"))                              # no new turn: the model answers in the same turn

    def test_thinking_switch(self):
        user = [{"role": "user", "content": "Hi"}]
        G.set_default("off")
        try:
            self.assertTrue(self.tpl.render(user).endswith("<|turn>model\n<|channel>thought\n<channel|>"))
            self.assertIn("<|think|>", self.tpl.render(user, enable_thinking=True))
            self.assertIn("<|think|>", self.tpl.render(user, reasoning_effort="low"))
            self.assertNotIn("<|think|>", self.tpl.render(user, reasoning_effort="none"))
            G.set_default("on")
            self.assertIn("<|think|>", self.tpl.render(user))
        finally:
            G.set_default("off")
        self.assertEqual(G.effort_kwargs("high"), {"enable_thinking": True})
        self.assertEqual(G.effort_kwargs("none"), {"enable_thinking": False})
        with self.assertRaises(ValueError):
            G.effort_kwargs("turbo")

    def test_open_model_turn_after_text_and_results(self):
        msgs = [{"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": "Checking.", "tool_calls": [{"function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}]},
                {"role": "tool", "content": "rain"}]
        prompt = self.tpl.render(msgs, tools=[WEATHER], enable_thinking=False)
        self.assertTrue(prompt.endswith("<turn|>\n<|turn>model\n"), prompt[-60:])          # llama.cpp's rule (common_chat_params_init_gemma4)
        self.assertEqual(G.finish_prompt("x<turn|>\n", add_generation_prompt=False), "x<turn|>\n")

    def test_prepare_keeps_given_ids_and_names(self):
        msgs = [{"role": "assistant", "tool_calls": [{"id": "c9", "function": {"name": "f"}}]}, {"role": "tool", "tool_call_id": "c9", "name": "g"}]
        out = G.prepare_messages(msgs)
        self.assertEqual((out[0]["tool_calls"][0]["id"], out[1]["tool_call_id"], out[1]["name"]), ("c9", "c9", "g"))
        bare = [{"role": "assistant", "tool_calls": [{"function": {"name": "f"}}]}, {"role": "tool", "content": "r"}]
        got = G.prepare_messages(bare)
        self.assertEqual(got[1]["tool_call_id"], got[0]["tool_calls"][0]["id"])
        self.assertEqual(got[1]["name"], "f")
        self.assertNotIn("id", bare[0]["tool_calls"][0])                                   # the request's own messages are not changed
        self.assertEqual(G.prepare_tools([WEATHER]), [{"type": "function", "function": WEATHER}])


class Kind(unittest.TestCase):
    def test_detection(self):
        self.assertTrue(K.is_gemma4({"arch": "gemma4"}))
        self.assertTrue(K.is_gemma4({"exe": "/opt/x/strata-gemma4"}))
        self.assertTrue(K.is_gemma4({"exe": "component:strata-gemma4"}))
        self.assertTrue(K.is_gemma4_exe("C:\\eng\\strata-gemma4.exe"))
        self.assertFalse(K.is_gemma4({"arch": "qwen35moe", "exe": "component:strata-engine"}))
        self.assertFalse(K.is_gemma4(None))

    def test_engine_args(self):
        cfg = {"arch": "gemma4", "args": ["--model", "m.gguf", "--max-context", "32768", "--kv", "fp16", "--vision"], "parallel": 3}
        prof = ["--expert-profile", str(K.default_expert_profile())]          # decision 28: the shipped ranking, unless the config names one
        self.assertIsNotNone(K.default_expert_profile())
        self.assertEqual(K.engine_args(cfg, announce=False), ["--model", "m.gguf", "--max-context", "32768", "--kv", "fp16"] + prof + ["--batch", "3"])
        self.assertEqual(K.engine_args({"arch": "gemma4", "args": ["--model", "m.gguf"]}, announce=False), ["--model", "m.gguf"] + prof)
        own = {"arch": "gemma4", "args": ["--model", "m.gguf", "--expert-profile", "/x.strp"]}
        self.assertEqual(K.engine_args(own, announce=False), ["--model", "m.gguf", "--expert-profile", "/x.strp"])

    def test_cards(self):
        # decision 35: one card, or two only in an explicit two-card mode with a VRAM reserve; never three
        one = {"arch": "gemma4", "args": ["--model", "m.gguf"]}
        self.assertIsNone(K.card_refusal(one, [3]))
        self.assertIsNotNone(K.card_refusal(one, [3, 2]))
        peer = {"arch": "gemma4", "args": ["--model", "m.gguf", "--peer-device", "1", "--vram-reserve-mib", "2048"]}
        self.assertIsNone(K.card_refusal(peer, [3, 2]))
        self.assertIsNotNone(K.card_refusal(peer, [3, 2, 1]))
        split = {"arch": "gemma4", "args": ["--model", "m.gguf", "--layer-split", "14"]}
        self.assertIsNotNone(K.card_refusal(split, [3, 2]))                  # no explicit reserve
        split["args"] += ["--vram-reserve-mib", "2048"]
        self.assertIsNone(K.card_refusal(split, [3, 2]))

    def test_end_ids_and_literals(self):
        import gemma4_tokenizer as T
        tokens = ["<pad>", "<eos>", "<bos>", "<turn|>", "<|tool_response>", "<|channel>", "<channel|>", '<|"|>', "x"]
        tk = T.Gemma4Tokenizer(tokens, [], [3, 3, 3, 3, 4, 4, 4, 4, 1], {"eos": 1})
        self.assertEqual(K.end_ids(tk), {1, 3, 4})
        self.assertEqual(set(K.literal_tags(tk)), {"<|tool_response>", "<|channel>", "<channel|>", '<|"|>'})

    def test_refusals(self):
        class E:
            gemma4_engine = True
        with self.assertRaises(ValueError):
            K.refuse(E(), {"logprobs": True})
        with self.assertRaises(ValueError):
            K.refuse(E(), {"logit_bias": {"1": 2}})
        K.refuse(E(), {"temperature": 0.5})
        K.refuse(object(), {"logprobs": True})                  # another engine: not this kind's business


if __name__ == "__main__":
    unittest.main()
