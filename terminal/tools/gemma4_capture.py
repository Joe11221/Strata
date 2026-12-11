"""tools/gemma4_capture.py - real Gemma 4 token streams for tools/gemma4_mock_engine.py, captured from a llama-server running the same GGUF.

Each case is an OpenAI chat request.  The prompt is built the way serve builds it (frontend.openai_to_messages, the gemma4 template preparation,
tools/gemma4_tokenizer.py with special tokens) and sent as token ids to POST /completion with temperature 0 and `return_tokens`, so the reply
is the model's own greedy continuation of Strata's prompt.  The output (ids, the end token included, and each id's piece) is written as a fixture:
terminal/serve/fixtures/gemma4_streams.json.  One request per case, sent only when /slots shows the server idle.

    python tools/gemma4_capture.py --tokenizer DIR --url http://host:11666 --out serve/fixtures/gemma4_streams.json
"""
from __future__ import annotations

import sys
if sys.platform == "win32":
    sys.modules["_wmi"] = None

import argparse
import copy
import json
import pathlib
import time
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather forecast for a city.",
                                            "parameters": {"type": "object", "properties": {
                                                "city": {"type": "string", "description": "The city name."},
                                                "days": {"type": "integer", "description": "How many days to forecast (1-7)."}},
                                                "required": ["city"]}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}}
RESULT = [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"},
          {"role": "assistant", "content": "", "tool_calls": [CALL]},
          {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"forecast": [{"day": 1, "sky": "sunny", "high_c": 21},
                                                                                         {"day": 2, "sky": "cloudy", "high_c": 18},
                                                                                         {"day": 3, "sky": "rain", "high_c": 15}]})}]

CASES = [
    ("plain", {"messages": [{"role": "system", "content": "You are a concise assistant."},
                            {"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
               "chat_template_kwargs": {"enable_thinking": False}}, 200),
    ("thinking", {"messages": [{"role": "user", "content": "What is 17 * 23? Show the result."}],
                  "chat_template_kwargs": {"enable_thinking": True}}, 1200),
    ("tool_call", {"messages": [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"}], "tools": [WEATHER],
                   "chat_template_kwargs": {"enable_thinking": False}}, 300),
    ("tool_call_thinking", {"messages": [{"role": "user", "content": "What's the weather in Paris for the next 3 days?"}], "tools": [WEATHER],
                            "chat_template_kwargs": {"enable_thinking": True}}, 1200),
    ("after_result_thinking", {"messages": RESULT, "tools": [WEATHER], "chat_template_kwargs": {"enable_thinking": True}}, 1200),
]


def strata_ids(tok, template_path, req):
    from serve import frontend, gemma4_dialect
    frontend.use_family("gemma4")
    tpl = frontend.ChatTemplate(template_path)
    messages, tools, kwargs = frontend.openai_to_messages(copy.deepcopy(req))
    kwargs = {**kwargs, "enable_thinking": gemma4_dialect.wants_thinking(kwargs)}
    prompt = tpl.render(messages, tools=tools, **kwargs)
    return prompt, tok.encode(prompt, parse_special=True)


def _post(url, body, timeout=600):
    rq = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _idle(base, wait_max=1800.0):
    t0 = time.monotonic()
    while True:
        with urllib.request.urlopen(base + "/slots", timeout=10) as r:
            if not any(s.get("is_processing") for s in json.loads(r.read().decode("utf-8"))):
                return
        if time.monotonic() - t0 > wait_max:
            raise SystemExit("the reference server stayed busy")
        time.sleep(5.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True, help="a directory tools/gemma4_tokenizer.py wrote")
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    import gemma4_tokenizer
    tok = gemma4_tokenizer.load_dir(a.tokenizer)
    base = a.url.rstrip("/")
    props = json.load(urllib.request.urlopen(base + "/props", timeout=10))
    out = {"source": {"server": "llama.cpp " + str(props.get("build_info")), "model": pathlib.Path(str(props.get("model_path"))).name,
                      "sampling": "temperature 0 (greedy), prompt as Strata's token ids", "captured": time.strftime("%Y-%m-%d %H:%M:%S %z")},
           "cases": []}
    for name, req, n_predict in CASES:
        if a.only and name not in a.only:
            continue
        prompt, ids = strata_ids(tok, pathlib.Path(a.tokenizer) / "chat_template.jinja", req)
        _idle(base)
        r = _post(base + "/completion", {"prompt": ids, "n_predict": n_predict, "temperature": 0, "top_k": 1, "seed": 1,
                                         "return_tokens": True, "cache_prompt": False})
        got = [int(t) for t in r.get("tokens") or []]
        out["cases"].append({"name": name, "request": req, "prompt_tail": prompt[-120:], "prompt_tokens": len(ids),
                             "stop_type": r.get("stop_type"), "tokens": got,
                             "vocab": {str(t): [tok.tokens[t], tok.token_types[t]] for t in sorted(set(got))},      # each id's token text and GGUF type (a test tokenizer is built from them)
                             "text": tok.decode(got)})
        print(f"{name}: {len(ids)} prompt tokens -> {len(got)} tokens, stop {r.get('stop_type')}: {tok.decode(got)[:300]!r}")
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
