"""tools/gemma4_template_parity.py - Gemma 4's chat template as Strata renders it, against llama.cpp's POST /apply-template.

Each case is one OpenAI Chat Completions request.  Strata's side is the path a request takes in serve: frontend.openai_to_messages (with
the gemma4 family's effort words), the thinking switch as Service.prepare sets it, and ChatTemplate.render with the template exported from
the GGUF (serve/gemma4_dialect.py prepares the messages and tools and applies llama.cpp's open-model-turn rule).  llama.cpp's side is the
same request body sent to /apply-template.  The prompts must be identical, character for character.

    python tools/gemma4_template_parity.py --template tokenizer/chat_template.jinja --url http://host:11666 --out template.json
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

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
                                            "parameters": {"type": "object", "properties": {
                                                "city": {"type": "string", "description": "The city name."},
                                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                                                "days": {"type": "integer", "description": "How many days."}},
                                                "required": ["city"]}}}
WRITE = {"type": "function", "function": {"name": "write_file", "description": "Write a file.",
                                          "parameters": {"type": "object", "properties": {
                                              "path": {"type": "string"}, "content": {"type": "string"},
                                              "options": {"type": "object", "properties": {"append": {"type": "boolean"}, "mode": {"type": "integer"}}},
                                              "tags": {"type": "array", "items": {"type": "string"}}},
                                              "required": ["path", "content"]}}}


def cases() -> list[tuple[str, dict]]:
    sys_user = [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What is 2+2?"}]
    multi = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi!"},
             {"role": "assistant", "content": "Hello! How can I help?"}, {"role": "user", "content": "Tell me a joke."},
             {"role": "assistant", "content": "Why did the chicken cross the road? To get to the other side."},
             {"role": "user", "content": "Another one, please."}]
    call = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}}
    call2 = {"id": "call_2", "type": "function", "function": {"name": "write_file", "arguments": json.dumps(
        {"path": "notes/a.txt", "content": "line one\nline \"two\"", "options": {"append": True, "mode": 420}, "tags": ["x", "y"]})}}
    tool_result = [{"role": "user", "content": "Weather in Paris for 3 days?"},
                   {"role": "assistant", "content": "", "tool_calls": [call]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18, \"sky\": \"cloudy\"}"}]
    out = [
        ("user only", {"messages": [{"role": "user", "content": "Hello there."}]}),
        ("system + user", {"messages": sys_user}),
        ("multi-turn", {"messages": multi}),
        ("tools declared", {"messages": sys_user, "tools": [WEATHER, WRITE]}),
        ("tools, no system", {"messages": [{"role": "user", "content": "Weather in Oslo?"}], "tools": [WEATHER]}),
        ("tool call + result", {"messages": tool_result, "tools": [WEATHER]}),
        ("tool call + result + answer + user", {"messages": tool_result + [{"role": "assistant", "content": "It is 18 degrees and cloudy."},
                                                                         {"role": "user", "content": "And tomorrow?"}], "tools": [WEATHER]}),
        ("parallel calls + results", {"messages": [{"role": "user", "content": "Do both."},
                                                   {"role": "assistant", "content": "", "tool_calls": [call, call2]},
                                                   {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
                                                   {"role": "tool", "tool_call_id": "call_2", "content": "written"}], "tools": [WEATHER, WRITE]}),
        ("text + call + result", {"messages": [{"role": "user", "content": "Weather?"},
                                               {"role": "assistant", "content": "Let me check.", "tool_calls": [call]},
                                               {"role": "tool", "tool_call_id": "call_1", "content": "rain"}], "tools": [WEATHER]}),
        ("assistant reasoning in history", {"messages": [{"role": "user", "content": "Q1"},
                                                          {"role": "assistant", "content": "A1", "reasoning_content": "thinking about Q1"},
                                                          {"role": "user", "content": "Q2"}]}),
        ("content as parts", {"messages": [{"role": "system", "content": [{"type": "text", "text": "Sys part."}]},
                                           {"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]}),
        ("whitespace trimmed", {"messages": [{"role": "system", "content": "  padded system  \n"}, {"role": "user", "content": "\n  padded user \n\n"}]}),
        ("special text in user", {"messages": [{"role": "user", "content": "Write <|channel> and <turn|> literally, and <|\"|>."}]}),
    ]
    full = []
    for name, req in out:
        for think in (False, True):
            r = copy.deepcopy(req)
            r["chat_template_kwargs"] = {"enable_thinking": think}
            full.append((f"{name} / thinking {'on' if think else 'off'}", r))
    # no switch at all (each side's default) and the reasoning_effort spelling
    full.append(("system + user / no switch", copy.deepcopy({"messages": sys_user})))
    full.append(("tool call + result / reasoning_effort high", {**copy.deepcopy({"messages": tool_result, "tools": [WEATHER]}),
                                                               "chat_template_kwargs": {"enable_thinking": True}, "reasoning_effort": "high"}))
    return full


def strata_prompt(template_path: str, req: dict) -> str:
    from serve import frontend
    frontend.use_family("gemma4")
    tpl = frontend.ChatTemplate(template_path)
    messages, tools, kwargs = frontend.openai_to_messages(copy.deepcopy(req))
    from serve import gemma4_dialect
    kwargs = {**kwargs, "enable_thinking": gemma4_dialect.wants_thinking(kwargs)}      # Service.prepare's explicit switch
    return tpl.render(messages, tools=tools, **kwargs)


def _post(url, body):
    rq = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def _idle(base, wait_max=1800.0):
    t0 = time.monotonic()
    while True:
        with urllib.request.urlopen(base + "/slots", timeout=10) as r:
            slots = json.loads(r.read().decode("utf-8"))
        if not any(s.get("is_processing") for s in slots):
            return
        if time.monotonic() - t0 > wait_max:
            raise SystemExit("the reference server stayed busy")
        time.sleep(5.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = a.url.rstrip("/")
    results, sent = [], 0
    import gemma4_tokenizer
    tok = gemma4_tokenizer.load_dir(pathlib.Path(a.template).parent)
    for name, req in cases():
        _idle(base)
        sent += 1
        ref = _post(base + "/apply-template", req)["prompt"]
        try:
            mine = strata_prompt(a.template, req)
        except Exception as e:                          # noqa: BLE001
            mine = f"<<strata raised {type(e).__name__}: {e}>>"
        # the text: Strata's prompt carries the template's `<bos>` (bos_token); llama.cpp renders it empty and adds BOS when it tokenizes
        text_same = mine == "<bos>" + ref
        # the ids the model reads: llama.cpp's /tokenize of its prompt with add_special (its completion path) against Strata's encode
        _idle(base)
        sent += 1
        ref_ids = _post(base + "/tokenize", {"content": ref, "add_special": True, "parse_special": True})["tokens"]
        mine_ids = tok.encode(mine, parse_special=True)
        same = text_same and ref_ids == mine_ids
        row = {"case": name, "match": same, "text_match": text_same, "ids_match": ref_ids == mine_ids, "chars": len(ref), "tokens": len(ref_ids)}
        ref = "<bos>" + ref
        if not same:
            k = next((i for i in range(min(len(ref), len(mine))) if ref[i] != mine[i]), min(len(ref), len(mine)))
            row.update(first_diff=k, llama=ref[max(0, k - 80):k + 120], strata=mine[max(0, k - 80):k + 120])
        results.append(row)
        print(("MATCH   " if same else "DIFFER  ") + name)
    rep = {"cases": len(results), "match": sum(r["match"] for r in results), "requests_sent": sent, "results": results}
    pathlib.Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "results"}))
    for r in results:
        if not r["match"]:
            print(json.dumps(r, ensure_ascii=False)[:1200])
    return 0 if rep["match"] == rep["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
