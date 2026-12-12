"""tools/gemma4/g4_calib.py - the calibration prompts of Gemma 4's default expert profile (docs/GEMMA4_DECISIONS.md, decision 28).

    python g4_calib.py --tokenizer DIR --repo ROOT --out DIR
        DIR/calib.ids (one prompt of ids per line), DIR/calib.json (each prompt's kind, source and length)

Two parts, rendered the way serve renders a request (serve.frontend.openai_to_messages, the gemma4 chat template,
tools/gemma4_tokenizer.py with special tokens), thinking off unless the case asks for it:
  * tools/bench/profile_corpus.json: 45 single-turn prompts (code, chat, reasoning, writing, ...);
  * 12 agent and coding transcripts: a coding agent with read_file / grep / run_tests tools, tool results that are real files
    of this repository (docs and code; no private data), the model asked for its next step after the last tool result.
The answers come from strata-gemma4 itself (--tokens-file --stop-eos), with --dump-expert-profile and --dump-routing.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
TERMINAL = HERE.parents[1]
sys.path.insert(0, str(TERMINAL))
sys.path.insert(0, str(TERMINAL / "tools"))

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file of the repository.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository for a regular expression.",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                                                     "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite of a folder and return its output.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
]
SYSTEM = ("You are a careful coding agent working in the Strata repository. Use the tools to look before you change anything, keep "
          "changes small, and explain each step in one or two sentences.")

#: (task, files read in order, thinking) - the file contents are the tool results
AGENT = [
    ("Find where the Gemma 4 engine decides the prompt chunk size and explain the rule.", ["engine/src/gemma4/g4_main.cpp", "docs/GEMMA4.md"], False),
    ("The hit-rate tool crashes when a gen file has fewer rows than the log. Find the check and suggest a clearer error.",
     ["terminal/tools/gemma4/g4_hitrate.py"], False),
    ("Summarise the contribution rules a pull request must follow before review.", [".github/CONTRIBUTING.md"], False),
    ("Add a --quiet flag to the prompt tokenizer helper. First read it, then propose the patch.", ["terminal/tools/gemma4/g4_check.py"], False),
    ("Explain what the slot driver measures in reader mode and one way it could mislead.", ["terminal/tools/gemma4/g4_slots.py"], True),
    ("Read the agent instructions and list the three parts of Strata with one line each.", ["AGENTS.md"], False),
    ("Check how the serve test drives a conversation and what r6 verifies.", ["terminal/tools/gemma4/g4_serve_test.py"], False),
    ("Review the prompt set for the Gemma 4 checks and suggest two prompts that would test long-context retrieval better.",
     ["terminal/tools/gemma4/g4_prompts.py"], True),
    ("What does the layer comparison tool print, and how would you use it to find a wrong layer?", ["terminal/tools/gemma4/g4_layers.py"], False),
    ("The engine header names its modes. Read it and write a short usage section for a README.", ["engine/include/strata/gemma4/engine.hpp",
                                                                                                    "docs/GEMMA4.md"], False),
    ("A user reports that two slots give different text than one. Using the docs, explain why that can happen and how to check it.",
     ["docs/GEMMA4.md", "terminal/tools/gemma4/g4_serve_test.py"], True),
    ("Write a pytest for parse_ids-style parsing of comma separated token ids, after reading how the check tool parses gen lines.",
     ["terminal/tools/gemma4/g4_check.py"], False),
]


def transcript(repo: pathlib.Path, task, files, cap=6000):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for i, f in enumerate(files):
        text = (repo / f).read_text(encoding="utf-8", errors="replace")[:cap]
        call = {"id": f"call_{i}", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": f})}}
        msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    return msgs


def render(tok, tpl, req):
    from serve import frontend, gemma4_dialect
    messages, tools, kwargs = frontend.openai_to_messages(copy.deepcopy(req))
    kwargs = {**kwargs, "enable_thinking": gemma4_dialect.wants_thinking(kwargs)}
    prompt = tpl.render(messages, tools=tools, add_generation_prompt=True, **kwargs) if "add_generation_prompt" not in kwargs else \
        tpl.render(messages, tools=tools, **kwargs)
    return tok.encode(prompt, parse_special=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import gemma4_tokenizer
    from serve import frontend
    frontend.use_family("gemma4")
    tok = gemma4_tokenizer.load_dir(a.tokenizer)
    tpl = frontend.ChatTemplate(str(pathlib.Path(a.tokenizer) / "chat_template.jinja"))
    repo = pathlib.Path(a.repo)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for c in json.loads((repo / "tools/bench/profile_corpus.json").read_text(encoding="utf-8")):
        req = {"messages": [{"role": "user", "content": c["p"]}], "chat_template_kwargs": {"enable_thinking": False}}
        rows.append({"kind": "corpus:" + c["d"], "ids": render(tok, tpl, req)})
    for task, files, think in AGENT:
        req = {"messages": transcript(repo, task, files), "tools": TOOLS, "chat_template_kwargs": {"enable_thinking": think}}
        rows.append({"kind": "agent" + (":thinking" if think else ""), "source": files, "ids": render(tok, tpl, req)})
    (out / "calib.ids").write_text("\n".join(",".join(map(str, r["ids"])) for r in rows) + "\n", encoding="utf-8")
    (out / "calib.json").write_text(json.dumps([{"kind": r["kind"], "source": r.get("source"), "tokens": len(r["ids"])} for r in rows],
                                               indent=1), encoding="utf-8")
    n_c = sum(1 for r in rows if r["kind"].startswith("corpus"))
    print(f"{len(rows)} prompts ({n_c} corpus, {len(rows) - n_c} agent), {sum(len(r['ids']) for r in rows)} prompt tokens")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
