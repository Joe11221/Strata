"""Gemma 4's chat spelling: the prompt side (what its template needs from serve's messages) and the reply side (its thought channel and its
tool-call spelling, translated to the form serve's OutputParser reads).

THE TEMPLATE (the GGUF's own `tokenizer.chat_template`, "Google Gemma 4 Canonical Chat Template", 2026-07-09) reads:
  * tools in the OpenAI wrapper form, `tool['function']['name']`: serve's frontends pass the bare function objects, so `prepare_tools` wraps them;
  * the name of a tool result from `tool_call_id` matched against the assistant call's `id`, else the tool message's own `name`, else "unknown":
    serve keeps no ids in the template messages, so `prepare_messages` gives every tool message the name of the call it answers (by position);
  * `enable_thinking` (default off): `<|think|>` at the top of the system turn, and a generation prompt that ends with an EMPTY thought channel
    `<|channel>thought\\n<channel|>` when thinking is off.  After a tool result with thinking on, the generation prompt is `<|channel>thought\\n`:
    the reply starts INSIDE the thought channel.
  llama.cpp's Gemma 4 handler (common/chat.cpp common_chat_params_init_gemma4) adds one rule on top: a prompt that ends with `<turn|>\\n` and asks for
  a generation prompt gets `<|turn>model\\n` (an assistant message with text and calls, then its results, otherwise leaves no model turn open).
  `finish_prompt` applies it.

THE REPLY.  The model writes
    <|channel>thought\\n ... <channel|>                 its reasoning (llama.cpp: `<|channel>thought` + whitespace + reasoning until `<channel|>`)
    <|tool_call>call:NAME{key:VALUE,key:VALUE}<tool_call|>   a call: keys bare (any characters but `:` and `}`), VALUE one of
                                                        <|"|>text<|"|>, a number, true, false, null, {nested}, [list]
and then `<|tool_response>` (an end-of-generation token: the server stops there).  `Gemma4Dialect.feed()` turns this, as it arrives, into
(kind, text) pieces: ("reasoning", ...) for the thought channel and ("text", ...) for everything else, with each call in the Qwen form
`<tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>`: a string value as its text (streamed as it comes), any
other value as JSON.  A `<|channel>` that does not open a thought channel and a stray `<channel|>` are dropped, as llama.cpp's parser drops them.
"""
from __future__ import annotations

import json
import re

CHANNEL_OPEN, CHANNEL_CLOSE = "<|channel>", "<channel|>"
CALL_OPEN, CALL_CLOSE = "<|tool_call>", "<tool_call|>"
RESP_OPEN, RESP_CLOSE = "<|tool_response>", "<tool_response|>"
QUOTE = '<|"|>'
TURN_OPEN, TURN_CLOSE = "<|turn>", "<turn|>"
THINK_TOKEN = "<|think|>"
BOS = "<bos>"
THOUGHT = "thought"
#: the generation prompt's opening of the thought channel (after a tool result with thinking on): the reply starts inside it
THOUGHT_PROMPT = CHANNEL_OPEN + THOUGHT + "\n"
#: the tokens that end a reply (llama.cpp's end-of-generation set for this model: <eos>, <turn|>, <|tool_response>)
END_TEXTS = ("<eos>", TURN_CLOSE, RESP_OPEN)
#: the tagged tokens that stay text when a client writes them inside a message (USER_DEFINED tokens are matched by the tokenizer either way)
LITERAL_TAGS = (CHANNEL_OPEN, CHANNEL_CLOSE, CALL_OPEN, CALL_CLOSE, RESP_OPEN, RESP_CLOSE, QUOTE)


def is_gemma4_template(source) -> bool:
    """A chat template in Gemma 4's spelling: its call opener and its channel tag."""
    return isinstance(source, str) and "<|tool_call>call:" in source and CHANNEL_OPEN in source


# ------------------------------------------------------------------ the prompt side
def prepare_tools(tools):
    """serve's tool list (bare {"name", "description", "parameters"}) -> the OpenAI wrapper form the template reads."""
    if not tools:
        return tools
    out = []
    for t in tools:
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            out.append(t)
        elif isinstance(t, dict):
            fn = dict(t)
            if "parameters" not in fn and isinstance(fn.get("input_schema"), dict):
                fn["parameters"] = fn["input_schema"]
            out.append({"type": "function", "function": fn})
        else:
            out.append(t)
    return out


def prepare_messages(messages):
    """A copy of serve's template messages in which every call has an id and every tool message the id of the call it answers (the k-th tool
    message after an assistant message answers its k-th call; serve orders the results that way: frontend._order_chat_tool_results).  The
    template names a result by matching `tool_call_id` against the calls' `id`: with no ids at all, None == None names every result after the
    LAST call.  A tool message's own `name` is kept as well (the template's fallback)."""
    if not messages:
        return messages
    out = [dict(m) if isinstance(m, dict) else m for m in messages]
    ids: list = []
    names: list = []
    k = 0
    n = 0
    for m in out:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            ids, names, k = [], [], 0
            calls = []
            for c in m.get("tool_calls") or []:
                if isinstance(c, dict):
                    c = dict(c)
                    if not c.get("id"):
                        n += 1
                        c["id"] = f"strata_call_{n}"
                    fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                    ids.append(c["id"])
                    names.append(fn.get("name") if isinstance(fn.get("name"), str) else None)
                calls.append(c)
            if calls:
                m["tool_calls"] = calls
        elif role == "tool":
            if k < len(ids):
                if not m.get("tool_call_id"):
                    m["tool_call_id"] = ids[k]
                if not m.get("name") and names[k]:
                    m["name"] = names[k]
            k += 1
        else:
            ids, names, k = [], [], 0
    return out


#: what a request that names no thinking gets: set once at start from the run config (`set_default`); the template's own default is off
_DEFAULT_ON = False
_OFF_WORDS = frozenset({"none", "off", "no_think", "disabled", "false", "0", "no", "minimal"})


def set_default(word) -> None:
    """The run config's thinking default: "on" or "off" (anything but an on-like word is off)."""
    global _DEFAULT_ON
    _DEFAULT_ON = str(word or "off").strip().lower() in ("on", "true", "1", "yes", "high")


def default_on() -> bool:
    return _DEFAULT_ON


def wants_thinking(kwargs: dict | None) -> bool:
    """Does a render with these kwargs think?  enable_thinking wins; then reasoning_effort / thinking_mode (none / off / minimal = off, any
    other level = on: the template has no levels); else the config's default."""
    kwargs = kwargs or {}
    en = kwargs.get("enable_thinking")
    if isinstance(en, bool):
        return en
    if en is not None:
        return str(en).strip().lower() not in _OFF_WORDS
    for key in ("reasoning_effort", "thinking_mode"):
        value = kwargs.get(key)
        if value is None or value == "":
            continue
        if value is False or value == 0:
            return False
        if value is True:
            return True
        return str(value).strip().lower() not in _OFF_WORDS
    return _DEFAULT_ON


#: reasoning_effort words (serve/frontend.py use_family): every level is thinking on, the off words are thinking off
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "no_think": None,
          "low": "high", "medium": "high", "high": "high", "xhigh": "high", "max": "high", "maximum": "high", "auto": "high", "default": "high"}


def effort_kwargs(value) -> dict:
    """A client's reasoning effort -> the template's kwargs (only on or off)."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    if value is True:
        return {"enable_thinking": True}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high (Gemma 4 thinks or does not)")
    return {"enable_thinking": EFFORT[key] is not None}


def template_kwargs(kwargs: dict | None) -> dict:
    """The kwargs the Gemma 4 template reads: `enable_thinking` always set (from enable_thinking, reasoning_effort or the default), and the
    effort words it does not read dropped."""
    out = dict(kwargs or {})
    out["enable_thinking"] = wants_thinking(out)
    out.pop("reasoning_effort", None)
    out.pop("thinking_mode", None)
    out.setdefault("bos_token", BOS)                 # the template starts with `{{ bos_token }}`: the prompt carries <bos> (llama.cpp adds it when it tokenizes)
    return out


def finish_prompt(prompt: str, add_generation_prompt: bool = True) -> str:
    """llama.cpp's rule on top of the template: a prompt that asks for a generation prompt and ends with `<turn|>\\n` opens the model's turn."""
    if add_generation_prompt and prompt.endswith(TURN_CLOSE + "\n"):
        return prompt + TURN_OPEN + "model\n"
    return prompt


def ends_in_thought(prompt_tail: str) -> bool:
    """The rendered prompt (its last characters are enough) leaves the reply inside an open thought channel."""
    return isinstance(prompt_tail, str) and prompt_tail.endswith(THOUGHT_PROMPT)


def ids_end_in_thought(tok, ids) -> bool:
    """ends_in_thought() for a prompt as token ids (the last few decoded)."""
    if not ids:
        return False
    try:
        return ends_in_thought(tok.decode(list(ids[-16:])))     # (16 ids: a tokenizer without merges spells "thought\\n" letter by letter)
    except Exception:                                  # noqa: BLE001 - a tokenizer without decode: the reply starts outside
        return False


# ------------------------------------------------------------------ values: Gemma's literal -> JSON
class _Lit:
    def __init__(self, s: str):
        self.s, self.i = s, 0

    def ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n":
            self.i += 1

    def value(self):
        self.ws()
        s, i = self.s, self.i
        if s.startswith(QUOTE, i):
            j = s.find(QUOTE, i + len(QUOTE))
            if j < 0:
                raise ValueError("an unclosed string")
            self.i = j + len(QUOTE)
            return s[i + len(QUOTE):j]
        if s.startswith("{", i):
            self.i += 1
            out = {}
            self.ws()
            if self.s.startswith("}", self.i):
                self.i += 1
                return out
            while True:
                self.ws()
                m = re.compile(r"[^:}]+").match(self.s, self.i)
                if not m:
                    raise ValueError("a key is missing")
                key = m.group(0).strip()
                if key.startswith(QUOTE) and key.endswith(QUOTE) and len(key) >= 2 * len(QUOTE):
                    key = key[len(QUOTE):-len(QUOTE)]
                self.i = m.end()
                if not self.s.startswith(":", self.i):
                    raise ValueError("a colon is missing")
                self.i += 1
                out[key] = self.value()
                self.ws()
                if self.s.startswith(",", self.i):
                    self.i += 1
                    continue
                if self.s.startswith("}", self.i):
                    self.i += 1
                    return out
                raise ValueError("an object does not close")
        if s.startswith("[", i):
            self.i += 1
            out = []
            self.ws()
            if self.s.startswith("]", self.i):
                self.i += 1
                return out
            while True:
                out.append(self.value())
                self.ws()
                if self.s.startswith(",", self.i):
                    self.i += 1
                    continue
                if self.s.startswith("]", self.i):
                    self.i += 1
                    return out
                raise ValueError("a list does not close")
        m = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?|true|false|null").match(s, i)
        if not m:
            raise ValueError("not a value")
        self.i = m.end()
        return json.loads(m.group(0))


def literal_to_python(text: str):
    """One Gemma value (`<|"|>x<|"|>`, `{a:1,b:[true]}`, `3.5`, ...) -> the Python value.  ValueError when it is not one."""
    p = _Lit(text)
    v = p.value()
    p.ws()
    if p.i != len(text):
        raise ValueError("text after the value")
    return v


def python_to_literal(value) -> str:
    """The template's format_argument(escape_keys=False): a Python value in Gemma's spelling (tests and force_text)."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return QUOTE + value + QUOTE
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}:{python_to_literal(v)}" for k, v in sorted(value.items())) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(python_to_literal(v) for v in value) + "]"
    return str(value)


# ------------------------------------------------------------------ the reply side
_HOLD_TAGS = {
    "text": (CHANNEL_OPEN, CHANNEL_CLOSE, CALL_OPEN, RESP_OPEN, RESP_CLOSE, TURN_CLOSE),
    "think": (CHANNEL_CLOSE,),
}


def _partial_at(buf: str, tags) -> int:
    """Where a possible start of one of `tags` begins at the end of `buf`, or -1."""
    longest = max(len(t) for t in tags)
    j = buf.find("<", max(0, len(buf) - longest + 1))
    while j >= 0:
        tail = buf[j:]
        if any(t.startswith(tail) for t in tags):
            return j
        j = buf.find("<", j + 1)
    return -1


class Gemma4Dialect:
    """Stateful: one per reply.  `feed(text)` -> [(kind, text)], kind "reasoning" or "text" (the text in the Qwen form).  `in_thought`: the
    prompt ended inside an open thought channel (ends_in_thought)."""

    def __init__(self, in_thought: bool = False):
        self.state = "think" if in_thought else "text"
        self.buf = ""
        self.think_lead = in_thought              # the whitespace after `<|channel>thought` is not reasoning
        self.calls = 0
        # call parsing
        self.name = ""
        self.key = ""
        self.depth = 0
        self.acc = ""
        self.in_str = False

    # -------------------------------------------------------------- helpers
    @property
    def reasoning_now(self) -> bool:
        return self.state in ("think", "chan")

    @property
    def clean(self) -> bool:
        """Nothing held back and not inside a call."""
        return not self.buf and self.state in ("text", "think")

    def _emit(self, out, kind, text):
        if text:
            if out and out[-1][0] == kind:
                out[-1] = (kind, out[-1][1] + text)
            else:
                out.append((kind, text))

    def feed(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self._step(out, final):
            pass
        if final:
            self._finish(out)
        return out

    # -------------------------------------------------------------- one step; True while there is more to do now
    def _step(self, out, final) -> bool:
        s = self.state
        b = self.buf
        if not b:
            return False
        if s == "text":
            best, tag = -1, None
            for t in _HOLD_TAGS["text"]:
                i = b.find(t)
                if i >= 0 and (best < 0 or i < best):
                    best, tag = i, t
            if tag is None:
                hold = -1 if final else _partial_at(b, _HOLD_TAGS["text"])
                end = len(b) if hold < 0 else hold
                self._emit(out, "text", b[:end])
                self.buf = b[end:]
                return False
            self._emit(out, "text", b[:best])
            self.buf = b[best + len(tag):]
            if tag == CHANNEL_OPEN:
                self.state = "chan"
            elif tag == CALL_OPEN:
                self.state, self.acc, self.name = "name", "", ""
            # CHANNEL_CLOSE (a stray close), RESP_OPEN / RESP_CLOSE / TURN_CLOSE (end tokens the server stops at): dropped
            return True
        if s == "chan":
            # `<|channel>` followed by "thought" opens the reasoning; anything else: the tag alone is dropped (llama.cpp's consume_empty_channels)
            if len(b) < len(THOUGHT) and THOUGHT.startswith(b) and not final:
                return False
            if b.startswith(THOUGHT):
                self.buf = b[len(THOUGHT):]
                self.state, self.think_lead = "think", True
            else:
                self.state = "text"
            return True
        if s == "think":
            if self.think_lead:
                stripped = b.lstrip(" \t\r\n")
                if not stripped:
                    self.buf = ""
                    return False
                self.buf = b = stripped
                self.think_lead = False
            i = b.find(CHANNEL_CLOSE)
            if i < 0:
                hold = -1 if final else _partial_at(b, _HOLD_TAGS["think"])
                end = len(b) if hold < 0 else hold
                self._emit(out, "reasoning", b[:end])
                self.buf = b[end:]
                return False
            self._emit(out, "reasoning", b[:i])
            self.buf = b[i + len(CHANNEL_CLOSE):]
            self.state = "text"
            return True
        if s == "name":
            # `call:NAME{`
            i = b.find("{")
            close = b.find(CALL_CLOSE)
            if close >= 0 and (i < 0 or close < i):          # `<|tool_call>call:NAME<tool_call|>`: a call with no arguments
                self.name = b[:close]
                self.buf = b[close + len(CALL_CLOSE):]
                self._open(out)
                self._emit(out, "text", "</function>\n</tool_call>")
                self.state = "text"
                return True
            if i < 0:
                if len(b) > 256:                             # not a call after all: give the text back
                    self._emit(out, "text", CALL_OPEN + b)
                    self.buf, self.state = "", "text"
                return False
            self.name = b[:i]
            self.buf = b[i + 1:]
            self._open(out)
            self.state = "key"
            return True
        if s == "key":
            b2 = b.lstrip(" \t\r\n,")
            if not b2:
                self.buf = ""
                return False
            if b2.startswith("}"):
                self.buf = b2[1:]
                self._emit(out, "text", "</function>\n</tool_call>")
                self.state = "after"
                return True
            j = b2.find(":")
            if j < 0:
                if "}" in b2 or len(b2) > 512:               # damaged: end the call here
                    self._emit(out, "text", "</function>\n</tool_call>")
                    self.buf, self.state = b2[b2.find("}") + 1:] if "}" in b2 else "", "after"
                    return True
                self.buf = b2
                return False
            key = b2[:j].strip()
            if key.startswith(QUOTE) and key.endswith(QUOTE) and len(key) >= 2 * len(QUOTE):
                key = key[len(QUOTE):-len(QUOTE)]
            self.key = key
            self.buf = b2[j + 1:]
            self.state = "vstart"
            return True
        if s == "vstart":
            b2 = b.lstrip(" \t\r\n")
            if not b2:
                self.buf = ""
                return False
            if b2.startswith(QUOTE) or (QUOTE.startswith(b2) and not final):
                if len(b2) < len(QUOTE):
                    self.buf = b2
                    return False
                self.buf = b2[len(QUOTE):]
                self._emit(out, "text", f"<parameter={self.key}>\n")
                self.state = "str"
                return True
            self.buf = b2
            self.acc, self.depth, self.in_str = "", 0, False
            self.state = "scalar"
            return True
        if s == "str":
            i = b.find(QUOTE)
            if i < 0:
                hold = -1 if final else _partial_at(b, (QUOTE,))
                end = len(b) if hold < 0 else hold
                self._emit(out, "text", b[:end])
                self.buf = b[end:]
                return False
            self._emit(out, "text", b[:i] + "\n</parameter>\n")
            self.buf = b[i + len(QUOTE):]
            self.state = "key"
            return True
        if s == "scalar":
            # a number / true / false / null, or a nested {...} / [...]: read whole (tracking <|"|> strings), then written as JSON
            i = 0
            while i < len(b):
                if self.in_str:
                    j = b.find(QUOTE, i)
                    if j < 0:
                        hold = _partial_at(b[i:], (QUOTE,))
                        take = len(b) if hold < 0 or final else i + hold
                        self.acc += b[:take]
                        self.buf = b[take:]
                        return False
                    i = j + len(QUOTE)
                    self.in_str = False
                    continue
                if b.startswith(QUOTE, i):
                    self.in_str = True
                    i += len(QUOTE)
                    continue
                if not final and QUOTE.startswith(b[i:]) and b[i] == "<":
                    break
                c = b[i]
                if c in "{[":
                    self.depth += 1
                elif c in "]}" and self.depth > 0:
                    self.depth -= 1
                elif self.depth == 0 and c in ",}":
                    self.acc += b[:i]
                    self.buf = b[i:]
                    self._value(out, self.acc)
                    self.state = "key"
                    return True
                elif self.depth == 0 and b.startswith(CALL_CLOSE, i):
                    self.acc += b[:i]
                    self.buf = b[i:]
                    self._value(out, self.acc)
                    self._emit(out, "text", "</function>\n</tool_call>")
                    self.buf = self.buf[len(CALL_CLOSE):]
                    self.state = "text"
                    return True
                i += 1
            self.acc += b[:i]
            self.buf = b[i:]
            return False
        if s == "after":
            # after the arguments' `}`: `<tool_call|>` (anything else is text again)
            b2 = b
            if b2.startswith(CALL_CLOSE):
                self.buf = b2[len(CALL_CLOSE):]
                self.state = "text"
                return True
            if CALL_CLOSE.startswith(b2) and not final:
                return False
            self.state = "text"
            return True
        return False

    def _open(self, out) -> None:
        name = self.name.strip()
        if name.startswith("call:"):
            name = name[len("call:"):].strip()
        self.name = name
        self.calls += 1
        self._emit(out, "text", f"<tool_call>\n<function={name}>\n")

    def _value(self, out, raw: str) -> None:
        raw = raw.strip()
        try:
            v = literal_to_python(raw)
            text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        except ValueError:
            text = raw                                       # damaged: the text as written (the parser's lenient reading applies)
        self._emit(out, "text", f"<parameter={self.key}>\n{text}\n</parameter>\n")
        self.acc = ""

    def _finish(self, out) -> None:
        """The reply ended: release what was held; a call cut short is closed the way a cut Qwen call reads."""
        s = self.state
        if s == "name" and self.buf:
            self.name, self.buf = self.buf, ""
            self._open(out)
        elif s == "scalar" and (self.acc or self.buf):
            self._value(out, self.acc + self.buf)
            self.buf = ""
        elif self.buf:
            self._emit(out, "reasoning" if s == "think" else "text", self.buf)
            self.buf = ""
        self.state = "text"


def force_text(force):
    """forced_call's opening of the call the reply must make (Qwen's spelling) in Gemma's: `<tool_call>\\n<function=NAME>\\n` -> `<|tool_call>call:NAME{`,
    `<tool_call>\\n` -> `<|tool_call>call:`."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALL_OPEN + "call:" + ((m.group(1) + "{") if m.group(1) else "")


def translate(text: str, in_thought: bool = False) -> tuple[str, str]:
    """The whole text at once -> (reasoning, text in the Qwen form) (tests, the Monitor's views)."""
    r, t = [], []
    for kind, chunk in Gemma4Dialect(in_thought).feed(text, final=True):
        (r if kind == "reasoning" else t).append(chunk)
    return "".join(r), "".join(t)
