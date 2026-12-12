"""The Gemma 4 engine as serve sees it: another engine program (`strata-gemma4`) behind the Qwen3.6 engine's `--serve` line protocol.

The program (engine/src/gemma4, built from the strata-q36 pattern) takes token ids and gives token ids: the tokenizer (tools/gemma4_tokenizer.py),
the chat template, the thought channel and the tool-call spelling (serve/gemma4_dialect.py) are all on this side.  Its protocol is strata-q36's
(engine/src/qwen35/q36_engine.cu `Serve`):
    [INFO batch_slots=N slot_cache=1]   READY <max_ctx> stop
    GEN <max_new> [temperature= top_p= top_k= min_p= penalty_last_n= penalty_repeat= penalty_freq= penalty_present= seed=] <id,id,...>
    PP <done> <total> <ms> <tok/s>   T <id>   DONE <made> <prompt_tokens> <prompt_ms> <decode_ms> <stop|length|cancel|...> ...   STOP
    and with --batch N the BGEN / BT / BDONE / BSTOP lines.
Its flags are strata-q36's: --model, --max-context, --kv fp16|fp8, --batch N (serve's "parallel"), --chunk; an option it does not have
is said and skipped in serve mode.  None of the Flash-Next flags serve adds to a Qwen start (drafters, card-fit rules, the expert profile, the
saved tuning) are added for it: every step that would is skipped by one test, `is_gemma4(cfg)`, so a config of any other engine takes exactly the
path it took before.

Text only (no picture reader), no drafter.
"""
from __future__ import annotations

import os
from pathlib import Path

ARCH = "gemma4"
TITLE = "Gemma 4 26B-A4B"
MODEL_NAME = "gemma-4-26b-a4b"
EXE_PREFIX = "strata-gemma4"
REFERENCE = "component:strata-gemma4"
#: what the engine does not do for a request, with the reason a client reads (400 before anything is sent): strata-q36's GEN line has no
#: logprobs and no logit bias, and would otherwise answer without them in silence
REFUSED = {"logprobs": "logprobs: not supported by the Gemma 4 engine",
           "logit_bias": "logit_bias: not supported by the Gemma 4 engine"}
NO_IMAGES_REPLY = "this Gemma 4 engine reads text only; send the text of the picture"


def _base(exe) -> str:
    """The program's file name, whichever separator the config was written with."""
    return str(exe or "").replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_gemma4(cfg: dict | None) -> bool:
    """A run config for the Gemma 4 engine: its arch, or its program."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    return exe == REFERENCE or _base(exe).startswith(EXE_PREFIX)


def is_gemma4_exe(exe) -> bool:
    return _base(exe).startswith(EXE_PREFIX)


def thinking_default(cfg: dict | None) -> str:
    """"on" or "off": what a request that names no thinking gets.  The run config's `thinking` (the launcher's --thinking on|off); else the
    family's default (strata_control/gemma4_family.DEFAULT_THINKING: the template's own default, off)."""
    from strata_control import gemma4_family
    word = str((cfg or {}).get("thinking") or gemma4_family.DEFAULT_THINKING).strip().lower()
    return "on" if word in ("on", "true", "1", "yes", "high") else "off"


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The arguments of a Gemma 4 start: the config's (the launcher wrote --model, --max-context, --kv), the options the person set by hand over
    them, and `--batch N` for "parallel" N (serve's usual rule, server_parts/engines.parallel_args).  Nothing else."""
    from serve.server_parts.engines import parallel_args
    from strata_control import user_args
    args = list(cfg["args"])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    if "--vision" in args:                       # text only: an engine that cannot read pictures is never asked to
        at = args.index("--vision")
        del args[at:at + (2 if at + 1 < len(args) and not str(args[at + 1]).startswith("--") else 1)]
        if announce:
            print("[strata] Gemma 4: this engine reads text only, so it starts without --vision", flush=True)
    if "--expert-profile" not in args and not os.environ.get("STRATA_GEMMA4_EXPERT_PROFILE"):
        prof = default_expert_profile()          # decision 28: the shipped ranking, so --expert-cache auto places experts by use, not round robin
        if prof is not None:
            args += ["--expert-profile", str(prof)]
    return args + parallel_args(cfg, args)


def card_refusal(cfg: dict, cards: list) -> str | None:
    """Decision 35: strata-gemma4 runs on one card, or on two with an explicit two-card mode.  Two cards are allowed only when the engine's
    final options name --peer-device or --layer-split AND --vram-reserve-mib (the second card may hold another program), the first card listed
    being card A (the engine's device 0).  None: the card list is fine."""
    if len(cards) <= 1:
        return None
    args = engine_args(cfg, announce=False)
    two = "--peer-device" in args or "--layer-split" in args
    if len(cards) == 2 and two and "--vram-reserve-mib" in args:
        return None
    return (f"[strata] the {TITLE} engine runs on one GPU, or on two only with --peer-device or --layer-split and an explicit "
            f"--vram-reserve-mib (this config names {cards})")


#: the expert ranking shipped with the Terminal (terminal/data, provenance in the .json beside it)
PROFILE_NAME = "gemma4-26b-a4b-expert-profile.strp"


def default_expert_profile() -> Path | None:
    p = Path(__file__).resolve().parents[1] / "data" / PROFILE_NAME
    return p if p.is_file() else None


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--model", "--native"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None


def refuse(engine, req: dict) -> None:
    """A request for something this engine cannot do is a 400 with the reason, never a silent difference in the answer."""
    if getattr(engine, "gemma4_engine", False) is not True:
        return
    from serve.server_parts.core import top_logprobs
    if top_logprobs(req) is not None:
        raise ValueError(REFUSED["logprobs"])
    if isinstance(req, dict) and req.get("logit_bias"):
        raise ValueError(REFUSED["logit_bias"])


def literal_tags(tokenizer) -> list[str]:
    """Gemma 4's tagged tokens that are not CONTROL (the channel, call, response and quote tags): written inside a message they stay text."""
    from serve import gemma4_dialect
    have = getattr(tokenizer, "special_tokens", None) or {}
    return [t for t in gemma4_dialect.LITERAL_TAGS if t in have]


def end_ids(tokenizer) -> set[int]:
    """The ids that end a reply: <eos>, <turn|> and <|tool_response> (llama.cpp's end-of-generation set for this model; after a call the
    model writes <|tool_response> and waits for the result)."""
    from serve import gemma4_dialect
    ids = set()
    for text in gemma4_dialect.END_TEXTS:
        got = tokenizer.encode(text, parse_special=True)
        if len(got) == 1:
            ids.add(int(got[0]))
    return ids
