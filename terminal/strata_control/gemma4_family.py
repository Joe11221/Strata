"""Gemma 4 26B-A4B (GGUF architecture `gemma4`): the family's facts for the Terminal and Control.

A local-file family: there is no download catalog.  `strata launch --model-path <file>.gguf` recognises the file by its header (`check_header`),
plans one card (`fit`), writes the tokenizer directory and the run config (`prepare`), and starts the engine `strata-gemma4` (serve/gemma4_kind.py)
when one is on this computer (`find_engine`).  Text only (no picture reader), no drafter.

The memory figures are estimates from the model's shape (docs/GEMMA4.md "Memory on one P100"), not measurements: weights 13.45 GiB; K/V of the
5 global layers (2 KV heads x 512) for every token of the context; K/V of the 25 sliding layers (8 KV heads x 256) for a 1,024-token window per
request; a fixed allowance for the engine's own buffers.  They are to be replaced by measured numbers once the engine runs.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

FAMILY = "gemma4"
ARCH = "gemma4"
TITLE = "Gemma 4 26B-A4B"
MODEL = "Q4_0"
MODEL_NAME = "gemma-4-26b-a4b"
EXE = "strata-gemma4"
REFERENCE = "component:strata-gemma4"
#: what a request that names no thinking gets: the chat template's own default (enable_thinking false).  llama.cpp's server defaults to on.
DEFAULT_THINKING = "off"
DEFAULT_CONTEXT = 32768
DEFAULT_KV = "fp16"
CONTEXTS = (8192, 32768, 65536, 131072, 262144)
KV_CHOICES = ("fp16", "fp8")           # the --kv words strata-gemma4 takes (fp16 default; fp8 = its int8 cache); it refuses fp32 and fp4 at start
#: bytes per stored K or V element: fp16, and the engine's int8 with one float scale per 32 values (36 / 32)
KV_BYTES = {"fp16": 2.0, "fp8": 36 / 32}
#: the model's shape (the GGUF header, read 2026-12-11)
SHAPE = {"layers": 30, "global_layers": 5, "sliding_layers": 25, "kv_heads_global": 2, "kv_heads_sliding": 8, "head_dim_global": 512,
         "head_dim_sliding": 256, "window": 1024, "vocab": 262144, "hidden": 2816, "experts": 128, "experts_used": 8, "context_max": 262144}
#: the weights of the Q4_0 files (docs/GEMMA4.md); the ggml-org file (Q8_0 token_embd) is about 0.17 GiB more
WEIGHTS_GIB = 13.45
#: the engine's own buffers besides weights and K/V (CUDA context, logits of 262,144 floats per request, prompt-chunk activations): an estimate
OVERHEAD_GIB = 0.75
GIB = 1024 ** 3


# ------------------------------------------------------------------ the file
def check_header(md: dict) -> list[str]:
    """What keeps these GGUF metadata from being the Gemma 4 26B-A4B this family runs: [] when they are it."""
    problems = []
    if md.get("general.architecture") != ARCH:
        problems.append(f"the architecture is {md.get('general.architecture')!r}, not {ARCH!r}")
        return problems
    if md.get("tokenizer.ggml.model") != "gemma4":
        problems.append("the tokenizer is not Gemma 4's (tokenizer.ggml.model)")
    for key, want in (("gemma4.block_count", SHAPE["layers"]), ("gemma4.expert_count", SHAPE["experts"]),
                      ("gemma4.embedding_length", SHAPE["hidden"])):
        got = md.get(key)
        if got is not None and int(got) != want:
            problems.append(f"{key} is {got}, not {want} (another Gemma 4 size)")
    return problems


def is_gemma4_gguf(path) -> bool:
    """A .gguf file whose header says Gemma 4 26B-A4B."""
    p = Path(str(path)).expanduser()
    if not p.is_file() or p.suffix.lower() != ".gguf":
        return False
    try:
        return not check_header(read_metadata(p))
    except Exception:                                    # noqa: BLE001 - an unreadable header is not this family
        return False


def read_metadata(path) -> dict:
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    from gguf_reader import GGUFFile
    return GGUFFile(Path(path)).metadata


# ------------------------------------------------------------------ memory
def kv_gib(context: int, parallel: int = 1, kv: str = DEFAULT_KV) -> dict:
    """The K/V cache in GiB: the global layers for the whole context of every request, the sliding layers for their window."""
    b = KV_BYTES.get(kv, KV_BYTES[DEFAULT_KV])
    n = max(1, int(parallel))
    per_tok_global = SHAPE["global_layers"] * SHAPE["kv_heads_global"] * SHAPE["head_dim_global"] * 2 * b
    per_tok_sliding = SHAPE["sliding_layers"] * SHAPE["kv_heads_sliding"] * SHAPE["head_dim_sliding"] * 2 * b
    glob = per_tok_global * int(context) * n / GIB
    slide = per_tok_sliding * min(int(context), SHAPE["window"]) * n / GIB
    return {"global": round(glob, 3), "sliding": round(slide, 3), "total": round(glob + slide, 3)}


def fit(vram_gib: float | None, context: int = DEFAULT_CONTEXT, parallel: int = 1, kv: str = DEFAULT_KV) -> dict:
    """Does the model fit one card of `vram_gib` (its total memory) with this context, requests at once and K/V width?  Estimates (see the
    module's note).  `largest_context`: the biggest of CONTEXTS that fits with the same parallel and kv."""
    kvd = kv_gib(context, parallel, kv)
    need = WEIGHTS_GIB + kvd["total"] + OVERHEAD_GIB
    out = {"weights_gib": WEIGHTS_GIB, "kv_gib": kvd, "overhead_gib": OVERHEAD_GIB, "need_gib": round(need, 2), "card_gib": vram_gib,
           "context": int(context), "parallel": int(parallel), "kv": kv, "estimate": True}
    if not vram_gib:
        out.update(fits=None, largest_context=None, words="the card's memory is not known")
        return out
    fits = need <= float(vram_gib)
    largest = max((c for c in CONTEXTS if WEIGHTS_GIB + kv_gib(c, parallel, kv)["total"] + OVERHEAD_GIB <= float(vram_gib)), default=None)
    out.update(fits=fits, largest_context=largest,
               words=(f"fits: about {need:.1f} of {float(vram_gib):.1f} GiB (estimate)" if fits else
                      f"does not fit: about {need:.1f} GiB needed, the card has {float(vram_gib):.1f} GiB (estimate)"))
    return out


def default_context(vram_gib: float | None, parallel: int = 1, kv: str = DEFAULT_KV) -> int:
    """DEFAULT_CONTEXT when it fits (or the card is not known), else the largest of CONTEXTS that does (at least the smallest)."""
    if not vram_gib:
        return DEFAULT_CONTEXT
    f = fit(vram_gib, DEFAULT_CONTEXT, parallel, kv)
    if f["fits"]:
        return DEFAULT_CONTEXT
    return f["largest_context"] or CONTEXTS[0]


# ------------------------------------------------------------------ the engine and the run config
def find_engine(engine_path: str | None = None) -> Path | None:
    """The strata-gemma4 program: the one named (--engine-path, or STRATA_GEMMA4_ENGINE), else one on the PATH.  None when there is none."""
    for cand in (engine_path, os.environ.get("STRATA_GEMMA4_ENGINE")):
        if cand:
            p = Path(str(cand)).expanduser()
            if p.is_file():
                return p
    found = shutil.which(EXE)
    return Path(found) if found else None


def tokenizer_dir(data_dir) -> Path:
    return Path(data_dir) / "gemma4" / "tokenizer"


def run_config(model_file, data_dir, *, context: int = DEFAULT_CONTEXT, kv: str = DEFAULT_KV, parallel: int = 1, exe: str | None = None,
               thinking: str | None = None, model_name: str | None = None) -> dict:
    """The run config serve reads for a Gemma 4 start (serve/gemma4_kind.py): strata-gemma4 with --model, --max-context and --kv."""
    if kv not in KV_CHOICES:
        raise ValueError(f"--kv for Gemma 4 is one of {', '.join(KV_CHOICES)}, not {kv!r}")
    context = int(context)
    if not 256 <= context <= SHAPE["context_max"]:
        raise ValueError(f"the context of Gemma 4 is 256 to {SHAPE['context_max']} tokens, not {context}")
    cfg = {"exe": str(exe) if exe else REFERENCE, "arch": ARCH, "model_name": model_name or MODEL_NAME, "backend": "cuda",
           "tokenizer": str(tokenizer_dir(data_dir)),
           "args": ["--model", str(model_file), "--max-context", str(context), "--kv", kv],
           "thinking": thinking or DEFAULT_THINKING}
    if int(parallel) > 1:
        cfg["parallel"] = int(parallel)
    return cfg


def prepare(model_file, data_dir, **kw) -> Path:
    """Write the tokenizer directory (from the GGUF's header) and the base run config; returns the config's path."""
    import json
    tools = str(Path(__file__).resolve().parents[1] / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import gemma4_tokenizer
    tok = tokenizer_dir(data_dir)
    if not (tok / "vocab.json").is_file():
        gemma4_tokenizer.export_dir(model_file, tok)
    cfg = run_config(model_file, data_dir, **kw)
    out = Path(data_dir) / "gemma4" / f"strata-{FAMILY}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return out
