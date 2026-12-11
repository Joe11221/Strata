"""tools/gemma4/g4_prompts.py - the fixed prompts of the strata-gemma4 checks (docs/GEMMA4.md): ten short chat prompts and
long ones that pass the 1,024-token sliding window, in Gemma 4's chat format with thinking off (the template's own
generation prompt: <|turn>model\n<|channel>thought\n<channel|>)."""
from __future__ import annotations

SHORT = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain why the sky is blue in two sentences.",
    "List three prime numbers greater than 100.",
    "Translate 'Good morning, how are you?' into German.",
    "What is 17 times 23? Show your working.",
    "Write a haiku about autumn leaves.",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "What does the HTTP status code 404 mean?",
    "Give me a JSON object with keys name and age for a fictional person.",
]

WORDS = ["amber", "basalt", "cedar", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kestrel",
         "lagoon", "marble", "nectar", "obsidian", "pepper", "quartz", "raven", "saffron", "timber", "umber", "violet",
         "walnut", "xenon", "yarrow", "zephyr"]


def long_text(n_items: int) -> str:
    """A list of n_items facts (about 13 tokens each), each with its own code word: the question asks for an early one."""
    lines = []
    for k in range(1, n_items + 1):
        w = WORDS[(k * 7) % len(WORDS)] + "-" + WORDS[(k * 11 + 3) % len(WORDS)]
        lines.append(f"Box {k} is painted {WORDS[k % len(WORDS)]} and its code word is {w}.")
    return "\n".join(lines)


def long_prompts() -> list[str]:
    return [
        long_text(120) + "\n\nWhat is the code word of box 7? Answer with the code word only.",
        long_text(160) + "\n\nWhich box has the code word " + WORDS[(150 * 7) % 26] + "-" + WORDS[(150 * 11 + 3) % 26] +
        "? Then say what colour box 3 is.",
    ]


def chat(user: str) -> str:
    return "<bos><|turn>user\n" + user.strip() + "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"


def m3_prompts() -> list[str]:
    """M3: prompts of about 4K, 16K and 31K tokens (the last fits a 32,768-cell context with its answer)."""
    out = []
    for n, early, mid in ((220, 9, 150), (880, 12, 600), (1690, 15, 1200)):
        w = lambda k: WORDS[(k * 7) % len(WORDS)] + "-" + WORDS[(k * 11 + 3) % len(WORDS)]  # noqa: E731
        out.append(long_text(n) + f"\n\nWhat are the code words of box {early} and box {mid}? Then name the colour of box 2.")
    return out
