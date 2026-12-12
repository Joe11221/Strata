# Gemma 4 26B-A4B on Strata

Status: development branch (`gemma4-family`), not in a release yet. Strata runs Google's Gemma 4 26B-A4B from the
person's own GGUF file with its own engine, `strata-gemma4`. It is text only: no pictures, no drafter.

It was built and measured on Tesla P100 16 GB cards (paulos), and also on a Tesla V100, an RTX 3060 and an RTX 2080 Ti
as a second card. Every number below says what it was measured on.

> **On this page:** [What you need](#what-you-need) · [One card](#one-card) · [Two cards](#two-cards) ·
> [Options](#options) · [What is opt-in and why](#what-is-opt-in-and-why) · [Measured numbers](#measured-numbers) ·
> [Limits](#limits) · [Docker](#docker) · [How it works](#how-it-works)

## What you need

- **The model file:** Google's QAT `gemma-4-26B_q4_0-it.gguf` (14.4 GB, from `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`).
  (The ggml-org Q4_0 file has the same tensors except a Q8_0 embedding table; it was not tested.) Strata reads the file
  where it is; nothing is downloaded or converted.
- **The engine:** `strata-gemma4`, built from source with `STRATA_BUILD_GEMMA4=ON`
  ([SOURCE_INSTALL.md](SOURCE_INSTALL.md); CUDA 12 for Pascal and Volta cards), or the Docker image below.
  There is no download source for it yet.
- **A card:** NVIDIA, 16 GB for every expert in VRAM at 32K. Smaller cards work: the experts that do not fit are read
  from RAM (slower). The engine is built for sm_60 (P100), sm_70 (V100), sm_75 (RTX 20) and sm_86 (RTX 30), plus PTX.
- **RAM:** the file is read from disk through the page cache. Experts that do not fit in VRAM go to pinned RAM (with
  `--expert-adapt`, a copy of all 11.96 GiB of experts), and so do `--kv-resident` cells.

## One card

The Terminal recognises the file and starts the engine:

```sh
export STRATA_GEMMA4_ENGINE=/path/to/strata-gemma4        # or pass --engine-path
strata launch --model-path /models/gemma-4-26B_q4_0-it.gguf --context 32768 --kv fp16 --parallel 1
```

The defaults are one slot, a 32K context and fp16 K/V (decision 9), thinking off (decision 12: this file is an instruct
model; a request or the run config can turn it on). On a 16 GB card all experts then fit in VRAM.

- `--parallel 4` serves four requests at once. Four 32K fp16 slots need 3.3 GiB of K/V, so about 660 experts move to RAM;
  `--kv fp8` (the engine's int8 cache) keeps more of them in VRAM. It is opt-in: it is worse at long-context retrieval
  (decision 9).
- The experts that do not fit are placed by the shipped usage profile (most used first) and, when the host has the RAM,
  swapped by what the conversation uses (`--expert-adapt`, on by default only then). Both keep the output bit for bit
  the same as with every expert in VRAM.

## Two cards

Two cards are set in the run config; `strata launch` does not write them yet (decision 36). Write the run config with
`strata launch` once, then add the card list and the engine options to it and start the server from it:

```json
"gpu": [3, 2],
"user_args": ["--vram-reserve-mib", "512", "--layer-split", "auto", "--split-device", "1"]
```

```sh
strata serve --config ~/.local/state/strata/launch/<name>.json --port 8089 --parallel 4
```

The first card in `gpu` is card A (it runs the embedding, the head and K/V of its layers); the server keeps that order
and refuses two cards unless the options name `--layer-split` or `--peer-device` and an explicit `--vram-reserve-mib`
(decision 35). (The measurements on this page started the server from a run config without `gpu`, in a container that
showed it exactly the two cards, card A first; the `gpu` list itself was not part of them.)

There are two designs. Both give the same tokens as one card when the two cards are the same model (checked bit for bit
on two P100s); on different cards each card rounds its own way (measured below by KL).

- **Layer split** (`--layer-split auto`, recommended, decision 36). Card A runs layers 0 to K-1, card B the rest, each
  with its own layers' experts and K/V. Long prompts are read on both cards at once (chunk N on B while chunk N+1 is on
  A), and four or more decoding slots run as two groups, one on each card. One stream alone is not faster than one card.
- **Peer tier** (`--peer-device 1 --peer-split auto`). Card A runs everything except the experts card B holds; B
  computes those. Best for one stream at a time.

`auto` measures both cards at start (a short decode-like and prompt-like test) and picks the split K or card B's share
of the experts. It keeps every card's experts in its VRAM when the two cards can hold them, and says so in the start
line, with its estimate of each card's room; the line after it gives what each card really holds. **K depends on the
slots and the context:** more slots or a longer context put more K/V on each card and move K. On a P100 + RTX 2080 Ti,
one slot gave K = 12, the server's four 32K slots gave K = 16. `--layer-split auto-prompt` balances prompt reading
instead of decode; a number (`--layer-split 14`, `--peer-split 0.6`) sets it by hand.

Cards without peer access (most pairs of different cards: check `nvidia-smi topo -p2p r`) work too: the copies between
them then go through host memory and decode runs without CUDA graphs. Two P100s on one PCIe switch have peer access.

## Options

The engine options (in the run config's `args` or `user_args`; `strata launch` writes the first ones). Defaults in
brackets.

| Option | What it does |
|---|---|
| `--model FILE` | The GGUF file (required). |
| `--max-context N` [32768] | Context per slot. Gemma 4's own limit is 262,144; tested to 131,072. |
| `--kv fp16\|fp8` [fp16] | K/V cache. `fp8` (also `int8`, `q8`) is an int8 cache with a scale per 32 values: half the memory, worse long-context retrieval (opt-in). |
| `--parallel N` [1] | Slots (also `--batch`, `--slots`); at most 8. |
| `--chunk N\|auto` [auto] | Prompt chunk: the largest of 2048 / 1024 / 512 that still lets every expert into VRAM. |
| `--expert-cache auto\|N%\|N GiB` [auto] | How many experts go to VRAM; the rest are read from pinned RAM. |
| `--expert-profile FILE` | The order experts are placed in (STRP v1). Default: the shipped `gemma4-26b-a4b-expert-profile.strp` beside the engine, else `STRATA_GEMMA4_EXPERT_PROFILE`. |
| `--expert-adapt on\|off\|auto` [auto] | Swap experts by use while serving. Auto: on when experts are in RAM and the host has their size plus 8 GB free. Same output. |
| `--expert-adapt-mib N` [96], `--expert-adapt-every N` [64] | Bytes copied per round, decode rows between rounds. |
| `--vram-reserve-mib N` [300] | VRAM left free on each card the engine uses. |
| `--layer-split K\|auto\|auto-prompt` [off] | Two cards, layer split (above). `--split-device D` [1] names card B. |
| `--peer-device D` [off], `--peer-split fill\|auto\|F` [fill] | Two cards, peer tier (above). `fill`: card A takes the most used experts until it is full. |
| `--expert-pool on\|off` [off] | The experts in RAM computed by the CPU instead of read over PCIe. Opt-in (below). |
| `--pool-workers N` [4] | CPU threads for the pool and for `--kv-resident`, the host thread one of them. |
| `--pcie-frac F` [0] | With the pool: this share of the experts in RAM is still read by the GPU. |
| `--kv-resident N` [off] | The global layers keep their newest N cells in VRAM and every cell in RAM; the CPU attends over the older ones. Refused at 32K or less. Opt-in (below). |
| `--kv-park M` [off] | With `--kv-resident`: up to M idle conversations kept in RAM and resumed later without reading them again. |
| `--no-graph`, `--no-warmup` | No CUDA graphs; no warm-up at start (tests). |
| `--info` | Print the model's shape and memory plan and exit. |

Environment settings (every Gemma switch is in [SETTINGS.md](SETTINGS.md)'s register, `terminal/data/settings-register.json`):

| Variable | What it does |
|---|---|
| `STRATA_GEMMA4_ENGINE` | Where the Terminal finds `strata-gemma4`. |
| `STRATA_GEMMA4_EXPERT_PROFILE` | Another expert profile (the engine option wins). |
| `STRATA_G4_HGEMM` | Prompt GEMMs with FP16 sums: 15-23% faster prompts on Pascal, a different rounding. `1` = Pascal cards only, `all`, or `sm60,sm70`. Off; making it the default is the owner's decision (decision 26). |
| `STRATA_G4_DECODE_FLOOR` [15.5] | tok/s each decoding slot keeps while another slot reads a long prompt (0: none). |
| `STRATA_G4_READ_SLICE` [512] | Tokens a long prompt reads between decode windows. |
| `STRATA_G4_*` (others) | Test switches (`research` in the register): not for normal use. |

## What is opt-in and why

| Feature | Default | Why |
|---|---|---|
| `--kv fp8` | off | Half the K/V memory, but long prompts can pick a different token early (9 of 12 short prompts the same as llama.cpp, 0 of 3 long ones; decision 9). |
| `STRATA_G4_HGEMM` | off | Faster prompts, but a different arithmetic (KL against llama.cpp's CPU run 0.0096 vs 0.0093, decision 26). The owner decides. |
| `--expert-pool on` | off | 2.4x faster decode with 30% of the experts in RAM, but not bit-identical to the GPU (KL 0.00106, top-1 96.4%) and it takes 4 CPU threads (decision 39). |
| `--kv-resident` | off | It frees VRAM for several long slots or contexts past 128K, but one slot decodes far slower (decision 40). |
| `--kv-park` | off | Exact resumes of idle conversations, at the cost of pinned RAM (about 0.2 GB a conversation plus its K/V). |
| Two cards | off | Set by hand in the run config for now (decision 36). |

## Measured numbers

All on paulos (Xeon W-2150B, 188 GB RAM), CUDA 12.9, the QAT Q4_0 file. "Server" rows are
`benchmark-slots-gemma.py` through the real server: solo decode (3 x 600 tokens), a 14,331-token prompt, 4 requests at
once (600 tokens each, per stream), and 3 writers beside a 21,584-token reader. gemma-p100 is llama.cpp b12843 on two
P100s with the same script.

**Through the server** (tok/s):

| Setup | Solo decode | 16K prompt | 4 at once, per stream | Writers beside a reader |
|---|---:|---:|---:|---:|
| gemma-p100 (llama.cpp, 2 x P100) | 68.5 | 847 | 37.7 | 14.5 |
| 1 x P100, 1 slot, fp16 | 62.5 | 476 | - | - |
| 1 x P100, 4 slots, fp8 | 60.1 | 353 | 26.3 | 14.7-15.4 |
| 2 x P100, layer split 14, 4 x 32K fp16 | 61.9 | 757 (901 HGEMM) | 33.0 | 14.8-15.2 |
| 2 x P100, peer tier 0.6, 4 x 32K fp16 | 68.6 | 638 (750 HGEMM) | 33.2 | 15.1-15.6 |
| V100 + P100, layer split auto (19) | **94.7** | **1,123** | **46.6** | 14.9-15.4 |
| P100 + RTX 3060, layer split auto (12) | 70.0 | 1,012 | 33.6 | 14.7-15.4 |
| P100 + RTX 2080 Ti, peer tier auto (0.74) | 65.4 | 618 | 32.4 | 15.5-15.8 |

**The engine alone** (`--bench-pp 16384 --bench-tg 64`, `--bench-pp 512 --bench-tg 128`, `--bench-rows 4`; tok/s):

| Setup | tg128 | 16K prompt (HGEMM) | 4 rows, per row | KL vs 1 x P100 (21 steps) |
|---|---:|---:|---:|---:|
| 1 x P100 | 61.5 | 505 (620) | 29.7 | 0 (reference) |
| llama.cpp b12843, 1 x P100 (same prompts) | 61.0-61.2 | 484 / 563 (`-ub 512` / `2048`) | - | - |
| 1 x V100 alone | 118.9 | 634 | - | 0.0028 |
| 1 x RTX 3060 alone (12 GB, 84% expert hits) | 29.7 | 513 | - | 0.0041 |
| 1 x RTX 2080 Ti alone (11 GB, 73% hits) | 20.4 | 925 | - | 0.0026 |
| 2 x P100, layer split 15 | 60.9 | 877 (1,069) | 37.0 (groups) | 0 (bit for bit) |
| 2 x P100, peer tier 0.6 | 67.7 | 658 (788) | 36.8 | 0 (bit for bit) |
| V100 + P100, layer split 20 | 94.6 | 1,368 (1,649) | 52.8 | 0.0030 |
| V100 + P100, peer tier 0.37 | 90.9 | 1,551 (1,655) | 51.9 | 0.0020 |
| P100 + RTX 3060, layer split 12 | 69.0 | 1,039 (1,239) | 36.6 | 0.0018 |
| P100 + RTX 3060, peer tier 0.65 | 63.9 | 621 (694) | 34.0 | 0.0030 |
| P100 + RTX 2080 Ti, layer split 12 (memory-aware) | 68.7 | 1,165 (1,398) | 32.6 | 0.0008 |
| P100 + RTX 2080 Ti, peer tier 0.79 | 64.5 | 608 (650) | 34.5 | 0.0046 |

One V100 alone decodes faster than any pair with a P100 in it: the pair runs at the slower card's pace for its layers.

**Correctness:** greedy answers through the server match one card's byte for byte on two P100s (both designs) and with
experts in RAM. Against llama.cpp (milestone M2, one P100): teacher-forced on llama.cpp's CPU run, mean KL 0.0033 and
the same top token at 85 of 86 steps; 6 of 12 greedy answers identical to gemma-p100's, every difference at a near-tie.

**Experts in RAM, one P100** (12 prompts x 256 tokens decoded, 70% of the experts in VRAM): reading the rest over PCIe
21.7 tok/s; swapping them by use (`--expert-adapt`, bit-identical) 24.3; the CPU pool (4 threads) **52.2**, with mean
KL 0.00106 and top-1 96.4% against all in VRAM. Production on the same machine decoded at 231-234 tok/s before, during
and after.

**K/V in RAM (`--kv-resident`), one P100, one slot** (decode, tok/s):

| Context | All K/V in VRAM | `--kv-resident 16384` | `--kv-resident 4096` | KL (4096) |
|---|---:|---:|---:|---:|
| 64K | 45.0 | 18.1 | 15.3 | 0.00108 |
| 128K | 30.2 | 9.3 | 7.7 | 0.00075 |

The CPU's 4 threads read every older cell on every step (about 28 GB/s), which sets the pace. Prompt reading is unchanged.
A needle in 55K, 65K, 112K and 131K-token prompts was found at 25%, 50% and 75% depth. `--kv-park 2` resumed a parked
3,611-token conversation reading 16 tokens in 0.74 s instead of all of them in 10.5 s, with the same answer byte for byte.

## Limits

- Text only: no pictures, no drafter, no logprobs or logit bias (the server says so with a 400).
- CUDA only (no AMD, Intel or Mac engine).
- Two cards are set by hand in the run config; `strata launch` writes one card.
- Four streams at once through the server stay below llama.cpp's 37.7 per stream on two P100s (33 vs 37.7): each new
  request's prompt (even 55 tokens) takes 1-1.5 s on the prompt path and pauses the others (decision 37, held for the owner).
- `--kv-resident` is a capacity setting, not a speed one, and is refused at 32K or less.
- Contexts above 131,072 were not tested.

## Docker

The source image (`tools/docker/Dockerfile.src`) carries the Gemma engine when it is built with `BUILD_GEMMA4=1` (off by
default; the image is then unchanged). It puts `strata-gemma4`, its CUDA libraries and the expert profile in
`/opt/strata/gemma4`:

```sh
docker build -t local/strata:gemma4-dev -f tools/docker/Dockerfile.src \
  --build-arg STRATA_COMMIT=$(git rev-parse HEAD) \
  --build-arg CUDA_IMAGE=nvidia/cuda:12.9.1-devel-ubuntu24.04 \
  --build-arg CUDA_ARCHITECTURES="60;70;75;86" \
  --build-arg BUILD_GEMMA4=1 --build-arg BUILD_VISION=0 --build-arg BUILD_JOBS=8 .
```

P100 and V100 cards need CUDA 12. `BUILD_JOBS` limits the build's threads (empty: all).

Start it with the model folder read-only and the engine's path:

```yaml
services:
  gemma4-strata:
    image: local/strata:gemma4-dev
    restart: "no"
    ports: ["127.0.0.1:8089:8080"]
    environment:
      MODEL_PATH: /models/gemma-4-26B_q4_0-it.gguf
      CONTEXT: "32768"
      PARALLEL: "1"
      KV: fp16
      VISION: "off"
      API_KEY_FILE: /run/gemma4-strata/api-key     # a key of its own: openssl rand -hex 24 > api-key; chmod 600 api-key
      STRATA_GEMMA4_ENGINE: /opt/strata/gemma4/strata-gemma4
      PRESET: gemma4
    volumes:
      - /path/to/models:/models:ro
      - ./data:/data
      - ./api-key:/run/gemma4-strata/api-key:ro
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, device_ids: ["GPU-<uuid>"], capabilities: [gpu]}]
    ulimits: {memlock: -1}
    shm_size: 2gb
    healthcheck:
      test: ["CMD", "/opt/strata/terminal/python/bin/python3", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=4).status == 200 else 1)"]
      interval: 30s
      start_period: 15m
```

The image always serves with an API key: clients send `Authorization: Bearer <key>`. Give the service a key of its own
rather than another service's. The start log shows the key's first 10 characters.

**Checked** on paulos (one P100, by UUID; image built from `gemma4-family` f6ffae6ef): it became healthy, with
all 3,840 experts in VRAM at 1 x 32K fp16, `/health` ok, a plain answer ("Paris") and one tool call
(`get_weather {"city":"Paris"}`, finish `tool_calls`). Two cards in the image were not tested.

## How it works

### The model file

Google QAT `gemma-4-26B_q4_0-it.gguf` (14,439,363,584 bytes; from `google/gemma-4-26B-A4B-it-qat-q4_0-gguf`). The
ggml-org Q4_0 file (`ggml-org/gemma-4-26B-A4B-it-GGUF`, 14,618,145,824 bytes) has the same tensors except
`token_embd` (Q8_0 instead of Q6_K). Both declare `general.architecture = gemma4`. Header, read on paulos 2026-12-11:

| Key | Value |
|---|---|
| block_count | 30 |
| embedding_length | 2816 |
| feed_forward_length (dense FFN) | 2112 |
| expert_feed_forward_length | 704 |
| expert_count / expert_used_count | 128 / 8 |
| head_count | 16 (every layer) |
| head_count_kv | per layer: 8 on sliding layers, 2 on global layers |
| key_length / value_length | 512 (global layers) |
| key_length_swa / value_length_swa | 256 (sliding layers) |
| sliding_window | 1024 |
| sliding_window_pattern | per-layer bool; every 6th layer (5, 11, 17, 23, 29) is global, the rest sliding |
| rope.freq_base / rope.freq_base_swa | 1e6 (global) / 1e4 (sliding) |
| final_logit_softcapping | 30.0 |
| context_length | 262144 |
| vocab | 262144, tokenizer model `gemma4`, `add_bos` true |
| file_type | 2 (Q4_0) |

Tensors (per layer `blk.N.`): `attn_norm`, `attn_q`, `attn_k`, `attn_v` (optional: if missing, V = K before the
norms), `attn_q_norm`, `attn_k_norm`, `attn_output`, `post_attention_norm`, `layer_output_scale` ([1]),
`ffn_norm`, `ffn_gate`, `ffn_up`, `ffn_down` (dense FFN), `post_ffw_norm_1`, `pre_ffw_norm_2`, `post_ffw_norm_2`,
`post_ffw_norm`, `ffn_gate_inp` ([2816,128] F32) and `ffn_gate_inp.scale` ([2816]), `ffn_gate_up_exps`
([2816, 1408, 128] Q4_0: rows 0..703 of each expert are gate, rows 704..1407 are up), `ffn_down_exps`
([704, 2816, 128] Q4_0) and `ffn_down_exps.scale` ([128], one scalar per expert). Global: `token_embd`
([2816, 262144], Q6_K or Q8_0; also the output head, there is no `output.weight`), `output_norm`, `rope_freqs`
([256] F32, used by the global layers only).

### Forward pass

Reference: llama.cpp `src/models/gemma4.cpp` and `src/llama-graph.cpp::build_moe_ffn` (local copy in
`p100-llama-cpp/llama.cpp`, b12843 line). All norms are plain RMSNorm `x / rms(x) * w` with eps
`attention.layer_norm_rms_epsilon` (no Gemma "+1": Gemma 4's norm is `x * w`, and the converter writes the weights with a shift of 0).

```
x = token_embd[tok] * sqrt(2816)
for layer l in 0..29:
    hd  = global(l) ? 512 : 256 ; hkv = global(l) ? 2 : 8 ; base = global(l) ? 1e6 : 1e4
    h   = rmsnorm(x, attn_norm)
    q   = attn_q @ h            -> [16, hd] ; q = rmsnorm_per_head(q, attn_q_norm)
    k   = attn_k @ h            -> [hkv, hd]
    v   = (attn_v ? attn_v @ h : k)          (taken before the k norm)
    k   = rmsnorm_per_head(k, attn_k_norm) ; v = rmsnorm_per_head(v, no weight)
    q,k = rope_neox(q,k, pos, n_rot = hd, base, freq_factors = global(l) ? rope_freqs : none)
          (rope_freqs holds 1.0 for the first 64 pairs and 1e30 for the rest: "proportional" partial rope)
    a   = softmax(q k^T * 1.0 + causal mask, and on sliding layers also mask keys older than pos-1023) v
          (attention scale is 1.0, not 1/sqrt(hd); GQA 16:8 and 16:2)
    x   = x + rmsnorm(attn_output @ a, post_attention_norm)          (= attn_out)
    # dense FFN ("shared expert")
    m   = rmsnorm(attn_out, ffn_norm)
    m   = ffn_down @ (gelu_tanh(ffn_gate @ m) * (ffn_up @ m))
    m   = rmsnorm(m, post_ffw_norm_1)
    # MoE
    r   = rmsnorm_noweight(attn_out) * (1/sqrt(2816)) * ffn_gate_inp.scale
    lg  = ffn_gate_inp @ r                        -> [128]
    p   = softmax(lg) ; top 8 ; renormalise the 8 weights to sum 1
    e_in = rmsnorm(attn_out, pre_ffw_norm_2)
    moe = sum_e w_e * down_scale[e] * (down_e @ (gelu_tanh(gate_e @ e_in) * (up_e @ e_in)))
    moe = rmsnorm(moe, post_ffw_norm_2)
    f   = rmsnorm(m + moe, post_ffw_norm)
    x   = (attn_out + f) * layer_output_scale
logits = token_embd @ rmsnorm(x, output_norm)
logits = 30 * tanh(logits / 30)
```

`gelu_tanh(x) = 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))` (ggml_gelu).

### Memory on one P100

Weights 13.43 GiB: 1.47 GiB of dense weights (with the 0.6 GiB embedding table, which is also the output head) and
11.96 GiB of routed experts (3,840 of them, 3.35 MB each). K/V per position at fp16: the 5 global layers keep every
position, 20 KiB; the 25 sliding layers keep a ring of 1,032 cells, about 0.2 GiB per slot whatever the context.
Measured on a P100 (engine log): one 32K fp16 slot is 0.82 GiB of K/V, four are 3.29 GiB; 32K int8 is 0.46 GiB a slot.

### The engine

`strata-gemma4` (`engine/src/gemma4/`) is its own engine. It is built only with `STRATA_BUILD_GEMMA4=ON`, so the default
build and every other engine are unchanged. Decode multiplies Q4_0 experts through per-expert pointer tables (an expert
can sit in VRAM, pinned RAM or on a second card without changing a kernel). A prompt is read in chunks of up to 2,048
tokens on FP16 GEMMs. The sliding layers keep a ring of their last 1,032 cells; the conversation cache saves that ring
16 tokens before a prompt ends, so the next turn reuses everything before it. Batched decode, CUDA graphs and GPU-side
sampling candidates are as in the Qwen engines. The decisions behind each part are in
[GEMMA4_DECISIONS.md](GEMMA4_DECISIONS.md), the design in [GEMMA4_PORT_PLAN.md](GEMMA4_PORT_PLAN.md).

### Server and Terminal side

The engine takes and gives token ids over strata-q36's `--serve` protocol; everything else is on the server's side.

| Part | File | What it does |
|---|---|---|
| Tokenizer | `terminal/tools/gemma4_tokenizer.py` | llama.cpp's `gemma4` BPE: spaces as `▁`, pieces cut only at newline runs, ranked merges, `<0xXX>` byte fallback, special tokens matched longest first, `<eos>`/`<turn|>`/`<|tool_response>` treated as control tokens. Exports `vocab.json`, `merges.json` (the merges contain newlines), `token_type.json`, `tokenizer.json`, `chat_template.jinja` from the GGUF header. |
| Template | `terminal/serve/gemma4_dialect.py`, `frontend.py` | The GGUF's own template in serve's sandboxed Jinja. Serve wraps tools in the OpenAI form, gives calls and results matching ids, always sets `enable_thinking`, writes `<bos>`, and adds `<|turn>model\n` after a prompt that ends in `<turn|>\n` (llama.cpp's rule). |
| Reply | `terminal/serve/gemma4_dialect.py` | `<|channel>thought…<channel|>` becomes reasoning; `<|tool_call>call:NAME{k:v}<tool_call|>` becomes serve's tool-call form, streamed. After a tool result with thinking on, the prompt ends inside the thought channel and the parser starts there. |
| Kind | `terminal/serve/gemma4_kind.py` | `strata-gemma4` with the config's arguments and `--batch N` for `parallel`; refuses `logprobs` and `logit_bias` with a 400. |
| Terminal | `terminal/strata_control/gemma4_family.py`, `models.py`, `strata_cli/launch/*` | `strata launch --model-path <file>.gguf` recognises the file, plans one card (estimate), writes the tokenizer and the run config, and starts `strata-gemma4` (`STRATA_GEMMA4_ENGINE`, `--engine-path` or the PATH). Text only, no drafter. |

Checked against llama.cpp b12843 on the same file (gemma-p100, 2026-12-11):

- Tokenizer: 977 + 6,380 strings (529K characters, 481K tokens per mode), with and without special tokens: 0 mismatches. Every one of the 261,888 non-byte tokens decodes to llama.cpp's piece; byte tokens checked through `/tokenize` pieces.
- Template: 28 requests (system + user, multi-turn, tools, tool results, parallel calls, text with calls, reasoning in history, content parts, thinking on and off): 27 identical prompts and token ids. The one difference is the default: llama-server thinks when a request names nothing, the template (and Strata) do not.
- Replies: 5 greedy replies captured from llama.cpp on Strata's prompts (`terminal/serve/fixtures/gemma4_streams.json`) parse to the expected text, reasoning and calls.

What the engine must do beyond strata-q36's protocol: stop on all three end tokens (`<eos>` 1, `<turn|>` 106, `<|tool_response>` 50) and report `stop`; take the prompt's `<bos>` (id 2) as given, without adding another; take `--batch N` (serve's `parallel`) and the `--kv` words fp32/fp16/fp8/fp4 (serve writes fp16 by default).
