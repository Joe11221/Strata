# Gemma 4 26B-A4B on Strata (work in progress, fork branch `gemma4-family`)

Status: development. Nothing here is released. This page is the working spec shared by the engine, tokenizer and
server work. Target: one Tesla P100 16 GB (sm_60), CUDA 12 experimental SM60 build, text only (no vision), no drafter.

## The model file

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

## Forward pass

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

## Memory on one P100 (estimates, to be measured)

Weights 13.45 GiB. KV per token at fp16: global layers 5 x 2 x 512 x 2 (K,V) x 2 B = 20 KiB; sliding layers
25 x 8 x 256 x 2 x 2 B = 200 KiB but only over a 1024-cell ring per sequence (about 200 MiB per slot). At 32K context
one slot is about 0.85 GiB fp16, 0.45 GiB int8.

## Plan

Engine `strata-gemma4`, built from the q36 engine pattern (`engine/src/qwen35/`): GGUF loader, decode, prompt
reading, sliding-window ring cache, conversation cache, GELU expert kernels. Server kind `gemma4` with its own
tokenizer (SentencePiece-style BPE with byte fallback), chat template, tool-call and thinking dialect. Opt-in: the
default build and every other family stay byte-identical.

## Server and Terminal side (fork branch `gemma4-serve`)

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
