# Gemma 4: porting Strata's features (design, 2026-12-11)

This is a summary of the design report written in T3 thread "Gemma4 port gap analysis + design". Every statement about
existing code comes from reading it, not running it (unconfirmed static analysis), unless marked as measured. The
decisions taken from it are in [GEMMA4_DECISIONS.md](GEMMA4_DECISIONS.md) (15-20).

## Main findings

1. **Strata's `--kv-resident` relies on sparse attention (QSA).** Each step reads only the selected KV blocks, so a
   small VRAM page cache catches most reads. Gemma's 5 global layers use dense attention, which reads every cell on every
   step. Estimated decode with the rest of the KV in RAM, at 64K:
   - about 8 tok/s if the GPU reads RAM directly;
   - 20-28 tok/s if the CPU computes attention over the RAM part;
   - about 52 tok/s with all KV in VRAM.
2. **Two P100s hold everything.** All 11.96 GiB of experts plus 4x32K fp16 slots fit, with about 10.8 GiB spare.
3. **One P100 needs expert offload for 4 slots.** About 80% of experts fit with 4x32K fp16 KV, and about 92% with int8.
   GPU 2 on its own (beside the image reader) cannot hold the weights plus one 32K slot.
4. **Reading missed experts straight from pinned RAM keeps results bit-identical** to the all-in-VRAM run: it uses the
   same kernel through a pointer table, and keeps the CUDA graph. The CPU expert pool is faster at low hit rates, but it is
   SiLU-only today and changes rounding.
5. **One long prompt starves the other slots.** With `--batch`, one decode window runs per 512-token prompt chunk being
   read. A 24K read leaves the other slots at about 0.8 tok/s, where llama.cpp manages 14.5. This needs a scheduler.

## Sizes

- **One expert:** gate/up 2.23 MB plus down 1.12 MB = 3.35 MB. That is 408 MiB per layer and 11.96 GiB for all 3,840.
- **Per token:** 30 x 8 experts = 803 MB of expert weights, plus about 1.53 GB of dense weights and head.
- **KV per slot, fp16:** 20 KiB per token plus 201.6 MiB of rings. 32K: 0.822 GiB; 128K: 2.70 GiB.
- **KV per slot, int8:** 11.25 KiB per token plus 113.4 MiB of rings. 32K: 0.462 GiB.

| Setup | KV GiB | Experts resident (estimate) |
|---|---:|---|
| GPU 3, 1x32K fp16 | 0.82 | ~100% (today) |
| GPU 3, 4x32K fp16 / int8 | 3.29 / 1.85 | ~80% / ~92% |
| GPU 2 (14.5 GiB free), 1x32K fp16 | 0.82 | ~88% |
| 2xP100, 4x32K fp16 | 3.29 | 100%, 10.8 GiB spare |
| 2xP100, 4x128K fp16 | 10.79 | 100%, 3.3 GiB spare |

## Choosing which experts live in VRAM

**How Strata does it today:**
- **Profile.** A profile file (STRP v1: pairs of (layer, expert), most used first) is built by `make_profile.py` from
  `--dump-routing` traces. For Gemma that is `--n-layer 30 --n-expert 128 --no-base`.
- **`--expert-cache auto`** fills free VRAM after the weights, sessions and KV, minus `--vram-reserve-mib`, in profile
  order.
- **Adaptive re-ranking.** Every 4 rounds, up to 96 of the most-routed missing experts are swapped in (decay 0.7, minimum
  gain 1.5x).
- **Misses.** A share of them (`pcie_frac`) is read by the GPU over PCIe, and the CPU pool computes the rest at the same
  time.
- **Prompt reading** streams the experts that are not resident.

Hit rates measured on paulos (engine logs):
- Swift with `--kv-resident`: 68% of pairs resident, 98.3% decode hit rate.
- Flash-Next UD-IQ4_XS: 56% resident, 96.6% hits.

Top-8 of 128 is likely flatter than top-10 of 512, so expect lower hit rates for Gemma.

**Gemma.**
- Experts become per-expert pointer tables. Dense weights, attention, rings and the head always stay on the GPU.
- Allocation order: dense weights, buffers, sessions, then expert slots last.

Estimated single-stream decode on one P100, from 60 tok/s with every expert resident:

| Hit rate | Misses read from RAM over PCIe | CPU pool, graph kept |
|---|---|---|
| 0.90 | ~34 tok/s | 46-50 |
| 0.95 | ~43 | 51-53 |
| 0.98 | ~52 | 54-55 |

## Phases

| Phase | What | Window needed |
|---|---|---|
| 0 Measure and profile | `--dump-routing`, a device histogram, `--dump-expert-profile`; the hit-rate curve; cost of losing the graph; cost of multi-row decode; a 4-slot int8 smoke test; read-window sweep with a 24K reader | gemma-p100 stopped, GPU 3, 2-3 h |
| 1a Expert offload | Pointer tables in `k_q4_ids`; STRP reader; budget; double-buffered staging for prompt reading; `--expert-cache`, `--expert-profile`, `--vram-reserve-mib`; hit-rate log lines. Test: logits and greedy text bitwise identical at 100/90/80/70% resident | GPU 3, then GPU 2 |
| 1b Adaptive | Device counts, decay, a swap budget in bytes on a copy stream. Must stay bit-identical | same |
| 2 Four slots | Read scheduler with a decode floor; sampling on the GPU; a `--batch` <= 8 guard; graphs captured at warmup. Targets: 37.7 tok/s per stream with 4 at once; 14.5 tok/s per decoder beside a 24K reader | GPU 3 (and 2) |
| 4 Two P100s | Layer split (per-stage state, hand-off through mapped pinned memory, embedding rows from RAM, pipelined prompt chunks, two slot groups) or the peer expert tier. Targets: 68.5 solo, 847 at 16K, 37.7 per stream with 4 at once | both P100s |
| 1c CPU expert pool | A GELU activation field in `native_expert` (SiLU default stays byte-identical); q36's hybrid flow; later, doorbells to keep the graph. Never left running beside production | 8088 stopped preferred |
| 3 KV residency (opt-in) | Global-layer attention split between GPU and CPU, merged by `k_attn_merge`; RAM part staged per prompt chunk; also `--kv-grow`-style growth and parking of idle sessions | 1 P100 |
| 5 Mixed GPUs | Build archs `60;70;75;86-real`; GEMM route and switches chosen per device; split balanced by measured per-layer time | needs 8088's cards (allowed; see decision 18) |

Not ported:
- MTP / DFlash: Gemma has no MTP block.
- Rope scaling: Gemma has a native 262,144 context, and hard rule 2 applies.
- KVA: it changes the output.

Worth porting later: prompt-lookup drafting (it fits the existing multi-row decode), pipeline windows (once drafting
exists), and per-device kernel selection instead of process-wide env switches.
