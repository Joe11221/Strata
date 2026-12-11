// include/strata/gemma4/engine.hpp - strata-gemma4: the engine path for Gemma 4 26B-A4B (GGUF architecture gemma4),
// text only, one CUDA card.  Opt-in (-DSTRATA_BUILD_GEMMA4=ON); see src/gemma4/g4_engine.cu and docs/GEMMA4.md.
#pragma once

namespace strata::gemma4 {

/// The engine's command line: the same modes and flag names as strata-q36 where they mean the same thing
/// (--model, --max-context, --chunk / --prefill, --kv, --batch / --parallel, --serve, --tokens, --n, --force,
/// --dump-full-logits, --bench-pp, --bench-tg, --no-graph), plus --info.  Returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::gemma4
