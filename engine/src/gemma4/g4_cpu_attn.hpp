// src/gemma4/g4_cpu_attn.hpp - Phase 3 (--kv-resident): a KV head's attention over the cells in RAM, on the CPU.
#pragma once
#include <cstdint>

namespace strata::gemma4 {

/// One query row's G heads against cells [c0, c1) of one KV head, the cells in blocks of `bs`:
/// block b's K rows at kblk[b] + (kvh * bs + cell % bs) * hd (FP16), V likewise.
struct CpuAttnRange {
    const float* q = nullptr;              // G x hd
    const uint16_t* const* kblk = nullptr;
    const uint16_t* const* vblk = nullptr;
    int64_t c0 = 0, c1 = 0;
    int bs = 4096, kvh = 0, hd = 512, g = 8;
};

/// The split-K partial of the range: m[g] the largest score, l[g] = sum exp(s - m), acc[g][hd] = sum exp(s - m) v.
/// An empty range gives m = -inf, l = 0, acc = 0.
void cpu_attn_partial(const CpuAttnRange& r, float* acc, float* m, float* l);
/// Partial (acc2, m2, l2) folded into (acc, m, l), G heads of hd.
void cpu_attn_combine(int g, int hd, const float* acc2, const float* m2, const float* l2, float* acc, float* m, float* l);
/// "AVX-512F", "AVX2+F16C+FMA" or "scalar": the path this CPU takes.
const char* cpu_attn_isa();

}  // namespace strata::gemma4
