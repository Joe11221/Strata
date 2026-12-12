// src/gemma4/g4_engine.cu - strata-gemma4: the engine path for Gemma 4 26B-A4B (GGUF architecture gemma4), text only,
// one CUDA card (the target is a Tesla P100 16 GB, sm_60).  Opt-in: built only with -DSTRATA_BUILD_GEMMA4=ON, so the
// default build and every other family are untouched.  The forward pass is docs/GEMMA4.md's (llama.cpp's
// src/models/gemma4.cpp and build_moe_ffn are the reference):
//
//   * weights straight from the GGUF, every main weight in its published type (Q4_0 projections and experts, the Q6_K
//     token table that is also the output head, the F32 norms, router and scales): nothing is re-encoded;
//   * 30 layers, sandwich norms; 25 sliding-window layers (head 256, 8 KV heads, window 1024, rope base 1e4) and 5 global
//     layers (head 512, 2 KV heads, V = K before the K norm, proportional rope from rope_freqs, base 1e6); attention
//     scale 1.0; V RMS-normed without a weight;
//   * the K / V of the global layers for the whole context, of the sliding layers in a ring of 1024 + 8 cells per
//     session (the window and one decode batch), FP16;
//   * a dense GELU FFN beside a 128-expert top-8 GELU MoE (softmax router on rms(x) / sqrt(n) * scale, the 8 weights
//     renormalised, one down scale per expert folded into the weight), the final logit softcap 30;
//   * decode (T <= 8 rows) on the native MMVQ (Q4_0, Q6_K) and this file's grouped Q4_0 expert kernels, captured in a
//     CUDA graph for one token; the prompt in chunks of --chunk tokens on FP16 GEMMs (prefill::Gemm::native, the GGUF
//     blocks dequantized) and cuBLAS attention.
//
// Modes and protocol are strata-q36's (src/qwen35/q36_engine.cu): --serve (serve/server.py's READY / GEN / T / DONE /
// STOP / PP lines), --tokens IDS [--n N] [--force IDS] [--dump-full-logits F] (the kl.py interface), --bench-pp N /
// --bench-tg N, and --info (the file's map and the memory plan, no GPU needed).
#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"
#include "strata/gemma4/engine.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/qwen35/sampling.hpp"
#include "g4_cpu_attn.hpp"
#if defined(STRATA_G4_CPU_POOL)
#include "strata/kernels/cpu/pool.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

namespace K = strata::kernels;

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "strata-gemma4: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(e_), __FILE__,      \
                         __LINE__);                                                                                    \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)
#define CB(x)                                                                                                          \
    do {                                                                                                               \
        if ((x) != CUBLAS_STATUS_SUCCESS) {                                                                            \
            std::fprintf(stderr, "strata-gemma4: %s failed (%s:%d)\n", #x, __FILE__, __LINE__);                        \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

constexpr int kGemmT = 8;          // a batch above this many rows runs its projections as GEMMs (the prompt path)
constexpr int kRingExtra = kGemmT;  // ring cells beyond the window: one decode batch of one session writes ahead
constexpr int kChunkG = 256;       // decode attention: cells per split-K chunk on the global layers
constexpr int kChunkS = 64;        // ... on the sliding layers (the window is 1024 cells: 16 chunks)
constexpr int kArgBlocks = 128;

// ------------------------------------------------------------------------------------------------ device helpers
struct Q40 {
    __half d;
    uint8_t qs[16];
};
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q40) == 18, "Q4_0 block");
static_assert(sizeof(Q81) == 36, "q8_1 block");

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
/// The sum over the block (blockDim.x a multiple of 32, <= 1024); every thread gets it.  Every thread must call it.
__device__ float block_sum(float v) {
    __shared__ float sh[32];
    v = warp_sum(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < (int) ((blockDim.x + 31) >> 5) ? sh[l] : 0.f;
    return warp_sum(r);
}
__device__ float block_max(float v) {
    __shared__ float sh[32];
    v = warp_max(v);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = l < (int) ((blockDim.x + 31) >> 5) ? sh[l] : -INFINITY;
    return warp_max(r);
}
/// --kv int8: a cache block of `rows` rows (KV heads x cells) of HD int8 codes, then the scales: one float per 32 values
/// (amax / 127, llama.cpp's q8_0 granularity), [row][HD / 32].
__device__ __forceinline__ float* q8_scale(void* base, size_t rows, int HD) {
    return reinterpret_cast<float*>(reinterpret_cast<int8_t*>(base) + rows * (size_t) HD);
}
__device__ __forceinline__ const float* q8_scale(const void* base, size_t rows, int HD) {
    return reinterpret_cast<const float*>(reinterpret_cast<const int8_t*>(base) + rows * (size_t) HD);
}
/// ggml's GELU (the tanh form, ggml-cuda unary.cu).
__device__ __forceinline__ float gelu_t(float x) {
    const float A = 0.044715f, S = 0.79788456080286535587989211986876f;
    return 0.5f * x * (1.0f + tanhf(S * x * (1.0f + A * x * x)));
}
__device__ __forceinline__ int load_b2(const uint8_t* p, int i) {
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (int) q[2 * i] | ((int) q[2 * i + 1] << 16);
}
/// Half of a Q4_0 block (iqs 0 or 2) times a q8_1 block: llama.cpp's vec_dot_q4_0_q8_1 with VDR 2 (the two halves
/// together give the block's exact product).
__device__ __forceinline__ float dot_q4_q81(const Q40* __restrict__ w, const Q81* __restrict__ x, int iqs) {
    int sumi = 0;
    const int* xq = reinterpret_cast<const int*>(x->qs);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_b2(w->qs, iqs + i);
        sumi = STRATA_DP4A((v >> 0) & 0x0f0f0f0f, xq[iqs + i], sumi);
        sumi = STRATA_DP4A((v >> 4) & 0x0f0f0f0f, xq[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    return __half2float(w->d) * ((float) sumi * ds.x - 4.0f * ds.y);
}

// ------------------------------------------------------------------------------------------------ kernels
/// x[r] = emb[r] * s; h[r] = rms(x[r]) * w.  grid T, block 256.
__global__ void k_embed_post(float* x, float s, const float* w, float* h, int n, float eps) {
    float* xr = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = xr[i] * s;
        xr[i] = v;
        ss += v * v;
    }
    ss = block_sum(ss);
    const float r = rsqrtf(ss / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) h[(size_t) blockIdx.x * n + i] = xr[i] * r * w[i];
}

/// Batch rows from several sessions (--batch): row t is session slot[t] at position pos[t]; its K / V bases per layer.
/// All null: one session, rows at *pos0 + t.
struct RowSel {
    const int32_t* pos = nullptr;    // device [T]
    const int32_t* slot = nullptr;   // device [T]
    __half* const* kc = nullptr;     // device [n_sess]: this layer's K base of each session
    __half* const* vc = nullptr;
};

/// The attention's per-token preparation: q heads RMS-normed (q_norm) and roped; k heads normed (k_norm), roped and
/// stored; v heads RMS-normed without a weight and stored.  NEOX rope over the whole head: pair (i, i + HD/2) turns by
/// pos * theta_scale^i / ff[i] (ff null: 1; the global layers' rope_freqs holds 1 for 64 pairs and 1e30 beyond).
/// K / V go to cell `pos % ncell` of the cache ([kvh][kv_stride][HD]), or, with stage_off >= 0 (a prompt chunk of a
/// sliding layer), to row stage_off + t of the staging block.  grid (H + 2 HKV, T), block HD / 2.
__global__ void k_attn_prep(const float* qr, const float* kr, const float* vr, int ldq, int ldk, int ldv, const float* qw,
                            const float* kw, const float* ff, float theta_scale, float* q, __half* kc, __half* vc,
                            int H, int HKV, int HD, const int32_t* pos0, int ncell, int kv_stride, int stage_off,
                            float eps, RowSel rs, int q8) {
    const int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, half = HD / 2;
    const int pos = rs.pos ? rs.pos[t] : *pos0 + t;
    int kind, hh;
    const float* src;
    const float* w;
    if (b < H) { kind = 0; hh = b; src = qr + (size_t) t * ldq + (size_t) hh * HD; w = qw; }
    else if (b < H + HKV) { kind = 1; hh = b - H; src = kr + (size_t) t * ldk + (size_t) hh * HD; w = kw; }
    else { kind = 2; hh = b - H - HKV; src = vr + (size_t) t * ldv + (size_t) hh * HD; w = nullptr; }
    float a = src[i], c = src[i + half];
    const float ss = block_sum(a * a + c * c);
    const float r = rsqrtf(ss / (float) HD + eps);
    a *= r;
    c *= r;
    if (w) { a *= w[i]; c *= w[i + half]; }
    if (kind < 2) {
        float theta = (float) pos * powf(theta_scale, (float) i);
        if (ff) theta /= ff[i];
        float sn, cs;
        sincosf(theta, &sn, &cs);
        const float a2 = a * cs - c * sn, c2 = a * sn + c * cs;
        a = a2;
        c = c2;
    }
    if (kind == 0) {
        float* qo = q + ((size_t) t * H + hh) * HD;
        qo[i] = a;
        qo[i + half] = c;
        return;
    }
    __half* base = kind == 1 ? kc : vc;
    if (rs.pos && stage_off < 0) base = kind == 1 ? rs.kc[rs.slot[t]] : rs.vc[rs.slot[t]];
    const size_t row = stage_off >= 0 ? (size_t) (stage_off + t) : (size_t) (pos % ncell);
    if (q8) {   // --kv int8: codes and a scale per 32 values (a warp's i are one block, its i + half another);
                // staging rows: the same values, dequantized, as FP16
        const float ma = warp_max(fabsf(a)), mc = warp_max(fabsf(c));
        const float da = ma / 127.0f, ia = ma > 0.f ? 127.0f / ma : 0.f;
        const float dc = mc / 127.0f, ic = mc > 0.f ? 127.0f / mc : 0.f;
        if (stage_off >= 0) {
            __half* o = base + ((size_t) hh * kv_stride + row) * HD;
            o[i] = __float2half((float) __float2int_rn(a * ia) * da);
            o[i + half] = __float2half((float) __float2int_rn(c * ic) * dc);
            return;
        }
        const size_t ri = (size_t) hh * kv_stride + row;
        int8_t* o8 = reinterpret_cast<int8_t*>(base) + ri * HD;
        o8[i] = (int8_t) __float2int_rn(a * ia);
        o8[i + half] = (int8_t) __float2int_rn(c * ic);
        if ((i & 31) == 0) {
            float* sc = q8_scale(base, (size_t) HKV * kv_stride, HD) + ri * (HD / 32);
            sc[i / 32] = da;
            sc[(i + half) / 32] = dc;
        }
        return;
    }
    __half* o = base + ((size_t) hh * kv_stride + row) * HD;
    o[i] = __float2half(a);
    o[i + half] = __float2half(c);
}

/// Decode attention, split-K: block (chunk, KV head, row) scores the chunk's cells for the G query heads of its KV
/// head, softmaxes them within the chunk and writes the partial accumulators (merged by k_attn_merge).  The cells a row
/// sees: [lo, pos] with lo = pos - win + 1 (win > 0, the sliding layers) or 0; chunk c covers lo + c C .. lo + (c+1) C.
/// Chunks past the row's cells return at once (graph mode launches the whole grid).  block 256.
template <int HD, int G, int C, bool Q8>
__global__ void __launch_bounds__(256) k_attn_dec(const float* q, const __half* kc, const __half* vc, int ncell, int H,
                                                  int HKV, const int32_t* pos0, int win, int nchunk, float* pacc,
                                                  float* pm, float* pl, RowSel rs) {
    constexpr int DPT = HD / 256;
    __shared__ float qs[G][HD];
    __shared__ float sc[G][C];
    __shared__ float mg[G], lg[G];
    const int c = blockIdx.x, kvh = blockIdx.y, t = blockIdx.z;
    const int pos = rs.pos ? rs.pos[t] : *pos0 + t;
    if (rs.pos) {
        kc = rs.kc[rs.slot[t]];
        vc = rs.vc[rs.slot[t]];
    }
    const int lo = win > 0 ? max(0, pos - win + 1) : 0;
    const int ntot = pos - lo + 1;
    if (c * C >= ntot) return;
    const int c0 = lo + c * C, nc = min(C, ntot - c * C);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int k = tid; k < G * HD; k += 256) qs[k / HD][k % HD] = q[((size_t) t * H + (size_t) kvh * G + k / HD) * HD + k % HD];
    __syncthreads();
    const size_t rows = (size_t) HKV * ncell;
    for (int j = warp; j < nc; j += 8) {
        const int cell = (c0 + j) % ncell;
        const size_t kri = (size_t) kvh * ncell + cell;
        float a[G];
#pragma unroll
        for (int g = 0; g < G; ++g) a[g] = 0.f;
        if constexpr (Q8) {
            const char2* kr = reinterpret_cast<const char2*>(reinterpret_cast<const int8_t*>(kc) + kri * HD);
            const float* ks = q8_scale(kc, rows, HD) + kri * (HD / 32);
#pragma unroll
            for (int i = lane; i < HD / 2; i += 32) {
                const char2 kv = kr[i];
                const float k0 = (float) kv.x * ks[i / 16], k1 = (float) kv.y * ks[i / 16];
#pragma unroll
                for (int g = 0; g < G; ++g) a[g] += qs[g][2 * i] * k0 + qs[g][2 * i + 1] * k1;
            }
        } else {
            const __half2* kr = reinterpret_cast<const __half2*>(kc + kri * HD);
#pragma unroll
            for (int i = lane; i < HD / 2; i += 32) {
                const float2 kv = __half22float2(kr[i]);
#pragma unroll
                for (int g = 0; g < G; ++g) a[g] += qs[g][2 * i] * kv.x + qs[g][2 * i + 1] * kv.y;
            }
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float s = warp_sum(a[g]);
            if (lane == 0) sc[g][j] = s;
        }
    }
    __syncthreads();
    if (warp < G) {
        float m = -INFINITY;
        for (int j = lane; j < nc; j += 32) m = fmaxf(m, sc[warp][j]);
        m = warp_max(m);
        float l = 0.f;
        for (int j = lane; j < nc; j += 32) {
            const float e = expf(sc[warp][j] - m);
            sc[warp][j] = e;
            l += e;
        }
        l = warp_sum(l);
        if (lane == 0) { mg[warp] = m; lg[warp] = l; }
    }
    __syncthreads();
    float acc[G][DPT];
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
        for (int k = 0; k < DPT; ++k) acc[g][k] = 0.f;
    const int d0 = tid * DPT;
    for (int j = 0; j < nc; ++j) {
        const int cell = (c0 + j) % ncell;
        float v[DPT];
        if constexpr (Q8) {
            const size_t vri = (size_t) kvh * ncell + cell;
            const int8_t* vr8 = reinterpret_cast<const int8_t*>(vc) + vri * HD + d0;
            const float vs = q8_scale(vc, rows, HD)[vri * (HD / 32) + d0 / 32];   // (d0 .. d0 + DPT - 1: one block)
#pragma unroll
            for (int k = 0; k < DPT; ++k) v[k] = (float) vr8[k] * vs;
        } else if constexpr (DPT == 2) {
            const __half* vr = vc + ((size_t) kvh * ncell + cell) * HD + d0;
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(vr));
            v[0] = f.x;
            v[1] = f.y;
        } else {
            v[0] = __half2float(vc[((size_t) kvh * ncell + cell) * HD + d0]);
        }
#pragma unroll
        for (int g = 0; g < G; ++g)
#pragma unroll
            for (int k = 0; k < DPT; ++k) acc[g][k] += sc[g][j] * v[k];
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t o = ((size_t) t * H + (size_t) kvh * G + g) * nchunk + c;
#pragma unroll
        for (int k = 0; k < DPT; ++k) pacc[o * HD + d0 + k] = acc[g][k];
        if (tid == 0) { pm[o] = mg[g]; pl[o] = lg[g]; }
    }
}

/// The chunks of k_attn_dec merged: grid (T H), block 256.
__global__ void k_attn_merge(const float* pacc, const float* pm, const float* pl, int H, int HD, const int32_t* pos0,
                             int win, int C, int nchunk, float* out, RowSel rs) {
    const int row = blockIdx.x, t = row / H;
    const int pos = rs.pos ? rs.pos[t] : *pos0 + t;
    const int lo = win > 0 ? max(0, pos - win + 1) : 0;
    const int nv = (pos - lo + 1 + C - 1) / C;
    const size_t base = (size_t) row * nchunk;
    float M = -INFINITY;
    for (int c = 0; c < nv; ++c) M = fmaxf(M, pm[base + c]);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float num = 0.f, den = 0.f;
        for (int c = 0; c < nv; ++c) {
            const float w = expf(pm[base + c] - M);
            num += w * pacc[(base + c) * HD + d];
            den += w * pl[base + c];
        }
        out[(size_t) row * HD + d] = num / den;
    }
}

/// --kv-resident: the ring's chunks (the window's last `win` cells, as k_attn_merge) and, when the row's position reaches
/// past the window, the CPU's partial over the cells before it (cacc [row][HD], cm / cl [row]).  grid (T H), block 256.
__global__ void k_attn_merge2(const float* pacc, const float* pm, const float* pl, int H, int HD, const int32_t* pos0,
                              int win, int C, int nchunk, const float* cacc, const float* cm, const float* cl, float* out,
                              RowSel rs) {
    const int row = blockIdx.x, t = row / H;
    const int pos = rs.pos ? rs.pos[t] : *pos0 + t;
    const int lo = max(0, pos - win + 1);
    const int nv = (pos - lo + 1 + C - 1) / C;
    const size_t base = (size_t) row * nchunk;
    float M = -INFINITY;
    for (int c = 0; c < nv; ++c) M = fmaxf(M, pm[base + c]);
    if (lo > 0) M = fmaxf(M, cm[row]);
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float num = 0.f, den = 0.f;
        for (int c = 0; c < nv; ++c) {
            const float w = expf(pm[base + c] - M);
            num += w * pacc[(base + c) * HD + d];
            den += w * pl[base + c];
        }
        if (lo > 0) {
            const float w = expf(cm[row] - M);
            num += w * cacc[(size_t) row * HD + d];
            den += w * cl[row];
        }
        out[(size_t) row * HD + d] = num / den;
    }
}

/// Prompt attention's softmax with the causal and window masks: row (h, t) of S (ld floats, R key cells from key
/// position kpos0) -> FP16 probabilities over the valid cells, 0 elsewhere.  grid (T, H), block 256.
__global__ void k_softmax_mask(float* S, __half* S16, int ld, int T, int R, int qpos0, int kpos0, int win) {
    const int t = blockIdx.x, h = blockIdx.y;
    float* row = S + ((size_t) h * T + t) * ld;
    __half* out = S16 ? S16 + ((size_t) h * T + t) * ld : nullptr;   // null: the FP32 probabilities in place
    const int qpos = qpos0 + t;
    const int jhi = min(R, qpos - kpos0 + 1);
    const int jlo = win > 0 ? max(0, qpos - win + 1 - kpos0) : 0;
    float mx = -INFINITY;
    for (int j = jlo + (int) threadIdx.x; j < jhi; j += blockDim.x) mx = fmaxf(mx, row[j]);
    {
        __shared__ float sm[32];
        mx = warp_max(mx);
        __syncthreads();
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = mx;
        __syncthreads();
        float r = (int) (threadIdx.x & 31) < (int) (blockDim.x >> 5) ? sm[threadIdx.x & 31] : -INFINITY;
        mx = warp_max(r);
    }
    float sum = 0.f;
    for (int j = jlo + (int) threadIdx.x; j < jhi; j += blockDim.x) sum += expf(row[j] - mx);
    sum = block_sum(sum);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < R; j += blockDim.x) {
        const float pv = j >= jlo && j < jhi ? expf(row[j] - mx) * inv : 0.f;
        if (out) out[j] = __float2half(pv);
        else row[j] = pv;
    }
}
/// Rows of HD from a K / V cache block (fp16, or --kv int8 codes + scales) -> FP16 or FP32 (a prompt's attention operands:
/// rows [r0, r0 + n) of KV head kvh; the cache holds `rows` rows in all).  grid n, block HD / 2.
__global__ void k_kv_rows(const void* src, int q8, size_t rows, size_t row0, int HD, __half* o16, float* o32) {
    const size_t r = row0 + blockIdx.x;
    const int i = threadIdx.x * 2;
    float a, b;
    if (q8) {
        const int8_t* s8 = reinterpret_cast<const int8_t*>(src) + r * HD;
        const float d = q8_scale(src, rows, HD)[r * (HD / 32) + i / 32];
        a = (float) s8[i] * d;
        b = (float) s8[i + 1] * d;
    } else {
        const float2 f = __half22float2(reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(src) + r * HD)[threadIdx.x]);
        a = f.x;
        b = f.y;
    }
    const size_t o = (size_t) blockIdx.x * HD + i;
    if (o16) { o16[o] = __float2half(a); o16[o + 1] = __float2half(b); }
    if (o32) { o32[o] = a; o32[o + 1] = b; }
}

/// Ring cells of positions [lo, lo + n) -> staging rows [0, n) (K and V), [kvh][R][HD] halves.  grid (n, HKV), block HD/2.
__global__ void k_ring_gather(const __half* rk, const __half* rv, int W, int lo, __half* sk, __half* sv, int R, int HD,
                              int q8) {
    const int j = blockIdx.x, kvh = blockIdx.y;
    const int cell = (lo + j) % W;
    if (q8) {   // --kv int8: dequantized into the FP16 staging rows
        const size_t rows = (size_t) gridDim.y * W, ri = (size_t) kvh * W + cell;
        const int i = threadIdx.x * 2;
        const int8_t* a8 = reinterpret_cast<const int8_t*>(rk) + ri * HD;
        const int8_t* b8 = reinterpret_cast<const int8_t*>(rv) + ri * HD;
        const float da = q8_scale(rk, rows, HD)[ri * (HD / 32) + i / 32], db = q8_scale(rv, rows, HD)[ri * (HD / 32) + i / 32];
        __half* oa = sk + ((size_t) kvh * R + j) * HD;
        __half* ob = sv + ((size_t) kvh * R + j) * HD;
        oa[i] = __float2half((float) a8[i] * da); oa[i + 1] = __float2half((float) a8[i + 1] * da);
        ob[i] = __float2half((float) b8[i] * db); ob[i + 1] = __float2half((float) b8[i + 1] * db);
        return;
    }
    const __half2* a = reinterpret_cast<const __half2*>(rk + ((size_t) kvh * W + cell) * HD);
    const __half2* b = reinterpret_cast<const __half2*>(rv + ((size_t) kvh * W + cell) * HD);
    __half2* oa = reinterpret_cast<__half2*>(sk + ((size_t) kvh * R + j) * HD);
    __half2* ob = reinterpret_cast<__half2*>(sv + ((size_t) kvh * R + j) * HD);
    oa[threadIdx.x] = a[threadIdx.x];
    ob[threadIdx.x] = b[threadIdx.x];
}
/// Staging rows [r0, r0 + n) (positions lo + row) -> their ring cells.  grid (n, HKV), block HD/2.
__global__ void k_ring_scatter(const __half* sk, const __half* sv, int R, int r0, int lo, __half* rk, __half* rv, int W,
                               int HD, int q8) {
    const int j = r0 + (int) blockIdx.x, kvh = blockIdx.y;
    const int cell = (lo + j) % W;
    if (q8) {   // --kv int8: each row quantized as k_attn_prep stores it
        const size_t rows = (size_t) gridDim.y * W, ri = (size_t) kvh * W + cell;
        const int i = threadIdx.x * 2;
        for (int kv = 0; kv < 2; ++kv) {
            const __half* src = (kv == 0 ? sk : sv) + ((size_t) kvh * R + j) * HD;
            __half* dst = kv == 0 ? rk : rv;
            const float a = __half2float(src[i]), c = __half2float(src[i + 1]);
            float amax = fmaxf(fabsf(a), fabsf(c));   // a 32-value block is 16 lanes
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = amax / 127.0f, id = amax > 0.f ? 127.0f / amax : 0.f;
            int8_t* o8 = reinterpret_cast<int8_t*>(dst) + ri * HD;
            o8[i] = (int8_t) __float2int_rn(a * id);
            o8[i + 1] = (int8_t) __float2int_rn(c * id);
            if ((threadIdx.x & 15) == 0) q8_scale(dst, rows, HD)[ri * (HD / 32) + i / 32] = d;
        }
        return;
    }
    reinterpret_cast<__half2*>(rk + ((size_t) kvh * W + cell) * HD)[threadIdx.x] =
        reinterpret_cast<const __half2*>(sk + ((size_t) kvh * R + j) * HD)[threadIdx.x];
    reinterpret_cast<__half2*>(rv + ((size_t) kvh * W + cell) * HD)[threadIdx.x] =
        reinterpret_cast<const __half2*>(sv + ((size_t) kvh * R + j) * HD)[threadIdx.x];
}

/// After the attention output projection o: x = x + rms(o) * post (attn_out), then from attn_out the dense FFN's input
/// h1 = rms(x) * ffn_norm, the experts' input h2 = rms(x) * pre2 and the router's input r = rms(x) * rmul * rscale.
/// grid T, block 256.
__global__ void k_post_attn(float* x, const float* o, const float* post, const float* ffn_norm, const float* pre2,
                            const float* rscale, float rmul, float* h1, float* h2, float* r, int n, float eps) {
    const size_t b = (size_t) blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += o[b + i] * o[b + i];
    s = block_sum(s);
    const float r0 = rsqrtf(s / (float) n + eps);
    float s2 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[b + i] + o[b + i] * r0 * post[i];
        x[b + i] = v;
        s2 += v * v;
    }
    s2 = block_sum(s2);
    const float rx = rsqrtf(s2 / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[b + i] * rx;
        h1[b + i] = v * ffn_norm[i];
        h2[b + i] = v * pre2[i];
        r[b + i] = v * rmul * rscale[i];
    }
}

/// The layer's end for one row: m = rms(mlp) * post1; e = sum_k w_k part_k (in pick order, FMA after the first
/// product); moe = rms(e) * post2; x = (x + rms(m + moe) * postf) * out_scale; h = rms(x) * wn (the next norm).
/// `prow`: the entries' rows in `parts` (the prompt's sorted order) or null (row t K + k).  grid T, block 256,
/// dynamic shared memory 2 n floats.
__global__ void k_layer_end(float* x, const float* mlp, const float* parts, const int32_t* prow, const float* wts, int K_,
                            const float* post1, const float* post2, const float* postf, float out_scale, const float* wn,
                            float* hout, int n, float eps) {
    extern __shared__ float sm[];
    float* sm_m = sm;
    float* sm_e = sm + n;
    __shared__ const float* pk[16];
    const int t = blockIdx.x;
    if ((int) threadIdx.x < K_) pk[threadIdx.x] = parts + (size_t) (prow ? prow[t * K_ + threadIdx.x] : t * K_ + threadIdx.x) * n;
    __syncthreads();
    const float* wr = wts + (size_t) t * K_;
    const size_t b = (size_t) t * n;
    float s1 = 0.f, s2 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float m = mlp[b + i];
        float e = wr[0] * pk[0][i];
        for (int k = 1; k < K_; ++k) e = fmaf(wr[k], pk[k][i], e);
        sm_m[i] = m;
        sm_e[i] = e;
        s1 += m * m;
        s2 += e * e;
    }
    s1 = block_sum(s1);
    s2 = block_sum(s2);
    const float r1 = rsqrtf(s1 / (float) n + eps), r2 = rsqrtf(s2 / (float) n + eps);
    float s3 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float f = sm_m[i] * r1 * post1[i] + sm_e[i] * r2 * post2[i];
        sm_m[i] = f;
        s3 += f * f;
    }
    s3 = block_sum(s3);
    const float r3 = rsqrtf(s3 / (float) n + eps);
    float s4 = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = (x[b + i] + sm_m[i] * r3 * postf[i]) * out_scale;
        x[b + i] = v;
        s4 += v * v;
    }
    s4 = block_sum(s4);
    const float r4 = rsqrtf(s4 / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) hout[b + i] = x[b + i] * r4 * wn[i];
}

/// y[t][o] = W[o] . x[t] for f32 W [n_out][n_in] (n_in % 128 == 0): warp per row, 8 rows a block, grid (ceil(n_out/8), T).
__global__ void k_gemv_f32(const float* W, const float* x, float* y, int n_in, int n_out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int o = blockIdx.x * 8 + warp;
    if (o >= n_out) return;
    const float4* wr = reinterpret_cast<const float4*>(W + (size_t) o * n_in);
    const float4* xr = reinterpret_cast<const float4*>(x + (size_t) blockIdx.y * n_in);
    float acc = 0.f;
    for (int i = lane; i < n_in / 4; i += 32) {
        const float4 a = wr[i], b = xr[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) blockIdx.y * n_out + o] = acc;
}

/// The router's picks for one row a warp: softmax over the E logits, the top K (ties: the lower id), their weights
/// renormalised to sum 1 (the sum clamped at 2^-14, as ggml) and then times the expert's down scale.  E <= 256.
/// grid ceil(T / 8), block 256.
__global__ void k_topk(const float* lgt, int E, int K_, const float* dscale, int32_t* ids, float* wts, int T) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = blockIdx.x * 8 + warp;
    if (t >= T) return;
    const float* l = lgt + (size_t) t * E;
    float p[8];
    const int per = (E + 31) / 32;
    float m = -INFINITY;
    for (int k = 0; k < per; ++k) {
        const int e = lane + 32 * k;
        p[k] = e < E ? l[e] : -INFINITY;
        m = fmaxf(m, p[k]);
    }
    m = warp_max(m);
    float s = 0.f;
    for (int k = 0; k < per; ++k) {
        const int e = lane + 32 * k;
        p[k] = e < E ? expf(p[k] - m) : 0.f;
        s += p[k];
    }
    s = warp_sum(s);
    const float inv = 1.0f / s;
    for (int k = 0; k < per; ++k) p[k] = lane + 32 * k < E ? p[k] * inv : -1.f;
    float sel[16];
    int sid[16];
    float wsum = 0.f;
    for (int j = 0; j < K_; ++j) {
        float bv = -2.f;
        int bi = 0x7fffffff;
        for (int k = 0; k < per; ++k)
            if (p[k] > bv) { bv = p[k]; bi = lane + 32 * k; }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        sel[j] = bv;
        sid[j] = bi;
        wsum += bv;
        if ((bi & 31) == lane) p[bi >> 5] = -1.f;
    }
    wsum = fmaxf(wsum, 6.103515625e-5f);
    if (lane == 0)
        for (int j = 0; j < K_; ++j) {
            ids[(size_t) t * K_ + j] = sid[j];
            wts[(size_t) t * K_ + j] = sel[j] / wsum * dscale[sid[j]];
        }
}

/// Grouped Q4_0 rows times q8_1 activations: entry e (blockIdx.y) multiplies expert ids[e]'s matrix (at W[ids[e]], the
/// expert's place: a VRAM slot or pinned RAM; n_out rows of n_in) with activation row e / x_div of xq, into y[e][n_out].  LPR lanes per row, 8 warps a
/// block.  grid (ceil(n_out / (8 * 32 / LPR)), n_ent), block 256.
template <int LPR>
__global__ void __launch_bounds__(256) k_q4_ids(const uint8_t* const* __restrict__ W, int n_in, int n_out,
                                                const int32_t* __restrict__ ids, int x_div, const uint8_t* __restrict__ xq,
                                                float* __restrict__ y) {
    constexpr int RPW = 32 / LPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    const uint8_t* we = W[ids[e]];
    if (!we) return;   // --peer-device: the other card computes this expert's rows (the whole block leaves)
    const int row = (blockIdx.x * 8 + warp) * RPW + lane / LPR;
    const int sub = lane % LPR;
    const int nb = n_in / 32;
    float acc = 0.f;
    if (row < n_out) {
        const Q40* w = reinterpret_cast<const Q40*>(we) + (size_t) row * nb;   // (a VRAM slot, pinned RAM or nothing: the peer's)
        const Q81* x = reinterpret_cast<const Q81*>(xq) + (size_t) (e / x_div) * nb;
        for (int it = sub; it < 2 * nb; it += LPR) acc += dot_q4_q81(w + (it >> 1), x + (it >> 1), (it & 1) * 2);
    }
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (sub == 0 && row < n_out) y[(size_t) e * n_out + row] = acc;
}

/// gelu(g) * u quantized to q8_1 blocks (llama.cpp's quantize_q8_1: d = amax / 127, the block's sum of the values),
/// rows of n (ld floats apart for g and u).  One warp per 32-value block; grid ceil(rows n / 32 / 8), block 256.
__global__ void k_geglu_q8(const float* g, const float* u, int ld, int n, int rows, uint8_t* out) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nbk = n / 32;
    const int gb = blockIdx.x * 8 + warp;
    if (gb >= rows * nbk) return;
    const int r = gb / nbk, bk = gb % nbk;
    const size_t i = (size_t) r * ld + (size_t) bk * 32 + lane;
    const float a = gelu_t(g[i]) * u[i];
    const float amax = warp_max(fabsf(a));
    const float sum = warp_sum(a);
    const float d = amax / 127.0f;
    const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(a / d);
    Q81* blk = reinterpret_cast<Q81*>(out) + (size_t) r * nbk + bk;
    blk->qs[lane] = qv;
    if (lane == 0) blk->ds = __halves2half2(__float2half(d), __float2half(sum));
}
/// gelu(g) * u as FP16 rows of n (the prompt's down-projection input).
__global__ void k_geglu_f16(const float* g, const float* u, int ld, int n, int64_t rows, __half* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const int64_t r = i / n, j = i % n;
    out[i] = __float2half(gelu_t(g[r * ld + j]) * u[r * ld + j]);
}
/// gelu(g) * u written over g (rows of n, ld apart): the FP32 prompt path's down-projection input.
__global__ void k_geglu_inplace(float* g, const float* u, int ld, int n, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * n) return;
    const int64_t r = i / n, j = i % n;
    g[r * ld + j] = gelu_t(g[r * ld + j]) * u[r * ld + j];
}
__global__ void k_gather_f32(const float* src, const int32_t* tok, int n, float* out) {
    const int r = blockIdx.x;
    const float* s = src + (size_t) tok[r] * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) r * n + i] = s[i];
}
__global__ void k_h2f(const __half* y, float* o, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) o[i] = __half2float(y[i]);
}
__global__ void k_to_f16(const float* x, __half* y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2half(x[i]);
}
/// The prompt's expert inputs sorted by expert: out[r] = fp16(src[tok[r]]), rows of n.  grid (rows), block 256.
__global__ void k_gather_f16(const float* src, const int32_t* tok, int n, __half* out) {
    const int r = blockIdx.x;
    const float* s = src + (size_t) tok[r] * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) r * n + i] = __float2half(s[i]);
}
/// Phase 0 routing counts: cnt[ids[e]] += 1 for every entry (one layer's [n_expert] counters).  Grid-stride, one launch.
__global__ void k_route_hist(const int32_t* ids, int n, unsigned long long* cnt) {
    for (int e = blockIdx.x * blockDim.x + threadIdx.x; e < n; e += gridDim.x * blockDim.x) atomicAdd(&cnt[ids[e]], 1ull);
}
/// Phase 0 routing log: row t's K picks of one layer -> log[(t * n_layer + li) * K ..].
__global__ void k_route_log(const int32_t* ids, int K_, int T, int n_layer, int li, int16_t* log) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * K_) return;
    const int t = i / K_, k = i % K_;
    log[((size_t) t * n_layer + li) * K_ + k] = (int16_t) ids[i];
}
/// Expert offload: decode picks that found their expert in VRAM (hits[0]) of all decode picks (hits[1]).  One block.
__global__ void k_hits(const int32_t* ids, int n, const uint8_t* res, unsigned long long* hits) {
    __shared__ unsigned int h;
    if (threadIdx.x == 0) h = 0;
    __syncthreads();
    for (int e = threadIdx.x; e < n; e += blockDim.x)
        if (res[ids[e]]) atomicAdd(&h, 1u);
    __syncthreads();
    if (threadIdx.x == 0) { atomicAdd(&hits[0], (unsigned long long) h); atomicAdd(&hits[1], (unsigned long long) n); }
}
__global__ void k_count(const int32_t* ids, int n, int32_t* cnt) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < n) atomicAdd(&cnt[ids[e]], 1);
}
__global__ void k_scatter(const int32_t* ids, int n, int K_, int32_t* cur, int32_t* src_tok, int32_t* ent_of) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= n) return;
    const int r = atomicAdd(&cur[ids[e]], 1);
    src_tok[r] = e / K_;
    ent_of[r] = e;
}
/// One expert's down rows into the MoE sum: moe[tok[r]] += w[ent[r]] * rows[r] (an expert holds a token once, and the
/// experts run one after another: no two writers of a row at a time).  grid (n rows), block 256.
__global__ void k_acc_rows(float* moe, const float* rows, const int32_t* tok, const int32_t* ent, const float* w, int n) {
    const int r = blockIdx.x;
    const float wr = w[ent[r]];
    float* dst = moe + (size_t) tok[r] * n;
    const float* src = rows + (size_t) r * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = fmaf(wr, src[i], dst[i]);
}
/// n 32-bit words from src to dst (--peer-device: card B reading card A's memory inside a captured decode graph, where
/// cudaMemcpyPeerAsync is refused).  grid ceil(n / 256), block 256.
__global__ void k_copy_words(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
/// --expert-pool: the CPU pool's rows into the decode batch's parts - entry e's row when miss[e] (the GPU skipped it).
/// grid (n entries), block 256.
__global__ void k_merge_cpu(float* parts, const float* cpu, const int32_t* miss, int n) {
    const int e = blockIdx.x;
    if (!miss[e]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = cpu[(size_t) e * n + i];
}
/// --peer-device without peer access: card B's rows (copied into A's `xp`) into the decode batch's parts - entry e's row
/// when its expert is B's (null in A's table).  grid (n entries), block 256.
__global__ void k_merge_peer(float* parts, const float* xp, const int32_t* ids, const uint8_t* const* tab, int n) {
    const int e = blockIdx.x;
    if (tab[ids[e]]) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) parts[(size_t) e * n + i] = xp[(size_t) e * n + i];
}
__global__ void k_fill(float* x, float v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = v;
}
/// logits = cap tanh(logits / cap), rows of n (ggml: scale 1/cap, tanh, scale cap).
__global__ void k_softcap(float* l, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) l[i] = tanhf(l[i] * (1.0f / cap)) * cap;
}
/// The greedy pick of each logits row (lowest id on ties): stage 1 (grid (kArgBlocks, rows)) and stage 2 (grid (1, rows)).
__global__ void k_argmax(const float* x, int n, int32_t* out, float* pv, int32_t* pi, bool stage2) {
    __shared__ float bv[256];
    __shared__ int bi[256];
    x += (size_t) blockIdx.y * (stage2 ? 0 : n);
    pv += (size_t) blockIdx.y * kArgBlocks;
    pi += (size_t) blockIdx.y * kArgBlocks;
    out += blockIdx.y;
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (stage2) {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (pv[i] > v || (pv[i] == v && pi[i] < id)) { v = pv[i]; id = pi[i]; }
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
            if (x[i] > v) { v = x[i]; id = i; }
    }
    bv[threadIdx.x] = v;
    bi[threadIdx.x] = id;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s];
            const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                bv[threadIdx.x] = ov;
                bi[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (stage2) *out = bi[0];
        else { pv[blockIdx.x] = bv[0]; pi[blockIdx.x] = bi[0]; }
    }
}

unsigned grid1(int64_t n, int b = 256) { return (unsigned) ((n + b - 1) / b); }

/// Sampling on the GPU's side (Phase 2): each logits row's 64 largest values and their ids, sorted, so the host samples
/// from 64 candidates instead of reading the whole row (the host sampler's own candidate set when top_k <= 64).
/// In-place bitonic sort of n = 4096 (value, id) pairs in shared memory, largest first; block 256.
__device__ void bitonic4096(float* v, int* id) {
    constexpr int n = 4096;
    for (int k = 2; k <= n; k <<= 1)
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int l = i ^ j;
                if (l > i) {
                    const bool desc = (i & k) == 0;
                    const bool sw = desc ? (v[i] < v[l] || (v[i] == v[l] && id[i] > id[l])) : (v[i] > v[l] || (v[i] == v[l] && id[i] < id[l]));
                    if (sw) { const float t = v[i]; v[i] = v[l]; v[l] = t; const int u = id[i]; id[i] = id[l]; id[l] = u; }
                }
            }
            __syncthreads();
        }
}
/// Stage 1: block b of row r sorts vocab cells [b * 4096, ...) and keeps its 64 largest.  grid (ceil(n / 4096), rows).
__global__ void __launch_bounds__(256) k_cand1(const float* lg, int n, float* cv, int* ci) {
    __shared__ float v[4096];
    __shared__ int id[4096];
    const int b = blockIdx.x, r = blockIdx.y;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        const int g = b * 4096 + i;
        v[i] = g < n ? lg[(size_t) r * n + g] : -INFINITY;
        id[i] = g < n ? g : 0x7fffffff;
    }
    __syncthreads();
    bitonic4096(v, id);
    if (threadIdx.x < 64) {
        cv[((size_t) r * gridDim.x + b) * 64 + threadIdx.x] = v[threadIdx.x];
        ci[((size_t) r * gridDim.x + b) * 64 + threadIdx.x] = id[threadIdx.x];
    }
}
/// Stage 2: the row's nb x 64 candidates (nb <= 64) merged into its 64 largest.  grid (rows).
__global__ void __launch_bounds__(256) k_cand2(const float* cv, const int* ci, int nb, float* ov, int* oi) {
    __shared__ float v[4096];
    __shared__ int id[4096];
    const int r = blockIdx.x;
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) {
        v[i] = i < nb * 64 ? cv[(size_t) r * nb * 64 + i] : -INFINITY;
        id[i] = i < nb * 64 ? ci[(size_t) r * nb * 64 + i] : 0x7fffffff;
    }
    __syncthreads();
    bitonic4096(v, id);
    if (threadIdx.x < 64) { ov[(size_t) r * 64 + threadIdx.x] = v[threadIdx.x]; oi[(size_t) r * 64 + threadIdx.x] = id[threadIdx.x]; }
}

// ------------------------------------------------------------------------------------------------ the model
/// Phase 5: a card-dependent switch decided per device (a mixed pair must not run one card's choice on the other).  The
/// variable's value: unset / 0 / off: no card; 1 / on: the Pascal cards (compute capability 6.x, where it was measured);
/// all: every card; else a list such as "sm60,sm70": those compute capabilities.
bool card_env(const char* name, int cc) {
    const char* v = std::getenv(name);
    if (!v || !v[0] || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) return false;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0) return cc / 10 == 6;
    if (std::strcmp(v, "all") == 0) return true;
    const std::string list = std::string(",") + v + ",", want = ",sm" + std::to_string(cc) + ",";
    return list.find(want) != std::string::npos;
}
int device_cc(int dev) {
    int a = 0, b = 0;
    CK(cudaDeviceGetAttribute(&a, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&b, cudaDevAttrComputeCapabilityMinor, dev));
    return a * 10 + b;
}

struct Mat {
    const uint8_t* d = nullptr;   // device, GGUF blocks
    int type = -1;
    int n_in = 0, n_out = 0;
    uint64_t bytes = 0;
};

struct Layer {
    bool global = false, has_v = false;
    int hd = 0, hkv = 0;
    float base = 0.f, theta_scale = 0.f;
    const float *attn_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr, *post_attn = nullptr;
    const float *ffn_norm = nullptr, *post1 = nullptr, *pre2 = nullptr, *post2 = nullptr, *postf = nullptr;
    const float *router = nullptr, *rscale = nullptr, *dscale = nullptr;
    float out_scale = 1.f;
    Mat wq, wk, wv, wo, gate, up, down;
    // the routed experts (Q4_0, per expert: gate/up [2 FFE rows][N / 32 blocks], rows [0, FFE) gate; down [N rows][FFE / 32]).
    // The file's copies (mapped) until place_experts puts each expert in a VRAM slot or in pinned RAM; every kernel reads
    // an expert through these tables (the device copies for the decode kernels, the host copies for the prompt's)
    const uint8_t *src_gu = nullptr, *src_dn = nullptr;   // the mapped file
    size_t gu_bytes = 0, dn_bytes = 0;                     // per expert
    std::vector<const uint8_t*> gu_p, dn_p;                // per expert: device-readable addresses
    const uint8_t* const* d_gu_p = nullptr;                // the same tables on the device
    const uint8_t* const* d_dn_p = nullptr;
    std::vector<uint8_t> resident;                         // per expert: 1 in VRAM
    std::vector<const uint8_t*> home;                      // --expert-adapt: every expert's pinned-RAM copy (device-readable)
    std::vector<const uint8_t*> hblob;                     // every expert in pinned RAM, its host address (--expert-pool)
    std::vector<uint8_t*> slot;                            // ... and its VRAM slot, or null
    const uint8_t* d_res = nullptr;                        // the same on the device (hit counting)
};

struct Model {
    int n_layer = 0, N = 0, H = 0, FF = 0, FFE = 0, E = 0, Kx = 0, vocab = 0, swa = 0;
    int hd_g = 0, hd_s = 0, hkv_g = 0, hkv_s = 0, n_global = 0;
    int64_t ctx_train = 0;
    float eps = 1e-6f, softcap = 0.f, base_g = 1e6f, base_s = 1e4f;
    std::vector<Layer> layers;
    const float* out_norm = nullptr;
    const float* rope_freqs = nullptr;
    const uint8_t* embd = nullptr;   // token_embd: the embeddings and the output head
    int embd_type = -1;
    size_t embd_row = 0;
    uint64_t dev_bytes = 0;          // weights on the device (the experts not counted: see exp_bytes)
    uint64_t exp_bytes = 0;          // all routed experts
    int exp_resident = 0;            // experts placed in VRAM (of n_layer x E)
    uint64_t exp_vram = 0, exp_ram = 0;
    size_t n_tensors = 0;
    std::shared_ptr<strata::GgufModel> file;
};

float* upload_f32(const strata::TensorInfo& t, const uint8_t* src) {
    float* d = nullptr;
    CK(cudaMalloc(&d, t.elements() * 4));
    CK(cudaMemcpy(d, src, t.elements() * 4, cudaMemcpyHostToDevice));
    return d;
}

/// Maps every tensor of the file (names, shapes, types checked against the header) and, with `upload`, copies them to
/// the device.  "" or the error.
std::string map_model(const std::string& path, Model& m, bool upload) {
    m.file = std::make_shared<strata::GgufModel>(strata::GgufModel::open(path));
    const strata::GgufModel& gm = *m.file;
    const strata::GgufFile& meta = gm.meta();
    const strata::MetaValue* arch = meta.get("general.architecture");
    if (!arch || strata::model_family_from_arch(arch->s) != strata::ModelFamily::Gemma4)
        return "strata-gemma4 runs Gemma 4 (general.architecture gemma4) files only";
    const std::string p = "gemma4.";
    auto num = [&](const std::string& k, double& v) -> bool {
        const strata::MetaValue* x = meta.get(p + k);
        if (!x || !x->is_num()) return false;
        v = x->num();
        return true;
    };
    double v = 0;
    std::string miss;
    auto need = [&](const char* k) -> double {
        if (!num(k, v)) { miss += std::string(miss.empty() ? "" : ", ") + p + k; return 0; }
        return v;
    };
    m.n_layer = (int) need("block_count");
    m.N = (int) need("embedding_length");
    m.FF = (int) need("feed_forward_length");
    m.FFE = (int) need("expert_feed_forward_length");
    m.E = (int) need("expert_count");
    m.Kx = (int) need("expert_used_count");
    m.H = (int) need("attention.head_count");
    m.hd_g = (int) need("attention.key_length");
    m.hd_s = (int) need("attention.key_length_swa");
    m.swa = (int) need("attention.sliding_window");
    m.eps = (float) need("attention.layer_norm_rms_epsilon");
    m.base_g = (float) need("rope.freq_base");
    m.base_s = (float) need("rope.freq_base_swa");
    m.ctx_train = (int64_t) need("context_length");
    if (num("final_logit_softcapping", v)) m.softcap = (float) v;
    if (!miss.empty()) return "missing " + miss;
    if (num("attention.value_length", v) && (int) v != m.hd_g) return "value_length != key_length";
    if (num("attention.value_length_swa", v) && (int) v != m.hd_s) return "value_length_swa != key_length_swa";
    if (num("attention.shared_kv_layers", v) && v != 0) return "shared KV layers are not supported";
    if (num("embedding_length_per_layer_input", v) && v != 0) return "per-layer embeddings are not supported";
    const strata::MetaValue* pat = meta.get(p + "attention.sliding_window_pattern");
    const strata::MetaValue* hkv = meta.get(p + "attention.head_count_kv");
    if (!pat || pat->items.size() != (size_t) m.n_layer) return "missing gemma4.attention.sliding_window_pattern";
    if (!hkv || hkv->items.size() != (size_t) m.n_layer) return "gemma4.attention.head_count_kv must be per layer";
    // the shapes the kernels take
    if (m.N % 256 != 0 || m.FF % 32 != 0 || m.FFE % 32 != 0 || m.E > 256 || m.Kx > 16 || m.hd_g != 512 ||
        m.hd_s != 256 || m.H % 8 != 0)
        return "a geometry this engine's kernels do not take (n_embd % 256, head dims 512 / 256, <= 256 experts, top-k <= 16)";
    m.layers.resize((size_t) m.n_layer);
    size_t checked = 0;
    auto find = [&](const std::string& name, size_t& s) -> const strata::TensorInfo* {
        const strata::TensorInfo* t = gm.find(name, &s);
        if (t) ++checked;
        return t;
    };
    std::string err;
    auto shape_is = [&](const strata::TensorInfo* t, std::initializer_list<uint64_t> sh) {
        if (t->shape.size() != sh.size()) return false;
        size_t i = 0;
        for (uint64_t d : sh)
            if (t->shape[i++] != d) return false;
        return true;
    };
    auto f32 = [&](const std::string& name, std::initializer_list<uint64_t> sh) -> const float* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        if (!t) { if (err.empty()) err = "missing " + name; return nullptr; }
        if (t->type != 0 || !shape_is(t, sh)) { if (err.empty()) err = name + ": expected F32 of the header's shape"; return nullptr; }
        m.dev_bytes += t->elements() * 4;
        return upload ? upload_f32(*t, gm.shard(s).tensor_data(*t)) : nullptr;
    };
    auto blocks = [&](const std::string& name, std::initializer_list<uint64_t> sh, int want_type, uint64_t& nb,
                      bool host = false) -> const uint8_t* {
        size_t s = 0;
        const strata::TensorInfo* t = find(name, s);
        if (!t) { if (err.empty()) err = "missing " + name; return nullptr; }
        if ((int) t->type != want_type || !shape_is(t, sh)) {
            if (err.empty()) err = name + " is " + t->type_name() + ", which this engine does not take here";
            return nullptr;
        }
        nb = strata::tensor_payload_bytes(*t);
        if (host) {   // (the experts: placed later, from the mapped file)
            m.exp_bytes += nb;
            return gm.shard(s).tensor_data(*t);
        }
        m.dev_bytes += nb;
        if (!upload) return nullptr;
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, nb));
        CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
        return d;
    };
    auto mat = [&](const std::string& name, int n_in, int n_out) -> Mat {
        Mat w;
        w.type = 2;
        w.n_in = n_in;
        w.n_out = n_out;
        w.d = blocks(name, {(uint64_t) n_in, (uint64_t) n_out}, 2, w.bytes);
        return w;
    };
    auto L = [](int l, const char* s) { return "blk." + std::to_string(l) + "." + s; };
    const uint64_t N = (uint64_t) m.N;
    for (int l = 0; l < m.n_layer && err.empty(); ++l) {
        Layer& y = m.layers[(size_t) l];
        y.global = pat->items[(size_t) l].u == 0;   // sliding_window_pattern: true = sliding
        y.hd = y.global ? m.hd_g : m.hd_s;
        y.hkv = (int) hkv->items[(size_t) l].u;
        if (y.hkv <= 0 || m.H % y.hkv != 0 || (m.H / y.hkv) > 8) { err = L(l, "head_count_kv") + " does not divide the 16 query heads"; break; }
        y.base = y.global ? m.base_g : m.base_s;
        y.theta_scale = powf(y.base, -2.0f / (float) y.hd);
        if (y.global) { m.hkv_g = y.hkv; ++m.n_global; } else m.hkv_s = y.hkv;
        const uint64_t nq = (uint64_t) m.H * y.hd, nk = (uint64_t) y.hkv * y.hd;
        y.attn_norm = f32(L(l, "attn_norm.weight"), {N});
        y.wq = mat(L(l, "attn_q.weight"), m.N, (int) nq);
        y.wk = mat(L(l, "attn_k.weight"), m.N, (int) nk);
        {
            size_t s = 0;
            y.has_v = gm.find(L(l, "attn_v.weight"), &s) != nullptr;   // the global layers have none: V = K
            if (y.has_v) y.wv = mat(L(l, "attn_v.weight"), m.N, (int) nk);
        }
        y.q_norm = f32(L(l, "attn_q_norm.weight"), {(uint64_t) y.hd});
        y.k_norm = f32(L(l, "attn_k_norm.weight"), {(uint64_t) y.hd});
        y.wo = mat(L(l, "attn_output.weight"), (int) nq, m.N);
        y.post_attn = f32(L(l, "post_attention_norm.weight"), {N});
        y.ffn_norm = f32(L(l, "ffn_norm.weight"), {N});
        y.gate = mat(L(l, "ffn_gate.weight"), m.N, m.FF);
        y.up = mat(L(l, "ffn_up.weight"), m.N, m.FF);
        y.down = mat(L(l, "ffn_down.weight"), m.FF, m.N);
        y.post1 = f32(L(l, "post_ffw_norm_1.weight"), {N});
        y.pre2 = f32(L(l, "pre_ffw_norm_2.weight"), {N});
        y.post2 = f32(L(l, "post_ffw_norm_2.weight"), {N});
        y.postf = f32(L(l, "post_ffw_norm.weight"), {N});
        y.router = f32(L(l, "ffn_gate_inp.weight"), {N, (uint64_t) m.E});
        y.rscale = f32(L(l, "ffn_gate_inp.scale"), {N});
        y.dscale = f32(L(l, "ffn_down_exps.scale"), {(uint64_t) m.E});
        uint64_t nb = 0;
        y.src_gu = blocks(L(l, "ffn_gate_up_exps.weight"), {N, (uint64_t) (2 * m.FFE), (uint64_t) m.E}, 2, nb, true);
        y.gu_bytes = (size_t) (nb / (uint64_t) m.E);
        y.src_dn = blocks(L(l, "ffn_down_exps.weight"), {(uint64_t) m.FFE, N, (uint64_t) m.E}, 2, nb, true);
        y.dn_bytes = (size_t) (nb / (uint64_t) m.E);
        {
            size_t s = 0;
            const strata::TensorInfo* t = find(L(l, "layer_output_scale.weight"), s);
            if (!t || t->type != 0 || t->elements() != 1) { if (err.empty()) err = "missing " + L(l, "layer_output_scale.weight"); break; }
            std::memcpy(&y.out_scale, gm.shard(s).tensor_data(*t), 4);
            m.dev_bytes += 4;
        }
    }
    if (!err.empty()) return err;
    if (m.hkv_s == 0 || m.n_global == 0) return "expected both sliding and global layers";
    m.out_norm = f32("output_norm.weight", {N});
    m.rope_freqs = f32("rope_freqs.weight", {(uint64_t) (m.hd_g / 2)});
    {
        size_t s = 0;
        const strata::TensorInfo* t = gm.find("output.weight", &s);
        if (t) return "a separate output.weight: this engine takes the tied head (token_embd) only";
        t = find("token_embd.weight", s);
        if (!t) return "missing token_embd.weight";
        if (t->shape.size() != 2 || t->shape[0] != N) return "token_embd.weight: unexpected shape";
        m.embd_type = (int) t->type;
        if (!K::embed_type_supported(m.embd_type) || !K::native_mmvq_supported(m.embd_type))
            return std::string("token_embd.weight is ") + t->type_name() + ", which the embedding / head kernels do not take";
        m.vocab = (int) t->shape[1];
        m.embd_row = K::iq_row_bytes(m.embd_type, (int64_t) N);
        if (m.embd_type == 14) m.embd_row = (size_t) (N / 256) * 210;
        else if (m.embd_type == 8) m.embd_row = (size_t) (N / 32) * 34;
        const uint64_t nb = strata::tensor_payload_bytes(*t);
        m.dev_bytes += nb;
        if (upload) {
            uint8_t* d = nullptr;
            CK(cudaMalloc(&d, nb));
            CK(cudaMemcpy(d, gm.shard(s).tensor_data(*t), nb, cudaMemcpyHostToDevice));
            m.embd = d;
        }
    }
    if (!err.empty()) return err;
    m.n_tensors = checked;
    size_t total = 0;
    for (size_t s = 0; s < gm.size(); ++s) total += gm.shard(s).tensors().size();
    if (checked != total)
        return "the file has " + std::to_string(total) + " tensors, " + std::to_string(checked) + " of them mapped";
    return {};
}

// ------------------------------------------------------------------------------------------------ memory plan
struct Plan {
    uint64_t weights = 0, kv_global = 0, kv_ring = 0, buffers = 0;
};
/// Bytes of one session's K / V: the global layers for ctx cells, the sliding layers' rings.
void kv_bytes(const Model& m, int ctx, uint64_t& g, uint64_t& r, bool q8 = false) {
    g = r = 0;
    for (const Layer& L : m.layers) {
        // K and V per cell: fp16, or --kv int8 (codes and one float scale per KV head)
        const uint64_t per = q8 ? (uint64_t) L.hkv * (L.hd + L.hd / 8) * 2 : (uint64_t) L.hkv * L.hd * 2 * 2;
        if (L.global) g += per * (uint64_t) ctx;
        else r += per * (uint64_t) (m.swa + kRingExtra);
    }
}

}  // namespace

namespace {

// ------------------------------------------------------------------------------------------------ the engine
template <class T> T* dalloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}

bool is_eos(int t) { return t == 1 || t == 106 || t == 50; }   // <eos>, <turn|>, <|tool_response> (llama.cpp's gemma4 EOG set)

struct Engine {
    const Model* m = nullptr;
    cudaStream_t st = nullptr;
    cublasHandle_t blas = nullptr;
    strata::prefill::Gemm gemm;
    int ctx = 32768, tmax = 512, W = 0;
    bool use_graph = true;
    int kvq = 0;              // --kv int8: the K / V caches as int8 codes with a scale per row (opt-in; fp16 default)
    bool slice_keys = !(std::getenv("STRATA_G4_SLICE_KEYS") && std::getenv("STRATA_G4_SLICE_KEYS")[0] == '0');
    int att_f32 = 0;          // STRATA_G4_ATT_F32 (tests), bits: 1 the prompt attention's P V in FP32, 2 its Q K^T in FP32
    uint64_t buf_bytes = 0;   // the engine's own buffers (the plan's "buffers" line)

    // ---- sessions (conversation states): one for --tokens / a single-request server, --batch N keeps N
    struct Ckpt {
        int64_t pos = -1;      // the ring holds positions [pos - W, pos): a request can resume at pos
        uint64_t used = 0;
    };
    struct Sess {
        std::vector<__half*> kc, vc;   // per layer: global [hkv][ctx][hd], sliding [hkv][W][hd]
        __half* ring = nullptr;        // every sliding layer's K and V in one block (checkpoints copy it whole)
        size_t ring_bytes = 0;
        std::vector<int32_t> live;     // the tokens the state holds
        int64_t pos = 0;
        uint64_t used = 0;
        bool active = false;
        cudaGraphExec_t g1 = nullptr;
        std::vector<Ckpt> ck;
        std::vector<void*> ck_host;    // pinned copies of the ring, one per checkpoint slot
    };
    std::vector<Sess> sess;
    int n_sess = 1, cur = 0, ckpt_slots = 2;
    uint64_t use_clock = 0;
    int64_t pos = 0;

    // ---- buffers (T = tmax rows)
    int32_t *tok = nullptr, *pos0 = nullptr, *hpin = nullptr;
    float *x = nullptr, *h = nullptr, *o = nullptr, *h1 = nullptr, *h2 = nullptr, *rin = nullptr, *mlp = nullptr;
    float *qr = nullptr, *kr = nullptr, *vr = nullptr, *q = nullptr, *att = nullptr, *gb = nullptr, *ub = nullptr;
    float *lr = nullptr, *wts = nullptr, *gu = nullptr, *parts = nullptr, *hfin = nullptr, *logits = nullptr;
    // the prompt's experts, one at a time: its rows' inputs (FP16), gate/up, GELU product (FP16) and down rows, and the sum
    __half *ex16 = nullptr, *ea16 = nullptr;
    float *egu = nullptr, *edn = nullptr, *moe = nullptr, *ones = nullptr;
    int32_t *ids = nullptr, *pick = nullptr, *cnt = nullptr, *cur_d = nullptr, *src_tok = nullptr, *ent_of = nullptr;
    int32_t* h_cnt = nullptr;   // pinned
    uint8_t *xq = nullptr, *aq = nullptr;
    __half *x16 = nullptr, *xs16 = nullptr, *a16 = nullptr, *q16 = nullptr, *k16 = nullptr, *v16 = nullptr, *p16 = nullptr;
    float *att_s = nullptr, *pacc = nullptr, *pm = nullptr, *pl = nullptr, *amv = nullptr;
    int32_t* ami = nullptr;
    size_t att_floats = 0;                        // the prompt attention's score budget (one KV head's G query heads)
    __half *gk16 = nullptr, *gv16 = nullptr;      // --kv int8: one global KV head's K / V as FP16 (the prompt GEMMs)
    float *gkf = nullptr, *gvf = nullptr;         // STRATA_G4_ATT_F32: one KV head's K / V as FP32
    int nchunk_g = 0, nchunk_s = 0;
    int stage_rows = 0;   // the sliding layers' prompt staging: window - 1 + tmax rows

    // rows mode (batch windows)
    bool rows_mode = false;
    int32_t *d_rpos = nullptr, *d_rslot = nullptr;
    __half** d_kc_tab = nullptr;   // [layer][n_sess]
    __half** d_vc_tab = nullptr;

    // ---- Phase 4, --peer-device B (docs/GEMMA4_PORT_PLAN.md): a second card holds the experts card A (this engine's
    // device: the dense weights, K / V, the head) does not, and computes their rows.  Each expert has one owner: A's
    // tables hold null for B's experts and B's for A's, so the same kernels skip them.  Decode: B gets the quantized
    // activations and the picks, and writes its experts' down rows into A's `parts` (peer writes), where the layer end
    // sums every row in the single-card order.  A prompt chunk: B gets the rows and the sort, computes its experts' rows
    // into its own buffer and copies each expert's rows into A's staging, and A sums every expert's rows in expert order:
    // the same products (same kernels, same card type) summed in the same order - the single-card logits, bit for bit
    struct Peer {
        int dev = -1, dev_a = 0, cc = 0;
        bool hgemm = false, p2p = true;   // (B's own HGEMM choice; peer access between the cards)
        float* parts_b = nullptr;          // no peer access: B's down rows here, then copied to A's parts_x
        cudaStream_t st = nullptr, cs = nullptr;   // compute; the copies of a prompt chunk's rows to A
        cublasHandle_t blas = nullptr;
        strata::prefill::Gemm gemm;
        cudaEvent_t ev_a = nullptr, ev_b = nullptr;   // (A's: its inputs are ready; B's: its rows are in A)
        std::vector<cudaEvent_t> ev_x;               // per expert: its rows are in B's buffer
        uint8_t *xq = nullptr, *aq = nullptr;
        int32_t *ids = nullptr, *src_tok = nullptr;
        float *gu = nullptr, *h2 = nullptr, *egu = nullptr, *bed = nullptr;
        __half *ex16 = nullptr, *ea16 = nullptr, *y16 = nullptr;
        std::vector<std::vector<uint8_t>> own;              // [layer][expert]: 1 = B's
        std::vector<std::vector<const uint8_t*>> gu_p, dn_p; // B's tables (host copies: the prompt path)
        std::vector<const uint8_t* const*> d_gu_p, d_dn_p;  // ... on B (decode)
        uint64_t buf_bytes = 0, exp_vram = 0;
        int n_exp = 0;
    } pr;
    // ---- Phase 4, --layer-split K: this engine (card A) runs the embedding, layers [0, K) and the head; `next` (card B, its
    // own Model with every dense weight on its card, the experts and K / V of its layers only) runs layers [K, n_layer).
    // After A's layers, B copies A's residual and normed rows (and the positions / rows tables) into its own buffers, runs
    // its layers, and writes its last `heads` final rows into A's; A's head reads them.  The same kernels on the same
    // card type: the single-card logits, bit for bit.  Sessions, positions and checkpoints are A's; B mirrors the session
    // index and saves / restores its own ring at the same positions.
    int l0 = 0, l1 = -1;       // this engine's layers [l0, l1) (l1 = n_layer when -1)
    int dev = 0;               // its CUDA device
    int cc = 0;                // its compute capability (10 major + minor)
    bool p2p = true;           // --layer-split / --peer-device: the two cards reach each other's memory (else staged copies)
    Engine* next = nullptr;
    cudaEvent_t ev_hand = nullptr, ev_back = nullptr, ev_copied = nullptr;
    // A prompt chunk's card-B part on a host thread of its own (card B's expert sort waits for B on the host), so A reads
    // chunk c + 1 while B reads chunk c; A waits only until B has copied its rows.  Anything else that touches B (a decode
    // step, a checkpoint, the chunk that gets logits) waits for the thread to be idle first.  STRATA_G4_SPLIT_SYNC=1: none.
    struct Stage {
        std::mutex mu;
        std::condition_variable cv;
        bool job = false, busy = false, copied = true, started = false, quit = false;
        int T = 0, cur = 0;
        std::thread th;
        int64_t p0 = 0;
    } stg;
    bool pipe = !(std::getenv("STRATA_G4_SPLIT_SYNC") && std::getenv("STRATA_G4_SPLIT_SYNC")[0] == '1');
    bool chunk_async = false;   // process(): this chunk's B part goes to the thread
    void stage_drain() {
        if (!next || !stg.started) return;
        std::unique_lock<std::mutex> lk(stg.mu);
        stg.cv.wait(lk, [&] { return !stg.job && !stg.busy; });
    }
    /// Before A overwrites its rows / positions for the next chunk: B's copies of the last ones are on B's stream (host
    /// side), and A's stream waits for them (ev_copied).
    void stage_wait_copied() {
        if (!next || !stg.started) return;
        {
            std::unique_lock<std::mutex> lk(stg.mu);
            stg.cv.wait(lk, [&] { return stg.copied; });
        }
        CK(cudaStreamWaitEvent(st, next->ev_copied, 0));
    }
    void stage_start() {
        stg.started = true;
        stg.th = std::thread([this] {
            Engine& b = *next;
            CK(cudaSetDevice(b.dev));
            for (;;) {
                int T, c;
                int64_t p0;
                {
                    std::unique_lock<std::mutex> lk(stg.mu);
                    stg.cv.wait(lk, [&] { return stg.job || stg.quit; });
                    if (stg.quit) return;
                    T = stg.T;
                    p0 = stg.p0;
                    c = stg.cur;
                }
                b.cur = c;
                b.rows_mode = false;
                b_copies(T, false);
                CK(cudaEventRecord(b.ev_copied, b.st));
                {
                    std::lock_guard<std::mutex> lk(stg.mu);
                    stg.copied = true;
                }
                stg.cv.notify_all();
                b_layers(T, p0, false);
                CK(cudaEventRecord(b.ev_back, b.st));
                CK(cudaStreamSynchronize(b.st));
                {
                    std::lock_guard<std::mutex> lk(stg.mu);
                    stg.job = false;
                    stg.busy = false;
                }
                stg.cv.notify_all();
            }
        });
    }
    ~Engine() {   // (the stage thread stops before the state it waits on goes)
        if (!stg.started) return;
        stage_drain();
        {
            std::lock_guard<std::mutex> lk(stg.mu);
            stg.quit = true;
        }
        stg.cv.notify_all();
        stg.th.join();
    }
    bool in_layers(int l) const { return l >= l0 && l < (l1 < 0 ? m->n_layer : l1); }
    // ---- Phase 3, --kv-resident N (opt-in): each global layer keeps its newest N cells in a VRAM ring of Wg = N + 8 (the
    // GPU attends over them as a sliding layer over its window), and every cell in pinned RAM blocks of kBS cells, which
    // grow as the session does.  Decode: the CPU attends over the cells before the window (the query copied to the host)
    // while the GPU attends over the ring; the CPU's partial joins the GPU's chunks in k_attn_merge2.  A prompt chunk: one
    // KV head at a time, its cells from RAM and the chunk's new rows in a staging buffer, the prompt attention as before.
    // New cells go to RAM (and the ring) after their step; a ring that does not end where a session continues is rebuilt
    // from RAM.  The sliding layers' rings stay in VRAM.  Not bit-identical (the CPU's sums): measured by KL.
    int kv_res = 0, Wg = 0, nchunk_r = 0;
    static constexpr int kBS = 4096;
    struct GBlocks { std::vector<uint16_t*> k, v; };
    std::vector<std::vector<GBlocks>> gram;   // [session][layer] (global layers)
    std::vector<int64_t> gring_end;           // [session]: the ring holds the cells before this position
    std::vector<std::pair<uint16_t*, uint16_t*>> free_blk;   // RAM blocks no session holds (reused before new ones)
    // ---- --kv-park M (with --kv-resident): up to M idle conversations kept in RAM.  A conversation's VRAM state is its
    // sliding rings (its global ring is rebuilt from RAM), so parking copies the rings to pinned RAM and keeps its RAM
    // blocks, tokens, position and checkpoints; unparking puts them back into a slot.
    struct Parked {
        std::vector<int32_t> live;
        int64_t pos = 0;
        void* ring = nullptr;                 // pinned: the sliding rings
        std::vector<GBlocks> gram;            // [layer]
        std::vector<Ckpt> ck;
        std::vector<void*> ck_host;
        uint64_t used = 0;
    };
    std::vector<Parked> parked;
    int park_max = 0;
    long long parks = 0, unparks = 0, park_drops = 0;
    double park_ms = 0;
    void park_free(Parked& p) {   // its RAM blocks to the free pool, its pinned buffers released
        for (GBlocks& gb : p.gram)
            for (size_t i = 0; i < gb.k.size(); ++i) free_blk.push_back({gb.k[i], gb.v[i]});
        if (p.ring) cudaFreeHost(p.ring);
        for (void* h : p.ck_host)
            if (h) cudaFreeHost(h);
        p = Parked{};
    }
    /// Slot s's conversation into the parked list (the least recently used one dropped when full); the slot is empty after.
    void park(int s) {
        Sess& ss = sess[(size_t) s];
        if (ss.live.empty() || park_max <= 0) return;
        const auto t0 = Clock::now();
        CK(cudaStreamSynchronize(st));
        if ((int) parked.size() >= park_max) {
            size_t lru = 0;
            for (size_t i = 1; i < parked.size(); ++i)
                if (parked[i].used < parked[lru].used) lru = i;
            park_free(parked[lru]);
            parked.erase(parked.begin() + (long) lru);
            ++park_drops;
        }
        Parked p;
        if (cudaMallocHost(&p.ring, ss.ring_bytes) != cudaSuccess) { (void) cudaGetLastError(); return; }
        CK(cudaMemcpy(p.ring, ss.ring, ss.ring_bytes, cudaMemcpyDeviceToHost));
        p.live = std::move(ss.live);
        p.pos = ss.pos;
        p.gram = std::move(gram[(size_t) s]);
        gram[(size_t) s].assign((size_t) m->n_layer, GBlocks{});
        p.ck = std::move(ss.ck);
        p.ck_host = std::move(ss.ck_host);
        p.used = ss.used;
        parked.push_back(std::move(p));
        ss.live.clear();
        ss.ck.clear();
        ss.ck_host.clear();
        ss.pos = 0;
        if (s == cur) pos = 0;
        gring_end[(size_t) s] = -1;
        ++parks;
        park_ms += ms_since(t0);
    }
    /// Parked conversation i into slot s (empty: park it first): rings, blocks, tokens, position and checkpoints back.
    void unpark(int i, int s) {
        Sess& ss = sess[(size_t) s];
        const auto t0 = Clock::now();
        Parked p = std::move(parked[(size_t) i]);
        parked.erase(parked.begin() + i);
        for (GBlocks& gb : gram[(size_t) s])   // (the slot's own blocks, if any, to the pool)
            for (size_t k = 0; k < gb.k.size(); ++k) free_blk.push_back({gb.k[k], gb.v[k]});
        for (void* h : ss.ck_host)
            if (h) cudaFreeHost(h);
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ss.ring, p.ring, ss.ring_bytes, cudaMemcpyHostToDevice));
        cudaFreeHost(p.ring);
        gram[(size_t) s] = std::move(p.gram);
        ss.live = std::move(p.live);
        ss.pos = p.pos;
        ss.ck = std::move(p.ck);
        ss.ck_host = std::move(p.ck_host);
        ss.used = ++use_clock;
        if (s == cur) pos = ss.pos;
        gring_end[(size_t) s] = -1;   // (rebuilt from RAM at its next step)
        ++unparks;
        park_ms += ms_since(t0);
    }
    __half *stK = nullptr, *stV = nullptr, *newK = nullptr, *newV = nullptr;
    float *h_q = nullptr, *h_cp = nullptr, *d_cp = nullptr;   // the query rows on the host; the CPU's partials (acc, m, l)
    cudaEvent_t ev_q = nullptr;
    int64_t rpos[kGemmT] = {};
    int rsess[kGemmT] = {};
    std::vector<float> cscr;
    long long res_cells = 0, res_calls = 0;
    double res_ms = 0, res_wait = 0, res_alloc_ms = 0;
    size_t res_ram = 0;
    int res_threads = 0;
#if defined(STRATA_G4_CPU_POOL)
    strata::kernels::cpu::ExpertPool* res_pool = nullptr;   // (the expert pool's threads when it runs, else its own)
    std::unique_ptr<strata::kernels::cpu::ExpertPool> res_own;
#endif
    bool global_l(int li) const { return m->layers[(size_t) li].global; }
    /// Before a step: RAM blocks for every cell up to `upto` of session s.
    void res_blocks(int s, int64_t upto) {
        const size_t one = (size_t) m->hkv_g * kBS * m->hd_g * 2;
        for (int l = 0; l < m->n_layer; ++l) {
            if (!global_l(l) || !in_layers(l)) continue;
            GBlocks& gb = gram[(size_t) s][(size_t) l];
            while ((int64_t) gb.k.size() * kBS < upto) {
                if (!free_blk.empty()) {   // (a dropped parked conversation's blocks first)
                    gb.k.push_back(free_blk.back().first);
                    gb.v.push_back(free_blk.back().second);
                    free_blk.pop_back();
                    continue;
                }
                const auto t0 = Clock::now();
                void *k = nullptr, *v = nullptr;
                if (cudaHostAlloc(&k, one, cudaHostAllocPortable) != cudaSuccess || cudaHostAlloc(&v, one, cudaHostAllocPortable) != cudaSuccess) {
                    std::fprintf(stderr, "strata-gemma4: --kv-resident: no pinned RAM for %zu more MiB\n", 2 * one >> 20);
                    std::exit(1);
                }
                gb.k.push_back(static_cast<uint16_t*>(k));
                gb.v.push_back(static_cast<uint16_t*>(v));
                res_ram += 2 * one;
                res_alloc_ms += ms_since(t0);
            }
        }
    }
    /// Cells [a, b) of session s, global layer l, head h: copied between RAM and a device row buffer (dev rows at
    /// row(p) = dev + (p - a) * hd, or on the ring: dev + ((p % Wg)) * hd when ring) in either direction.
    void res_copy(int s, int l, int h, int64_t a, int64_t b, __half* dev, bool ring, bool to_dev, bool isv) {
        const int HD = m->hd_g;
        GBlocks& gb = gram[(size_t) s][(size_t) l];
        for (int64_t p = a; p < b;) {
            const int64_t blk = p / kBS, off = p % kBS;
            int64_t n = std::min<int64_t>(b - p, kBS - off);
            if (ring) n = std::min<int64_t>(n, Wg - p % Wg);
            uint16_t* hp = (isv ? gb.v : gb.k)[(size_t) blk] + ((size_t) h * kBS + (size_t) off) * HD;
            __half* dp = dev + (size_t) (ring ? p % Wg : p - a) * HD;
            CK(cudaMemcpyAsync(to_dev ? (void*) dp : (void*) hp, to_dev ? (const void*) hp : (const void*) dp, (size_t) n * HD * 2,
                               to_dev ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost, st));
            p += n;
        }
    }
    /// Session s continues at position p: its RAM blocks cover p + T, its rings hold the kv_res cells before p.
    void res_prepare(int s, int64_t p, int T) {
        res_blocks(s, p + T);
        if (gring_end[(size_t) s] == p) return;
        const int64_t a = std::max<int64_t>(0, p - kv_res);
        for (int l = l0; l < l1; ++l) {
            if (!global_l(l)) continue;
            for (int h = 0; h < m->hkv_g; ++h) {
                res_copy(s, l, h, a, p, sess[(size_t) s].kc[(size_t) l] + (size_t) h * Wg * m->hd_g, true, true, false);
                res_copy(s, l, h, a, p, sess[(size_t) s].vc[(size_t) l] + (size_t) h * Wg * m->hd_g, true, true, true);
            }
        }
        gring_end[(size_t) s] = p;
    }
    /// Decode, global layer li, after its prep: the CPU's partials over the cells before each row's window, into d_cp.
    void res_cpu(int li, int T) {
        const int H = m->H, HD = m->hd_g, HKV = m->hkv_g, G = H / HKV;
        const auto t0 = Clock::now();
        CK(cudaEventSynchronize(ev_q));
        res_wait += ms_since(t0);
        struct Task { int t, kvh; int64_t c0, c1; };
        std::vector<Task> tasks;
        constexpr int64_t kSplit = 2048;
        for (int t = 0; t < T; ++t) {
            const int64_t lo = std::max<int64_t>(0, rpos[t] - kv_res + 1);
            for (int kvh = 0; kvh < HKV; ++kvh)
                for (int64_t c = 0; c < lo; c += kSplit) tasks.push_back({t, kvh, c, std::min(lo, c + kSplit)});
            res_cells += lo * HKV;
        }
        const size_t per = (size_t) G * HD + 2 * G;
        if (cscr.size() < tasks.size() * per) cscr.resize(tasks.size() * per);
        struct Ctx { Engine* e; const std::vector<Task>* tasks; int li; size_t per; } cx{this, &tasks, li, per};
        auto run = [](void* p, int i) {
            Ctx& c = *static_cast<Ctx*>(p);
            const Task& k = (*c.tasks)[(size_t) i];
            Engine& e = *c.e;
            const GBlocks& gb = e.gram[(size_t) e.rsess[k.t]][(size_t) c.li];
            strata::gemma4::CpuAttnRange r;
            r.q = e.h_q + ((size_t) k.t * e.m->H + (size_t) k.kvh * (e.m->H / e.m->hkv_g)) * e.m->hd_g;
            r.kblk = gb.k.data();
            r.vblk = gb.v.data();
            r.c0 = k.c0;
            r.c1 = k.c1;
            r.bs = kBS;
            r.kvh = k.kvh;
            r.hd = e.m->hd_g;
            r.g = e.m->H / e.m->hkv_g;
            float* o = e.cscr.data() + (size_t) i * c.per;
            strata::gemma4::cpu_attn_partial(r, o, o + (size_t) r.g * r.hd, o + (size_t) r.g * r.hd + r.g);
        };
#if defined(STRATA_G4_CPU_POOL)
        if (!tasks.empty()) res_pool->run_range((int) tasks.size(), run, &cx);
#endif
        // every (row, KV head): its tasks combined in order -> the row's heads' partials (m -inf where no cell)
        float* acc = h_cp;
        float* mm = h_cp + (size_t) T * H * HD;
        float* ll = mm + (size_t) T * H;
        for (int t = 0; t < T; ++t)
            for (int kvh = 0; kvh < HKV; ++kvh) {
                float* a = acc + ((size_t) t * H + (size_t) kvh * G) * HD;
                float* m2 = mm + (size_t) t * H + (size_t) kvh * G;
                float* l2 = ll + (size_t) t * H + (size_t) kvh * G;
                for (int g = 0; g < G; ++g) { m2[g] = -INFINITY; l2[g] = 0.f; }
                std::memset(a, 0, sizeof(float) * (size_t) G * HD);
                for (size_t i = 0; i < tasks.size(); ++i)
                    if (tasks[i].t == t && tasks[i].kvh == kvh) {
                        const float* o = cscr.data() + i * per;
                        strata::gemma4::cpu_attn_combine(G, HD, o, o + (size_t) G * HD, o + (size_t) G * HD + G, a, m2, l2);
                    }
            }
        CK(cudaMemcpyAsync(d_cp, h_cp, (size_t) T * H * (HD + 2) * 4, cudaMemcpyHostToDevice, st));
        ++res_calls;
        res_ms += ms_since(t0);
    }
    /// After decode step's global layer li: each row's new cell (ring) to RAM.
    void res_spill_rows(int li, int T) {
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < m->hkv_g; ++h) {
                const int s = rsess[t];
                res_copy(s, li, h, rpos[t], rpos[t] + 1, sess[(size_t) s].kc[(size_t) li] + (size_t) h * Wg * m->hd_g, true, false, false);
                res_copy(s, li, h, rpos[t], rpos[t] + 1, sess[(size_t) s].vc[(size_t) li] + (size_t) h * Wg * m->hd_g, true, false, true);
            }
    }
    /// After a prompt chunk's global layer li (T rows from p0, new cells in newK / newV): to RAM and to the ring.
    void res_spill_chunk(int li, int T, int64_t p0) {
        const int HD = m->hd_g;
        for (int h = 0; h < m->hkv_g; ++h) {
            __half* nk = newK + (size_t) h * tmax * HD;
            __half* nv = newV + (size_t) h * tmax * HD;
            res_copy(cur, li, h, p0, p0 + T, nk, false, false, false);
            res_copy(cur, li, h, p0, p0 + T, nv, false, false, true);
            const int64_t a = std::max<int64_t>(p0, p0 + T - Wg);
            for (int64_t p = a; p < p0 + T;) {   // the chunk's last Wg rows into the ring
                const int64_t n = std::min<int64_t>(p0 + T - p, Wg - p % Wg);
                CK(cudaMemcpyAsync(sess[(size_t) cur].kc[(size_t) li] + ((size_t) h * Wg + (size_t) (p % Wg)) * HD, nk + (size_t) (p - p0) * HD,
                                   (size_t) n * HD * 2, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(sess[(size_t) cur].vc[(size_t) li] + ((size_t) h * Wg + (size_t) (p % Wg)) * HD, nv + (size_t) (p - p0) * HD,
                                   (size_t) n * HD * 2, cudaMemcpyDeviceToDevice, st));
                p += n;
            }
        }
    }
#if defined(STRATA_G4_CPU_POOL)
    // ---- Phase 1c, --expert-pool on (opt-in): the experts in pinned RAM are split between the CPU pool (ggml-cpu's dot,
    // NativeFmt::act_fn 1 = GELU) and the GPU reading them from RAM (--pcie-frac F: that share, spread down the profile's
    // ranking).  Decode: the routing and the experts' input go to the host (ev_route) while the GPU runs the dense FFN and
    // its own experts; the host runs the pool on the CPU's entries, uploads their rows and merges them into `parts`, where
    // the layer end sums every row as before.  Not bit-identical to the all-GPU run (the CPU's dot, Q8_0 activations and
    // GELU in FP32 on the CPU): measured by top-1 and KL.  Decode is eager (host work in every layer).  Prompt chunks
    // stream every expert on the GPU as before.
    struct PoolState {
        std::unique_ptr<strata::kernels::cpu::ExpertPool> pool;
        strata::kernels::cpu::NativeFmt fmt;
        std::vector<std::vector<uint8_t>> cpu;   // [layer][expert]: 1 = the CPU computes it
        int32_t *h_ids = nullptr, *h_miss = nullptr, *d_miss = nullptr;
        float *h_h2 = nullptr, *out = nullptr, *d_out = nullptr;
        uint8_t* acts = nullptr;
        cudaEvent_t ev_route = nullptr;
        std::vector<strata::kernels::cpu::ExpertJobMulti> jobs;
        long long rows_cpu = 0, rows_ram = 0, calls = 0, seen_cpu = 0, seen_ram = 0, seen_calls = 0;
        double ms = 0, ms_wait = 0, seen_ms = 0, seen_wait = 0;
        int threads = 0, n_cpu = 0, n_ram = 0;
    } xpl;
    bool pool_on() const { return xpl.pool != nullptr; }
    /// After the experts are placed: the pool (`threads` CPU threads in all, the host thread one of them) and the split of the
    /// experts in pinned RAM (pcie_frac of them read by the GPU, the rest the CPU's, in `rank` order).  "" or the error.
    std::string pool_init(int threads, double pcie_frac, const std::vector<std::pair<int, int>>& rank) {
        namespace C = strata::kernels::cpu;
        const int L = m->n_layer, E = m->E, N = m->N, FFE = m->FFE, Kx = m->Kx;
        std::string err;
        if (!C::native_experts_available()) return "--expert-pool: this build has no ggml-cpu expert rows";
        if (!C::native_fmt(2, 2, N, FFE, xpl.fmt, err)) return "--expert-pool: " + err;
        xpl.fmt.act_fn = 1;
        const Layer& y0 = m->layers[0];
        if (xpl.fmt.up_off != y0.gu_bytes / 2 || xpl.fmt.down_off != y0.gu_bytes || xpl.fmt.bytes != y0.gu_bytes + y0.dn_bytes)
            return "--expert-pool: the CPU rows' layout is not the placed experts' [gate | up | down]";
        if ((size_t) N > C::kNativeActBytes / 34 * 32 || (size_t) FFE > C::kNativeHBytes / 34 * 32)
            return "--expert-pool: this model's activations do not fit the pool's buffers";
        xpl.cpu.assign((size_t) L, std::vector<uint8_t>((size_t) E, 0));
        int j = 0;
        const double c = 1.0 - std::min(1.0, std::max(0.0, pcie_frac));   // the CPU's share
        for (const auto& pr2 : rank) {
            const Layer& y = m->layers[(size_t) pr2.first];
            if (y.resident[(size_t) pr2.second] || !y.hblob[(size_t) pr2.second]) continue;
            const bool on_cpu = std::floor((j + 1) * c) > std::floor(j * c);
            ++j;
            xpl.cpu[(size_t) pr2.first][(size_t) pr2.second] = on_cpu ? 1 : 0;
            (on_cpu ? xpl.n_cpu : xpl.n_ram) += 1;
        }
        // the decode tables: the CPU's experts null (the GPU kernels skip them); the prompt keeps reading them from RAM
        for (int l = 0; l < L; ++l) {
            Layer& y = const_cast<Layer&>(m->layers[(size_t) l]);
            std::vector<const uint8_t*> g = y.gu_p, d = y.dn_p;
            for (int e = 0; e < E; ++e)
                if (xpl.cpu[(size_t) l][(size_t) e]) g[(size_t) e] = d[(size_t) e] = nullptr;
            CK(cudaMemcpy(const_cast<const uint8_t**>(y.d_gu_p), g.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(const_cast<const uint8_t**>(y.d_dn_p), d.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
        }
        const size_t ne = (size_t) kGemmT * Kx;
        CK(cudaMallocHost(&xpl.h_ids, ne * 4));
        CK(cudaMallocHost(&xpl.h_miss, ne * 4));
        CK(cudaMallocHost(&xpl.h_h2, (size_t) kGemmT * N * 4));
        CK(cudaMallocHost(&xpl.out, ne * N * 4));
        xpl.acts = static_cast<uint8_t*>(std::malloc((size_t) kGemmT * C::kNativeActBytes));
        xpl.d_out = dalloc<float>(ne * N);
        xpl.d_miss = dalloc<int32_t>(ne);
        CK(cudaEventCreateWithFlags(&xpl.ev_route, cudaEventDisableTiming));
        xpl.threads = std::max(1, threads);
        xpl.pool = std::make_unique<C::ExpertPool>(xpl.threads - 1, true, true);
        use_graph = false;   // (host work in every decode layer)
        return {};
    }
    /// Decode, layer li, T rows, after the GPU's experts are queued: the CPU's entries on the pool, merged into parts.
    void pool_layer(int li, int T) {
        namespace C = strata::kernels::cpu;
        const int N = m->N, Kx = m->Kx, n_ent = T * Kx;
        const Layer& L = m->layers[(size_t) li];
        const auto t0 = Clock::now();
        CK(cudaEventSynchronize(xpl.ev_route));   // the routing and the experts' input are on the host
        xpl.ms_wait += ms_since(t0);
        xpl.jobs.clear();
        bool quantized[kGemmT] = {};
        int open[256];
        std::fill(std::begin(open), std::end(open), -1);
        int n_cpu = 0;
        const std::vector<uint8_t>& own = xpl.cpu[(size_t) li];
        for (int e = 0; e < n_ent; ++e) {
            const int x = xpl.h_ids[e];
            const bool miss = own[(size_t) x] != 0;
            xpl.h_miss[e] = miss ? 1 : 0;
            if (!miss) {
                if (!L.resident[(size_t) x]) ++xpl.rows_ram;
                continue;
            }
            ++n_cpu;
            const int t = e / Kx;
            if (!quantized[t]) {
                C::native_quant_act(xpl.fmt, xpl.h_h2 + (size_t) t * N, xpl.acts + (size_t) t * C::kNativeActBytes);
                quantized[t] = true;
            }
            int& o = open[x];
            if (o < 0 || xpl.jobs[(size_t) o].nt == C::MAXT) {
                C::ExpertJobMulti jb;
                jb.blob = L.hblob[(size_t) x];
                xpl.jobs.push_back(jb);
                o = (int) xpl.jobs.size() - 1;
            }
            C::ExpertJobMulti& jb = xpl.jobs[(size_t) o];
            jb.nact[jb.nt] = xpl.acts + (size_t) t * C::kNativeActBytes;
            jb.out[jb.nt] = xpl.out + (size_t) e * N;
            ++jb.nt;
        }
        if (!xpl.jobs.empty()) xpl.pool->run_split_multi_native(xpl.fmt, xpl.jobs.data(), (int) xpl.jobs.size());
        xpl.rows_cpu += n_cpu;
        ++xpl.calls;
        xpl.ms += ms_since(t0);
        if (n_cpu == 0) return;
        CK(cudaMemcpyAsync(xpl.d_out, xpl.out, (size_t) n_ent * N * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(xpl.d_miss, xpl.h_miss, (size_t) n_ent * 4, cudaMemcpyHostToDevice, st));
        k_merge_cpu<<<n_ent, 256, 0, st>>>(parts, xpl.d_out, xpl.d_miss, N);
    }
#else
    bool pool_on() const { return false; }
#endif
    float* parts_x = nullptr;   // A: card B's decode rows when the cards have no peer access (merged into parts)
    float* bst = nullptr;     // A: a prompt chunk's expert rows by sorted entry (B's copied in), then summed in expert order
    uint8_t* xq2 = nullptr;   // A: a decode step's expert inputs (quantized before the dense FFN, which B overlaps)
    bool peer_on() const { return pr.dev >= 0; }
    struct OnDev {   // cudaSetDevice(d) for a scope
        int prev = 0;
        explicit OnDev(int d) { CK(cudaGetDevice(&prev)); CK(cudaSetDevice(d)); }
        ~OnDev() { cudaSetDevice(prev); }
    };
    /// After init: card B (CUDA device `dev`) with its own stream, cuBLAS and buffers, peer access to A.  "" or the error.
    std::string peer_init(int dev) {
        CK(cudaGetDevice(&pr.dev_a));
        int n = 0;
        CK(cudaGetDeviceCount(&n));
        if (dev < 0 || dev >= n || dev == pr.dev_a) return "--peer-device " + std::to_string(dev) + ": not another CUDA device of this process";
        int ok = 0;
        CK(cudaDeviceCanAccessPeer(&ok, dev, pr.dev_a));
        pr.p2p = ok != 0 && !std::getenv("STRATA_G4_NO_P2P");   // (Phase 5: without it, B's rows reach A through staged peer copies;
                                                                // decode without graphs.  STRATA_G4_NO_P2P=1, tests: that path on any pair)
        pr.cc = device_cc(dev);
        pr.hgemm = card_env("STRATA_G4_HGEMM", pr.cc);   // (B's own card)
        if (sgemm) return "--peer-device does not take STRATA_G4_SGEMM";
        const size_t T = (size_t) tmax, N = (size_t) m->N, Kx = (size_t) m->Kx, FFE = (size_t) m->FFE;
        // A: the staging of a prompt chunk's expert rows, and the decode step's expert inputs
        bst = dalloc<float>(T * Kx * N);
        xq2 = dalloc<uint8_t>(K::native_q8_1_bytes(m->N, 1) * kGemmT);
        if (!pr.p2p) {
            parts_x = dalloc<float>((size_t) kGemmT * Kx * N);
            use_graph = false;
        }
        CK(cudaEventCreateWithFlags(&pr.ev_a, cudaEventDisableTiming));
        OnDev on(dev);
        pr.dev = dev;
        size_t fr0 = 0, tot = 0;
        CK(cudaMemGetInfo(&fr0, &tot));
        if (pr.p2p) {
            const cudaError_t pe = cudaDeviceEnablePeerAccess(pr.dev_a, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) return std::string("peer access: ") + cudaGetErrorString(pe);
            (void) cudaGetLastError();
        }
        CK(cudaStreamCreateWithFlags(&pr.st, cudaStreamNonBlocking));
        CK(cudaStreamCreateWithFlags(&pr.cs, cudaStreamNonBlocking));
        CB(cublasCreate(&pr.blas));
        CB(cublasSetStream(pr.blas, pr.st));
        CK(cudaEventCreateWithFlags(&pr.ev_b, cudaEventDisableTiming));
        pr.ev_x.resize((size_t) m->E);
        for (cudaEvent_t& e : pr.ev_x) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        pr.xq = dalloc<uint8_t>(K::native_q8_1_bytes(m->N, 1) * kGemmT);
        pr.aq = dalloc<uint8_t>(K::native_q8_1_bytes(m->FFE, 1) * kGemmT * Kx);
        pr.ids = dalloc<int32_t>(T * Kx);
        pr.src_tok = dalloc<int32_t>(T * Kx);
        pr.gu = dalloc<float>((size_t) kGemmT * Kx * 2 * FFE);
        pr.h2 = dalloc<float>(T * N);
        pr.ex16 = dalloc<__half>(T * N);
        pr.egu = dalloc<float>(T * 2 * FFE);
        pr.ea16 = dalloc<__half>(T * FFE);
        pr.bed = dalloc<float>(T * Kx * N);
        if (pr.hgemm) pr.y16 = dalloc<__half>(T * std::max(N, 2 * FFE));
        if (!pr.p2p) pr.parts_b = dalloc<float>((size_t) kGemmT * Kx * N);
        std::string gerr;
        if (!pr.gemm.init(pr.st, (int64_t) (2 * FFE * N), gerr)) return gerr;
        CK(cudaDeviceSynchronize());
        size_t fr1 = 0;
        CK(cudaMemGetInfo(&fr1, &tot));
        pr.buf_bytes = fr0 > fr1 ? (uint64_t) (fr0 - fr1) : 0;
        return {};
    }
    /// Decode, layer li, T rows: B's experts (after A's ev_a: xq2 and ids are ready) into A's parts; ev_b when done.
    void peer_decode(int li, int T) {
        OnDev on(pr.dev);
        const int N = m->N, FFE = m->FFE, Kx = m->Kx, n_ent = T * Kx;
        CK(cudaStreamWaitEvent(pr.st, pr.ev_a, 0));
        const int64_t wq = (int64_t) (K::native_q8_1_bytes(N, 1) * (size_t) T / 4);   // (q8_1 rows: 36-byte blocks)
        if (pr.p2p) {
            k_copy_words<<<grid1(wq), 256, 0, pr.st>>>(reinterpret_cast<const uint32_t*>(xq2), reinterpret_cast<uint32_t*>(pr.xq), wq);
            k_copy_words<<<grid1(n_ent), 256, 0, pr.st>>>(reinterpret_cast<const uint32_t*>(ids), reinterpret_cast<uint32_t*>(pr.ids), n_ent);
        } else {   // (no peer access: staged copies, outside a graph)
            CK(cudaMemcpyPeerAsync(pr.xq, pr.dev, xq2, pr.dev_a, (size_t) wq * 4, pr.st));
            CK(cudaMemcpyPeerAsync(pr.ids, pr.dev, ids, pr.dev_a, (size_t) n_ent * 4, pr.st));
        }
        k_q4_ids<32><<<dim3((2 * FFE + 7) / 8, n_ent), 256, 0, pr.st>>>(pr.d_gu_p[(size_t) li], N, 2 * FFE, pr.ids, Kx, pr.xq, pr.gu);
        k_geglu_q8<<<grid1((int64_t) n_ent * (FFE / 32), 8), 256, 0, pr.st>>>(pr.gu, pr.gu + FFE, 2 * FFE, FFE, n_ent, pr.aq);
        k_q4_ids<8><<<dim3((N + 31) / 32, n_ent), 256, 0, pr.st>>>(pr.d_dn_p[(size_t) li], FFE, N, pr.ids, 1, pr.aq,
                                                                    pr.p2p ? parts : pr.parts_b);
        if (!pr.p2p) CK(cudaMemcpyPeerAsync(parts_x, pr.dev_a, pr.parts_b, pr.dev, (size_t) n_ent * N * 4, pr.st));
        CK(cudaEventRecord(pr.ev_b, pr.st));
    }
    /// A prompt chunk, layer li, T rows: B's experts (after ev_a: h2 and the sort are ready; cnt / off on the host), each
    /// expert's rows into B's buffer at its sorted offset and copied to A's staging there; ev_b when the last copy is done.
    void peer_prompt(int li, int T, const int32_t* cntv, const int32_t* off) {
        OnDev on(pr.dev);
        const int N = m->N, FFE = m->FFE, n_ent = T * m->Kx;
        CK(cudaStreamWaitEvent(pr.st, pr.ev_a, 0));
        CK(cudaMemcpyPeerAsync(pr.h2, pr.dev, h2, pr.dev_a, (size_t) T * N * 4, pr.st));
        CK(cudaMemcpyPeerAsync(pr.src_tok, pr.dev, src_tok, pr.dev_a, (size_t) n_ent * 4, pr.st));
        const std::vector<uint8_t>& own = pr.own[(size_t) li];
        for (int e = 0; e < m->E; ++e) {
            const int c = cntv[e];
            if (c == 0 || !own[(size_t) e]) continue;
            float* rows = pr.bed + (size_t) off[e] * N;
            k_gather_f16<<<c, 256, 0, pr.st>>>(pr.h2, pr.src_tok + off[e], N, pr.ex16);
            pg_on(pr.gemm, pr.blas, pr.st, pr.y16, pr.hgemm, 2, pr.gu_p[(size_t) li][(size_t) e], 2 * FFE, N, pr.ex16, pr.egu, c);
            k_geglu_f16<<<grid1((int64_t) c * FFE), 256, 0, pr.st>>>(pr.egu, pr.egu + FFE, 2 * FFE, FFE, c, pr.ea16);
            pg_on(pr.gemm, pr.blas, pr.st, pr.y16, pr.hgemm, 2, pr.dn_p[(size_t) li][(size_t) e], N, FFE, pr.ea16, rows, c);
            CK(cudaEventRecord(pr.ev_x[(size_t) e], pr.st));
            CK(cudaStreamWaitEvent(pr.cs, pr.ev_x[(size_t) e], 0));
            CK(cudaMemcpyPeerAsync(bst + (size_t) off[e] * N, pr.dev_a, rows, pr.dev, (size_t) c * N * 4, pr.cs));
        }
        CK(cudaEventRecord(pr.ev_b, pr.st));   // (the copy stream after B's last product too, then ev_b at its end)
        CK(cudaStreamWaitEvent(pr.cs, pr.ev_b, 0));
        CK(cudaEventRecord(pr.ev_b, pr.cs));
    }

    void init(const Model& model, int ctx_, int tmax_, int n_sessions) {
        m = &model;
        ctx = ctx_;
        tmax = std::max(tmax_, kGemmT + 1);
        n_sess = std::max(1, n_sessions);
        W = m->swa + kRingExtra;
        const size_t T = (size_t) tmax, N = (size_t) m->N, Kx = (size_t) m->Kx;
        const size_t NQ = (size_t) m->H * m->hd_g;
        const size_t NK = (size_t) std::max(m->hkv_s * m->hd_s, m->hkv_g * m->hd_g);
        size_t fr0 = 0, tot = 0;
        CK(cudaGetDevice(&dev));
        cc = device_cc(dev);
        hgemm = card_env("STRATA_G4_HGEMM", cc);   // (Phase 5: per card)
        sgemm = card_env("STRATA_G4_SGEMM", cc);
        if (l1 < 0) l1 = m->n_layer;
        CK(cudaMemGetInfo(&fr0, &tot));
        CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ev_hand, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_back, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ev_copied, cudaEventDisableTiming));
        CB(cublasCreate(&blas));
        CB(cublasSetStream(blas, st));
        tok = dalloc<int32_t>(T);
        pos0 = dalloc<int32_t>(1);
        CK(cudaMallocHost(&hpin, 1024 * 4));   // [0, 64): small values (process, greedy, step_rows); [512, 768): expert offsets
        CK(cudaMallocHost(&h_cnt, 256 * 4));
        x = dalloc<float>(T * N); h = dalloc<float>(T * N); o = dalloc<float>(T * N); h1 = dalloc<float>(T * N);
        h2 = dalloc<float>(T * N);
        // one buffer for the attention output's projection, the router's input and the dense FFN's output (each dead
        // before the next is written: the router runs before the dense FFN), and the final norm writes where h is
        rin = o;
        mlp = o;
        hfin = h;
        qr = dalloc<float>(T * NQ); kr = dalloc<float>(T * NK); vr = dalloc<float>(T * NK);
        q = qr;   // k_attn_prep writes each q head where it read it
        att = dalloc<float>(T * NQ);
        gb = dalloc<float>(T * m->FF); ub = dalloc<float>(T * m->FF);
        lr = dalloc<float>(T * m->E); wts = dalloc<float>(T * Kx); ids = dalloc<int32_t>(T * Kx);

        cnt = dalloc<int32_t>(256); cur_d = dalloc<int32_t>(256);
        src_tok = dalloc<int32_t>(T * Kx); ent_of = dalloc<int32_t>(T * Kx);
        logits = dalloc<float>((size_t) kGemmT * m->vocab); pick = dalloc<int32_t>(kGemmT);
        amv = dalloc<float>((size_t) kGemmT * kArgBlocks); ami = dalloc<int32_t>((size_t) kGemmT * kArgBlocks);
        const int max_in = (int) std::max<size_t>({NQ, (size_t) m->FF, N});
        xq = dalloc<uint8_t>(K::native_q8_1_bytes(max_in, 1) * kGemmT);
        aq = dalloc<uint8_t>(K::native_q8_1_bytes(m->FFE, 1) * kGemmT * Kx);
        x16 = dalloc<__half>(T * (size_t) max_in);

        q16 = dalloc<__half>(T * NQ);
        stage_rows = m->swa - 1 + tmax;
        k16 = dalloc<__half>((size_t) m->hkv_s * stage_rows * m->hd_s);
        v16 = dalloc<__half>((size_t) m->hkv_s * stage_rows * m->hd_s);
        nchunk_g = (ctx + kChunkG - 1) / kChunkG;
        if (kv_res > 0) {   // --kv-resident: the global layers' rings, their chunks and the CPU's slot
            Wg = kv_res + kGemmT;
            nchunk_r = (Wg + kChunkG - 1) / kChunkG + 1;
        }
        nchunk_s = (m->swa + kChunkS - 1) / kChunkS;
        {
            // one region for two phases of a layer that never overlap: the attention (a prompt chunk's scores and FP16
            // probabilities, or a decode batch's split-K partials) and then the experts (a prompt chunk's gate/up and
            // down rows and their FP16 inputs, or a decode batch's)
            auto al = [](size_t b) { return (b + 255) / 256 * 256; };
            const size_t FFE = (size_t) m->FFE;
            const size_t prow = (size_t) kGemmT * m->H * std::max({nchunk_g, nchunk_s, nchunk_r});
            const size_t dec_b = al(prow * m->hd_g * 4) + 2 * al(prow * 4);
            const int G = m->H / m->hkv_g;
            // the prompt attention's scores (fp32) and probabilities (fp16) for one KV head's query heads at a time:
            // 16 M values (96 MB), at least one query row of the whole context
            att_floats = std::max<size_t>((size_t) G * ((ctx + 7) / 8 * 8), (size_t) 16 << 20);
            if (const char* v = std::getenv("STRATA_G4_ATT_MB")) att_floats = std::max<size_t>((size_t) G * ((ctx + 7) / 8 * 8), (size_t) std::atoi(v) * 1048576 / 6);
            const size_t att_b = al(att_floats * 4) + al(att_floats * 2);
            uint8_t* arena = dalloc<uint8_t>(std::max(dec_b, att_b));
            att_s = reinterpret_cast<float*>(arena);
            p16 = reinterpret_cast<__half*>(arena + al(att_floats * 4));
            pacc = reinterpret_cast<float*>(arena);
            pm = reinterpret_cast<float*>(arena + al(prow * m->hd_g * 4));
            pl = reinterpret_cast<float*>(arena + al(prow * m->hd_g * 4) + al(prow * 4));
            // a decode batch's experts (kGemmT tokens x top-k entries)
            gu = dalloc<float>((size_t) kGemmT * Kx * 2 * FFE);
            parts = dalloc<float>((size_t) kGemmT * Kx * N);
            // a prompt chunk's experts, one at a time (an expert takes at most one row per token)
            ex16 = dalloc<__half>(T * N);
            egu = dalloc<float>(T * 2 * FFE);
            ea16 = dalloc<__half>(T * FFE);
            edn = dalloc<float>(T * N);
            moe = dalloc<float>(T * N);
            ones = dalloc<float>(T);
            k_fill<<<grid1((int64_t) T), 256>>>(ones, 1.0f, (int) T);
            CK(cudaDeviceSynchronize());
        }
        if (sgemm) wf32 = dalloc<float>(kWf32);
        if (hgemm) y16 = dalloc<__half>(T * NQ);
        if (kvq) {
            gk16 = dalloc<__half>((size_t) ctx * m->hd_g);
            gv16 = dalloc<__half>((size_t) ctx * m->hd_g);
        }
        if (att_f32 & 2) gkf = dalloc<float>((size_t) std::max(ctx, stage_rows) * m->hd_g);
        if (att_f32 & 1) gvf = dalloc<float>((size_t) std::max(ctx, stage_rows) * m->hd_g);
        d_rpos = dalloc<int32_t>(kGemmT);
        d_rslot = dalloc<int32_t>(kGemmT);
        // the prompt GEMMs' dequant scratch: the largest dense matrix (attn_q / attn_output of a global layer)
        std::string gerr;
        const int64_t big = (int64_t) NQ * N;
        if (!gemm.init(st, big, gerr)) {
            std::fprintf(stderr, "strata-gemma4: %s\n", gerr.c_str());
            std::exit(1);
        }
        // sessions
        sess.resize((size_t) n_sess);
        std::vector<__half*> ktab((size_t) m->n_layer * n_sess), vtab((size_t) m->n_layer * n_sess);
        for (int s = 0; s < n_sess; ++s) {
            Sess& ss = sess[(size_t) s];
            ss.kc.assign((size_t) m->n_layer, nullptr);
            ss.vc.assign((size_t) m->n_layer, nullptr);
            // bytes of one layer's K (or V) block for n cells: fp16, or int8 codes then one float scale per row
            auto blk = [&](const Layer& L, size_t n) {
                const size_t rows = (size_t) L.hkv * n;
                return kvq ? (rows * L.hd + rows * (L.hd / 32) * 4 + 255) / 256 * 256 : rows * L.hd * 2;
            };
            size_t ring = 0;
            for (int l = 0; l < m->n_layer; ++l)
                if (!m->layers[(size_t) l].global && in_layers(l)) ring += 2 * blk(m->layers[(size_t) l], (size_t) W);
            uint8_t* rb = dalloc<uint8_t>(ring);
            ss.ring = reinterpret_cast<__half*>(rb);
            ss.ring_bytes = ring;
            size_t off = 0;
            for (int l = 0; l < m->n_layer; ++l) {
                const Layer& L = m->layers[(size_t) l];
                if (!in_layers(l)) {   // (--layer-split: the other card's layer)
                } else if (L.global) {
                    const size_t gc = kv_res > 0 ? (size_t) Wg : (size_t) ctx;   // (--kv-resident: the ring)
                    ss.kc[(size_t) l] = reinterpret_cast<__half*>(dalloc<uint8_t>(blk(L, gc)));
                    ss.vc[(size_t) l] = reinterpret_cast<__half*>(dalloc<uint8_t>(blk(L, gc)));
                } else {
                    ss.kc[(size_t) l] = reinterpret_cast<__half*>(rb + off);
                    off += blk(L, (size_t) W);
                    ss.vc[(size_t) l] = reinterpret_cast<__half*>(rb + off);
                    off += blk(L, (size_t) W);
                }
                ktab[(size_t) l * n_sess + s] = ss.kc[(size_t) l];
                vtab[(size_t) l * n_sess + s] = ss.vc[(size_t) l];
            }
        }
        if (kv_res > 0) {
            gram.assign((size_t) n_sess, std::vector<GBlocks>((size_t) m->n_layer));
            gring_end.assign((size_t) n_sess, 0);
            stK = dalloc<__half>((size_t) ctx * m->hd_g);
            stV = dalloc<__half>((size_t) ctx * m->hd_g);
            newK = dalloc<__half>((size_t) m->hkv_g * tmax * m->hd_g);
            newV = dalloc<__half>((size_t) m->hkv_g * tmax * m->hd_g);
            CK(cudaMallocHost(&h_q, (size_t) kGemmT * m->H * m->hd_g * 4));
            CK(cudaMallocHost(&h_cp, (size_t) kGemmT * m->H * (m->hd_g + 2) * 4));
            d_cp = dalloc<float>((size_t) kGemmT * m->H * (m->hd_g + 2));
            CK(cudaEventCreateWithFlags(&ev_q, cudaEventDisableTiming));
        }
        d_kc_tab = dalloc<__half*>(ktab.size());
        d_vc_tab = dalloc<__half*>(vtab.size());
        CK(cudaMemcpy(d_kc_tab, ktab.data(), ktab.size() * sizeof(__half*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc_tab, vtab.data(), vtab.size() * sizeof(__half*), cudaMemcpyHostToDevice));
        size_t fr1 = 0;
        CK(cudaMemGetInfo(&fr1, &tot));
        buf_bytes = fr0 > fr1 ? (uint64_t) (fr0 - fr1) : 0;
        select(0);
    }

    void select(int i) {
        sess[(size_t) cur].pos = pos;
        cur = i;
        pos = sess[(size_t) cur].pos;
        sess[(size_t) cur].used = ++use_clock;
    }
    void reset() { pos = 0; }

    // ---- decode-path products (T <= kGemmT rows): q8_1 activations, the native MMVQ in batches of 8 columns
    void quant(const float* xin, int n, int T, uint8_t* qdst) { K::native_quantize_q8_1(xin, qdst, n * T, 1, st); }
    void mmv(const Mat& w, const uint8_t* qx, float* out, int T) {
        const size_t qb = K::native_q8_1_bytes(w.n_in, 1);
        for (int c0 = 0; c0 < T; c0 += 8) {
            const int nc = std::min(8, T - c0);
            K::native_mmvq(w.type, w.d, qx + (size_t) c0 * qb, out + (size_t) c0 * w.n_out, w.n_in, w.n_out, nc, st);
        }
    }
    // ---- prompt-path products: FP16 activations, the GGUF blocks dequantized
    void to16(const float* xin, int64_t n, __half* dst) { k_to_f16<<<grid1(n), 256, 0, st>>>(xin, dst, n); }
    // STRATA_G4_HGEMM=1 (opt-in): a prompt's dense and expert products with FP16 sums (cuBLAS CUBLAS_COMPUTE_16F, twice
    // the FP32-sum rate on a P100), the arithmetic llama.cpp's cuBLAS path takes for quantized weights on cards with fast
    // FP16 (ggml-cuda.cu ggml_cuda_mul_mat_cublas); the attention keeps FP32 sums.  The result (FP16) is widened to FP32.
    bool hgemm = false;   // (init: card_switch STRATA_G4_HGEMM for this engine's card)
    __half* y16 = nullptr;   // T x the widest product
    void pg(int type, const void* W, int n_out, int n_in, const __half* x, float* out, int T) {
        pg_on(gemm, blas, st, y16, hgemm, type, W, n_out, n_in, x, out, T);
    }
    // (the same product on any card's stream, cuBLAS handle, Gemm and FP16 result rows: --peer-device runs it on card B)
    void pg_on(strata::prefill::Gemm& g, cublasHandle_t bh, cudaStream_t s, __half* y16x, bool hg, int type, const void* W, int n_out,
               int n_in, const __half* x, float* out, int T) {
        if (!hg) {
            g.native(reinterpret_cast<const uint16_t*>(x), type, W, out, T, n_out, n_in);
            return;
        }
        __half* wh = reinterpret_cast<__half*>(g.scratch());
        strata::kernels::dequant_f16(type, W, 0, n_out, n_in, reinterpret_cast<uint16_t*>(wh), s);
        const __half one = __float2half(1.0f), zero = __float2half(0.0f);
        CB(cublasGemmEx(bh, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &one, wh, CUDA_R_16F, n_in, x, CUDA_R_16F, n_in,
                        &zero, y16x, CUDA_R_16F, n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT));
        k_h2f<<<grid1((int64_t) T * n_out), 256, 0, s>>>(y16x, out, (int64_t) T * n_out);
    }
    void gmm(const Mat& w, const __half* xin, float* out, int T) { pg(w.type, w.d, w.n_out, w.n_in, xin, out, T); }
    // STRATA_G4_SGEMM=1: the prompt's products in FP32 - the GGUF blocks dequantized to FP32 (in row slices of at most
    // kWf32 values), the activations as they are (FP32), cublasSgemm (Pascal's fast GEMM: cuBLAS takes slow Maxwell
    // kernels for FP16 operands there, see prefill/gemm.cu's STRATA_DENSE_F32 note)
    bool sgemm = false;   // (init: card_switch STRATA_G4_SGEMM for this engine's card)
    static constexpr size_t kWf32 = (size_t) 8 << 20;
    float* wf32 = nullptr;
    void sgmm(int type, const void* W, int n_out, int n_in, const float* x, int ldx, float* out, int T) {
        const int rows = (int) std::min<size_t>((size_t) n_out, kWf32 / (size_t) n_in);
        const float one = 1.0f, zero = 0.0f;
        for (int r0 = 0; r0 < n_out; r0 += rows) {
            const int n = std::min(rows, n_out - r0);
            strata::kernels::dequant_f32(type, W, r0, n, n_in, wf32, st);
            CB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, n, T, n_in, &one, wf32, n_in, x, ldx, &zero, out + r0, n_out));
        }
    }
    void gmm32(const Mat& w, const float* x, float* out, int T) { sgmm(w.type, w.d, w.n_out, w.n_in, x, w.n_in, out, T); }

    /// Attention of layer li for T rows (positions p0 ..): q (normed, roped) -> att.
    void attention(int li, int T, int64_t p0, bool graph_mode, int stage_lo) {
        const Layer& L = m->layers[(size_t) li];
        Sess& ss = sess[(size_t) cur];
        const int H = m->H, HD = L.hd, HKV = L.hkv, G = H / HKV;
        const int win = L.global ? 0 : m->swa;
        if (T <= kGemmT) {
            RowSel rs;
            if (rows_mode) {
                rs.pos = d_rpos;
                rs.slot = d_rslot;
                rs.kc = d_kc_tab + (size_t) li * n_sess;
                rs.vc = d_vc_tab + (size_t) li * n_sess;
            }
            const __half* kc = rows_mode ? nullptr : ss.kc[(size_t) li];
            const __half* vc = rows_mode ? nullptr : ss.vc[(size_t) li];
            const int ncell = L.global ? ctx : W;
            if (L.global && kv_res > 0) {   // --kv-resident: the ring on the GPU, the cells before it on the CPU, merged
                if (G != 8 || HD != 512) { std::fprintf(stderr, "strata-gemma4: global layer geometry\n"); std::exit(1); }
                CK(cudaMemcpyAsync(h_q, q, (size_t) T * H * HD * 4, cudaMemcpyDeviceToHost, st));
                CK(cudaEventRecord(ev_q, st));
                k_attn_dec<512, 8, kChunkG, false><<<dim3(nchunk_r - 1, HKV, T), 256, 0, st>>>(q, kc, vc, Wg, H, HKV, pos0, kv_res,
                                                                                                nchunk_r, pacc, pm, pl, rs);
                res_cpu(li, T);
                k_attn_merge2<<<T * H, 256, 0, st>>>(pacc, pm, pl, H, HD, pos0, kv_res, kChunkG, nchunk_r, d_cp,
                                                     d_cp + (size_t) T * H * HD, d_cp + (size_t) T * H * HD + (size_t) T * H, att, rs);
            } else if (L.global) {
                const int nc = graph_mode || rows_mode ? nchunk_g : (int) std::min<int64_t>(nchunk_g, (p0 + T + kChunkG - 1) / kChunkG);
                if (G != 8 || HD != 512) { std::fprintf(stderr, "strata-gemma4: global layer geometry\n"); std::exit(1); }
                if (kvq) k_attn_dec<512, 8, kChunkG, true><<<dim3(nc, HKV, T), 256, 0, st>>>(q, kc, vc, ncell, H, HKV, pos0, 0, nchunk_g, pacc, pm, pl, rs);
                else k_attn_dec<512, 8, kChunkG, false><<<dim3(nc, HKV, T), 256, 0, st>>>(q, kc, vc, ncell, H, HKV, pos0, 0, nchunk_g, pacc, pm, pl, rs);
                k_attn_merge<<<T * H, 256, 0, st>>>(pacc, pm, pl, H, HD, pos0, 0, kChunkG, nchunk_g, att, rs);
            } else {
                if (G != 2 || HD != 256) { std::fprintf(stderr, "strata-gemma4: sliding layer geometry\n"); std::exit(1); }
                if (kvq) k_attn_dec<256, 2, kChunkS, true><<<dim3(nchunk_s, HKV, T), 256, 0, st>>>(q, kc, vc, ncell, H, HKV, pos0, win, nchunk_s, pacc, pm, pl, rs);
                else k_attn_dec<256, 2, kChunkS, false><<<dim3(nchunk_s, HKV, T), 256, 0, st>>>(q, kc, vc, ncell, H, HKV, pos0, win, nchunk_s, pacc, pm, pl, rs);
                k_attn_merge<<<T * H, 256, 0, st>>>(pacc, pm, pl, H, HD, pos0, win, kChunkS, nchunk_s, att, rs);
            }
            return;
        }
        // a prompt chunk, one KV head at a time: scores = Q K^T (its G query heads one strided batch, FP16 operands,
        // FP32 sums), the masked softmax, out = P V with FP16 probabilities.  --kv int8 dequantizes the head's cells
        // first; STRATA_G4_ATT_F32 (tests) keeps P and V in FP32 (1) and Q and K too (2)
        const int P = (int) p0 + T;
        const __half* Kb;
        const __half* Vb;
        int R, kpos0;
        size_t kstride;   // halves between KV heads (fp16 operands in place)
        const bool cache_q8 = L.global && kvq;   // (the sliding layers' staging rows are FP16 whatever --kv says)
        if (L.global) {
            Kb = ss.kc[(size_t) li];
            Vb = ss.vc[(size_t) li];
            R = P;
            kpos0 = 0;
            kstride = (size_t) ctx * HD;
        } else {
            Kb = k16;
            Vb = v16;
            R = P - stage_lo;
            kpos0 = stage_lo;
            kstride = (size_t) stage_rows * HD;
        }
        const int ldp = (R + 7) / 8 * 8;
        // query slices: within the score budget, and on a sliding layer at most kSlideQ queries, so a slice scores only
        // the keys its queries can see (its window: 1023 + kSlideQ cells, not 1023 + the chunk)
        static const int slide_q = std::getenv("STRATA_G4_SLIDE_Q") ? std::max(16, std::atoi(std::getenv("STRATA_G4_SLIDE_Q"))) : 256;
        int tq = (int) std::max<int64_t>(1, std::min<int64_t>(T, (int64_t) (att_floats / ((size_t) G * ldp))));
        if (!L.global && slice_keys) tq = std::min(tq, slide_q);
        if (!(att_f32 & 2)) to16(q, (int64_t) T * H * HD, q16);
        const float one = 1.0f, zero = 0.0f;
        for (int kvh = 0; kvh < HKV; ++kvh) {
            // this head's operands
            const __half* Kh = Kb + (size_t) kvh * kstride;
            const __half* Vh = Vb + (size_t) kvh * kstride;
            if (L.global && kv_res > 0) {   // --kv-resident: the head's cells before the chunk from RAM, then the chunk's rows
                res_copy(cur, li, kvh, 0, p0, stK, false, true, false);
                res_copy(cur, li, kvh, 0, p0, stV, false, true, true);
                CK(cudaMemcpyAsync(stK + (size_t) p0 * HD, newK + (size_t) kvh * tmax * HD, (size_t) T * HD * 2, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(stV + (size_t) p0 * HD, newV + (size_t) kvh * tmax * HD, (size_t) T * HD * 2, cudaMemcpyDeviceToDevice, st));
                Kh = stK;
                Vh = stV;
            }
            const size_t rows = L.global ? (size_t) HKV * ctx : (size_t) HKV * stage_rows;
            const size_t row0 = L.global ? (size_t) kvh * ctx : (size_t) kvh * stage_rows;
            if (att_f32 & 2) k_kv_rows<<<R, HD / 2, 0, st>>>(Kb, cache_q8, rows, row0, HD, nullptr, gkf);
            else if (cache_q8) { k_kv_rows<<<R, HD / 2, 0, st>>>(Kb, 1, rows, row0, HD, gk16, nullptr); Kh = gk16; }
            if (att_f32 & 1) k_kv_rows<<<R, HD / 2, 0, st>>>(Vb, cache_q8, rows, row0, HD, nullptr, gvf);
            else if (cache_q8) { k_kv_rows<<<R, HD / 2, 0, st>>>(Vb, 1, rows, row0, HD, gv16, nullptr); Vh = gv16; }
            for (int t0 = 0; t0 < T; t0 += tq) {
                const int nt = std::min(tq, T - t0);
                float* Oh = att + ((size_t) t0 * H + (size_t) kvh * G) * HD;
                // this slice's keys: [ks, its last query's position]; (STRATA_G4_SLICE_KEYS=0: every chunk key, as before)
                const int qlo = (int) p0 + t0, qhi = qlo + nt - 1;
                const int ks = slice_keys ? (win > 0 ? std::max(kpos0, qlo - win + 1) : kpos0) : kpos0;
                const int Rs = slice_keys ? qhi + 1 - ks : R;
                const size_t ro = (size_t) (ks - kpos0) * HD;   // the slice's first key row
                const int lds = (Rs + 7) / 8 * 8;
                if (att_f32 & 2) {
                    const float* Qf = q + ((size_t) t0 * H + (size_t) kvh * G) * HD;
                    CB(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, Rs, nt, HD, &one, gkf + ro, HD, 0, Qf, H * HD,
                                                 HD, &zero, att_s, lds, (long long) nt * lds, G));
                } else {
                    const __half* Qh = q16 + ((size_t) t0 * H + (size_t) kvh * G) * HD;
                    CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, Rs, nt, HD, &one, Kh + ro, CUDA_R_16F, HD, 0,
                                                  Qh, CUDA_R_16F, H * HD, HD, &zero, att_s, CUDA_R_32F, lds, (long long) nt * lds,
                                                  G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
                k_softmax_mask<<<dim3(nt, G), 256, 0, st>>>(att_s, (att_f32 & 1) ? nullptr : p16, lds, nt, Rs, qlo, ks, win);
                if (att_f32 & 1) {
                    CB(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, Rs, &one, gvf + ro, HD, 0, att_s, lds,
                                                 (long long) nt * lds, &zero, Oh, H * HD, HD, G));
                } else {
                    CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, nt, Rs, &one, Vh + ro, CUDA_R_16F, HD, 0,
                                                  p16, CUDA_R_16F, lds, (long long) nt * lds, &zero, Oh, CUDA_R_32F, H * HD, HD,
                                                  G, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                }
            }
        }
    }

    /// One layer for T rows: x (the residual) -> the next layer's input; `hout` = rms(x) * wn (the next norm).
    // ---- STRATA_G4_PREFILL_TIMING=1: a prompt chunk's time per stage of every layer (CUDA events; a chunk is eager)
    enum { kStQkv, kStPrep, kStAttn, kStOut, kStDense, kStRouter, kStSort, kStGU, kStDown, kStEnd, kStHead, kStN };
    bool timing = std::getenv("STRATA_G4_PREFILL_TIMING") != nullptr;
    bool tmr_on = false;
    std::vector<cudaEvent_t> tev;
    std::vector<int> tid_;
    size_t tn = 0;
    double tsum[kStN] = {};
    long long t_tokens = 0;
    void tmark(int stage) {
        if (!tmr_on) return;
        if (tn == tev.size()) { cudaEvent_t e; CK(cudaEventCreate(&e)); tev.push_back(e); tid_.push_back(0); }
        CK(cudaEventRecord(tev[tn], st));
        tid_[tn++] = stage;
    }
    void tcollect() {   // after the chunk's sync: each mark's time since the one before goes to the mark's stage
        for (size_t i = 1; i < tn; ++i) {
            float ms = 0.f;
            CK(cudaEventElapsedTime(&ms, tev[i - 1], tev[i]));
            tsum[tid_[i]] += ms;
        }
        tn = 0;
    }
    void treport() {
        static const char* nm[kStN] = {"q/k/v GEMMs", "norm+rope+K/V", "attention", "out GEMM", "dense FFN", "router+top8",
                                       "expert sort (host sync)", "expert gate/up", "expert down", "layer end", "embed/head"};
        double tot = 0;
        for (double v : tsum) tot += v;
        if (tot <= 0) return;
        std::fprintf(stderr, "strata-gemma4: prompt timing, %lld tokens, %.1f ms on the GPU stream:\n", t_tokens, tot);
        for (int i = 0; i < kStN; ++i)
            std::fprintf(stderr, "  %-24s %9.1f ms  %5.1f%%\n", nm[i], tsum[i], 100.0 * tsum[i] / tot);
        for (double& v : tsum) v = 0;
        t_tokens = 0;
    }

    void layer(int li, int T, int64_t p0, bool graph_mode, const float* wn, float* hout) {
        const Layer& L = m->layers[(size_t) li];
        Sess& ss = sess[(size_t) cur];
        const int N = m->N, H = m->H, HD = L.hd, HKV = L.hkv, NQ = H * HD, NKV = HKV * HD;
        const int Kx = m->Kx, FFE = m->FFE, E = m->E;
        const bool big = T > kGemmT;
        // projections
        if (big) {
            if (sgemm) {
                gmm32(L.wq, h, qr, T);
                gmm32(L.wk, h, kr, T);
                if (L.has_v) gmm32(L.wv, h, vr, T);
            } else {
                to16(h, (int64_t) T * N, x16);
                gmm(L.wq, x16, qr, T);
                gmm(L.wk, x16, kr, T);
                if (L.has_v) gmm(L.wv, x16, vr, T);
            }
        } else {
            quant(h, N, T, xq);
            mmv(L.wq, xq, qr, T);
            mmv(L.wk, xq, kr, T);
            if (L.has_v) mmv(L.wv, xq, vr, T);
        }
        tmark(kStQkv);
        const float* vsrc = L.has_v ? vr : kr;
        // q / k / v prepared; K / V into the cache (a sliding layer's prompt chunk: into the staging rows after the
        // window's cells, gathered from the ring first)
        int stage_lo = 0, stage_off = -1;
        __half* kdst = ss.kc[(size_t) li];
        __half* vdst = ss.vc[(size_t) li];
        const bool res = kv_res > 0 && L.global;   // --kv-resident
        int kv_stride = L.global ? (res ? Wg : ctx) : W;
        int stage_off_g = -1;
        if (big && res) {   // the chunk's new cells in newK / newV (rows 0 .. T - 1); RAM and ring after the attention
            kdst = newK;
            vdst = newV;
            kv_stride = tmax;
            stage_off_g = 0;
        }
        if (big && !L.global) {
            stage_lo = (int) std::max<int64_t>(0, p0 - (m->swa - 1));
            stage_off = (int) (p0 - stage_lo);
            if (stage_off > 0)
                k_ring_gather<<<dim3(stage_off, HKV), HD / 2, 0, st>>>(ss.kc[(size_t) li], ss.vc[(size_t) li], W, stage_lo, k16,
                                                                     v16, stage_rows, HD, kvq);
            kdst = k16;
            vdst = v16;
            kv_stride = stage_rows;
        }
        RowSel rs;
        if (rows_mode) {
            rs.pos = d_rpos;
            rs.slot = d_rslot;
            rs.kc = d_kc_tab + (size_t) li * n_sess;
            rs.vc = d_vc_tab + (size_t) li * n_sess;
        }
        if (stage_off_g >= 0) stage_off = stage_off_g;
        k_attn_prep<<<dim3(H + 2 * HKV, T), HD / 2, 0, st>>>(qr, kr, vsrc, NQ, NKV, NKV, L.q_norm, L.k_norm,
                                                             L.global ? m->rope_freqs : nullptr, L.theta_scale, q, kdst, vdst,
                                                             H, HKV, HD, pos0, L.global ? (res ? Wg : ctx) : W, kv_stride, stage_off,
                                                             m->eps, rs, kvq);
        tmark(kStPrep);
        attention(li, T, p0, graph_mode, stage_lo);
        tmark(kStAttn);
        if (res) {   // --kv-resident: the new cells to RAM (and, for a chunk, to the ring)
            if (big) res_spill_chunk(li, T, p0);
            else res_spill_rows(li, T);
        }
        if (big && !L.global) {   // the chunk's K / V (its last W rows) into the ring
            const int R = (int) (p0 + T - stage_lo);
            const int r0 = std::max(stage_off, R - W);
            k_ring_scatter<<<dim3(R - r0, HKV), HD / 2, 0, st>>>(k16, v16, stage_rows, r0, stage_lo, ss.kc[(size_t) li],
                                                                ss.vc[(size_t) li], W, HD, kvq);
        }
        // the output projection
        if (big) {
            if (sgemm) gmm32(L.wo, att, o, T);
            else {
                to16(att, (int64_t) T * NQ, x16);
                gmm(L.wo, x16, o, T);
            }
        } else {
            quant(att, NQ, T, xq);
            mmv(L.wo, xq, o, T);
        }
        tmark(kStOut);
        k_post_attn<<<T, 256, 0, st>>>(x, o, L.post_attn, L.ffn_norm, L.pre2, L.rscale, 1.0f / sqrtf((float) N), h1, h2,
                                       rin, N, m->eps);
        // the router
        if (T <= kGemmT) {
            k_gemv_f32<<<dim3((E + 7) / 8, T), 256, 0, st>>>(L.router, rin, lr, N, E);
        } else {
            const float one = 1.0f, zero = 0.0f;
            CB(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, E, T, N, &one, L.router, N, rin, N, &zero, lr, E));
        }
        k_topk<<<(T + 7) / 8, 256, 0, st>>>(lr, E, Kx, L.dscale, ids, wts, T);
        if (ad.d_cnt && T <= kGemmT)
            k_route_hist<<<std::min<int>(64, grid1((int64_t) T * Kx)), 256, 0, st>>>(ids, T * Kx, ad.d_cnt + (size_t) li * E);
        if (d_hist) k_route_hist<<<std::min<int>(64, grid1((int64_t) T * Kx)), 256, 0, st>>>(ids, T * Kx, d_hist + ((size_t) (T > kGemmT ? m->n_layer : 0) + li) * E);
        if (d_rlog && T <= kGemmT) k_route_log<<<grid1((int64_t) T * Kx), 256, 0, st>>>(ids, Kx, T, m->n_layer, li, d_rlog);
        tmark(kStRouter);
        // --peer-device, decode: the experts' inputs quantized now, and B started on its experts beside A's dense FFN
        const bool peer = peer_on();
        if (peer && !big) {
            quant(h2, N, T, xq2);
            CK(cudaEventRecord(pr.ev_a, st));
            peer_decode(li, T);
        }
#if defined(STRATA_G4_CPU_POOL)
        if (pool_on() && !big) {   // --expert-pool: the routing and the experts' input to the host, before the dense FFN
            CK(cudaMemcpyAsync(xpl.h_ids, ids, (size_t) T * Kx * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(xpl.h_h2, h2, (size_t) T * N * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaEventRecord(xpl.ev_route, st));
        }
#endif
        // --peer-device, a prompt chunk: the experts sorted first, so B works beside A's dense FFN and A's experts
        int32_t off[256];
        auto sort_experts = [&] {
            const int n_ent = T * Kx;
            CK(cudaMemsetAsync(cnt, 0, (size_t) E * 4, st));
            k_count<<<grid1(n_ent), 256, 0, st>>>(ids, n_ent, cnt);
            CK(cudaMemcpyAsync(h_cnt, cnt, (size_t) E * 4, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            int acc = 0;
            for (int e = 0; e < E; ++e) { off[e] = acc; acc += h_cnt[e]; }
            std::memcpy(hpin + 512, off, (size_t) E * 4);
            CK(cudaMemcpyAsync(cur_d, hpin + 512, (size_t) E * 4, cudaMemcpyHostToDevice, st));
            k_scatter<<<grid1(n_ent), 256, 0, st>>>(ids, n_ent, Kx, cur_d, src_tok, ent_of);
        };
        if (peer && big) {
            sort_experts();
            CK(cudaEventRecord(pr.ev_a, st));
            peer_prompt(li, T, h_cnt, off);
        }
        // the dense FFN
        if (big) {
            if (sgemm) {
                gmm32(L.gate, h1, gb, T);
                gmm32(L.up, h1, ub, T);
                k_geglu_inplace<<<grid1((int64_t) T * m->FF), 256, 0, st>>>(gb, ub, m->FF, m->FF, T);
                gmm32(L.down, gb, mlp, T);
            } else {
                to16(h1, (int64_t) T * N, x16);
                gmm(L.gate, x16, gb, T);
                gmm(L.up, x16, ub, T);
                k_geglu_f16<<<grid1((int64_t) T * m->FF), 256, 0, st>>>(gb, ub, m->FF, m->FF, T, x16);
                gmm(L.down, x16, mlp, T);
            }
        } else {
            quant(h1, N, T, xq);
            mmv(L.gate, xq, gb, T);
            mmv(L.up, xq, ub, T);
            k_geglu_q8<<<grid1((int64_t) T * (m->FF / 32), 8), 256, 0, st>>>(gb, ub, m->FF, m->FF, T, xq);
            Mat dn = L.down;
            mmv(dn, xq, mlp, T);
        }
        tmark(kStDense);
        // the experts
        const int n_ent = T * Kx;
        const int32_t* prow = nullptr;
        if (big) {
            if (!peer) sort_experts();
            CK(cudaMemsetAsync(moe, 0, (size_t) T * N * 4, st));
            tmark(kStSort);
            // one expert at a time: its rows gathered (FP16), gate/up, GELU x up (FP16), down, the weighted rows summed
            // (--peer-device: A's experts' down rows into the staging at their sorted offsets, B's skipped; the sum below)
            for (int e = 0; e < E; ++e) {
                const int c = h_cnt[e];
                if (c == 0) continue;
                if (peer) {
                    if (pr.own[(size_t) li][(size_t) e]) continue;
                    k_gather_f16<<<c, 256, 0, st>>>(h2, src_tok + off[e], N, ex16);
                    pg(2, L.gu_p[(size_t) e], 2 * FFE, N, ex16, egu, c);
                    k_geglu_f16<<<grid1((int64_t) c * FFE), 256, 0, st>>>(egu, egu + FFE, 2 * FFE, FFE, c, ea16);
                    pg(2, L.dn_p[(size_t) e], N, FFE, ea16, bst + (size_t) off[e] * N, c);
                    continue;
                }
                if (sgemm) {   // (the gathered rows in edn: dead before the down rows land there)
                    k_gather_f32<<<c, 256, 0, st>>>(h2, src_tok + off[e], N, edn);
                    sgmm(2, L.gu_p[(size_t) e], 2 * FFE, N, edn, N, egu, c);
                    k_geglu_inplace<<<grid1((int64_t) c * FFE), 256, 0, st>>>(egu, egu + FFE, 2 * FFE, FFE, c);
                    tmark(kStGU);
                    sgmm(2, L.dn_p[(size_t) e], N, FFE, egu, 2 * FFE, edn, c);
                } else {
                    k_gather_f16<<<c, 256, 0, st>>>(h2, src_tok + off[e], N, ex16);
                    pg(2, L.gu_p[(size_t) e], 2 * FFE, N, ex16, egu, c);
                    k_geglu_f16<<<grid1((int64_t) c * FFE), 256, 0, st>>>(egu, egu + FFE, 2 * FFE, FFE, c, ea16);
                    tmark(kStGU);
                    pg(2, L.dn_p[(size_t) e], N, FFE, ea16, edn, c);
                }
                k_acc_rows<<<c, 256, 0, st>>>(moe, edn, src_tok + off[e], ent_of + off[e], wts, N);
                tmark(kStDown);
            }
            if (peer) {   // B's rows are in the staging too: every expert's rows summed in expert order (the single-card order)
                CK(cudaStreamWaitEvent(st, pr.ev_b, 0));
                for (int e = 0; e < E; ++e)
                    if (h_cnt[e] > 0)
                        k_acc_rows<<<h_cnt[e], 256, 0, st>>>(moe, bst + (size_t) off[e] * N, src_tok + off[e], ent_of + off[e], wts, N);
                tmark(kStDown);
            }
        } else {
            const uint8_t* xe = xq;
            if (peer) xe = xq2;   // (quantized before the dense FFN)
            else quant(h2, N, T, xq);
            if (d_hits) k_hits<<<1, 256, 0, st>>>(ids, n_ent, L.d_res, d_hits);
            k_q4_ids<32><<<dim3((2 * FFE + 7) / 8, n_ent), 256, 0, st>>>(L.d_gu_p, N, 2 * FFE, ids, Kx, xe, gu);
            k_geglu_q8<<<grid1((int64_t) n_ent * (FFE / 32), 8), 256, 0, st>>>(gu, gu + FFE, 2 * FFE, FFE, n_ent, aq);
            k_q4_ids<8><<<dim3((N + 31) / 32, n_ent), 256, 0, st>>>(L.d_dn_p, FFE, N, ids, 1, aq, parts);
            if (peer) {
                CK(cudaStreamWaitEvent(st, pr.ev_b, 0));   // B's rows are in parts (or, no peer access, in parts_x)
                if (!pr.p2p) k_merge_peer<<<n_ent, 256, 0, st>>>(parts, parts_x, ids, L.d_gu_p, N);
            }
#if defined(STRATA_G4_CPU_POOL)
            if (pool_on()) pool_layer(li, T);   // the CPU's entries, merged into parts
#endif
        }
        if (!big) tmark(kStDown);
        // (a prompt chunk: the experts' weighted sum is already in `moe`; the layer end takes it as one part of weight 1)
        k_layer_end<<<T, 256, (size_t) 2 * N * sizeof(float), st>>>(x, mlp, big ? moe : parts, prow, big ? ones : wts,
                                                                   big ? 1 : Kx, L.post1, L.post2, L.postf, L.out_scale, wn,
                                                                   hout, N, m->eps);
        tmark(kStEnd);
    }

    /// The model over T rows (device `tok`, positions at *pos0 = p0): `heads` rows from the end get logits and picks.
    void forward(int T, int64_t p0, int heads, bool graph_mode) {
        const int N = m->N;
        tmr_on = timing && T > kGemmT;
        tmark(kStHead);
        if (kv_res > 0) {   // --kv-resident: each row's session and position; RAM blocks and rings ready for them
            if (rows_mode) {
                for (int t = 0; t < T; ++t) {
                    rsess[t] = hpin[32 + t];
                    rpos[t] = hpin[16 + t];
                    res_prepare(rsess[t], rpos[t], 1);
                }
            } else {
                for (int t = 0; t < std::min(T, kGemmT); ++t) { rsess[t] = cur; rpos[t] = p0 + t; }
                res_prepare(cur, p0, T);
            }
        }
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, T, N, x, st);
        k_embed_post<<<T, 256, 0, st>>>(x, sqrtf((float) N), m->layers[0].attn_norm, h, N, m->eps);
        tmark(kStHead);
        for (int l = l0; l < l1; ++l) {
            const bool last = l + 1 == m->n_layer;
            layer(l, T, p0, graph_mode, last ? m->out_norm : m->layers[(size_t) l + 1].attn_norm, last ? hfin : h);
            if (dump_layers) {   // --dump-layers (eager only): x after the layer, [pos][layer][n_embd] once the rows are in
                CK(cudaStreamSynchronize(st));
                std::vector<float> rows((size_t) T * N);
                CK(cudaMemcpy(rows.data(), x, rows.size() * 4, cudaMemcpyDeviceToHost));
                if (dump_rows.size() < (size_t) T * m->n_layer * N) dump_rows.resize((size_t) T * m->n_layer * N);
                for (int t = 0; t < T; ++t)
                    std::memcpy(dump_rows.data() + ((size_t) t * m->n_layer + l) * N, rows.data() + (size_t) t * N, (size_t) N * 4);
            }
        }
        if (dump_layers) std::fwrite(dump_rows.data(), 4, (size_t) T * m->n_layer * N, dump_layers);
        if (next) hand_off(T, p0, heads, graph_mode);   // --layer-split: card B's layers; its last `heads` rows land in hfin
        if (kv_res > 0) {   // (the rings now end after this step's cells)
            if (rows_mode) for (int t = 0; t < T; ++t) gring_end[(size_t) rsess[t]] = rpos[t] + 1;
            else gring_end[(size_t) cur] = p0 + T;
        }
        if (heads > 0) head_rows(hfin + (size_t) (T - heads) * N, heads);
        tmark(kStHead);
        if (tmr_on) {
            CK(cudaStreamSynchronize(st));
            tcollect();
            t_tokens += T;
        }
        tmr_on = false;
    }
    /// --layer-split, on card A's stream after its layers: card B (after ev_hand) copies A's rows x / h, the positions and
    /// the rows tables into its own buffers, runs layers [B.l0, B.l1), and writes its last `heads` final rows into A's hfin;
    /// A's stream waits for that (ev_back).
    void b_copy(const void* src, void* dst, int64_t words, bool to_b = true) {   // (on B's stream, B's device current)
        if (p2p) {
            k_copy_words<<<grid1(words), 256, 0, next->st>>>(static_cast<const uint32_t*>(src), static_cast<uint32_t*>(dst), words);
            return;
        }
        // (Phase 5, no peer access between the cards: a staged copy, stream-ordered on B's stream)
        CK(cudaMemcpyPeerAsync(dst, to_b ? next->dev : dev, src, to_b ? dev : next->dev, (size_t) words * 4, next->st));
    }
    void b_copies(int T, bool rows) {   // B (after ev_hand): A's rows, positions and rows tables into B's buffers
        Engine& b = *next;
        CK(cudaStreamWaitEvent(b.st, ev_hand, 0));
        b_copy(x, b.x, (int64_t) T * m->N);
        b_copy(h, b.h, (int64_t) T * m->N);
        b_copy(pos0, b.pos0, 1);
        if (rows) {
            b_copy(d_rpos, b.d_rpos, T);
            b_copy(d_rslot, b.d_rslot, T);
        }
    }
    void b_layers(int T, int64_t p0, bool graph_mode) {
        Engine& b = *next;
        for (int l = b.l0; l < b.l1; ++l) {
            const bool last = l + 1 == m->n_layer;
            b.layer(l, T, p0, graph_mode, last ? b.m->out_norm : b.m->layers[(size_t) l + 1].attn_norm, last ? b.hfin : b.h);
        }
    }
    void hand_off(int T, int64_t p0, int heads, bool graph_mode) {
        Engine& b = *next;
        const int N = m->N;
        CK(cudaEventRecord(ev_hand, st));
        if (chunk_async) {   // a prompt chunk without logits: B's part on the stage thread
            if (!stg.started) stage_start();
            stage_drain();   // (B's last chunk done: by now A has read this one beside it)
            {
                std::lock_guard<std::mutex> lk(stg.mu);
                stg.T = T;
                stg.p0 = p0;
                stg.cur = cur;
                stg.job = stg.busy = true;
                stg.copied = false;
            }
            stg.cv.notify_all();
            return;
        }
        stage_drain();
        b.cur = cur;
        b.rows_mode = rows_mode;
        {
            OnDev on(b.dev);
            b_copies(T, rows_mode);
            b_layers(T, p0, graph_mode);
            if (heads > 0) b_copy(b.hfin + (size_t) (T - heads) * N, hfin + (size_t) (T - heads) * N, (int64_t) heads * N, false);
            CK(cudaEventRecord(b.ev_back, b.st));
        }
        CK(cudaStreamWaitEvent(st, b.ev_back, 0));
    }
    FILE* dump_layers = nullptr;
    // ---- Phase 0 (docs/GEMMA4_PORT_PLAN.md): routing counts per (layer, expert), decode [0] and prompt [1] apart, on the
    // device (graph-safe); and each decode row's picks, logged for offline hit-rate curves.  Off unless asked.
    unsigned long long* d_hist = nullptr;   // [2][n_layer][n_expert]
    unsigned long long* d_hits = nullptr;   // expert offload: decode hits, decode picks (null: every expert in VRAM)
    // ---- Phase 1b, --expert-adapt: the VRAM slots follow the conversation.  Decode picks are counted per (layer, expert) on
    // the device; every `every` decode rows the counts join decayed scores, and the missing experts that score more than
    // `gain` times the weakest residents take their slots, up to `budget` bytes a round: the evicted ones' tables point back
    // to their pinned homes (compute stream), then a copy stream fills the freed slots, and the tables point the newcomers at
    // them once the copies are done (polled, never waited for).  Every expert's bytes are the same wherever they are read
    // from, so the output is the fixed placement's, bit for bit.
    struct Adapt {
        int every = 64;
        double decay = 0.7, gain = 1.5;
        size_t budget = (size_t) 96 << 20;
        unsigned long long* d_cnt = nullptr;   // [n_layer][E]
        std::vector<unsigned long long> h_cnt;
        std::vector<double> score;
        long long rows = 0, rounds = 0, swaps = 0, swap_bytes = 0;
        cudaStream_t cs = nullptr;
        cudaEvent_t ev_a = nullptr, ev_b = nullptr;
        bool pending = false;
        std::vector<std::pair<int, uint8_t*>> admit;   // (layer * E + expert, its new slot)
        const uint8_t** stage = nullptr;               // pinned: the table values the async copies read
        uint8_t* stage_res = nullptr;
    } ad;
    bool adapt_on() const { return ad.d_cnt != nullptr; }
    void adapt_init() {
        const int L = m->n_layer, E = m->E;
        ad.d_cnt = dalloc<unsigned long long>((size_t) L * E);
        ad.h_cnt.assign((size_t) L * E, 0);
        ad.score.assign((size_t) L * E, 0.0);
        CK(cudaStreamCreateWithFlags(&ad.cs, cudaStreamNonBlocking));
        CK(cudaEventCreateWithFlags(&ad.ev_a, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&ad.ev_b, cudaEventDisableTiming));
        CK(cudaMallocHost(&ad.stage, (size_t) 2 * 4 * L * E * sizeof(void*)));
        CK(cudaMallocHost(&ad.stage_res, (size_t) 2 * L * E));
    }
    /// One table entry (gate/up, down, resident flag) of expert (l, e) to the device, on the compute stream; `k` picks the staging cell.
    void adapt_point(int l, int e, const uint8_t* p, uint8_t res, size_t k) {
        Layer& y = const_cast<Layer&>(m->layers[(size_t) l]);
        y.gu_p[(size_t) e] = p;
        y.dn_p[(size_t) e] = p + y.gu_bytes;
        y.resident[(size_t) e] = res;
        ad.stage[2 * k] = p;
        ad.stage[2 * k + 1] = p + y.gu_bytes;
        ad.stage_res[k] = res;
        CK(cudaMemcpyAsync(const_cast<const uint8_t**>(y.d_gu_p) + e, &ad.stage[2 * k], sizeof(void*), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(const_cast<const uint8_t**>(y.d_dn_p) + e, &ad.stage[2 * k + 1], sizeof(void*), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(const_cast<uint8_t*>(y.d_res) + e, &ad.stage_res[k], 1, cudaMemcpyHostToDevice, st));
    }
    void adapt_finish() {   // the copies are done: the newcomers' tables at their slots
        const int E = m->E;
        size_t k = (size_t) m->n_layer * E;   // (the staging cells' second half)
        for (const auto& [i, slot] : ad.admit) {
            Layer& y = const_cast<Layer&>(m->layers[(size_t) (i / E)]);
            y.slot[(size_t) (i % E)] = slot;
            adapt_point(i / E, i % E, slot, 1, k++);
        }
        ad.swaps += (long long) ad.admit.size();
        ad.admit.clear();
        ad.pending = false;
    }
    /// After a decode step / window of `rows` rows.
    void adapt_tick(int rows) {
        if (!adapt_on()) return;
        ad.rows += rows;
        if (ad.pending && cudaEventQuery(ad.ev_b) == cudaSuccess) adapt_finish();
        if (ad.pending || ad.rows < ad.every) return;
        ad.rows = 0;
        ++ad.rounds;
        const int L = m->n_layer, E = m->E;
        CK(cudaMemcpyAsync(ad.h_cnt.data(), ad.d_cnt, (size_t) L * E * 8, cudaMemcpyDeviceToHost, st));
        CK(cudaMemsetAsync(ad.d_cnt, 0, (size_t) L * E * 8, st));
        CK(cudaStreamSynchronize(st));
        for (size_t i = 0; i < ad.score.size(); ++i) ad.score[i] = ad.score[i] * ad.decay + (double) ad.h_cnt[i];
        std::vector<int> miss, res;
        for (int i = 0; i < L * E; ++i) {
            const Layer& y = m->layers[(size_t) (i / E)];
            if (y.slot[(size_t) (i % E)]) res.push_back(i);
            else if (ad.score[(size_t) i] > 0) miss.push_back(i);
        }
        std::sort(miss.begin(), miss.end(), [&](int a, int b) { return ad.score[(size_t) a] > ad.score[(size_t) b]; });
        std::sort(res.begin(), res.end(), [&](int a, int b) { return ad.score[(size_t) a] < ad.score[(size_t) b]; });
        const size_t one = m->layers[0].gu_bytes + m->layers[0].dn_bytes;
        size_t bytes = 0, k = 0;
        for (size_t j = 0; j < miss.size() && j < res.size() && bytes + one <= ad.budget; ++j) {
            const int in = miss[j], out = res[j];
            if (ad.score[(size_t) in] <= ad.gain * ad.score[(size_t) out] + 1e-9) break;
            Layer& yo = const_cast<Layer&>(m->layers[(size_t) (out / E)]);
            uint8_t* slot = yo.slot[(size_t) (out % E)];
            yo.slot[(size_t) (out % E)] = nullptr;
            adapt_point(out / E, out % E, yo.home[(size_t) (out % E)], 0, k++);   // the evicted one read from its home
            ad.admit.push_back({in, slot});
            bytes += one;
        }
        if (ad.admit.empty()) return;
        CK(cudaEventRecord(ad.ev_a, st));
        CK(cudaStreamWaitEvent(ad.cs, ad.ev_a, 0));   // (no reader of the freed slots is left on the compute stream)
        for (const auto& [i, slot] : ad.admit) {
            const Layer& y = m->layers[(size_t) (i / E)];
            CK(cudaMemcpyAsync(slot, y.home[(size_t) (i % E)], one, cudaMemcpyDefault, ad.cs));   // (pinned RAM -> VRAM)
        }
        CK(cudaEventRecord(ad.ev_b, ad.cs));
        ad.pending = true;
        ad.swap_bytes += (long long) bytes;
    }
    unsigned long long hits_seen[2] = {0, 0};
    /// The decode hit rate since the last call (and in all): "" when every expert is in VRAM.
    std::string hit_line() {
        std::string rl;
        if (kv_res > 0 && res_calls > 0) {   // --kv-resident: the CPU's share of the global layers' attention
            char b2[200];
            std::snprintf(b2, sizeof b2, "KV in RAM: %.2f GiB; CPU attention %.2f ms a global layer (%.2f waiting for the query), "
                          "%.0f cells a call", (double) res_ram / (1ull << 30), res_ms / res_calls, res_wait / res_calls,
                          (double) res_cells / res_calls);
            rl = b2;
            res_ms = res_wait = 0;
            res_calls = res_cells = 0;
        }
        if (!d_hits) return rl;
        unsigned long long h[2];
        CK(cudaMemcpy(h, d_hits, 16, cudaMemcpyDeviceToHost));
        const unsigned long long dh = h[0] - hits_seen[0], dn = h[1] - hits_seen[1];
        hits_seen[0] = h[0];
        hits_seen[1] = h[1];
        char b[160];
        std::snprintf(b, sizeof b, "expert hits %.1f%% (%llu of %llu decode picks; %.1f%% in all)", dn ? 100.0 * dh / dn : 0.0, dh, dn,
                      h[1] ? 100.0 * h[0] / h[1] : 0.0);
        std::string out = b;
#if defined(STRATA_G4_CPU_POOL)
        if (pool_on()) {   // the misses: on the CPU pool / read by the GPU from RAM; the host's time per layer call
            const long long rc = xpl.rows_cpu - xpl.seen_cpu, rg = xpl.rows_ram - xpl.seen_ram, nc = xpl.calls - xpl.seen_calls;
            const double ms = xpl.ms - xpl.seen_ms, mw = xpl.ms_wait - xpl.seen_wait;
            std::snprintf(b, sizeof b, "; misses: %lld rows on the CPU pool, %lld read from RAM by the GPU; pool %.2f ms a layer "
                          "(%.2f of it waiting for the routing)", rc, rg, nc ? ms / nc : 0.0, nc ? mw / nc : 0.0);
            out += b;
            xpl.seen_cpu = xpl.rows_cpu;
            xpl.seen_ram = xpl.rows_ram;
            xpl.seen_calls = xpl.calls;
            xpl.seen_ms = xpl.ms;
            xpl.seen_wait = xpl.ms_wait;
        }
#endif
        if (!rl.empty()) out += "; " + rl;
        return out;
    }
    int16_t* d_rlog = nullptr;              // [kGemmT][n_layer][K]
    FILE* rlog = nullptr;
    long long rlog_rows = 0;
    void hist_on() {
        if (!d_hist) d_hist = dalloc<unsigned long long>((size_t) 2 * m->n_layer * m->E);
    }
    void rlog_on() {   // before warmup, so the captured decode graphs carry the log kernel; the file comes later
        if (!d_rlog) d_rlog = dalloc<int16_t>((size_t) kGemmT * m->n_layer * m->Kx);
    }
    /// After a decode step / window of `rows` rows: their logged picks to the file (int16, [row][layer][K]).
    void rlog_flush(int rows) {
        if (!rlog || rows <= 0) return;
        std::vector<int16_t> h((size_t) rows * m->n_layer * m->Kx);
        CK(cudaMemcpyAsync(h.data(), d_rlog, h.size() * 2, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        std::fwrite(h.data(), 2, h.size(), rlog);
        rlog_rows += rows;
    }
    /// The counts as an STRP v1 profile (tools/make_profile.py's format: the (layer, expert) pairs by decode count, then
    /// prompt count) and as text (`F.counts`: layer expert decode prompt).
    void write_profile(const std::string& path) {
        if (!d_hist) return;
        const int L = m->n_layer, E = m->E;
        std::vector<unsigned long long> c((size_t) 2 * L * E);
        CK(cudaMemcpy(c.data(), d_hist, c.size() * 8, cudaMemcpyDeviceToHost));
        std::vector<std::pair<int, int>> pr;
        for (int l = 0; l < L; ++l)
            for (int e = 0; e < E; ++e) pr.push_back({l, e});
        auto dc = [&](const std::pair<int, int>& p) { return c[(size_t) p.first * E + p.second]; };
        auto pc = [&](const std::pair<int, int>& p) { return c[(size_t) (L + p.first) * E + p.second]; };
        std::stable_sort(pr.begin(), pr.end(), [&](const auto& a, const auto& b) {
            return dc(a) != dc(b) ? dc(a) > dc(b) : pc(a) > pc(b);
        });
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "strata-gemma4: cannot write %s\n", path.c_str()); return; }
        const char magic[4] = {'S', 'T', 'R', 'P'};
        const uint32_t hdr[5] = {1u, (uint32_t) L, (uint32_t) E, (uint32_t) (L * E), (uint32_t) pr.size()};
        std::fwrite(magic, 1, 4, f);
        std::fwrite(hdr, 4, 5, f);
        for (const auto& p : pr) {
            const uint16_t e2[2] = {(uint16_t) p.first, (uint16_t) p.second};
            std::fwrite(e2, 2, 2, f);
        }
        std::fclose(f);
        FILE* t = std::fopen((path + ".counts").c_str(), "w");
        if (t) {
            std::fprintf(t, "layer expert decode prompt\n");
            for (int l = 0; l < L; ++l)
                for (int e = 0; e < E; ++e)
                    std::fprintf(t, "%d %d %llu %llu\n", l, e, c[(size_t) l * E + e], c[(size_t) (L + l) * E + e]);
            std::fclose(t);
        }
        std::fprintf(stderr, "strata-gemma4: expert profile %s (%d x %d pairs) and %s.counts written\n", path.c_str(), L, E, path.c_str());
    }
    std::vector<int64_t> split_at;   // STRATA_G4_SPLIT_AT=a,b,..: chunk boundaries at these positions (tests: a fresh read
                                     // with a resumed read's boundaries must give its exact state)
    std::vector<float> dump_rows;
    void head_rows(const float* hn, int n) { head_rows_on(st, hn, n, xq, logits, pick, amv, ami); }
    // (the same on any stream and buffers: --layer-split's slot groups run a group's head beside the other group's layers)
    void head_rows_on(cudaStream_t s, const float* hn, int n, uint8_t* xqb, float* lg, int32_t* pk, float* av, int32_t* ai) {
        const int N = m->N;
        K::native_quantize_q8_1(hn, xqb, N * n, 1, s);
        const size_t qb = K::native_q8_1_bytes(N, 1);
        for (int c0 = 0; c0 < n; c0 += 8) {
            const int nc = std::min(8, n - c0);
            K::native_mmvq(m->embd_type, m->embd, xqb + (size_t) c0 * qb, lg + (size_t) c0 * m->vocab, N, m->vocab, nc, s);
        }
        if (m->softcap > 0.f) k_softcap<<<grid1((int64_t) n * m->vocab), 256, 0, s>>>(lg, (int64_t) n * m->vocab, m->softcap);
        k_argmax<<<dim3(kArgBlocks, n), 256, 0, s>>>(lg, m->vocab, pk, av, ai, false);
        k_argmax<<<dim3(1, n), 256, 0, s>>>(lg, kArgBlocks, pk, av, ai, true);
    }

    template <class F> void graph_run(cudaGraphExec_t& gx, F body) {
        if (!use_graph) { body(); return; }
        if (!gx) {
            cudaGraph_t graph = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            body();
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&gx, graph, 0));
            CK(cudaGraphDestroy(graph));
        }
        CK(cudaGraphLaunch(gx, st));
    }

    /// Reads n tokens into the current session from `pos`; on_chunk(done) after each chunk (false: stop there).  The
    /// last chunk's last row gets logits.  `ckpt_at` (> pos): a chunk boundary there and a checkpoint of the ring.
    template <class F> int64_t process(const int32_t* toks, int64_t n, F on_chunk_, int64_t ckpt_at = -1) {
        auto on_chunk = [&](int64_t done) -> bool {
            if constexpr (std::is_void_v<decltype(on_chunk_(done))>) {
                on_chunk_(done);
                return true;
            } else {
                return on_chunk_(done);
            }
        };
        if (n == 1) {
            CK(cudaStreamSynchronize(st));
            hpin[0] = toks[0];
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, hpin, 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            graph_run(sess[(size_t) cur].g1, [&] { forward(1, pos, 1, use_graph); });
            rlog_flush(1);
            pos += 1;
            adapt_tick(1);
            on_chunk(1);
            return 1;
        }
        for (int64_t i = 0; i < n;) {
            int64_t T = std::min<int64_t>(slice > 0 ? std::min(tmax, slice) : tmax, n - i);
            if (ckpt_at > pos && ckpt_at < pos + T) T = ckpt_at - pos;   // a chunk boundary at the checkpoint
            for (int64_t b : split_at)                                    // STRATA_G4_SPLIT_AT (tests): more boundaries
                if (b > pos && b < pos + T) T = b - pos;
            CK(cudaStreamSynchronize(st));
            stage_wait_copied();   // (--layer-split: B has taken the last chunk's rows)
            hpin[1] = (int32_t) pos;
            CK(cudaMemcpyAsync(tok, toks + i, (size_t) T * 4, cudaMemcpyHostToDevice, st));
            CK(cudaMemcpyAsync(pos0, hpin + 1, 4, cudaMemcpyHostToDevice, st));
            chunk_async = next && pipe && i + T < n;
            forward((int) T, pos, i + T == n ? 1 : 0, false);
            chunk_async = false;
            pos += T;
            i += T;
            CK(cudaStreamSynchronize(st));
            if (pos == ckpt_at) ckpt_save(sess[(size_t) cur], pos);
            if (!on_chunk(i)) return i;
        }
        return n;
    }

    // ---- checkpoints of the sliding layers' ring (the global layers keep every cell, so the ring is the only state a
    // shorter prefix needs back): a request whose prompt leaves the held tokens before their end resumes at the newest
    // checkpoint at or below the divergence, in pinned host memory (ckpt_slots per session, the least recently used goes)
    void ckpt_save(Sess& ss, int64_t p) {
        if (ckpt_slots <= 0) return;
        stage_drain();
        if (ss.ck_host.empty()) {
            ss.ck_host.assign((size_t) ckpt_slots, nullptr);
            ss.ck.assign((size_t) ckpt_slots, Ckpt{});
        }
        size_t slot = 0;
        for (size_t i = 0; i < ss.ck.size(); ++i) {
            if (ss.ck[i].pos == p) { slot = i; break; }
            if (ss.ck[i].pos < 0) { slot = i; break; }
            if (ss.ck[i].used < ss.ck[slot].used) slot = i;
        }
        if (!ss.ck_host[slot]) {
            if (cudaMallocHost(&ss.ck_host[slot], ss.ring_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                ss.ck_host[slot] = nullptr;
                return;
            }
        }
        CK(cudaMemcpyAsync(ss.ck_host[slot], ss.ring, ss.ring_bytes, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        ss.ck[slot].pos = p;
        ss.ck[slot].used = ++use_clock;
        if (next) { OnDev on(next->dev); next->ckpt_save(next->sess[(size_t) (&ss - sess.data())], p); }   // (its ring too)
    }
    /// The newest checkpoint at or below p, or -1.
    int64_t ckpt_at_or_below(const Sess& ss, int64_t p) const {
        int64_t best = -1;
        for (const Ckpt& c : ss.ck)
            if (c.pos >= 0 && c.pos <= p && c.pos > best) best = c.pos;
        return best;
    }
    void ckpt_restore(Sess& ss, int64_t p) {
        stage_drain();
        for (size_t i = 0; i < ss.ck.size(); ++i)
            if (ss.ck[i].pos == p) {
                CK(cudaMemcpyAsync(ss.ring, ss.ck_host[i], ss.ring_bytes, cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));
                ss.ck[i].used = ++use_clock;
                if (next) {
                    OnDev on(next->dev);
                    Sess& nb = next->sess[(size_t) (&ss - sess.data())];
                    if (next->ckpt_at_or_below(nb, p) != p) { std::fprintf(stderr, "strata-gemma4: --layer-split: card B lost the checkpoint at %lld\n", (long long) p); std::exit(1); }
                    next->ckpt_restore(nb, p);
                }
                return;
            }
    }
    /// Checkpoints above position p describe tokens the session no longer holds: dropped.
    void ckpt_drop_above(Sess& ss, int64_t p) {
        for (Ckpt& c : ss.ck)
            if (c.pos > p) c.pos = -1;
        stage_drain();
        if (next) next->ckpt_drop_above(next->sess[(size_t) (&ss - sess.data())], p);
    }

    int greedy() {
        CK(cudaMemcpyAsync(hpin + 8, pick, 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        return hpin[8];
    }
    void host_logits(std::vector<float>& out, int row = 0) {
        out.resize((size_t) m->vocab);
        CK(cudaMemcpyAsync(out.data(), logits + (size_t) row * m->vocab, (size_t) m->vocab * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }

    // ---- sampling from the GPU's 64 candidates of a row (Phase 2): the host sampler's candidate set when top_k <= 64 and no
    // penalties apply; the full row otherwise
    float *cand_v = nullptr, *cand_ov = nullptr;
    int *cand_i = nullptr, *cand_oi = nullptr;
    float* h_cv = nullptr;
    int* h_ci = nullptr;
    void cand_init() {
        const int nb = (m->vocab + 4095) / 4096;
        cand_v = dalloc<float>((size_t) kGemmT * nb * 64); cand_i = dalloc<int>((size_t) kGemmT * nb * 64);
        cand_ov = dalloc<float>((size_t) kGemmT * 64); cand_oi = dalloc<int>((size_t) kGemmT * 64);
        CK(cudaMallocHost(&h_cv, (size_t) kGemmT * 64 * 4));
        CK(cudaMallocHost(&h_ci, (size_t) kGemmT * 64 * 4));
    }
    /// Row `row`'s 64 largest logits (sorted, largest first) and their ids into v / id.
    void host_cands(int row, std::vector<float>& v, std::vector<int32_t>& id) {
        if (!cand_v) cand_init();
        const int nb = (m->vocab + 4095) / 4096;
        if (nb > 64) { std::fprintf(stderr, "strata-gemma4: vocabulary too large for the GPU candidates\n"); std::exit(1); }
        k_cand1<<<dim3(nb, 1), 256, 0, st>>>(logits + (size_t) row * m->vocab, m->vocab, cand_v, cand_i);
        k_cand2<<<1, 256, 0, st>>>(cand_v, cand_i, nb, cand_ov, cand_oi);
        CK(cudaMemcpyAsync(h_cv, cand_ov, 64 * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaMemcpyAsync(h_ci, cand_oi, 64 * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        v.assign(h_cv, h_cv + 64);
        id.assign(h_ci, h_ci + 64);
    }
    int slice = 0;   // > 0: a prompt read's chunks are at most this long (other slots decode meanwhile)

    // ---- batch windows: the next token of several sessions in one forward (one row each)
    struct Row { int slot; int32_t tok; };
    std::map<int, cudaGraphExec_t> row_graphs;
    int32_t rows_pick[kGemmT] = {};
    void step_rows(const Row* rows, int nb) {
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < nb; ++r) {
            hpin[r] = rows[r].tok;
            hpin[16 + r] = (int32_t) sess[(size_t) rows[r].slot].pos;
            hpin[32 + r] = rows[r].slot;
        }
        CK(cudaMemcpyAsync(tok, hpin, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rpos, hpin + 16, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, hpin + 32, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        auto it = row_graphs.find(nb);
        if (it == row_graphs.end()) it = row_graphs.emplace(nb, nullptr).first;
        graph_run(it->second, [&] { forward(nb, 0, nb, true); });
        rows_mode = false;
        rlog_flush(nb);
        adapt_tick(nb);
        CK(cudaMemcpyAsync(hpin + 48, pick, (size_t) nb * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        for (int r = 0; r < nb; ++r) {
            rows_pick[r] = hpin[48 + r];
            Sess& ss = sess[(size_t) rows[r].slot];
            ss.pos += 1;
            if (rows[r].slot == cur) pos = ss.pos;
        }
    }

    // ---- --layer-split slot groups (Phase 4): two groups of decoding slots in flight, so card A reads one group's layers
    // while card B reads the other's.  A group step: A's layers (main stream), B's copies / layers / final rows into the
    // group's head buffer on A (B's stream), the head on A's second stream into the group's rows of logits / picks
    // (rows g x 4 ..).  Eager (no graphs); every row is the batch path's, so the picks are step_rows' bit for bit.
    struct Grp {
        bool live = false;
        int nb = 0;
        Row rows[kGemmT / 2];
        cudaEvent_t done = nullptr, back = nullptr;   // (A's: picks copied to the host; B's: final rows in hb)
        float* hb = nullptr;
        int32_t* hp = nullptr;                        // pinned: tok [0, 8), pos [8, 16), slot [16, 24), picks [24, 32)
    } grp[2];
    cudaStream_t hst = nullptr;
    uint8_t* xq_h = nullptr;
    float* amv_h = nullptr;
    int32_t* ami_h = nullptr;
    bool grp_pending_copy = false;   // B's copies of the last issued group not yet waited for by A's stream
    int grp_oldest = 0;
    void group_init() {
        if (hst) return;
        CK(cudaStreamCreateWithFlags(&hst, cudaStreamNonBlocking));
        xq_h = dalloc<uint8_t>(K::native_q8_1_bytes(m->N, 1) * kGemmT);
        amv_h = dalloc<float>((size_t) kGemmT * kArgBlocks);
        ami_h = dalloc<int32_t>((size_t) kGemmT * kArgBlocks);
        for (Grp& g : grp) {
            CK(cudaEventCreateWithFlags(&g.done, cudaEventDisableTiming));
            g.hb = dalloc<float>((size_t) (kGemmT / 2) * m->N);
            CK(cudaMallocHost(&g.hp, 32 * 4));
            OnDev on(next->dev);
            CK(cudaEventCreateWithFlags(&g.back, cudaEventDisableTiming));
        }
    }
    /// Issues group gi's step for rows (nb <= kGemmT / 2): nothing waits on the host.
    void group_issue(int gi, const Row* rows, int nb) {
        group_init();
        stage_drain();
        Grp& g = grp[gi];
        Engine& b = *next;
        const int N = m->N;
        g.nb = nb;
        for (int r = 0; r < nb; ++r) {
            g.rows[r] = rows[r];
            g.hp[r] = rows[r].tok;
            g.hp[8 + r] = (int32_t) sess[(size_t) rows[r].slot].pos;
            g.hp[16 + r] = rows[r].slot;
        }
        if (grp_pending_copy) CK(cudaStreamWaitEvent(st, b.ev_copied, 0));   // (A's rows / tables of the last group taken)
        CK(cudaMemcpyAsync(tok, g.hp, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rpos, g.hp + 8, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(d_rslot, g.hp + 16, (size_t) nb * 4, cudaMemcpyHostToDevice, st));
        rows_mode = true;
        K::iq_embed_rows(m->embd_type, m->embd, m->embd_row, tok, nb, N, x, st);
        k_embed_post<<<nb, 256, 0, st>>>(x, sqrtf((float) N), m->layers[0].attn_norm, h, N, m->eps);
        for (int l = l0; l < l1; ++l) layer(l, nb, 0, true, m->layers[(size_t) l + 1].attn_norm, h);
        rows_mode = false;
        CK(cudaEventRecord(ev_hand, st));
        {
            OnDev on(b.dev);
            b.rows_mode = true;
            b_copies(nb, true);
            CK(cudaEventRecord(b.ev_copied, b.st));
            b_layers(nb, 0, true);
            b.rows_mode = false;
            b_copy(b.hfin, g.hb, (int64_t) nb * N, false);
            CK(cudaEventRecord(g.back, b.st));
        }
        grp_pending_copy = true;
        const int r0 = gi * (kGemmT / 2);
        CK(cudaStreamWaitEvent(hst, g.back, 0));
        head_rows_on(hst, g.hb, nb, xq_h, logits + (size_t) r0 * m->vocab, pick + r0, amv_h + (size_t) r0 * kArgBlocks,
                     ami_h + (size_t) r0 * kArgBlocks);
        CK(cudaMemcpyAsync(g.hp + 24, pick + r0, (size_t) nb * 4, cudaMemcpyDeviceToHost, hst));
        CK(cudaEventRecord(g.done, hst));
        g.live = true;
    }
    /// Waits for group gi's picks (rows_pick[gi * kGemmT / 2 + r]); its slots advance one position.
    void group_finish(int gi) {
        Grp& g = grp[gi];
        CK(cudaEventSynchronize(g.done));
        for (int r = 0; r < g.nb; ++r) {
            rows_pick[gi * (kGemmT / 2) + r] = g.hp[24 + r];
            Sess& ss = sess[(size_t) g.rows[r].slot];
            ss.pos += 1;
            if (g.rows[r].slot == cur) pos = ss.pos;
        }
        g.live = false;
    }
    bool groups_live() const { return grp[0].live || grp[1].live; }
    void groups_sync() {   // (after the groups: every stream idle, the copies waited for)
        if (!hst) return;
        CK(cudaStreamSynchronize(hst));
        CK(cudaStreamSynchronize(st));
        { OnDev on(next->dev); CK(cudaStreamSynchronize(next->st)); }
        grp_pending_copy = false;
    }

    void warmup() {
        // one decode step and one small prompt chunk on a scratch state (captures the one-token graph's kernels'
        // first-launch costs and cuBLAS's handles), then the state is cleared
        const int32_t t2[16] = {2, 105, 2364, 107, 9259, 236764, 106, 107, 105, 4368, 107, 2, 2, 2, 2, 2};
        // every session's one-token graph, then the batch windows' graphs for 1 .. n_sess rows (none is captured later)
        for (int s2 = 0; s2 < n_sess; ++s2) {
            select(s2);
            reset();
            process(t2, 16, [](int64_t) {});
            const int32_t one = 2;
            process(&one, 1, [](int64_t) {});
            (void) greedy();
            sess[(size_t) s2].pos = pos;
        }
        if (n_sess > 1) {
            std::vector<Row> rows((size_t) n_sess);
            for (int nb = 1; nb <= n_sess; ++nb) {
                for (int s2 = 0; s2 < nb; ++s2) rows[(size_t) s2] = {s2, 2};
                step_rows(rows.data(), nb);
            }
        }
        for (int s2 = 0; s2 < n_sess; ++s2) {
            sess[(size_t) s2].pos = 0;
            sess[(size_t) s2].live.clear();
        }
        select(0);
        reset();
        if (adapt_on()) { ad.rows = 0; std::fill(ad.score.begin(), ad.score.end(), 0.0); CK(cudaMemset(ad.d_cnt, 0, (size_t) m->n_layer * m->E * 8)); }
    }
};

// ------------------------------------------------------------------------------------------------ sampling
using strata::qwen35::Sampling;

int sample(std::vector<float>& lg, const Sampling& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    strata::qwen35::apply_penalties(lg, s, hist);
    if (s.temperature <= 0.f) return (int) (std::max_element(lg.begin(), lg.end()) - lg.begin());
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));
    std::vector<int> idx(lg.size());
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

/// sample() over the GPU's 64 candidates (sorted, largest first): the same arithmetic on the same set when top_k <= 64
/// and no penalty applies (cands_ok).
bool cands_ok(const Sampling& s) {
    return s.temperature > 0.f && s.repeat == 1.f && s.freq == 0.f && s.present == 0.f && (s.top_k > 0 ? s.top_k : 64) <= 64;
}
int sample_cands(const std::vector<float>& v, const std::vector<int32_t>& id, const Sampling& s, std::mt19937_64& rng) {
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) v.size()));
    std::vector<double> p((size_t) kk);
    const double mx = v[0];
    double sum = 0;
    for (int i = 0; i < kk; ++i) sum += (p[(size_t) i] = std::exp((v[(size_t) i] - mx) / s.temperature));
    size_t keep = (size_t) kk;
    double cum = 0;
    for (size_t i = 0; i < (size_t) kk; ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i)
        if ((r -= p[i]) <= 0) return id[i];
    return id[keep - 1];
}

std::vector<int32_t> parse_ids(const char* s) {
    std::vector<int32_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ' || *s == '\n' || *s == '\r') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long x = std::strtol(s, &e, 10);
        if (e == s) break;
        v.push_back((int32_t) x);
        s = e;
    }
    return v;
}

// ------------------------------------------------------------------------------------------------ serve
/// A batch slot: a session decoding (its next token is `x`, not yet in the state).
struct Slot {
    bool active = false, stop = false;
    int32_t x = 0;
    int64_t produced = 0, max_new = 0;
    Sampling smp;
    std::mt19937_64 rng;
    std::vector<int32_t> hist;
    Clock::time_point t0;
};

/// The engine protocol (serve/server.py), strata-q36's lines: GEN alone; with --batch N also BGEN <slot> (the prompt
/// is read into that slot's session between the other slots' windows, then its tokens come as BT lines until BDONE),
/// BSTOP <slot>, and STOP for the request on the control lines.  No GENI (text only).
struct Serve {
    Engine& E;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<float> lg;
    int read_windows = 1;
    // Phase 2: while other slots decode, a read goes in slices of read_slice tokens, and after each slice the decoding slots
    // get enough windows to hold `floor` tokens a second each (STRATA_G4_DECODE_FLOOR, 0: read_windows only)
    int read_slice = 512;
    double floor = 15.5;   // measured per decoder beside a 24K read: 14.5 -> 13.9-14.1, 15 -> 14.4, 15.5 -> 14.7-15.1 tok/s (target >= 14.5)
    std::vector<float> cand_vals;
    std::vector<int32_t> cand_ids;
    bool cand_check = std::getenv("STRATA_G4_CAND_CHECK") != nullptr;
    long long cand_checked = 0, cand_bad = 0;
    int pick(int row, const Sampling& smp, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
        if (cands_ok(smp)) {
            E.host_cands(row, cand_vals, cand_ids);
            if (cand_check) {   // STRATA_G4_CAND_CHECK=1 (tests): the GPU's 64 against the host's top 64 of the same row
                E.host_logits(lg, row);
                std::vector<int> idx(lg.size());
                for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
                std::partial_sort(idx.begin(), idx.begin() + 64, idx.end(), [&](int a, int b) { return lg[(size_t) a] > lg[(size_t) b]; });
                int bad = 0;
                for (int i = 0; i < 64; ++i) bad += lg[(size_t) idx[(size_t) i]] != cand_vals[(size_t) i];
                ++cand_checked;
                cand_bad += bad != 0;
                if (bad) std::fprintf(stderr, "strata-gemma4: GPU candidates differ from the host's top 64 in %d values\n", bad);
            }
            return sample_cands(cand_vals, cand_ids, smp, rng);
        }
        E.host_logits(lg, row);
        return sample(lg, smp, hist, rng);
    }
    int64_t ckpt_margin = 16;   // the checkpoint a prompt leaves: this many tokens before its end

    bool trace = std::getenv("STRATA_G4_TRACE") != nullptr;   // tests: each emitted token's top-2 logprobs on stderr
    std::vector<float> tl;
    void trace_tok(const char* what, int row, int tok) {
        if (!trace) return;
        E.host_logits(tl, row);
        int a = 0, b = -1;
        for (int j = 1; j < (int) tl.size(); ++j) if (tl[(size_t) j] > tl[(size_t) a]) a = j;
        for (int j = 0; j < (int) tl.size(); ++j) if (j != a && (b < 0 || tl[(size_t) j] > tl[(size_t) b])) b = j;
        double z = 0;
        for (float v : tl) z += std::exp((double) v - tl[(size_t) a]);
        const double lz = std::log(z) + tl[(size_t) a];
        std::fprintf(stderr, "trace %s tok %d top %d %.4f %d %.4f\n", what, tok, a, tl[(size_t) a] - lz, b, tl[(size_t) b] - lz);
    }
    explicit Serve(Engine& e) : E(e), slots((size_t) e.n_sess) {
        if (const char* v = std::getenv("STRATA_G4_READ_WINDOWS")) read_windows = std::max(0, std::min(64, std::atoi(v)));
        if (const char* v = std::getenv("STRATA_G4_READ_SLICE")) read_slice = std::max(0, std::atoi(v));
        if (const char* v = std::getenv("STRATA_G4_DECODE_FLOOR")) floor = std::max(0.0, std::atof(v));
        if (const char* v = std::getenv("STRATA_G4_CKPT_MARGIN")) ckpt_margin = std::max(1, std::atoi(v));
    }

    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One token of every active slot.
    double win_ms = 20.0;   // a decode window's time, a running average (the floor's arithmetic)
    /// Slot b's step done (row `row` of the engine's logits / picks): its token picked, sent, and the slot ended or fed.
    void emit_row(int b, int row) {
        Slot& sl = slots[(size_t) b];
        Engine::Sess& ss = E.sess[(size_t) b];
        ss.live.push_back(sl.x);
        int y;
        if (sl.smp.needs_logits()) y = pick(row, sl.smp, sl.hist, sl.rng);
        else y = E.rows_pick[row];
        if (trace) { char tg[16]; std::snprintf(tg, sizeof tg, "BT%d", b); trace_tok(tg, row, y); }
        std::printf("BT %d %d\n", b, y);
        ++sl.produced;
        sl.hist.push_back(y);
        const char* fin = is_eos(y) ? "stop" : sl.stop ? "cancel" : sl.produced >= sl.max_new ? "length"
                          : ss.pos + 1 > E.ctx ? "length" : nullptr;
        if (fin) {
            std::printf("BDONE %d %lld %s %.1f\n", b, (long long) sl.produced, fin, ms_since(sl.t0));
            sl.active = false;
            ss.active = false;
            --n_active;
        } else {
            sl.x = y;
        }
    }
    void window() {
        if (group_mode()) { group_window(); return; }
        drain_groups();
        poll_control();
        const auto w0 = Clock::now();
        struct WinTime { Serve& S; Clock::time_point t; ~WinTime() { S.win_ms = 0.8 * S.win_ms + 0.2 * ms_since(t); } } wt{*this, w0};
        std::vector<Engine::Row> rows;
        for (int b = 0; b < E.n_sess; ++b)
            if (slots[(size_t) b].active) rows.push_back({b, slots[(size_t) b].x});
        if (rows.empty()) return;
        E.step_rows(rows.data(), (int) rows.size());
        for (size_t r = 0; r < rows.size(); ++r) emit_row(rows[r].slot, (int) r);
        std::fflush(stdout);
    }
    // ---- --layer-split slot groups (Phase 4): while only decoding (no prompt being read), the decoding slots are two groups
    // in flight on the two cards; a window finishes the older group (its tokens sent) and issues its next step at once.
    // A request, a read or fewer than two decoders: the groups are finished first, then the one-step window as before.
    // STRATA_G4_SPLIT_SYNC=1: never.
    int grp_of[kGemmT] = {-1, -1, -1, -1, -1, -1, -1, -1};
    bool group_mode() const { return E.next && E.pipe && n_active >= 2 && E.slice == 0 && E.n_sess <= kGemmT; }
    void group_done(int g) {
        E.group_finish(g);
        for (int r = 0; r < E.grp[g].nb; ++r) emit_row(E.grp[g].rows[r].slot, g * (kGemmT / 2) + r);
        std::fflush(stdout);
    }
    void drain_groups() {
        if (!E.next) return;
        if (E.groups_live()) {
            const int o = E.grp_oldest;
            for (int g : {o, 1 - o})
                if (E.grp[g].live) group_done(g);
        }
        E.groups_sync();
        std::fill(std::begin(grp_of), std::end(grp_of), -1);
    }
    void group_issue(int g) {
        Engine::Row rows[kGemmT / 2];
        int nb = 0;
        int other = 0;
        for (int b = 0; b < E.n_sess; ++b) if (slots[(size_t) b].active && grp_of[b] == 1 - g) ++other;
        for (int b = 0; b < E.n_sess && nb < kGemmT / 2; ++b) {
            if (!slots[(size_t) b].active) { grp_of[b] = -1; continue; }
            if (grp_of[b] == g || (grp_of[b] < 0 && (nb <= other || !E.grp[1 - g].live))) {
                grp_of[b] = g;
                rows[nb++] = {b, slots[(size_t) b].x};
            }
        }
        if (nb > 0) E.group_issue(g, rows, nb);
    }
    void group_window() {
        poll_control();
        if (!E.groups_live()) {   // both issued now; their tokens come in the next windows
            int k = 0;
            for (int b = 0; b < E.n_sess; ++b) grp_of[b] = slots[(size_t) b].active ? (k++ % 2) : -1;
            group_issue(0);
            group_issue(1);
            E.grp_oldest = 0;
            return;
        }
        int g = E.grp_oldest;
        if (!E.grp[g].live) g = 1 - g;
        group_done(g);
        if (n_active > 0) group_issue(g);
        E.grp_oldest = E.grp[1 - g].live ? 1 - g : g;
    }

    /// The length a request can resume session ss at: the whole held run when it is a prefix of the prompt (shorter
    /// than it), else - the ring has moved on past the divergence - the newest checkpoint at or below it, else, when the
    /// divergence is within the ring's spare cells of the end, the divergence itself; 0 otherwise.
    // tests: STRATA_G4_NO_REUSE=1 - every request reads its prompt afresh; =prefix - only a request that extends exactly what
    // a session holds continues it (serve's GEN -> BGEN promotion), a shared prefix is never reused
    const char* no_reuse_env = std::getenv("STRATA_G4_NO_REUSE");
    bool no_reuse = no_reuse_env != nullptr && std::strcmp(no_reuse_env, "prefix") != 0;
    bool extend_only = no_reuse_env != nullptr && std::strcmp(no_reuse_env, "prefix") == 0;
    size_t resume_len(const Engine::Sess& ss, const std::vector<int32_t>& ids) const {
        if (no_reuse) return 0;
        size_t L = 0;
        const size_t n = std::min(ss.live.size(), ids.size());
        while (L < n && ss.live[L] == ids[L]) ++L;
        if (L == 0 || ids.empty()) return 0;
        const size_t last = ids.size() - 1;   // the last prompt token is always read (its logits pick the first)
        if (L > last) L = last;
        if (L == ss.live.size()) return L;
        if (extend_only) return 0;
        // the ring holds positions [max(0, P - W), P) of the held run P = live.size(); resuming at L needs
        // [max(0, L - window + 1), L) of them
        if (std::max<int64_t>(0, (int64_t) L - (E.m->swa - 1)) >= std::max<int64_t>(0, (int64_t) ss.live.size() - E.W)) return L;
        const int64_t p = E.ckpt_at_or_below(ss, (int64_t) L);
        return p > 0 ? (size_t) p : 0;
    }

    int pick_session(const std::vector<int32_t>& ids) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < E.n_sess; ++i) {
            const Engine::Sess& ss = E.sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = resume_len(ss, ids);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < E.sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : lru;
    }

    void request(const std::string& line) {
        drain_groups();   // (--layer-split slot groups: finished before the engine reads a prompt)
        const bool adm = line[0] == 'B';
        if (line.rfind("GENI ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
            std::printf("ERR this engine reads text only (no --vision)\n");
            std::fflush(stdout);
            return;
        }
        if (!adm && line.rfind("GEN ", 0) != 0) {
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + (adm ? 5 : 4);
        int slot = -1;
        if (adm) {
            char* e1 = nullptr;
            const long b = std::strtol(p, &e1, 10);
            p = e1;
            slot = (int) b;
            if (e1 == line.c_str() || b < 0 || b >= (long) slots.size() || slots[(size_t) b].active || E.n_sess < 2) {
                std::printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", E.n_sess < 2 ? 0 : E.n_sess);
                std::fflush(stdout);
                return;
            }
        }
        const long long max_new = std::strtoll(p, &p, 10);
        Sampling smp;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);
            else if (key == "top_k") smp.top_k = std::atoi(v);
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);
        }
        const std::vector<int32_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        if ((int64_t) ids.size() + max_new > E.ctx) {
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%d)\n", ids.size(), max_new, E.ctx);
            std::fflush(stdout);
            return;
        }
        bool bad = false;
        for (int32_t t : ids) bad |= t < 0 || t >= (int32_t) E.m->vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        stop.store(false);
        const int s = adm ? slot : pick_session(ids);
        if (E.park_max > 0) {   // --kv-park: a parked conversation that fits the request better comes back; one being replaced is parked
            const Engine::Sess& cs = E.sess[(size_t) s];
            const size_t here = resume_len(cs, ids);
            int bp = -1;
            size_t bl = here;
            for (size_t i = 0; i < E.parked.size(); ++i) {
                const std::vector<int32_t>& pl2 = E.parked[i].live;
                size_t L = 0;
                const size_t n = std::min(pl2.size(), ids.size());
                while (L < n && pl2[L] == ids[L]) ++L;
                if (L > bl + 256) { bl = L; bp = (int) i; }
            }
            if (bp >= 0) {
                E.park(s);
                E.unpark(bp, s);
            } else if (cs.live.size() >= 512 && here < 64) {
                E.park(s);
            }
        }
        Engine::Sess& ss = E.sess[(size_t) s];
        size_t reuse = resume_len(ss, ids);
        E.select(s);
        if (reuse == 0) {
            E.reset();
            ss.live.clear();
            E.ckpt_drop_above(ss, -1);
        } else if (reuse < ss.live.size()) {
            // the divergence is before the held run's end: a checkpoint of the ring back (or, within the ring's spare
            // cells of the end, the ring as it is); the global layers' cells of the prefix are still in place
            const int64_t ck = E.ckpt_at_or_below(ss, (int64_t) reuse);
            if (ck == (int64_t) reuse) E.ckpt_restore(ss, ck);
            ss.live.resize(reuse);
            E.pos = (int64_t) reuse;
            E.ckpt_drop_above(ss, (int64_t) reuse);
        }
        const auto t0 = Clock::now();
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        const int64_t ck_at = (int64_t) ids.size() - ckpt_margin;   // a checkpoint shortly before the prompt's end
        bool cancelled = false;
        E.slice = n_active > 0 ? read_slice : 0;
        Clock::time_point t_slice = Clock::now();
        const Clock::time_point t_read = t_slice;
        long long wins_read = 0;   // (--layer-split: decode windows since the read began)
        const int64_t got = E.process(ids.data() + reuse, fresh, [&](int64_t done) -> bool {
            std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms_since(t0),
                        (double) done / std::max(1e-9, ms_since(t0) / 1000.0));
            std::fflush(stdout);
            if (n_active > 0 && done < fresh) {
                poll_control();
                // the decode floor: windows so that the decoders average `floor` tokens a second over the slice and the windows
                // together (W = floor x slice / (1 - floor x window)), the read keeping at least a quarter of the time
                if (E.next) {   // --layer-split: windows until the decoders have `floor` tokens a second since the read began
                    int w = 0;   // (a slice's card-B part ends inside the first window, so its time is not the window's)
                    for (; w < 256 && n_active > 0 && (w < read_windows || wins_read < (long long) std::ceil(floor * ms_since(t_read) / 1000.0)); ++w) {
                        window();
                        ++wins_read;
                    }
                } else {
                const double share = std::min(0.75, floor * win_ms / 1000.0);
                const int want = floor > 0 ? (int) std::ceil(floor * ms_since(t_slice) / 1000.0 / (1.0 - share)) : 0;
                const int nw = std::min(256, std::max(read_windows, want));
                for (int w = 0; w < nw && n_active > 0; ++w) window();
                }
            } else {
                poll_control();
            }
            E.slice = n_active > 0 ? read_slice : 0;
            t_slice = Clock::now();
            if (stop.load() && done < fresh) { cancelled = true; return false; }
            return true;
        }, ck_at > (int64_t) reuse ? ck_at : -1);
        E.slice = 0;
        ss.live.insert(ss.live.end(), ids.begin() + (long) reuse, ids.begin() + (long) reuse + (long) got);
        E.sess[(size_t) E.cur].pos = E.pos;
        const double prompt_ms = ms_since(t0);
        if (cancelled) {
            std::printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0 0 0 0.0 %lld 0\n", ids.size(), prompt_ms, reuse, (long long) got);
            if (adm) std::printf("BADM %d 0\n", slot);
            std::fflush(stdout);
            return;
        }
        std::mt19937_64 rng(smp.seed);
        static const bool pen_prompt = strata::kernels::penalty_counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        std::vector<int32_t> hist = strata::qwen35::penalty_history_start(ids, pen_prompt);
        const auto d0 = Clock::now();
        long long produced = 0;
        const char* finish = "length";
        int nx = smp.needs_logits() ? -1 : E.greedy();
        if (adm) {
            if (smp.needs_logits()) nx = pick(0, smp, hist, rng);
            trace_tok("T", 0, nx);
            std::printf("T %d\n", nx);
            ++produced;
            hist.push_back(nx);
            const char* fin = is_eos(nx) ? "stop" : stop.load() ? "cancel" : max_new <= 1 ? "length"
                              : E.pos + 1 > E.ctx ? "length" : nullptr;
            const bool cont = fin == nullptr;
            std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms,
                        ms_since(d0), cont ? "length" : fin, reuse, (long long) fresh);
            if (cont) {
                Slot& sl = slots[(size_t) slot];
                sl = Slot{};
                sl.active = true;
                sl.x = nx;
                sl.produced = 1;
                sl.max_new = max_new;
                sl.smp = smp;
                sl.rng = rng;
                sl.hist = hist;
                sl.t0 = Clock::now();
                ss.active = true;
                ++n_active;
            }
            std::printf("BADM %d %d\n", slot, cont ? 1 : 0);
            std::fflush(stdout);
            std::fprintf(stderr, "strata batch: slot %d takes a prompt of %zu tokens = %zu reused + %lld read in %.0f ms (%.1f "
                         "tok/s)%s\n", slot, ids.size(), reuse, (long long) fresh, prompt_ms,
                         prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, cont ? "" : ", done at once");
            return;
        }
        bool need_sample = smp.needs_logits();
        for (;;) {
            if (need_sample) nx = pick(0, smp, hist, rng);
            need_sample = smp.needs_logits();
            trace_tok("T", 0, nx);
            std::printf("T %d\n", nx);
            std::fflush(stdout);
            ++produced;
            hist.push_back(nx);
            if (is_eos(nx)) { finish = "stop"; break; }
            if (produced >= max_new) break;
            if (stop.load()) { finish = "cancel"; break; }
            if (n_active > 0) window();
            if (E.pos + 1 > E.ctx) break;
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            ss.live.push_back(nx);
            if (!smp.needs_logits()) nx = E.greedy();
        }
        E.sess[(size_t) E.cur].pos = E.pos;
        const double decode_ms = ms_since(d0);
        std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n", produced, ids.size(), prompt_ms, decode_ms,
                    finish, reuse, (long long) fresh);
        std::fflush(stdout);
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s) (%s)\n", s, ids.size(), reuse, (long long) fresh, prompt_ms,
                     prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced, decode_ms,
                     decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, finish);
        if (E.d_hits) std::fprintf(stderr, "strata serve: %s\n", E.hit_line().c_str());
    }

    int run() {
        if (E.n_sess > 1) std::printf("INFO batch_slots=%d slot_cache=1\n", E.n_sess);
        std::printf("READY %d stop\n", E.ctx);
        std::fflush(stdout);
        std::thread reader([&] {
            std::string l;
            while (std::getline(std::cin, l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return 0;
                }
            }
            if (!have) { window(); continue; }
            if (line.empty()) continue;
            if (line == "QUIT") return 0;   // (serve's shutdown: STOP, then QUIT)
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
            } else if (line.rfind("GEN", 0) == 0 || line.rfind("BGEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
                std::fflush(stdout);
            }
            if (n_active > 0) window();
        }
    }
};

double gib(uint64_t b) { return (double) b / (double) (1ull << 30); }

/// Phase 1a (docs/GEMMA4_PORT_PLAN.md, decision 20): every routed expert in a VRAM slot or in pinned RAM.  `n_res` experts
/// (of n_layer x E) take VRAM slots, chosen in `rank` order (an STRP profile's pairs, else round robin over the layers); the
/// rest are copied to mapped pinned RAM, which the same kernels read through the same pointer tables, so the arithmetic -
/// and every logit - is the all-in-VRAM run's.  "" or the error.
std::string place_experts(Model& m, int n_res, const std::vector<std::pair<int, int>>& rank, bool homes = false, int la = 0,
                          int lb = -1) {
    // (--layer-split: only layers [la, lb) - this card's - are placed; `rank` holds only their pairs)
    const int L = m.n_layer, E = m.E;
    if (lb < 0) lb = L;
    const size_t one = m.layers[0].gu_bytes + m.layers[0].dn_bytes;
    n_res = std::max(0, std::min(n_res, (lb - la) * E));
    for (Layer& y : m.layers) {
        y.resident.assign((size_t) E, 0);
        y.gu_p.assign((size_t) E, nullptr);
        y.dn_p.assign((size_t) E, nullptr);
        y.home.assign((size_t) E, nullptr);
        y.slot.assign((size_t) E, nullptr);
        y.hblob.assign((size_t) E, nullptr);
    }
    for (int i = 0; i < n_res; ++i) m.layers[(size_t) rank[(size_t) i].first].resident[(size_t) rank[(size_t) i].second] = 1;
    uint8_t* vram = nullptr;
    uint8_t* ram = nullptr;
    if (n_res > 0 && cudaMalloc(&vram, (size_t) n_res * one) != cudaSuccess) {
        (void) cudaGetLastError();
        return "no VRAM for " + std::to_string(n_res) + " expert slots";
    }
    const int n_miss = (lb - la) * E - n_res;
    // (--expert-adapt: every expert has a home in pinned RAM - an eviction then only points the tables back to it)
    const int n_ram = homes ? (lb - la) * E : n_miss;
    if (n_ram > 0) {
        if (cudaHostAlloc(&ram, (size_t) n_ram * one, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return "no pinned RAM for " + std::to_string(n_ram) + " experts";
        }
    }
    size_t iv = 0, ir = 0;
    for (int l = la; l < lb; ++l) {
        Layer& y = m.layers[(size_t) l];
        for (int e = 0; e < E; ++e) {
            const uint8_t* sg = y.src_gu + (size_t) e * y.gu_bytes;
            const uint8_t* sd = y.src_dn + (size_t) e * y.dn_bytes;
            if (homes) {
                uint8_t* h = ram + ir++ * one;
                std::memcpy(h, sg, y.gu_bytes);
                std::memcpy(h + y.gu_bytes, sd, y.dn_bytes);
                void* dp = nullptr;
                CK(cudaHostGetDevicePointer(&dp, h, 0));
                y.home[(size_t) e] = static_cast<const uint8_t*>(dp);
                y.hblob[(size_t) e] = h;
            }
            if (y.resident[(size_t) e]) {
                uint8_t* d = vram + iv++ * one;
                CK(cudaMemcpy(d, sg, y.gu_bytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d + y.gu_bytes, sd, y.dn_bytes, cudaMemcpyHostToDevice));
                y.gu_p[(size_t) e] = d;
                y.dn_p[(size_t) e] = d + y.gu_bytes;
                y.slot[(size_t) e] = d;
            } else if (homes) {
                y.gu_p[(size_t) e] = y.home[(size_t) e];
                y.dn_p[(size_t) e] = y.home[(size_t) e] + y.gu_bytes;
            } else {
                uint8_t* h = ram + ir++ * one;
                std::memcpy(h, sg, y.gu_bytes);
                std::memcpy(h + y.gu_bytes, sd, y.dn_bytes);
                void* dp = nullptr;
                CK(cudaHostGetDevicePointer(&dp, h, 0));
                y.hblob[(size_t) e] = h;
                y.gu_p[(size_t) e] = static_cast<const uint8_t*>(dp);
                y.dn_p[(size_t) e] = static_cast<const uint8_t*>(dp) + y.gu_bytes;
            }
        }
        const uint8_t** tg = nullptr;
        const uint8_t** td = nullptr;
        uint8_t* tr = nullptr;
        CK(cudaMalloc(&tg, (size_t) E * sizeof(void*)));
        CK(cudaMalloc(&td, (size_t) E * sizeof(void*)));
        CK(cudaMalloc(&tr, (size_t) E));
        CK(cudaMemcpy(tg, y.gu_p.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(td, y.dn_p.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tr, y.resident.data(), (size_t) E, cudaMemcpyHostToDevice));
        y.d_gu_p = tg;
        y.d_dn_p = td;
        y.d_res = tr;
    }
    m.exp_resident = n_res;
    m.exp_vram = (uint64_t) n_res * one;
    m.exp_ram = (uint64_t) n_ram * one;
    return {};
}

/// Phase 4, --peer-device: every routed expert in VRAM, on card A (this process's device) or on card B (pr.dev), in `rank`
/// order.  split < 0 ("fill"): A takes the first n_a pairs, B the rest.  0 < split < 1: B takes that share of the ranked
/// pairs, spread evenly down the ranking (pair i is B's when floor((i + 1) split) > floor(i split)), so the two cards'
/// routing loads are about split : 1 - split; a card that is full passes its pairs to the other.  A's tables hold null for
/// B's experts and B's tables null for A's.  "" or the error.
std::string place_experts_peer(Model& m, Engine::Peer& pr, const std::vector<std::pair<int, int>>& rank, int n_a, int n_b,
                               double split) {
    const int L = m.n_layer, E = m.E, pairs = L * E;
    const size_t one = m.layers[0].gu_bytes + m.layers[0].dn_bytes;
    if ((int64_t) n_a + n_b < pairs)
        return "the experts do not fit on both cards: " + std::to_string(n_a) + " + " + std::to_string(n_b) + " slots for " +
               std::to_string(pairs) + " (a smaller --max-context / --batch, --kv int8, or a lower --vram-reserve-mib)";
    pr.own.assign((size_t) L, std::vector<uint8_t>((size_t) E, 0));
    int ca = 0, cb = 0;
    for (int i = 0; i < pairs; ++i) {
        bool to_b;
        if (split < 0) to_b = i >= n_a;
        else to_b = std::floor((i + 1) * split) > std::floor(i * split);
        if (to_b && cb >= n_b) to_b = false;
        if (!to_b && ca >= n_a) to_b = true;
        (to_b ? cb : ca) += 1;
        pr.own[(size_t) rank[(size_t) i].first][(size_t) rank[(size_t) i].second] = to_b ? 1 : 0;
    }
    uint8_t* va = nullptr;
    uint8_t* vb = nullptr;
    if (ca > 0 && cudaMalloc(&va, (size_t) ca * one) != cudaSuccess) { (void) cudaGetLastError(); return "no VRAM on card A for " + std::to_string(ca) + " experts"; }
    {
        Engine::OnDev on(pr.dev);
        if (cb > 0 && cudaMalloc(&vb, (size_t) cb * one) != cudaSuccess) { (void) cudaGetLastError(); return "no VRAM on card B for " + std::to_string(cb) + " experts"; }
    }
    pr.gu_p.assign((size_t) L, {});
    pr.dn_p.assign((size_t) L, {});
    pr.d_gu_p.assign((size_t) L, nullptr);
    pr.d_dn_p.assign((size_t) L, nullptr);
    size_t ia = 0, ib = 0;
    for (int l = 0; l < L; ++l) {
        Layer& y = m.layers[(size_t) l];
        y.resident.assign((size_t) E, 1);
        y.gu_p.assign((size_t) E, nullptr);
        y.dn_p.assign((size_t) E, nullptr);
        y.home.assign((size_t) E, nullptr);
        y.slot.assign((size_t) E, nullptr);
        pr.gu_p[(size_t) l].assign((size_t) E, nullptr);
        pr.dn_p[(size_t) l].assign((size_t) E, nullptr);
        for (int e = 0; e < E; ++e) {
            const uint8_t* sg = y.src_gu + (size_t) e * y.gu_bytes;
            const uint8_t* sd = y.src_dn + (size_t) e * y.dn_bytes;
            if (pr.own[(size_t) l][(size_t) e]) {
                uint8_t* d = vb + ib++ * one;
                Engine::OnDev on(pr.dev);
                CK(cudaMemcpy(d, sg, y.gu_bytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d + y.gu_bytes, sd, y.dn_bytes, cudaMemcpyHostToDevice));
                pr.gu_p[(size_t) l][(size_t) e] = d;
                pr.dn_p[(size_t) l][(size_t) e] = d + y.gu_bytes;
            } else {
                uint8_t* d = va + ia++ * one;
                CK(cudaMemcpy(d, sg, y.gu_bytes, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d + y.gu_bytes, sd, y.dn_bytes, cudaMemcpyHostToDevice));
                y.gu_p[(size_t) e] = d;
                y.dn_p[(size_t) e] = d + y.gu_bytes;
                y.slot[(size_t) e] = d;
            }
        }
        auto table = [&](const std::vector<const uint8_t*>& h) {
            const uint8_t** t = nullptr;
            CK(cudaMalloc(&t, (size_t) E * sizeof(void*)));
            CK(cudaMemcpy(t, h.data(), (size_t) E * sizeof(void*), cudaMemcpyHostToDevice));
            return (const uint8_t* const*) t;
        };
        y.d_gu_p = table(y.gu_p);
        y.d_dn_p = table(y.dn_p);
        uint8_t* tr = nullptr;
        CK(cudaMalloc(&tr, (size_t) E));
        CK(cudaMemcpy(tr, y.resident.data(), (size_t) E, cudaMemcpyHostToDevice));
        y.d_res = tr;
        Engine::OnDev on(pr.dev);
        pr.d_gu_p[(size_t) l] = table(pr.gu_p[(size_t) l]);
        pr.d_dn_p[(size_t) l] = table(pr.dn_p[(size_t) l]);
    }
    m.exp_resident = pairs;
    m.exp_vram = (uint64_t) ca * one;
    m.exp_ram = 0;
    pr.n_exp = cb;
    pr.exp_vram = (uint64_t) cb * one;
    return {};
}

/// The VRAM order of the experts: an STRP v1 profile's ranked (layer, expert) pairs, then any pair it does not list (in round
/// robin order); without a profile, round robin over the layers (expert 0 of every layer, then expert 1, ...).  "" or the error.
std::string expert_rank(const Model& m, const std::string& profile, std::vector<std::pair<int, int>>& rank) {
    const int L = m.n_layer, E = m.E;
    std::vector<uint8_t> seen((size_t) L * E, 0);
    rank.clear();
    if (!profile.empty()) {
        FILE* f = std::fopen(profile.c_str(), "rb");
        if (!f) return "cannot open " + profile;
        char magic[4];
        uint32_t hdr[5];
        if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "STRP", 4) != 0 || std::fread(hdr, 4, 5, f) != 5 || hdr[0] != 1 ||
            hdr[1] != (uint32_t) L || hdr[2] != (uint32_t) E) {
            std::fclose(f);
            return profile + " is not an STRP v1 profile of " + std::to_string(L) + " layers x " + std::to_string(E) + " experts";
        }
        for (uint32_t i = 0; i < hdr[4]; ++i) {
            uint16_t p[2];
            if (std::fread(p, 2, 2, f) != 2) break;
            if (p[0] < L && p[1] < E && !seen[(size_t) p[0] * E + p[1]]) {
                seen[(size_t) p[0] * E + p[1]] = 1;
                rank.push_back({p[0], p[1]});
            }
        }
        std::fclose(f);
    }
    for (int e = 0; e < E; ++e)
        for (int l = 0; l < L; ++l)
            if (!seen[(size_t) l * E + e]) rank.push_back({l, e});
    return {};
}

void print_info(const Model& m, const std::string& path, int ctx, int chunk, int n_sess, bool q8) {
    std::printf("strata-gemma4: %s\n", path.c_str());
    std::printf("  family: %s (architecture %s)\n", strata::model_family_title(strata::ModelFamily::Gemma4),
                strata::model_family_arch(strata::ModelFamily::Gemma4));
    std::printf("  tensors: %zu of %zu mapped; layers %d (%d global, %d sliding, window %d)\n", m.n_tensors, m.n_tensors,
                m.n_layer, m.n_global, m.n_layer - m.n_global, m.swa);
    std::printf("  dims: n_embd %d, heads %d, head %d (global) / %d (sliding), KV heads %d / %d, dense FFN %d, experts %d "
                "x %d (top %d)\n", m.N, m.H, m.hd_g, m.hd_s, m.hkv_g, m.hkv_s, m.FF, m.E, m.FFE, m.Kx);
    int no_v = 0;
    std::string gl;
    for (int l = 0; l < m.n_layer; ++l) {
        if (m.layers[(size_t) l].global) gl += (gl.empty() ? "" : ",") + std::to_string(l);
        if (!m.layers[(size_t) l].has_v) ++no_v;
    }
    std::printf("  global layers: %s; layers without attn_v (V = K before the K norm): %d\n", gl.c_str(), no_v);
    std::printf("  rope base %.0f (global, with rope_freqs) / %.0f (sliding); eps %g; final softcap %.1f; vocab %d; "
                "trained context %lld\n", m.base_g, m.base_s, m.eps, m.softcap, m.vocab, (long long) m.ctx_train);
    std::printf("  end of generation ids: 1 <eos>, 106 <turn|>, 50 <|tool_response>\n");
    uint64_t g = 0, r = 0;
    kv_bytes(m, ctx, g, r, q8);
    std::printf("  memory plan (--max-context %d, --chunk %d, %d session(s), K/V %s):\n", ctx, chunk, n_sess, q8 ? "int8" : "fp16");
    std::printf("    weights            %8.2f GiB (every tensor in its file type; the routed experts %.2f GiB of it)\n",
                gib(m.dev_bytes + m.exp_bytes), gib(m.exp_bytes));
    std::printf("    K/V per session    %8.2f GiB = global %.2f (5 layers x %d cells) + sliding ring %.2f (%d cells)\n",
                gib(g + r), gib(g), ctx, gib(r), m.swa + kRingExtra);
    std::printf("    K/V, all sessions  %8.2f GiB\n", gib((g + r) * (uint64_t) n_sess));
    std::printf("    checkpoints        %8.2f GiB of pinned host memory per session (2 rings)\n", gib(2 * r));
}

}  // namespace

namespace {
/// Phase 5: a card's speed, measured on synthetic work (no model weights needed): the time of a 1-row Q4_0 product over a
/// 2816 x 8192 matrix (decode: memory-bound, as every decode product is) and of a 1024-row prompt GEMM of the same matrix
/// (the engine's prompt route for that card).  ms per call, the best of a few.
struct CardTime { double dec = 0, pp = 0; int cc = 0; std::string name; };
CardTime calibrate(int dev) {
    Engine::OnDev on(dev);
    CardTime ct;
    ct.cc = device_cc(dev);
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    ct.name = p.name;
    const int n_in = 2816, n_out = 8192, T = 1024;
    const size_t wb = (size_t) n_out * (n_in / 32) * 18;
    uint8_t *W = nullptr, *xq = nullptr;
    float *y = nullptr, *Y = nullptr;
    __half* X = nullptr;
    cudaStream_t s = nullptr;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    CK(cudaMalloc(&W, wb));
    CK(cudaMemset(W, 0x11, wb));   // (scales 0x1111: small, finite)
    const size_t qb = K::native_q8_1_bytes(n_in, 1);
    CK(cudaMalloc(&xq, qb));
    CK(cudaMemset(xq, 0x11, qb));
    CK(cudaMalloc(&y, (size_t) n_out * 4));
    CK(cudaMalloc(&X, (size_t) T * n_in * 2));
    CK(cudaMemset(X, 0, (size_t) T * n_in * 2));
    CK(cudaMalloc(&Y, (size_t) T * n_out * 4));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    auto best = [&](int reps, int inner, auto&& fn) {
        double bm = 1e30;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(a, s));
            for (int i = 0; i < inner; ++i) fn();
            CK(cudaEventRecord(b, s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, a, b));
            bm = std::min(bm, (double) ms / inner);
        }
        return bm;
    };
    ct.dec = best(4, 50, [&] { K::native_mmvq(2, W, xq, y, n_in, n_out, 1, s); });
    {
        strata::prefill::Gemm g;
        std::string err;
        if (g.init(s, (int64_t) n_out * n_in, err)) ct.pp = best(3, 4, [&] { g.native(reinterpret_cast<const uint16_t*>(X), 2, W, Y, T, n_out, n_in); });
    }
    CK(cudaStreamSynchronize(s));
    cudaFree(W); cudaFree(xq); cudaFree(y); cudaFree(X); cudaFree(Y);
    cudaEventDestroy(a); cudaEventDestroy(b);
    cudaStreamDestroy(s);
    return ct;
}
}  // namespace

int strata::gemma4::run(int argc, char** argv) {
    std::string model, tokens, force, dump_full, tokens_file, dump_layers, dump_profile, dump_routing;
    int bench_rows = 0, vram_reserve_mib = 300;
    bool stop_eos = false;
    std::string expert_cache = "auto", expert_profile, token_times;
    int adapt = -1, adapt_mib = 96, adapt_every = 64;   // --expert-adapt: -1 auto (decision 31), 0 off, 1 on
    int peer_dev = -1;          // Phase 4, --peer-device B: a second card holds and computes the experts A does not
    double peer_split = -1.0;   // --peer-split fill (A first, B the rest) | F (B's share of the ranked experts, 0 < F < 1)
    int split_k = 0, split_dev = 1;   // Phase 4, --layer-split K [--split-device D]: layers [K, n_layer) on card D
    int split_auto = 0;               // Phase 5: --layer-split auto (1, decode-balanced) / auto-prompt (2)
    bool peer_auto = false;           // Phase 5: --peer-split auto
    bool pool_req = false;            // Phase 1c, --expert-pool on: the experts in RAM on the CPU pool (opt-in)
    int kv_res = 0;                   // Phase 3, --kv-resident N: the global layers' newest N cells in VRAM, the rest on the CPU
    int kv_park = 0;                  // Phase 3, --kv-park M: up to M idle conversations parked in RAM (with --kv-resident)
    int pool_workers = 4;             // --pool-workers N: CPU threads in all (the host thread one of them)
    double pcie_frac = 0.0;           // --pcie-frac F: that share of the experts in RAM read by the GPU instead
    int ctx = 32768, chunk = 0, n_gen = 64, bench_pp = 0, bench_tg = 0, batch = 0, kvq = 0;
    bool serve_mode = false, graph = true, warm = true, info = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "strata-gemma4: %s needs a value\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model" || a == "--native") model = next();
        else if (a == "--max-new") n_gen = std::atoi(next().c_str());
        else if (a == "--no-token-graph" || a == "--no-graph") graph = false;
        else if (a == "--gpu") (void) next();
        else if (a == "--greedy") {}
        else if (a == "--serve") serve_mode = true;
        else if (a == "--info") info = true;
        else if (a == "--max-context" || a == "--ctx") ctx = std::atoi(next().c_str());
        else if (a == "--chunk" || a == "--prefill") { const std::string v = next(); chunk = v == "auto" ? 0 : std::atoi(v.c_str()); }
        else if (a == "--tokens") tokens = next();
        else if (a == "--n") n_gen = std::atoi(next().c_str());
        else if (a == "--force") force = next();
        else if (a == "--dump-full-logits") dump_full = next();
        else if (a == "--tokens-file") tokens_file = next();   // one prompt of ids per line: "gen[i]:" lines, a fresh state each
        else if (a == "--dump-expert-profile") dump_profile = next();   // Phase 0: STRP v1 of the routing counts (+ .counts)
        else if (a == "--dump-routing") dump_routing = next();          // Phase 0: every decode row's picks (int16 [row][layer][K])
        else if (a == "--stop-eos") stop_eos = true;
        else if (a == "--expert-cache") expert_cache = next();          // auto (default), N% of the experts, or N GiB of slots
        else if (a == "--expert-profile") expert_profile = next();      // STRP v1: the experts' VRAM order
        else if (a == "--expert-adapt") {   // on | off | auto (the default: on when experts are offloaded and RAM allows)
            const std::string v = next();
            if (v == "on" || v == "1") adapt = 1;
            else if (v == "off" || v == "0") adapt = 0;
            else if (v == "auto") adapt = -1;
            else { std::fprintf(stderr, "strata-gemma4: --expert-adapt takes on, off or auto, not %s\n", v.c_str()); return 2; }
        }
        else if (a == "--expert-adapt-mib") adapt_mib = std::max(4, std::atoi(next().c_str()));      // bytes a round (96 MiB)
        else if (a == "--expert-adapt-every") adapt_every = std::max(1, std::atoi(next().c_str()));  // decode rows a round (64)
        else if (a == "--peer-device") peer_dev = std::atoi(next().c_str());
        else if (a == "--layer-split") {   // K, or auto (decode-balanced) / auto-prompt (prompt-balanced), measured at start
            const std::string v = next();
            if (v == "auto") split_auto = 1;
            else if (v == "auto-prompt") split_auto = 2;
            else split_k = std::atoi(v.c_str());
            if (split_auto) split_k = 1;   // (placeholder until the cards are measured)
        }
        else if (a == "--expert-pool") {
            const std::string v = next();
            if (v == "on" || v == "1") pool_req = true;
            else if (v == "off" || v == "0") pool_req = false;
            else { std::fprintf(stderr, "strata-gemma4: --expert-pool takes on or off, not %s\n", v.c_str()); return 2; }
        }
        else if (a == "--kv-resident") kv_res = std::max(0, std::atoi(next().c_str()));
        else if (a == "--kv-park") kv_park = std::max(0, std::atoi(next().c_str()));
        else if (a == "--pool-workers") pool_workers = std::max(1, std::atoi(next().c_str()));
        else if (a == "--pcie-frac") pcie_frac = std::min(1.0, std::max(0.0, std::atof(next().c_str())));
        else if (a == "--split-device") split_dev = std::atoi(next().c_str());
        else if (a == "--peer-split") {
            const std::string v = next();
            peer_auto = v == "auto";
            peer_split = v == "fill" || peer_auto ? -1.0 : std::atof(v.c_str());
            if (v != "fill" && !peer_auto && !(peer_split > 0.0 && peer_split < 1.0)) {
                std::fprintf(stderr, "strata-gemma4: --peer-split takes fill, auto or a share between 0 and 1, not %s\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--vram-reserve-mib") vram_reserve_mib = std::max(0, std::atoi(next().c_str()));   // left free (300)   // --tokens-file: an answer ends at an end-of-generation id
        else if (a == "--bench-rows") bench_rows = std::atoi(next().c_str());   // Phase 0: decode windows of 1 .. N sessions
        else if (a == "--dump-layers") dump_layers = next();   // x after every layer, [pos][layer][n_embd] f32 (eager)
        else if (a == "--bench-pp") bench_pp = std::atoi(next().c_str());
        else if (a == "--bench-tg") bench_tg = std::atoi(next().c_str());
        else if (a == "--no-warmup") warm = false;
        else if (a == "--batch" || a == "--slots" || a == "--parallel") batch = std::atoi(next().c_str());
        else if (a == "--kv" || a.rfind("--kv=", 0) == 0) {
            const std::string v = a == "--kv" ? next() : a.substr(5);
            if (v == "fp16" || v == "f16" || v == "half") kvq = 0;
            else if (v == "int8" || v == "fp8" || v == "q8" || v == "q8_0") kvq = 1;   // opt-in: int8 codes, a scale per 32 values
            else {   // (fp32 and fp4, which strata-q36 also takes, are refused rather than mapped to another width)
                std::fprintf(stderr, "strata-gemma4: --kv %s is not a K / V width of this engine: it takes fp16 (also f16, half; "
                             "the default) or int8 (also fp8, q8, q8_0)\n", v.c_str());
                return 2;
            }
        } else if (serve_mode && a.rfind("--", 0) == 0) {
            const bool val = i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0;
            std::fprintf(stderr, "strata-gemma4: ignoring %s%s%s (not an option of this engine)\n", a.c_str(), val ? " " : "",
                         val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            std::fprintf(stderr,
                         "usage: strata-gemma4 --model GGUF [--max-context 32768] [--chunk 512] [--kv fp16|int8] [--batch N] [--no-graph]\n"
                         "       (--serve | --info | --tokens IDS [--n 64] [--force IDS] [--dump-full-logits F] | --bench-pp N --bench-tg N)\n");
            return 2;
        }
    }
    if (model.empty()) { std::fprintf(stderr, "strata-gemma4: --model is required\n"); return 2; }
    if ((chunk != 0 && chunk <= kGemmT) || chunk > 4096 || ctx < 1024) { std::fprintf(stderr, "strata-gemma4: bad --chunk (9 .. 4096) / --max-context (>= 1024)\n"); return 2; }
    const int n_sess = std::max({1, batch, bench_rows});
    if (n_sess > kGemmT) {
        std::fprintf(stderr, "strata-gemma4: --batch %d: this engine decodes at most %d slots together\n", n_sess, kGemmT);
        return 2;
    }
    Model m;
    const auto t0 = Clock::now();
    try {
        const std::string err = map_model(model, m, !info);
        if (!err.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return 1; }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-gemma4: %s\n", e.what());
        return 1;
    }
    if (info) {
        print_info(m, model, ctx, chunk > 0 ? chunk : 2048, n_sess, kvq != 0);
        return 0;
    }
    std::fprintf(stderr, "strata-gemma4: %s: %zu tensors mapped, %.2f GiB of dense weights on the GPU in %.1f s (the experts, "
                 "%.2f GiB, are placed after the buffers)\n", model.c_str(), m.n_tensors, gib(m.dev_bytes), ms_since(t0) / 1000.0,
                 gib(m.exp_bytes));
    if (chunk == 0) {
        // auto: the largest prompt chunk of 2048 / 1024 / 512 that leaves 0.3 GiB free beside every session's K / V.  Measured
        // on a P100 (one 32K fp16 slot): the buffers take ~0.32 GiB at 512 (0.35 counted) and ~0.24 GiB more per 1024 tokens;
        // a 16K prompt reads at ~330 / 393 / 496 tok/s at 512 / 1024 / 2048 (pp16384, docs/GEMMA4.md)
        uint64_t g = 0, r = 0;
        kv_bytes(m, ctx, g, r, kvq != 0);
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const double GiB = (double) (1ull << 30), kv = (double) ((g + r) * (uint64_t) n_sess);
        // (the experts are placed after the buffers: the chunk is the largest that still lets every expert into VRAM; when
        // none does, 1024 - a chunk streams the experts it misses from RAM - or 512 on a card with little room)
        // (--peer-device: the experts can live on card B, so A's chunk is sized without them)
        const double ex = peer_dev >= 0 ? 0.0 : split_k > 0 ? (double) m.exp_bytes * (split_auto ? m.n_layer / 2 : split_k) / m.n_layer : (double) m.exp_bytes,
                     res = (double) vram_reserve_mib * 1048576.0;
        chunk = 0;
        for (int c : {2048, 1024, 512})
            if (kv + 0.35 * GiB + (double) (c - 512) / 1024.0 * 0.24 * GiB + res + ex <= (double) fr) { chunk = c; break; }
        if (chunk == 0) chunk = kv + 0.35 * GiB + 0.24 * 0.5 * GiB + res + 2.0 * GiB <= (double) fr ? 1024 : 512;
        std::fprintf(stderr, "strata-gemma4: --chunk auto: %d (%.2f GiB free after the dense weights, experts %.2f GiB, K/V %.2f GiB)\n",
                     chunk, (double) fr / GiB, ex / GiB, kv / GiB);
    }
    Engine E;
    E.use_graph = graph && dump_layers.empty();
    E.kvq = kvq;
    if (const char* v = std::getenv("STRATA_G4_ATT_F32")) E.att_f32 = std::max(0, std::min(3, std::atoi(v)));
    if (split_k != 0 && (split_k < 1 || split_k >= m.n_layer || peer_dev >= 0 || !dump_layers.empty())) {
        std::fprintf(stderr, "strata-gemma4: --layer-split takes 1 .. %d and not with --peer-device / --dump-layers\n", m.n_layer - 1);
        return 2;
    }
    if ((split_auto && split_k > 0) || peer_auto) {   // Phase 5: the two cards measured, K / B's share from their times
        int dev_a = 0;
        CK(cudaGetDevice(&dev_a));
        const int dev_b = peer_auto ? peer_dev : split_dev;
        int nd = 0;
        CK(cudaGetDeviceCount(&nd));
        if (dev_b < 0 || dev_b >= nd || dev_b == dev_a) { std::fprintf(stderr, "strata-gemma4: the second card %d is not another CUDA device\n", dev_b); return 2; }
        const CardTime ta = calibrate(dev_a), tb = calibrate(dev_b);
        const int n = m.n_layer;
        // each card's room for experts (decision 42: auto respects memory): its free VRAM now (A holds its dense weights
        // already; B will hold its own copy) less the engine's buffers for the chunk, the K/V of its layers for every
        // session, and --vram-reserve-mib
        const double GiB = (double) (1ull << 30);
        size_t fa = 0, fb = 0, t0 = 0;
        CK(cudaMemGetInfo(&fa, &t0));
        {
            Engine::OnDev on(dev_b);
            CK(cudaMemGetInfo(&fb, &t0));
        }
        uint64_t kg = 0, kr = 0;
        kv_bytes(m, ctx, kg, kr, kvq != 0);
        const double kv_g = (double) kg / m.n_global * n_sess, kv_s = (double) kr / (n - m.n_global) * n_sess;
        auto kv_of = [&](int l0, int l1) {
            double b = 0;
            for (int l = l0; l < l1; ++l) b += m.layers[(size_t) l].global ? kv_g : kv_s;
            return b;
        };
        const double bufs = (0.4 + (double) (std::max(chunk, 512) - 512) / 1024.0 * 0.24) * GiB, res = (double) vram_reserve_mib * 1048576.0;
        const double per = (double) m.exp_bytes / n;   // one layer's experts
        // the layer split: K among those whose layers' experts both cards hold, the step the slower card sets shortest (decode:
        // A also runs the head, about a layer; prompt: the chunk's layers); none fits: the K that keeps the most experts in VRAM
        auto room_a = [&](int K) { return (double) fa - bufs - kv_of(0, K) - res; };
        // (B: 0.25 GiB more for what its engine adds there - cuBLAS, the prompt GEMM's scratch, the hand-off rows; measured: the
        // estimate without it was 1.7% short on an RTX 2080 Ti, which then placed 2265 of its 2304 experts)
        auto room_b = [&](int K) { return (double) fb - (double) m.dev_bytes - bufs - 0.25 * GiB - kv_of(K, n) - res; };
        auto cost = [&](int K, int mode) {
            return mode == 2 ? std::max(K * ta.pp, (n - K) * tb.pp) : std::max((K + 1) * ta.dec, (n - K) * tb.dec);
        };
        // (costs within 2% of the best are a tie - the cards' timings are that noisy - and a tie goes to the K the time ratio
        // alone gives: n tB / (tA + tB), one less for decode's head)
        const int k0d = std::max(2, std::min(n - 2, (int) std::lround(n * tb.dec / (ta.dec + tb.dec)) - 1));
        const int k0p = std::max(2, std::min(n - 2, (int) std::lround(n * tb.pp / (ta.pp + tb.pp))));
        auto pick = [&](int mode, bool& fit) {
            int best = -1;
            for (int K = 2; K <= n - 2; ++K)
                if (room_a(K) >= K * per && room_b(K) >= (n - K) * per && (best < 0 || cost(K, mode) < cost(best, mode))) best = K;
            fit = best >= 0;
            if (fit) {
                const double c = cost(best, mode);
                const int k0 = mode == 2 ? k0p : k0d;
                for (int K = 2; K <= n - 2; ++K)
                    if (room_a(K) >= K * per && room_b(K) >= (n - K) * per && cost(K, mode) <= c * 1.02 && std::abs(K - k0) < std::abs(best - k0)) best = K;
                return best;
            }
            double br = -1;
            for (int K = 2; K <= n - 2; ++K) {
                const double r = std::min((double) K, std::max(0.0, room_a(K) / per)) + std::min((double) (n - K), std::max(0.0, room_b(K) / per));
                if (r > br + 1e-9 || (std::fabs(r - br) <= 1e-9 && cost(K, mode) < cost(best, mode))) { br = r; best = K; }
            }
            return best;
        };
        bool fit_d = false, fit_p = false;
        const int kd = pick(1, fit_d), kp = pick(2, fit_p);
        // the peer tier: B's share by time (two P100s: 0.6, as measured), within what each card holds
        const double tot = (double) m.exp_bytes;
        const double ra = (double) fa - bufs - kv_of(0, n) - (double) chunk * m.Kx * m.N * 4 - res, rb = (double) fb - 0.55 * GiB - res;
        const double f_lo = std::max(0.0, 1.0 - ra / tot), f_hi = std::min(1.0, rb / tot);
        const double f_t = std::max(0.05, std::min(0.95, 1.2 * ta.dec / (ta.dec + tb.dec)));
        const double f = f_lo > f_hi ? f_hi : std::max(f_lo, std::min(f_hi, f_t));
        // (an estimate: the placement line below gives what each card really holds)
        std::fprintf(stderr, "strata-gemma4: cards measured: A %s (sm_%d) decode %.3f ms, prompt %.2f ms, %.2f GiB free; B %s (sm_%d) decode %.3f ms, "
                     "prompt %.2f ms, %.2f GiB free -> split %d (decode-balanced%s), %d (prompt-balanced%s); peer share %.2f (by time %.2f, B holds "
                     "%.2f-%.2f%s)\n", ta.name.c_str(), ta.cc, ta.dec, ta.pp, (double) fa / GiB, tb.name.c_str(), tb.cc, tb.dec, tb.pp, (double) fb / GiB,
                     kd, fit_d ? ", estimated to keep every card's experts in its VRAM" : "; no split is estimated to keep every expert in VRAM: the one "
                     "estimated to keep the most", kp, fit_p ? ", estimated all in VRAM" : ", the most in VRAM", f, f_t, f_lo, f_hi,
                     f_lo > f_hi ? ": not every expert fits" : "");
        if (split_auto) split_k = split_auto == 2 ? kp : kd;
        if (peer_auto) peer_split = f;
    }
    if (split_k > 0) E.l1 = split_k;
    if (kv_res > 0) {
#if !defined(STRATA_G4_CPU_POOL)
        std::fprintf(stderr, "strata-gemma4: --kv-resident: this build has no CPU thread pool (STRATA_NATIVE_EXPERTS)\n");
        return 2;
#endif
        const char* any = std::getenv("STRATA_G4_KV_RES_ANY");   // (tests: any context)
        if (kvq || std::getenv("STRATA_G4_ATT_F32") || peer_dev >= 0 || split_k > 0 || !dump_layers.empty()) {
            std::fprintf(stderr, "strata-gemma4: --kv-resident takes fp16 K/V and one card (not with --kv int8, STRATA_G4_ATT_F32, "
                         "--peer-device, --layer-split or --dump-layers)\n");
            return 2;
        }
        if (kv_res >= ctx) {
            std::fprintf(stderr, "strata-gemma4: --kv-resident %d keeps every cell of a %d context in VRAM: it would do nothing\n", kv_res, ctx);
            return 2;
        }
        if (ctx <= 32768 && !(any && any[0] == '1')) {
            std::fprintf(stderr, "strata-gemma4: --kv-resident is for contexts above 32K: at %d a session's global K/V is %.2f GiB, "
                             "which VRAM holds, and the CPU's attention would only slow decode (leave it off)\n", ctx,
                             (double) ctx * 20480.0 / (1ull << 30));
            return 2;
        }
        E.kv_res = kv_res;
        E.park_max = kv_park;
        E.use_graph = false;   // (host work in every global layer)
    }
    if (kv_park > 0 && kv_res == 0) {
        std::fprintf(stderr, "strata-gemma4: --kv-park needs --kv-resident (a conversation's global K/V must already be in RAM)\n");
        return 2;
    }
    if (pool_req) {
#if !defined(STRATA_G4_CPU_POOL)
        std::fprintf(stderr, "strata-gemma4: --expert-pool: this build has no CPU expert pool (STRATA_NATIVE_EXPERTS)\n");
        return 2;
#endif
        if (peer_dev >= 0 || split_k > 0) { std::fprintf(stderr, "strata-gemma4: --expert-pool is not for --peer-device / --layer-split\n"); return 2; }
        if (adapt == 1) { std::fprintf(stderr, "strata-gemma4: --expert-pool does not take --expert-adapt on (the pool's experts are fixed)\n"); return 2; }
        adapt = 0;
    }
    E.init(m, ctx, chunk, n_sess);
    Model m1;   // --layer-split: card B's copy of the dense weights, its experts and its engine
    Engine E1;
    if (split_k > 0) {
        int dev_a = 0, n = 0;
        CK(cudaGetDevice(&dev_a));
        CK(cudaGetDeviceCount(&n));
        int ok = 0;
        if (split_dev < 0 || split_dev >= n || split_dev == dev_a) { std::fprintf(stderr, "strata-gemma4: --split-device %d: not another CUDA device\n", split_dev); return 2; }
        CK(cudaDeviceCanAccessPeer(&ok, split_dev, dev_a));
        E.p2p = ok != 0 && !std::getenv("STRATA_G4_NO_P2P");   // (Phase 5: without peer access the hand-offs are staged copies;
                                                               // decode without graphs.  STRATA_G4_NO_P2P=1, tests: that path)
        if (!E.p2p) E.use_graph = false;
        Engine::OnDev on(split_dev);
        if (E.p2p) {
            const cudaError_t pe = cudaDeviceEnablePeerAccess(dev_a, 0);
            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { std::fprintf(stderr, "strata-gemma4: peer access: %s\n", cudaGetErrorString(pe)); return 1; }
            (void) cudaGetLastError();
        }
        const std::string err = map_model(model, m1, true);
        if (!err.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return 1; }
        E1.kvq = kvq;
        E1.att_f32 = E.att_f32;
        E1.l0 = split_k;
        E1.l1 = m.n_layer;
        E1.init(m1, ctx, chunk, n_sess);
        E.next = &E1;
    }
    if (peer_dev >= 0) {
        const std::string pe = E.peer_init(peer_dev);
        if (!pe.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe.c_str()); return 1; }
    }
    {
        uint64_t g = 0, r = 0;
        kv_bytes(m, ctx, g, r, kvq != 0);
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-gemma4: context %d, chunk %d, %d session(s): K/V %s %.2f GiB (global %.2f + rings %.2f per "
                     "session), engine buffers and K/V %.2f GiB, %.2f GiB free of %.2f%s\n", ctx, E.tmax, n_sess, kvq ? "int8" : "fp16",
                     gib((g + r) * (uint64_t) n_sess), gib(g), gib(r), gib(E.buf_bytes), gib(fr), gib(tot),
                     E.att_f32 ? " (STRATA_G4_ATT_F32: FP32 prompt attention)" : "");
    }
    {
        // Phase 1a: the experts - every one in VRAM when they fit beside the buffers and K / V (leaving --vram-reserve-mib),
        // else as many as fit, in --expert-profile order, the rest in pinned RAM; --expert-cache N% / GiB asks for fewer
        // the VRAM order: --expert-profile, else STRATA_GEMMA4_EXPERT_PROFILE, else the default profile beside the engine
        // (gemma4-26b-a4b-expert-profile.strp, terminal/data's copy), else round robin (decision 28)
        std::string profile_src = expert_profile.empty() ? "" : "--expert-profile";
        if (expert_profile.empty()) {
            if (const char* v = std::getenv("STRATA_GEMMA4_EXPERT_PROFILE")) { expert_profile = v; profile_src = "STRATA_GEMMA4_EXPERT_PROFILE"; }
        }
#if !defined(_WIN32)
        if (expert_profile.empty()) {
            char buf[4096];
            const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
            if (n > 0) {
                std::string dir(buf, (size_t) n);
                dir = dir.substr(0, dir.find_last_of('/') + 1);
                const std::string f = dir + "gemma4-26b-a4b-expert-profile.strp";
                if (std::FILE* t = std::fopen(f.c_str(), "rb")) { std::fclose(t); expert_profile = f; profile_src = "default"; }
            }
        }
#endif
        std::vector<std::pair<int, int>> rank;
        const std::string re = expert_rank(m, expert_profile, rank);
        if (!re.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", re.c_str()); return 2; }
        size_t fr = 0, tot = 0;
        CK(cudaMemGetInfo(&fr, &tot));
        const size_t one = m.layers[0].gu_bytes + m.layers[0].dn_bytes;
        const int pairs = m.n_layer * m.E;
        const double room = (double) fr - (double) vram_reserve_mib * 1048576.0;
        int n_res = room > 0 ? (int) std::min<double>(pairs, room / (double) one) : 0;
        if (!expert_cache.empty() && expert_cache != "auto") {
            const double v = std::atof(expert_cache.c_str());
            const int want = expert_cache.back() == '%' ? (int) std::lround(pairs * v / 100.0) : (int) (v * (1ull << 30) / (double) one);
            n_res = std::min(n_res, std::max(0, want));
        }
        const auto p0 = Clock::now();
        if (split_k > 0) {   // --layer-split: each card's layers' experts in its VRAM in profile order, the rest in pinned RAM
            std::vector<std::pair<int, int>> ra, rb;
            for (const auto& pr : rank) (pr.first < split_k ? ra : rb).push_back(pr);
            const int na = std::min<int>((int) ra.size(), room > 0 ? (int) (room / (double) one) : 0);
            std::string pe = place_experts(m, na, ra, false, 0, split_k);
            if (!pe.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe.c_str()); return 1; }
            size_t frb = 0, totb = 0;
            {
                Engine::OnDev on(split_dev);
                CK(cudaMemGetInfo(&frb, &totb));
                const double room_b = (double) frb - (double) vram_reserve_mib * 1048576.0;
                const int nb = std::min<int>((int) rb.size(), room_b > 0 ? (int) (room_b / (double) one) : 0);
                pe = place_experts(m1, nb, rb, false, split_k, m.n_layer);
                if (!pe.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe.c_str()); return 1; }
                CK(cudaMemGetInfo(&frb, &totb));
            }
            CK(cudaMemGetInfo(&fr, &tot));
            int dev_a = 0;
            CK(cudaGetDevice(&dev_a));
            std::fprintf(stderr, "strata-gemma4: --layer-split %d: layers 0-%d on device %d (experts %d of %d in VRAM, %.2f GiB), layers %d-%d on "
                         "device %d (experts %d of %d in VRAM, %.2f GiB; dense weights %.2f GiB, its buffers and K/V %.2f GiB), %s order, placed "
                         "in %.1f s; free: A %.2f GiB of %.2f, B %.2f GiB of %.2f (--vram-reserve-mib %d on each)\n", split_k, split_k - 1, dev_a,
                         m.exp_resident, (int) ra.size(), gib(m.exp_vram), split_k, m.n_layer - 1, split_dev, m1.exp_resident, (int) rb.size(),
                         gib(m1.exp_vram), gib(m1.dev_bytes), gib(E1.buf_bytes),
                         expert_profile.empty() ? "round robin" : (profile_src + " " + expert_profile).c_str(), ms_since(p0) / 1000.0, gib(fr),
                         gib(tot), gib(frb), gib(totb), vram_reserve_mib);
        } else if (peer_dev >= 0) {   // Phase 4: every expert in VRAM on A or B (B leaves --vram-reserve-mib free too); no RAM tier
            size_t frb = 0, totb = 0;
            {
                Engine::OnDev on(peer_dev);
                CK(cudaMemGetInfo(&frb, &totb));
            }
            const double room_b = (double) frb - (double) vram_reserve_mib * 1048576.0;
            const int n_b = room_b > 0 ? (int) std::min<double>(pairs, room_b / (double) one) : 0;
            const std::string pe = place_experts_peer(m, E.pr, rank, n_res, n_b, peer_split);
            if (!pe.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe.c_str()); return 1; }
            CK(cudaMemGetInfo(&fr, &tot));
            {
                Engine::OnDev on(peer_dev);
                CK(cudaMemGetInfo(&frb, &totb));
            }
            int dev_a = 0;
            CK(cudaGetDevice(&dev_a));
            std::fprintf(stderr, "strata-gemma4: --peer-device %d (--peer-split %s): experts %d on card A (device %d, %.2f GiB), %d on card B "
                         "(device %d, %.2f GiB; its buffers %.2f GiB), %s order, placed in %.1f s; free: A %.2f GiB of %.2f, B %.2f GiB of %.2f "
                         "(--vram-reserve-mib %d on each)\n", peer_dev, peer_split < 0 ? "fill" : std::to_string(peer_split).substr(0, 4).c_str(),
                         pairs - E.pr.n_exp, dev_a, gib(m.exp_vram), E.pr.n_exp, peer_dev, gib(E.pr.exp_vram), gib(E.pr.buf_bytes),
                         expert_profile.empty() ? "round robin" : (profile_src + " " + expert_profile).c_str(), ms_since(p0) / 1000.0,
                         gib(fr), gib(tot), gib(frb), gib(totb), vram_reserve_mib);
        } else {
        // decision 31: auto = on when experts are offloaded and the host's available RAM (MemAvailable) holds every expert's
        // pinned home plus 8 GiB; with every expert in VRAM it stays off and pins nothing; on / off always win
        bool adapting = adapt == 1 && n_res < pairs;
        if (adapt == -1 && n_res < pairs) {
            const double need = (double) m.exp_bytes + 8.0 * (1ull << 30);
            double avail = -1;
#if !defined(_WIN32)
            if (std::FILE* mi = std::fopen("/proc/meminfo", "r")) {
                char key[64];
                unsigned long long kb = 0;
                char unit[16];
                while (std::fscanf(mi, "%63s %llu %15s", key, &kb, unit) == 3)
                    if (std::strcmp(key, "MemAvailable:") == 0) { avail = (double) kb * 1024.0; break; }
                std::fclose(mi);
            }
#endif
            adapting = avail >= need;
            if (!adapting)
                std::fprintf(stderr, "strata-gemma4: adaptive expert swaps off: needs %.1f GiB of free RAM, %s available\n",
                             need / (1ull << 30), avail < 0 ? "unknown" : (std::to_string((int) (avail / (1ull << 30) * 10) / 10.0).substr(0, 5) + " GiB").c_str());
        }
        const std::string pe = place_experts(m, n_res, rank, adapting);
        if (!pe.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe.c_str()); return 1; }
        if (m.exp_resident < pairs) {
            E.d_hits = dalloc<unsigned long long>(2);
        }
        if (adapting) {
            E.ad.budget = (size_t) adapt_mib << 20;
            E.ad.every = adapt_every;
            E.adapt_init();
            std::fprintf(stderr, "strata-gemma4: --expert-adapt: every %d decode rows, decay %.2f, gain %.1f, up to %d MiB a round "
                         "(every expert's home in pinned RAM)\n", E.ad.every, E.ad.decay, E.ad.gain, adapt_mib);
        }
#if defined(STRATA_G4_CPU_POOL)
        if (pool_req && m.exp_resident == pairs) {
            std::fprintf(stderr, "strata-gemma4: --expert-pool: every expert is in VRAM, the pool has nothing to do (not started)\n");
        } else if (pool_req) {
            const std::string pe2 = E.pool_init(pool_workers, pcie_frac, rank);
            if (!pe2.empty()) { std::fprintf(stderr, "strata-gemma4: %s\n", pe2.c_str()); return 1; }
            std::fprintf(stderr, "strata-gemma4: --expert-pool on: %d threads (the host one of them; %s), the experts in RAM: %d on the CPU "
                         "pool (GELU rows, ggml-cpu's Q4_0 dot), %d read by the GPU (--pcie-frac %.2f); decode without graphs\n",
                         E.xpl.threads, E.xpl.pool->placement_line().c_str(), E.xpl.n_cpu, E.xpl.n_ram, pcie_frac);
        }
#endif
        CK(cudaMemGetInfo(&fr, &tot));
        std::fprintf(stderr, "strata-gemma4: experts: %d of %d in VRAM (%.2f GiB), %d in pinned RAM (%.2f GiB), %s order, placed in "
                     "%.1f s; %.2f GiB free of %.2f\n", m.exp_resident, pairs, gib(m.exp_vram), pairs - m.exp_resident,
                     gib(m.exp_ram), expert_profile.empty() ? "round robin" : (profile_src + " " + expert_profile).c_str(), ms_since(p0) / 1000.0,
                     gib(fr), gib(tot));
        }
    }
#if defined(STRATA_G4_CPU_POOL)
    if (kv_res > 0) {   // the CPU attention's threads: the expert pool's when it runs, else its own (--pool-workers in all)
        if (E.pool_on()) E.res_pool = E.xpl.pool.get();
        else {
            E.res_own = std::make_unique<strata::kernels::cpu::ExpertPool>(std::max(0, pool_workers - 1), true, true);
            E.res_pool = E.res_own.get();
        }
        E.res_threads = E.res_pool->workers() + (E.res_pool->host_works() ? 1 : 0);
        const double cell = (double) m.n_global * 2 * m.hkv_g * m.hd_g * 2;   // bytes of one position's global K / V
        std::fprintf(stderr, "strata-gemma4: --kv-resident %d: the %d global layers keep their newest %d cells in VRAM (%.0f MiB a session), "
                     "every cell in pinned RAM as the session grows (%d-cell blocks, %.0f MiB a block); the cells before the window "
                     "on the CPU (%d threads, %s), merged with the GPU's; decode without graphs\n", kv_res, m.n_global, kv_res,
                     cell * E.Wg / 1048576.0, E.kBS, cell * E.kBS / 1048576.0, E.res_threads, strata::gemma4::cpu_attn_isa());
    }
#endif
    E.reset();
    if (!dump_profile.empty()) E.hist_on();
    if (!dump_routing.empty()) E.rlog_on();
    if (warm) E.warmup();
    if (E.d_hist) CK(cudaMemset(E.d_hist, 0, (size_t) 2 * m.n_layer * m.E * 8));   // (the warmup's routings not counted)
    if (!dump_routing.empty()) {
        E.rlog = std::fopen(dump_routing.c_str(), "wb");
        if (!E.rlog) { std::fprintf(stderr, "strata-gemma4: cannot write %s\n", dump_routing.c_str()); return 2; }
    }
    struct AtExit {   // the Phase 0 files on every way out (serve's QUIT / EOF too)
        Engine& E;
        std::string prof;
        ~AtExit() {
            if (!prof.empty()) E.write_profile(prof);
            if (E.adapt_on())
                std::fprintf(stderr, "strata-gemma4: --expert-adapt: %lld rounds, %lld experts swapped in (%.2f GiB copied); %s\n", E.ad.rounds,
                             E.ad.swaps, gib((uint64_t) E.ad.swap_bytes), E.hit_line().c_str());
            if (E.rlog) {
                std::fclose(E.rlog);
                std::fprintf(stderr, "strata-gemma4: routing log: %lld decode rows\n", E.rlog_rows);
            }
        }
    } at_exit{E, dump_profile};
    if (bench_rows > 0 && E.next && E.pipe && bench_rows >= 2) {
        // Phase 4, --layer-split: the slot groups - bench_rows sessions in two groups in flight (64-token prompts), 64 steps
        // of each group; then the same rows as one batch (step_rows) for comparison
        std::mt19937 rng(4321);
        const int n = std::min(bench_rows, kGemmT);
        std::vector<Engine::Row> rows((size_t) n);
        for (int s = 0; s < n; ++s) {
            std::vector<int32_t> pr(64);
            for (auto& t : pr) t = (int32_t) (rng() % 200000u);
            E.select(s);
            E.reset();
            E.process(pr.data(), (int64_t) pr.size(), [](int64_t) {});
            rows[(size_t) s] = {s, E.greedy()};
            E.sess[(size_t) s].pos = E.pos;
        }
        const int n0 = (n + 1) / 2, n1 = n - n0;
        E.group_issue(0, rows.data(), n0);
        E.group_issue(1, rows.data() + n0, n1);
        int g = 0;
        double t_wait = 0, t_issue = 0;
        auto step = [&] {
            const auto f0 = Clock::now();
            E.group_finish(g);
            t_wait += ms_since(f0);
            Engine::Row* rg = rows.data() + (g == 0 ? 0 : n0);
            for (int r = 0; r < E.grp[g].nb; ++r) rg[r].tok = E.rows_pick[g * (kGemmT / 2) + r];
            const auto i0 = Clock::now();
            E.group_issue(g, rg, E.grp[g].nb);
            t_issue += ms_since(i0);
            g = 1 - g;
        };
        for (int w = 0; w < 8; ++w) step();
        t_wait = t_issue = 0;
        const auto a0 = Clock::now();
        for (int w = 0; w < 128; ++w) step();
        const double ms = ms_since(a0);
        std::printf("bench groups %d+%d rows: %.2f ms per group step, %.1f tok/s per row, %.1f tok/s in all\n", n0, n1, ms / 128.0,
                    64.0 * 1000.0 / ms, 128.0 / 2.0 * n * 1000.0 / ms);
        std::printf("bench groups: host %.2f ms waiting and %.2f ms issuing per group step\n", t_wait / 128.0, t_issue / 128.0);
        E.group_finish(g);
        E.group_finish(1 - g);
        E.groups_sync();
        CK(cudaStreamSynchronize(E.st));
        const auto b0 = Clock::now();
        for (int w = 0; w < 64; ++w) {
            E.step_rows(rows.data(), n);
            for (int s = 0; s < n; ++s) rows[(size_t) s].tok = E.rows_pick[s];
        }
        const double mb = ms_since(b0);
        std::printf("bench rows %d (one batch): %.2f ms per window, %.1f tok/s per row\n", n, mb / 64.0, 64.0 * 1000.0 / mb);
        return 0;
    }
    if (bench_rows > 0) {
        // Phase 0: decode windows of nb = 1, 2, 4, 8 .. bench_rows sessions at once (one row each, the batch path), each session
        // after its own 64-token prompt; 64 windows per nb; then the single-session decode path for comparison
        std::mt19937 rng(4321);
        for (int nb = 1; nb <= bench_rows; nb = nb < 8 ? nb * 2 : nb + 8) {
            const int n = std::min(nb, bench_rows);
            std::vector<Engine::Row> rows((size_t) n);
            for (int s = 0; s < n; ++s) {
                std::vector<int32_t> pr(64);
                for (auto& t : pr) t = (int32_t) (rng() % 200000u);
                E.select(s);
                E.reset();
                E.process(pr.data(), (int64_t) pr.size(), [](int64_t) {});
                rows[(size_t) s] = {s, E.greedy()};
                E.sess[(size_t) s].pos = E.pos;
            }
            E.step_rows(rows.data(), n);   // (captures this size's graph)
            for (int s = 0; s < n; ++s) rows[(size_t) s].tok = E.rows_pick[s];
            CK(cudaStreamSynchronize(E.st));
            const auto a0 = Clock::now();
            for (int w = 0; w < 64; ++w) {
                E.step_rows(rows.data(), n);
                for (int s = 0; s < n; ++s) rows[(size_t) s].tok = E.rows_pick[s];
            }
            const double ms = ms_since(a0);
            std::printf("bench rows %d: %.2f ms per window, %.1f tok/s per row, %.1f tok/s in all\n", n, ms / 64.0,
                        64.0 * 1000.0 / ms, 64.0 * n * 1000.0 / ms);
            std::fflush(stdout);
            if (n == bench_rows) break;
        }
        E.select(0);
        E.reset();
        std::vector<int32_t> pr(64);
        for (auto& t : pr) t = (int32_t) (rng() % 200000u);
        E.process(pr.data(), 64, [](int64_t) {});
        int nx = E.greedy();
        const auto a0 = Clock::now();
        for (int i = 0; i < 64; ++i) {
            const int32_t one = nx;
            E.process(&one, 1, [](int64_t) {});
            nx = E.greedy();
        }
        std::printf("bench single-session decode path (%s): %.1f tok/s\n", E.use_graph ? "graph" : "no graph", 64.0 * 1000.0 / ms_since(a0));
        return 0;
    }
    if (const char* v = std::getenv("STRATA_G4_SPLIT_AT"))
        for (const int32_t b : parse_ids(v)) E.split_at.push_back(b);
    if (serve_mode) {
        Serve sv(E);
        return sv.run();
    }
    if (bench_pp > 0 || bench_tg > 0) {
        std::vector<int32_t> toks((size_t) std::max(bench_pp, 1));
        std::mt19937 rng(1234);
        for (auto& t : toks) t = (int32_t) (rng() % 200000u);
        const int reps = std::getenv("STRATA_G4_BENCH_REPS") ? std::max(1, std::atoi(std::getenv("STRATA_G4_BENCH_REPS"))) : 3;
        for (int rep = 0; rep < reps; ++rep) {
            E.reset();
            const auto a0 = Clock::now();
            E.process(toks.data(), (int64_t) toks.size(), [](int64_t) {});
            CK(cudaStreamSynchronize(E.st));
            const double pp_ms = ms_since(a0);
            E.treport();
            const auto a1 = Clock::now();
            int nx = E.greedy();
            for (int i = 0; i < bench_tg; ++i) {
                const int32_t one = nx;
                E.process(&one, 1, [](int64_t) {});
                nx = E.greedy();
            }
            const double tg_ms = ms_since(a1);
            std::printf("bench %d: pp%d %.1f tok/s, tg%d %.1f tok/s%s%s\n", rep, (int) toks.size(),
                        (double) toks.size() / (pp_ms / 1000.0), bench_tg, bench_tg > 0 ? (double) bench_tg / (tg_ms / 1000.0) : 0.0,
                        E.d_hits ? ", " : "", E.d_hits ? E.hit_line().c_str() : "");
            std::fflush(stdout);
        }
        return 0;
    }
    if (!dump_layers.empty()) E.dump_layers = std::fopen(dump_layers.c_str(), "wb");
    if (!tokens_file.empty()) {
        std::FILE* tf = std::fopen(tokens_file.c_str(), "r");
        if (!tf) { std::fprintf(stderr, "strata-gemma4: cannot open %s\n", tokens_file.c_str()); return 2; }
        std::string line;
        int idx = 0;
        // STRATA_G4_TOKEN_TIMES=F: each decode step's wall time (ms, from one pick to the next), one per line
        std::FILE* tt = std::getenv("STRATA_G4_TOKEN_TIMES") ? std::fopen(std::getenv("STRATA_G4_TOKEN_TIMES"), "w") : nullptr;
        if (tt) std::setvbuf(tt, nullptr, _IOLBF, 0);   // (a line a step: a watcher sees the decode as it runs)
        Clock::time_point t_last = Clock::now();
        for (int ch = std::fgetc(tf);; ch = std::fgetc(tf)) {
            if (ch != '\n' && ch != EOF) { line += (char) ch; continue; }
            const std::vector<int32_t> pr = parse_ids(line.c_str());
            line.clear();
            if (!pr.empty()) {
                E.reset();
                const auto b0 = Clock::now();
                E.process(pr.data(), (int64_t) pr.size(), [](int64_t) {});
                const double pms = ms_since(b0);
                E.treport();
                std::vector<int32_t> g;
                const auto b1 = Clock::now();
                for (int i = 0; i < n_gen; ++i) {
                    if (tt) { const double now = ms_since(t_last); if (i > 0) std::fprintf(tt, "%.3f\n", now); t_last = Clock::now(); }
                    const int a = E.greedy();
                    g.push_back(a);
                    if (i + 1 == n_gen || (int64_t) pr.size() + i + 1 >= ctx || (stop_eos && is_eos(a))) break;
                    const int32_t nx = a;
                    E.process(&nx, 1, [](int64_t) {});
                }
                std::printf("gen[%d]:", idx);
                for (int t : g) std::printf(" %d", t);
                std::printf("\n");
                std::fflush(stdout);
                std::fprintf(stderr, "strata-gemma4: [%d] prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms "
                             "(%.1f tok/s)%s%s\n", idx, pr.size(), pms, pr.size() / (pms / 1000.0), g.size(), ms_since(b1),
                             g.size() / (ms_since(b1) / 1000.0), E.d_hits ? ", " : "", E.d_hits ? E.hit_line().c_str() : "");
                ++idx;
            }
            if (ch == EOF) break;
        }
        std::fclose(tf);
        if (tt) std::fclose(tt);
        return 0;
    }
    auto ids_arg = [](const std::string& v) -> std::string {   // "@path": the ids from a file (a 32K prompt is too long
        if (v.empty() || v[0] != '@') return v;                     // for one argument)
        std::FILE* f = std::fopen(v.c_str() + 1, "rb");
        if (!f) { std::fprintf(stderr, "strata-gemma4: cannot open %s\n", v.c_str() + 1); std::exit(2); }
        std::string s;
        char buf[65536];
        for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) s.append(buf, k);
        std::fclose(f);
        return s;
    };
    tokens = ids_arg(tokens);
    force = ids_arg(force);
    const std::vector<int32_t> prompt = parse_ids(tokens.c_str()), forced = parse_ids(force.c_str());
    if (prompt.empty()) { std::fprintf(stderr, "strata-gemma4: --tokens, --serve, --info or --bench-pp is required\n"); return 2; }
    if ((int64_t) prompt.size() + n_gen > ctx) { std::fprintf(stderr, "strata-gemma4: prompt + --n exceeds the context\n"); return 2; }
    if (!forced.empty()) n_gen = (int) forced.size() + 1;
    FILE* ff = dump_full.empty() ? nullptr : std::fopen(dump_full.c_str(), "wb");
    std::vector<float> lg;
    std::vector<int32_t> gen;
    const auto a0 = Clock::now();
    E.process(prompt.data(), (int64_t) prompt.size(), [](int64_t) {});
    const double pp_ms = ms_since(a0);
    const auto a1 = Clock::now();
    for (int i = 0; i < n_gen; ++i) {
        const int a = E.greedy();
        gen.push_back(a);
        if (ff) {
            E.host_logits(lg);
            std::fwrite(lg.data(), 4, lg.size(), ff);
        }
        if (i + 1 == n_gen) break;
        const int32_t nx = i < (int) forced.size() ? forced[(size_t) i] : a;
        E.process(&nx, 1, [](int64_t) {});
    }
    if (ff) std::fclose(ff);
    if (E.dump_layers) std::fclose(E.dump_layers);
    std::printf("gen:");
    for (int t : gen) std::printf(" %d", t);
    std::printf("\n");
    std::fprintf(stderr, "strata-gemma4: prompt %zu tokens in %.1f ms (%.1f tok/s), %zu generated in %.1f ms (%.1f tok/s)\n",
                 prompt.size(), pp_ms, prompt.size() / (pp_ms / 1000.0), gen.size(), ms_since(a1),
                 gen.size() / (ms_since(a1) / 1000.0));
    return 0;
}
