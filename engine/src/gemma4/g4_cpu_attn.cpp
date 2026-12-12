// src/gemma4/g4_cpu_attn.cpp - Phase 3 (--kv-resident): one KV head's attention over the cells kept in RAM, on the CPU.
//
// A global layer's K / V cells live in pinned RAM blocks of `bs` cells ([kv head][bs][hd] FP16 each, K and V apart).
// For one query row and one KV head, its G query heads (q: G x hd floats, normed and roped as the GPU made them) attend
// over cells [c0, c1): the partial a split-K attention chunk gives - m = the largest score, l = sum exp(s - m),
// acc = sum exp(s - m) v - so the GPU merges it with its own chunks (k_attn_merge2).  Scores are q . k with scale 1
// (Gemma 4), sums in FP32.  AVX-512F where the CPU has it, else AVX2 + F16C + FMA, else scalar; the same arithmetic order
// within a path (cells in order, 16-wide lanes summed the same way), not bit-equal across paths or to the GPU.
#include "g4_cpu_attn.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::gemma4 {

namespace {

constexpr int kTile = 32;   // cells scored before the running max / sums are updated

inline float h2f(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s;
        else {   // subnormal
            int ee = -1;
            uint32_t mm = m;
            do { ++ee; mm <<= 1; } while (!(mm & 0x400));
            f = s | ((uint32_t) (127 - 15 - ee) << 23) | ((mm & 0x3ff) << 13);
        }
    } else if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 127 - 15) << 23) | (m << 13);
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

/// Scores of `n` cells (rows k, hd each) for G query heads: sc[g][j].
template <int G>
void scores_scalar(const float* q, const uint16_t* k, int hd, int n, float sc[][kTile]) {
    for (int j = 0; j < n; ++j) {
        const uint16_t* kr = k + (size_t) j * hd;
        for (int g = 0; g < G; ++g) {
            float s = 0.f;
            for (int d = 0; d < hd; ++d) s += q[(size_t) g * hd + d] * h2f(kr[d]);
            sc[g][j] = s;
        }
    }
}
template <int G>
void pv_scalar(const float sc[][kTile], const uint16_t* v, int hd, int n, float* acc) {
    for (int j = 0; j < n; ++j) {
        const uint16_t* vr = v + (size_t) j * hd;
        for (int d = 0; d < hd; ++d) {
            const float x = h2f(vr[d]);
            for (int g = 0; g < G; ++g) acc[(size_t) g * hd + d] += sc[g][j] * x;
        }
    }
}

#if defined(__x86_64__) || defined(_M_X64)
template <int G>
__attribute__((target("avx512f"))) void scores_512(const float* q, const uint16_t* k, int hd, int n, float sc[][kTile]) {
    for (int j = 0; j < n; ++j) {
        const uint16_t* kr = k + (size_t) j * hd;
        __m512 a[G];
        for (int g = 0; g < G; ++g) a[g] = _mm512_setzero_ps();
        for (int d = 0; d < hd; d += 16) {
            const __m512 kv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(kr + d)));
            for (int g = 0; g < G; ++g) a[g] = _mm512_fmadd_ps(_mm512_loadu_ps(q + (size_t) g * hd + d), kv, a[g]);
        }
        for (int g = 0; g < G; ++g) sc[g][j] = _mm512_reduce_add_ps(a[g]);
    }
}
template <int G>
__attribute__((target("avx512f"))) void pv_512(const float sc[][kTile], const uint16_t* v, int hd, int n, float* acc) {
    for (int d = 0; d < hd; d += 16) {
        __m512 a[G];
        for (int g = 0; g < G; ++g) a[g] = _mm512_loadu_ps(acc + (size_t) g * hd + d);
        for (int j = 0; j < n; ++j) {
            const __m512 vv = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + (size_t) j * hd + d)));
            for (int g = 0; g < G; ++g) a[g] = _mm512_fmadd_ps(_mm512_set1_ps(sc[g][j]), vv, a[g]);
        }
        for (int g = 0; g < G; ++g) _mm512_storeu_ps(acc + (size_t) g * hd + d, a[g]);
    }
}
template <int G>
__attribute__((target("avx2,f16c,fma"))) void scores_256(const float* q, const uint16_t* k, int hd, int n, float sc[][kTile]) {
    for (int j = 0; j < n; ++j) {
        const uint16_t* kr = k + (size_t) j * hd;
        __m256 a[G];
        for (int g = 0; g < G; ++g) a[g] = _mm256_setzero_ps();
        for (int d = 0; d < hd; d += 8) {
            const __m256 kv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kr + d)));
            for (int g = 0; g < G; ++g) a[g] = _mm256_fmadd_ps(_mm256_loadu_ps(q + (size_t) g * hd + d), kv, a[g]);
        }
        for (int g = 0; g < G; ++g) {
            __m128 s = _mm_add_ps(_mm256_castps256_ps128(a[g]), _mm256_extractf128_ps(a[g], 1));
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_movehdup_ps(s));
            sc[g][j] = _mm_cvtss_f32(s);
        }
    }
}
template <int G>
__attribute__((target("avx2,f16c,fma"))) void pv_256(const float sc[][kTile], const uint16_t* v, int hd, int n, float* acc) {
    for (int d = 0; d < hd; d += 8) {
        __m256 a[G];
        for (int g = 0; g < G; ++g) a[g] = _mm256_loadu_ps(acc + (size_t) g * hd + d);
        for (int j = 0; j < n; ++j) {
            const __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + (size_t) j * hd + d)));
            for (int g = 0; g < G; ++g) a[g] = _mm256_fmadd_ps(_mm256_set1_ps(sc[g][j]), vv, a[g]);
        }
        for (int g = 0; g < G; ++g) _mm256_storeu_ps(acc + (size_t) g * hd + d, a[g]);
    }
}
#endif

int isa() {
    static const int v = [] {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c")) return 1;
#endif
        return 0;
    }();
    return v;
}

template <int G>
void partial_g(const CpuAttnRange& r, float* acc, float* m, float* l) {
    const int hd = r.hd;
    float sc[G][kTile];
    for (int g = 0; g < G; ++g) { m[g] = -INFINITY; l[g] = 0.f; }
    std::memset(acc, 0, sizeof(float) * (size_t) G * hd);
    const int mode = isa();
    for (int64_t c = r.c0; c < r.c1;) {
        const int64_t b = c / r.bs, off = c % r.bs;
        const int n = (int) std::min<int64_t>({(int64_t) kTile, r.c1 - c, r.bs - off});
        const uint16_t* k = r.kblk[b] + ((size_t) r.kvh * r.bs + (size_t) off) * hd;
        const uint16_t* v = r.vblk[b] + ((size_t) r.kvh * r.bs + (size_t) off) * hd;
#if defined(__x86_64__) || defined(_M_X64)
        if (mode == 2) scores_512<G>(r.q, k, hd, n, sc);
        else if (mode == 1) scores_256<G>(r.q, k, hd, n, sc);
        else
#endif
            scores_scalar<G>(r.q, k, hd, n, sc);
        // the running max: acc and l rescaled once per tile; the tile's weights in sc
        for (int g = 0; g < G; ++g) {
            float tm = m[g];
            for (int j = 0; j < n; ++j) tm = std::max(tm, sc[g][j]);
            if (tm > m[g]) {
                const float f = std::isinf(m[g]) ? 0.f : std::exp(m[g] - tm);
                l[g] *= f;
                if (f != 1.f)
                    for (int d = 0; d < hd; ++d) acc[(size_t) g * hd + d] *= f;
                m[g] = tm;
            }
            for (int j = 0; j < n; ++j) {
                const float e = std::exp(sc[g][j] - m[g]);
                sc[g][j] = e;
                l[g] += e;
            }
        }
#if defined(__x86_64__) || defined(_M_X64)
        if (mode == 2) pv_512<G>(sc, v, hd, n, acc);
        else if (mode == 1) pv_256<G>(sc, v, hd, n, acc);
        else
#endif
            pv_scalar<G>(sc, v, hd, n, acc);
        c += n;
    }
}

}  // namespace

const char* cpu_attn_isa() {
    const int v = isa();
    return v == 2 ? "AVX-512F" : v == 1 ? "AVX2+F16C+FMA" : "scalar";
}

void cpu_attn_partial(const CpuAttnRange& r, float* acc, float* m, float* l) {
    if (r.g == 8) partial_g<8>(r, acc, m, l);
    else {   // (Gemma 4's global layers have G = 8; other shapes one head at a time)
        CpuAttnRange one = r;
        one.g = 1;
        for (int g = 0; g < r.g; ++g) {
            one.q = r.q + (size_t) g * r.hd;
            partial_g<1>(one, acc + (size_t) g * r.hd, m + g, l + g);
        }
    }
}

void cpu_attn_combine(int g, int hd, const float* acc2, const float* m2, const float* l2, float* acc, float* m, float* l) {
    for (int k = 0; k < g; ++k) {
        if (std::isinf(m2[k]) && m2[k] < 0) continue;
        const float mm = std::max(m[k], m2[k]);
        const float fa = std::isinf(m[k]) && m[k] < 0 ? 0.f : std::exp(m[k] - mm), fb = std::exp(m2[k] - mm);
        for (int d = 0; d < hd; ++d) acc[(size_t) k * hd + d] = acc[(size_t) k * hd + d] * fa + acc2[(size_t) k * hd + d] * fb;
        l[k] = l[k] * fa + l2[k] * fb;
        m[k] = mm;
    }
}

}  // namespace strata::gemma4
