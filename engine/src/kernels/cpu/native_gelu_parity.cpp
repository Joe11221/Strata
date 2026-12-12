// src/kernels/cpu/native_gelu_parity.cpp - Gemma 4's CPU expert rows (NativeFmt::act_fn 1, GELU with the tanh
// approximation; builds with strata-gemma4 only, STRATA_NATIVE_GELU) on Gemma 4 26B-A4B's shape: Q4_0 gate/up (2 x 704
// rows of 2816) and down (2816 rows of 704), synthetic weights.
//
//   1. the GELU rows (gate/up stage) against FP64 from the same quantized weights and the same Q8_0 activation: only
//      float rounding apart
//   2. the rows and the whole expert against ggml-cpu's own graph (ggml_mul_mat, ggml_gelu, ggml_mul): ggml's GELU
//      goes through its FP16 table, so they agree to that table's rounding, not bit for bit
//   3. the pool (ExpertPool::run_split_multi_native, 1 .. 8 tokens on one expert) against the single-token rows, bit
//      for bit: a token's row does not depend on its group
//   4. SiLU (act_fn 0, every other engine's rows) against ggml's graph with ggml_silu, as before
// Exit 0 when all hold; 77 (skipped) in a build without STRATA_NATIVE_GELU.
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels::cpu;

#if !defined(STRATA_NATIVE_GELU)
int main() {
    std::printf("native_gelu_parity: this build has no NativeFmt::act_fn (STRATA_BUILD_GEMMA4 is OFF): skipped\n");
    return 77;
}
#else
namespace {

constexpr int kH = 2816, kFF = 704, QT = 2;   // Gemma 4 26B-A4B: n_embd, expert width, Q4_0

double rel(const float* a, const float* b, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        num += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
        den += (double) b[i] * b[i];
    }
    return std::sqrt(num / (den > 0 ? den : 1));
}
double gelu64(double x) { return 0.5 * x * (1.0 + std::tanh(0.79788456080286535587989211986876 * x * (1.0 + 0.044715 * x * x))); }
double silu64(double x) { return x / (1.0 + std::exp(-x)); }

std::vector<float> dequant(int type, const uint8_t* q, int64_t n) {
    std::vector<float> f((size_t) n);
    ggml_get_type_traits((ggml_type) type)->to_float(q, f.data(), n);
    return f;
}

struct Expert {
    std::vector<uint8_t> blob;   // [gate rows | up rows | down rows] (the pool's layout)
    NativeFmt f;
};

Expert make_expert(std::mt19937& rng, int act_fn) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> wgu((size_t) 2 * kFF * kH), wd((size_t) kH * kFF);
    for (auto& v : wgu) v = nd(rng) * 0.02f;
    for (auto& v : wd) v = nd(rng) * 0.03f;
    Expert e;
    std::string err;
    if (!native_fmt(QT, QT, kH, kFF, e.f, err)) { std::fprintf(stderr, "native_fmt: %s\n", err.c_str()); std::exit(1); }
    e.f.act_fn = act_fn;
    e.blob.assign(e.f.bytes, 0);
    ggml_quantize_chunk((ggml_type) QT, wgu.data(), e.blob.data(), 0, 2 * kFF, kH, nullptr);   // gate rows, then up rows
    ggml_quantize_chunk((ggml_type) QT, wd.data(), e.blob.data() + e.f.down_off, 0, kH, kFF, nullptr);
    return e;
}

// the CPU path for one token: activation, gate/up rows, the hidden's quantization, down rows
void strata_expert(const Expert& e, const float* x, float* ff, float* out) {
    std::vector<uint8_t> act(kNativeActBytes), hq(kNativeHBytes);
    native_quant_act(e.f, x, act.data());
    const void* a[1] = {act.data()};
    float* fp[1] = {ff};
    native_gu_rows(e.f, e.blob.data(), a, 1, fp, 0, kFF);
    native_quant_h(e.f, ff, hq.data());
    const void* hp[1] = {hq.data()};
    float* op[1] = {out};
    native_down_rows(e.f, e.blob.data(), hp, 1, op, 0, kH);
}

// ggml-cpu's graph for the same expert: gelu (or silu) of the gate product, times the up product, through down
void ggml_expert(const Expert& e, const float* x, bool gelu, float* ff, float* out) {
    ggml_init_params ip = {(size_t) 128 << 20, nullptr, false};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* wg = ggml_new_tensor_2d(ctx, (ggml_type) QT, kH, kFF);
    ggml_tensor* wu = ggml_new_tensor_2d(ctx, (ggml_type) QT, kH, kFF);
    ggml_tensor* wd = ggml_new_tensor_2d(ctx, (ggml_type) QT, kFF, kH);
    std::memcpy(wg->data, e.blob.data(), ggml_nbytes(wg));
    std::memcpy(wu->data, e.blob.data() + e.f.up_off, ggml_nbytes(wu));
    std::memcpy(wd->data, e.blob.data() + e.f.down_off, ggml_nbytes(wd));
    ggml_tensor* xt = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kH);
    std::memcpy(xt->data, x, kH * sizeof(float));
    ggml_tensor* g = ggml_mul_mat(ctx, wg, xt);
    ggml_tensor* u = ggml_mul_mat(ctx, wu, xt);
    ggml_tensor* h = ggml_mul(ctx, gelu ? ggml_gelu(ctx, g) : ggml_silu(ctx, g), u);
    ggml_tensor* o = ggml_mul_mat(ctx, wd, h);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);
    ggml_graph_compute_with_ctx(ctx, gf, 4);
    std::memcpy(ff, h->data, kFF * sizeof(float));
    std::memcpy(out, o->data, kH * sizeof(float));
    ggml_free(ctx);
}

}  // namespace

int main() {
    int bad = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("  %-74s %s\n", what, ok ? "ok" : "FAILED");
        if (!ok) ++bad;
    };
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Expert eg = make_expert(rng, 1);
    std::vector<float> x(kH);
    for (auto& v : x) v = nd(rng);
    x[5] = 30.f;   // a large channel, as the residual stream has

    // 1. the GELU rows against FP64 from the same quantized weights and the same Q8_0 activation
    std::vector<float> ff(kFF), out(kH);
    strata_expert(eg, x.data(), ff.data(), out.data());
    {
        std::vector<uint8_t> act(kNativeActBytes);
        native_quant_act(eg.f, x.data(), act.data());
        const std::vector<float> xa = dequant(eg.f.gu_act, act.data(), kH);   // the activation the dot sees
        const std::vector<float> wgu = dequant(QT, eg.blob.data(), (int64_t) 2 * kFF * kH);
        std::vector<float> ref(kFF);
        double worst = 0;
        for (int r = 0; r < kFF; ++r) {
            double g = 0, u = 0;
            for (int c = 0; c < kH; ++c) {
                g += (double) wgu[(size_t) r * kH + c] * xa[c];
                u += (double) wgu[(size_t) (kFF + r) * kH + c] * xa[c];
            }
            ref[r] = (float) (gelu64(g) * u);
            worst = std::max(worst, std::fabs((double) ff[r] - ref[r]) / (std::fabs(ref[r]) + 1e-3));
        }
        const double e = rel(ff.data(), ref.data(), kFF);
        std::printf("GELU rows (%d x %d, Q4_0) vs FP64 on the same quantized weights and activation: rel %.2e, worst row %.2e\n", kFF, kH, e, worst);
        check(e < 1e-5, "GELU rows = FP64 to float rounding (rel < 1e-5)");
    }
    // 2. against ggml-cpu's graph (ggml_gelu: its FP16 table)
    {
        std::vector<float> gff(kFF), gout(kH);
        ggml_expert(eg, x.data(), true, gff.data(), gout.data());
        const double e_ff = rel(ff.data(), gff.data(), kFF), e_out = rel(out.data(), gout.data(), kH);
        std::printf("GELU vs ggml-cpu's graph (ggml_gelu): rows rel %.2e, whole expert rel %.2e\n", e_ff, e_out);
        check(e_ff < 2e-3 && e_out < 5e-3, "GELU rows and expert = ggml's graph to its FP16 GELU table (2e-3 / 5e-3)");
    }
    // 3. the pool, 1 .. 8 tokens on one expert: each token's output = its single-token rows, bit for bit
    {
        ExpertPool pool(4, false, false);
        for (int nt = 1; nt <= 8; ++nt) {
            std::vector<std::vector<float>> xs((size_t) nt, std::vector<float>(kH)), outs((size_t) nt, std::vector<float>(kH));
            std::vector<std::vector<uint8_t>> acts((size_t) nt, std::vector<uint8_t>(kNativeActBytes));
            ExpertJobMulti job;
            job.blob = eg.blob.data();
            job.nt = nt;
            for (int t = 0; t < nt; ++t) {
                for (auto& v : xs[(size_t) t]) v = nd(rng);
                native_quant_act(eg.f, xs[(size_t) t].data(), acts[(size_t) t].data());
                job.nact[t] = acts[(size_t) t].data();
                job.out[t] = outs[(size_t) t].data();
            }
            pool.run_split_multi_native(eg.f, &job, 1);
            int diff = 0;
            for (int t = 0; t < nt; ++t) {
                std::vector<float> f1(kFF), o1(kH);
                strata_expert(eg, xs[(size_t) t].data(), f1.data(), o1.data());
                if (std::memcmp(o1.data(), outs[(size_t) t].data(), kH * sizeof(float)) != 0) ++diff;
            }
            char what[96];
            std::snprintf(what, sizeof what, "pool, %d token(s): every token's expert output = its single-token rows", nt);
            check(diff == 0, what);
        }
    }
    // 4. SiLU (act_fn 0) unchanged: against ggml's graph with ggml_silu
    {
        std::mt19937 rng2(4242);
        const Expert es = make_expert(rng2, 0);
        std::vector<float> sff(kFF), sout(kH), gff(kFF), gout(kH);
        strata_expert(es, x.data(), sff.data(), sout.data());
        ggml_expert(es, x.data(), false, gff.data(), gout.data());
        const double e_ff = rel(sff.data(), gff.data(), kFF), e_out = rel(sout.data(), gout.data(), kH);
        std::printf("SiLU (act_fn 0) vs ggml-cpu's graph (ggml_silu): rows rel %.2e, whole expert rel %.2e\n", e_ff, e_out);
        check(e_ff < 2e-3 && e_out < 5e-3, "SiLU rows and expert = ggml's graph (the default path)");
        // and the GELU expert really differs from the SiLU one (the field is read)
        check(rel(ff.data(), sff.data(), kFF) > 0.05, "GELU rows differ from SiLU rows on the same weights");
    }
    std::printf("native_gelu_parity: %s\n", bad == 0 ? "PASS" : "FAILED");
    return bad == 0 ? 0 : 1;
}
#endif
