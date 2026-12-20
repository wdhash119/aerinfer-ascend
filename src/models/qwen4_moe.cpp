#include "proto/models/qwen4_forward.h"
#include "proto/artifact/quants.h"
#include "qwen4_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace proto::models {

using namespace detail;

// ===========================================================================
// MoE: router top-k + shared expert
//
// Routed experts are the largest CPU-side cost on the device decode path
// (~1.0e9 weight elements per token across 40 layers). Baseline behaviour
// dequantizes every selected row with TensorView::row_f32_into and runs a
// serial `dot_f` on it inside a per-token loop. This file keeps the exact
// arithmetic (fp32, same dequantizer, same per-row accumulation order) but
// restructures the work:
//   * router logits are computed in parallel over (token, expert);
//   * routed gate/up rows and down rows of all T tokens are flattened into
//     single OpenMP parallel-for regions (better load balance across T and
//     fewer barriers per token);
//   * per-thread row scratch buffers are thread_local and reused;
//   * gate/up and down jobs decode four rows at a time into thread-local
//     buffers and evaluate four dot products with independent accumulators
//     (dot4_rows, fp-contract off), which gives instruction-level parallelism
//     on the in-order aarch64 core without changing any rounding order.
//
// A host-side fp32 dequantization cache was prototyped and measured on this
// host: it requires ~12 MiB per (layer, expert) block (~13-17 GB for a typical
// benchmark working set) and its 3.8 GB/token fp32 read traffic is sensitive
// to OpenMP thread placement across the 4 NUMA nodes (fast when pinned to one
// node, otherwise 3-5x slower than the on-the-fly path). It was therefore
// dropped in favour of the low-memory direct path below.
//
// T-2 additions (each switchable; default on, env value "0" restores the old
// behaviour for A/B and rollback):
//   * Router weight cache (PROTO_MOE_FUSED does not control this): the router
//     matrices ffn_gate_inp.weight / ffn_gate_inp_shexp are kept dequantized
//     in fp32 by TensorView::dequantized() (2 MiB/layer for this model, ~80 MiB
//     over 40 layers) and read directly instead of re-dequantizing 256 rows
//     per token per layer. The fp32 four-row dot is bit-identical to the old
//     row_f32_into + dot_f.
//   * Fused packed dot (PROTO_MOE_FUSED): on the device path the routed
//     gate/up/down rows are read straight from the mmap'd quantized weights
//     and accumulated in NEON registers (artifact::rows_dot_f32,
//     DotMode::kFast) instead of materializing 4 fp32 row buffers and reading
//     them back. Block decode is bit-identical to artifact::dequantize; only
//     the fp32 summation order / FMA rounding differs (max abs error 4e-6 on
//     real rows). The CPU reference path keeps row_f32_into + dot4_rows so
//     its logits stay bit-identical.
//   * Shared expert (PROTO_MOE_SHBATCH / PROTO_MOE_SHCPU): all T tokens go
//     through one batched matmul_w (CPU path is bit-identical: same per-row
//     dot per token). On the device path the default is to evaluate the
//     shared expert with the fused packed CPU kernels too (fp32 accumulate,
//     no host/device round trips): Q8_0 for 40 layers (+ Q5_K blk.40). Setting
//     PROTO_MOE_SHCPU=0 falls back to device matmuls with gate+up fused into
//     one [2*SW, H] fp16 weight / single matmul_f16_a (bit-identical to the
//     per-token n=1 calls in measurement), and PROTO_MOE_SHBATCH=0 restores
//     the original per-token T=1 calls.
// ===========================================================================

namespace {

// Four independent row dot products sharing `x`. Each accumulator visits its
// row in ascending order exactly like dot_f (no reassociation), and
// fp-contract=off keeps the multiply and add separately rounded so every
// result is bit-identical to dot_f(row_r, x, n). The loop is unrolled four
// elements per row to expose independent loads/FMAs.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("fp-contract=off")))
#endif
void dot4_rows(const float* __restrict r0, const float* __restrict r1,
               const float* __restrict r2, const float* __restrict r3,
               const float* __restrict x, int n, float& s0, float& s1, float& s2, float& s3) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const float x0 = x[i + 0], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        const float p00 = r0[i + 0], p01 = r0[i + 1], p02 = r0[i + 2], p03 = r0[i + 3];
        const float p10 = r1[i + 0], p11 = r1[i + 1], p12 = r1[i + 2], p13 = r1[i + 3];
        const float p20 = r2[i + 0], p21 = r2[i + 1], p22 = r2[i + 2], p23 = r2[i + 3];
        const float p30 = r3[i + 0], p31 = r3[i + 1], p32 = r3[i + 2], p33 = r3[i + 3];
        a0 += p00 * x0;
        a0 += p01 * x1;
        a0 += p02 * x2;
        a0 += p03 * x3;
        a1 += p10 * x0;
        a1 += p11 * x1;
        a1 += p12 * x2;
        a1 += p13 * x3;
        a2 += p20 * x0;
        a2 += p21 * x1;
        a2 += p22 * x2;
        a2 += p23 * x3;
        a3 += p30 * x0;
        a3 += p31 * x1;
        a3 += p32 * x2;
        a3 += p33 * x3;
    }
    for (; i < n; ++i) {
        const float xi = x[i];
        a0 += r0[i] * xi;
        a1 += r1[i] * xi;
        a2 += r2[i] * xi;
        a3 += r3[i] * xi;
    }
    s0 = a0;
    s1 = a1;
    s2 = a2;
    s3 = a3;
}

// Feature switch: on unless the environment variable is exactly "0".
bool env_on(const char* name) {
    const char* v = std::getenv(name);
    return !(v && v[0] == '0' && v[1] == '\0');
}

}  // namespace

void Qwen4Forward::moe_forward(uint32_t L, const float* x, int T, std::vector<float>& y) {
    const auto& c = weights_.config();
    const int H = static_cast<int>(c.hidden_size);
    const int E = static_cast<int>(c.num_experts);
    const int K = static_cast<int>(c.num_experts_per_tok);
    const int Wm = static_cast<int>(c.moe_intermediate_size);
    const int SW = static_cast<int>(c.shared_expert_intermediate_size);

    static const bool kFused = env_on("PROTO_MOE_FUSED");
    static const bool kSharedBatch = env_on("PROTO_MOE_SHBATCH");
    static const bool kSharedCpu = env_on("PROTO_MOE_SHCPU");
    static const bool kInt16 = env_on("PROTO_MOE_INT16");

    y.assign(static_cast<size_t>(T) * H, 0.0f);

    const TensorView* router = tv(Qwen4Weights::layer_name(L, "ffn_gate_inp.weight"));
    const TensorView* sgate_in = tv(Qwen4Weights::layer_name(L, "ffn_gate_inp_shexp.weight"));
    const TensorView* g_exps = tv(Qwen4Weights::layer_name(L, "ffn_gate_exps.weight"));
    const TensorView* u_exps = tv(Qwen4Weights::layer_name(L, "ffn_up_exps.weight"));
    const TensorView* d_exps = tv(Qwen4Weights::layer_name(L, "ffn_down_exps.weight"));
    const TensorView* sg = tv(Qwen4Weights::layer_name(L, "ffn_gate_shexp.weight"));
    const TensorView* su = tv(Qwen4Weights::layer_name(L, "ffn_up_shexp.weight"));
    const TensorView* sd = tv(Qwen4Weights::layer_name(L, "ffn_down_shexp.weight"));

    // Router weights cached as fp32 [E, H] / [H] for the lifetime of the
    // weight tensors (TensorView::dequantized() keeps the buffer); avoids
    // re-dequantizing 256 rows of 2048 values per token per layer.
    const float* router_f32 = const_cast<TensorView*>(router)->dequantized();
    const float* sgin_row = const_cast<TensorView*>(sgate_in)->dequantized();

    // --- Router: logits over (token, expert), then per-token top-K (fp32) ---
    std::vector<int> idx_all(static_cast<size_t>(T) * K);
    std::vector<float> wts_all(static_cast<size_t>(T) * K);
    {
        std::vector<float> logits(static_cast<size_t>(T) * E);
        const int egroups = (E + 3) / 4;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int job = 0; job < T * egroups; ++job) {
            const int t = job / egroups;
            const int e0 = (job % egroups) * 4;
            const float* xt = x + static_cast<size_t>(t) * H;
            const int cnt = std::min(4, E - e0);
            if (cnt == 4) {
                const uint8_t* rows[4] = {
                    reinterpret_cast<const uint8_t*>(router_f32 + static_cast<size_t>(e0 + 0) * H),
                    reinterpret_cast<const uint8_t*>(router_f32 + static_cast<size_t>(e0 + 1) * H),
                    reinterpret_cast<const uint8_t*>(router_f32 + static_cast<size_t>(e0 + 2) * H),
                    reinterpret_cast<const uint8_t*>(router_f32 + static_cast<size_t>(e0 + 3) * H)};
                float o[4];
                artifact::rows_dot_f32(GgmlType::F32, rows, xt, o, static_cast<size_t>(H), 4,
                                       artifact::DotMode::kExact);
                float* dst = logits.data() + static_cast<size_t>(t) * E + e0;
                dst[0] = o[0];
                dst[1] = o[1];
                dst[2] = o[2];
                dst[3] = o[3];
            } else {
                for (int k = 0; k < cnt; ++k) {
                    logits[static_cast<size_t>(t) * E + e0 + k] =
                        dot_f(router_f32 + static_cast<size_t>(e0 + k) * H, xt,
                              static_cast<size_t>(H));
                }
            }
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int t = 0; t < T; ++t) {
            std::vector<float> p(static_cast<size_t>(E));
            std::memcpy(p.data(), logits.data() + static_cast<size_t>(t) * E,
                        sizeof(float) * static_cast<size_t>(E));
            softmax_inplace(p.data(), E);
            std::vector<int> idx(static_cast<size_t>(E));
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                return p[a] > p[b] || (p[a] == p[b] && a < b);
            });
            float denom = 0.0f;
            for (int j = 0; j < K; ++j) denom += p[idx[j]];
            for (int j = 0; j < K; ++j) {
                idx_all[static_cast<size_t>(t) * K + j] = idx[j];
                wts_all[static_cast<size_t>(t) * K + j] = p[idx[j]] / denom;
            }
        }
    }

    // --- Routed experts: gate/up then down, all T tokens in one parallel-for -
    std::vector<float> hbuf(static_cast<size_t>(T) * K * Wm);
    const int chunks_g = Wm / 4;
    const int chunks_d = H / 4;

    // Fused packed path (device path only): raw quantized row pointers straight
    // from the GGUF mapping.
    const GgmlType gt = g_exps->info().type;
    const GgmlType ut = u_exps->info().type;
    const GgmlType dt = d_exps->info().type;
    bool fused_ru = kFused && use_device_;
    const uint8_t* graw = nullptr;
    const uint8_t* uraw = nullptr;
    const uint8_t* draw = nullptr;
    size_t g_rb = 0, u_rb = 0, d_rb = 0;
    if (fused_ru) {
        graw = weights_.file().tensor_data(g_exps->info());
        uraw = weights_.file().tensor_data(u_exps->info());
        draw = weights_.file().tensor_data(d_exps->info());
        g_rb = ggml_type_row_bytes(gt, static_cast<size_t>(H));
        u_rb = ggml_type_row_bytes(ut, static_cast<size_t>(H));
        d_rb = ggml_type_row_bytes(dt, static_cast<size_t>(Wm));
        if (!graw || !uraw || !draw || g_rb == 0 || u_rb == 0 || d_rb == 0) fused_ru = false;
    }

    // int16/sdot integer fast path (PROTO_MOE_INT16=0 restores the fp32 fused
    // path bit for bit): quantize each token's activation once per layer, then
    // evaluate every packed row with exact int32 block accumulation. The
    // quantization depends only on the vector, so per-token results stay
    // independent of T (prefill vs incremental decode).
    const bool q16_routed =
        fused_ru && kInt16 &&
        artifact::q16_dot_supported(gt, static_cast<size_t>(H)) &&
        artifact::q16_dot_supported(ut, static_cast<size_t>(H)) &&
        artifact::q16_dot_supported(dt, static_cast<size_t>(Wm));
    std::vector<artifact::XQ16> qx;
    if (q16_routed) {
        qx.resize(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t)
            qx[static_cast<size_t>(t)].prepare(x + static_cast<size_t>(t) * H,
                                               static_cast<size_t>(H));
    }

    // Gate/up: K*Wm rows per token, four rows per job chunk.
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        thread_local std::vector<float> rows_g;
        if (!fused_ru && static_cast<int>(rows_g.size()) < 4 * H)
            rows_g.resize(static_cast<size_t>(4 * H));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long ch = 0; ch < static_cast<long long>(T) * K * chunks_g; ++ch) {
            const int pair = static_cast<int>(ch / chunks_g);
            const int t = pair / K;
            const int i = static_cast<int>(ch % chunks_g) * 4;
            const int e = idx_all[static_cast<size_t>(pair)];
            const float* xt = x + static_cast<size_t>(t) * H;
            const int r1 = i + 1 < Wm ? i + 1 : Wm - 1;
            const int r2 = i + 2 < Wm ? i + 2 : Wm - 1;
            const int r3 = i + 3 < Wm ? i + 3 : Wm - 1;
            const size_t erow = static_cast<size_t>(e) * static_cast<size_t>(Wm);
            float g0, g1, g2, g3, u0, u1, u2, u3;
            if (fused_ru) {
                const size_t el = erow + static_cast<size_t>(i);
                const uint8_t* rows[4] = {graw + (el + 0) * g_rb, graw + (erow + r1) * g_rb,
                                          graw + (erow + r2) * g_rb, graw + (erow + r3) * g_rb};
                float gv[4];
                if (q16_routed) {
                    artifact::rows_dot_q16(gt, rows, qx[static_cast<size_t>(t)], gv,
                                           static_cast<size_t>(H), 4);
                } else {
                    artifact::rows_dot_f32(gt, rows, xt, gv, static_cast<size_t>(H), 4,
                                           artifact::DotMode::kFast);
                }
                g0 = gv[0];
                g1 = gv[1];
                g2 = gv[2];
                g3 = gv[3];
                const uint8_t* rowsu[4] = {uraw + (el + 0) * u_rb, uraw + (erow + r1) * u_rb,
                                           uraw + (erow + r2) * u_rb, uraw + (erow + r3) * u_rb};
                float uv[4];
                if (q16_routed) {
                    artifact::rows_dot_q16(ut, rowsu, qx[static_cast<size_t>(t)], uv,
                                           static_cast<size_t>(H), 4);
                } else {
                    artifact::rows_dot_f32(ut, rowsu, xt, uv, static_cast<size_t>(H), 4,
                                           artifact::DotMode::kFast);
                }
                u0 = uv[0];
                u1 = uv[1];
                u2 = uv[2];
                u3 = uv[3];
            } else {
                float* const b0 = rows_g.data();
                float* const b1 = b0 + H;
                float* const b2 = b0 + 2 * H;
                float* const b3 = b0 + 3 * H;
                g_exps->row_f32_into(static_cast<int64_t>(erow + i), b0);
                g_exps->row_f32_into(static_cast<int64_t>(erow + r1), b1);
                g_exps->row_f32_into(static_cast<int64_t>(erow + r2), b2);
                g_exps->row_f32_into(static_cast<int64_t>(erow + r3), b3);
                dot4_rows(b0, b1, b2, b3, xt, H, g0, g1, g2, g3);
                u_exps->row_f32_into(static_cast<int64_t>(erow + i), b0);
                u_exps->row_f32_into(static_cast<int64_t>(erow + r1), b1);
                u_exps->row_f32_into(static_cast<int64_t>(erow + r2), b2);
                u_exps->row_f32_into(static_cast<int64_t>(erow + r3), b3);
                dot4_rows(b0, b1, b2, b3, xt, H, u0, u1, u2, u3);
            }
            float* hb = hbuf.data() + static_cast<size_t>(pair) * Wm + i;
            hb[0] = silu_f(g0) * u0;
            if (i + 1 < Wm) hb[1] = silu_f(g1) * u1;
            if (i + 2 < Wm) hb[2] = silu_f(g2) * u2;
            if (i + 3 < Wm) hb[3] = silu_f(g3) * u3;
        }
    }

    // Down: H output rows per token; each row sums the K experts in j order.
    std::vector<artifact::XQ16> qh;
    if (q16_routed) {
        qh.resize(static_cast<size_t>(T) * K);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int pair = 0; pair < T * K; ++pair)
            qh[static_cast<size_t>(pair)].prepare(hbuf.data() + static_cast<size_t>(pair) * Wm,
                                                  static_cast<size_t>(Wm));
    }
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        thread_local std::vector<float> rows_d;
        if (!fused_ru && static_cast<int>(rows_d.size()) < 4 * Wm) {
            rows_d.resize(static_cast<size_t>(4 * Wm));
        }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (long long ch = 0; ch < static_cast<long long>(T) * chunks_d; ++ch) {
            const int t = static_cast<int>(ch / chunks_d);
            const int o = static_cast<int>(ch % chunks_d) * 4;
            const int r1 = o + 1 < H ? o + 1 : H - 1;
            const int r2 = o + 2 < H ? o + 2 : H - 1;
            const int r3 = o + 3 < H ? o + 3 : H - 1;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            for (int j = 0; j < K; ++j) {
                const int pair = t * K + j;
                const int e = idx_all[static_cast<size_t>(pair)];
                const size_t erow = static_cast<size_t>(e) * static_cast<size_t>(H);
                float s0, s1, s2, s3;
                if (fused_ru) {
                    const uint8_t* rows[4] = {draw + (erow + o) * d_rb,
                                              draw + (erow + r1) * d_rb,
                                              draw + (erow + r2) * d_rb,
                                              draw + (erow + r3) * d_rb};
                    float sv[4];
                    if (q16_routed) {
                        artifact::rows_dot_q16(dt, rows, qh[static_cast<size_t>(pair)], sv,
                                               static_cast<size_t>(Wm), 4);
                    } else {
                        artifact::rows_dot_f32(dt, rows,
                                               hbuf.data() + static_cast<size_t>(pair) * Wm,
                                               sv, static_cast<size_t>(Wm), 4,
                                               artifact::DotMode::kFast);
                    }
                    s0 = sv[0];
                    s1 = sv[1];
                    s2 = sv[2];
                    s3 = sv[3];
                } else {
                    float* const b0 = rows_d.data();
                    float* const b1 = b0 + Wm;
                    float* const b2 = b0 + 2 * Wm;
                    float* const b3 = b0 + 3 * Wm;
                    d_exps->row_f32_into(static_cast<int64_t>(erow + o), b0);
                    d_exps->row_f32_into(static_cast<int64_t>(erow + r1), b1);
                    d_exps->row_f32_into(static_cast<int64_t>(erow + r2), b2);
                    d_exps->row_f32_into(static_cast<int64_t>(erow + r3), b3);
                    dot4_rows(b0, b1, b2, b3, hbuf.data() + static_cast<size_t>(pair) * Wm, Wm,
                              s0, s1, s2, s3);
                }
                const float wj = wts_all[static_cast<size_t>(pair)];
                acc0 += wj * s0;
                acc1 += wj * s1;
                acc2 += wj * s2;
                acc3 += wj * s3;
            }
            float* dst = y.data() + static_cast<size_t>(t) * H + o;
            dst[0] += acc0;
            if (o + 1 < H) dst[1] += acc1;
            if (o + 2 < H) dst[2] += acc2;
            if (o + 3 < H) dst[3] += acc3;
        }
    }

    // --- Shared expert -------------------------------------------------------
    // All T tokens share one router score pass and one pass per projection.
    std::vector<float> sh(static_cast<size_t>(T) * SW);
    std::vector<float> sdo(static_cast<size_t>(T) * H);
    if (kSharedBatch) {
        bool shared_done = false;
        // Device path: evaluate the shared expert with the fused packed CPU
        // kernels (fp32 accumulate) instead of 2-3 device matmuls + host/device
        // round trips per layer. Weights are Q8_0 for the text layers (Q5_K
        // for blk.40), both covered by artifact::rows_dot_f32.
        if (use_device_ && kSharedCpu) {
            const GgmlType sgt = sg->info().type;
            const GgmlType sut = su->info().type;
            const GgmlType sdt = sd->info().type;
            const uint8_t* sgr = weights_.file().tensor_data(sg->info());
            const uint8_t* sur = weights_.file().tensor_data(su->info());
            const uint8_t* sdr = weights_.file().tensor_data(sd->info());
            const size_t sgrb = ggml_type_row_bytes(sgt, static_cast<size_t>(H));
            const size_t surb = ggml_type_row_bytes(sut, static_cast<size_t>(H));
            const size_t sdrb = ggml_type_row_bytes(sdt, static_cast<size_t>(SW));
            const bool q16_shared =
                kInt16 && artifact::q16_dot_supported(sgt, static_cast<size_t>(H)) &&
                artifact::q16_dot_supported(sut, static_cast<size_t>(H)) &&
                artifact::q16_dot_supported(sdt, static_cast<size_t>(SW));
            if (sgr && sur && sdr && sgrb && surb && sdrb) {
                std::vector<float> scores(static_cast<size_t>(T));
                for (int t = 0; t < T; ++t) {
                    scores[static_cast<size_t>(t)] =
                        sigmoid_f(dot_f(sgin_row, x + static_cast<size_t>(t) * H,
                                        static_cast<size_t>(H)));
                }
                std::vector<artifact::XQ16> qx_sh, qsh;
                if (q16_shared) {
                    qx_sh.resize(static_cast<size_t>(T));
                    qsh.resize(static_cast<size_t>(T));
                    for (int t = 0; t < T; ++t)
                        qx_sh[static_cast<size_t>(t)].prepare(
                            x + static_cast<size_t>(t) * H, static_cast<size_t>(H));
                }
                const int s_chunks_gu = SW / 4;
                const int s_chunks_d = H / 4;
#ifdef _OPENMP
#pragma omp parallel
#endif
                {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (long long ch = 0; ch < static_cast<long long>(T) * s_chunks_gu; ++ch) {
                        const int t = static_cast<int>(ch / s_chunks_gu);
                        const int i = static_cast<int>(ch % s_chunks_gu) * 4;
                        const float* xt = x + static_cast<size_t>(t) * H;
                        const uint8_t* rowsg[4] = {sgr + static_cast<size_t>(i + 0) * sgrb,
                                                   sgr + static_cast<size_t>(i + 1) * sgrb,
                                                   sgr + static_cast<size_t>(i + 2) * sgrb,
                                                   sgr + static_cast<size_t>(i + 3) * sgrb};
                        const uint8_t* rowsu[4] = {sur + static_cast<size_t>(i + 0) * surb,
                                                   sur + static_cast<size_t>(i + 1) * surb,
                                                   sur + static_cast<size_t>(i + 2) * surb,
                                                   sur + static_cast<size_t>(i + 3) * surb};
                        float gv[4], uv[4];
                        if (q16_shared) {
                            artifact::rows_dot_q16(sgt, rowsg, qx_sh[static_cast<size_t>(t)], gv,
                                                   static_cast<size_t>(H), 4);
                            artifact::rows_dot_q16(sut, rowsu, qx_sh[static_cast<size_t>(t)], uv,
                                                   static_cast<size_t>(H), 4);
                        } else {
                            artifact::rows_dot_f32(sgt, rowsg, xt, gv, static_cast<size_t>(H), 4,
                                                   artifact::DotMode::kFast);
                            artifact::rows_dot_f32(sut, rowsu, xt, uv, static_cast<size_t>(H), 4,
                                                   artifact::DotMode::kFast);
                        }
                        float* shd = sh.data() + static_cast<size_t>(t) * SW + i;
                        for (int q = 0; q < 4; ++q) shd[q] = silu_f(gv[q]) * uv[q];
                    }
                    if (q16_shared) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                        for (int t = 0; t < T; ++t)
                            qsh[static_cast<size_t>(t)].prepare(
                                sh.data() + static_cast<size_t>(t) * SW,
                                static_cast<size_t>(SW));
                    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                    for (long long ch = 0; ch < static_cast<long long>(T) * s_chunks_d; ++ch) {
                        const int t = static_cast<int>(ch / s_chunks_d);
                        const int o = static_cast<int>(ch % s_chunks_d) * 4;
                        const float* shi = sh.data() + static_cast<size_t>(t) * SW;
                        const uint8_t* rowsd[4] = {sdr + static_cast<size_t>(o + 0) * sdrb,
                                                   sdr + static_cast<size_t>(o + 1) * sdrb,
                                                   sdr + static_cast<size_t>(o + 2) * sdrb,
                                                   sdr + static_cast<size_t>(o + 3) * sdrb};
                        float dv[4];
                        if (q16_shared) {
                            artifact::rows_dot_q16(sdt, rowsd, qsh[static_cast<size_t>(t)], dv,
                                                   static_cast<size_t>(SW), 4);
                        } else {
                            artifact::rows_dot_f32(sdt, rowsd, shi, dv, static_cast<size_t>(SW), 4,
                                                   artifact::DotMode::kFast);
                        }
                        const float sc_t = scores[static_cast<size_t>(t)];
                        float* dst = y.data() + static_cast<size_t>(t) * H + o;
                        for (int q = 0; q < 4; ++q) dst[q] += sc_t * dv[q];
                    }
                }
                shared_done = true;
            }
        }
        if (!shared_done) {
            bool gu_done = false;
            if (use_device_) {
                // Device path: gate and up uploaded as one [2*SW, H] fp16
                // buffer, one matmul_f16_a for both, then one for down.
                const std::string key = sg->name() + "#fused_gu";
                device::DeviceBuffer* dev = nullptr;
                auto it = weight_cache_.find(key);
                if (it != weight_cache_.end()) {
                    dev = it->second.get();
                } else {
                    std::vector<float> wgu(static_cast<size_t>(2 * SW) * H);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
                    for (long long r = 0; r < 2LL * SW; ++r) {
                        if (r < SW) {
                            sg->row_f32_into(r, wgu.data() + static_cast<size_t>(r) * H);
                        } else {
                            su->row_f32_into(r - SW, wgu.data() + static_cast<size_t>(r) * H);
                        }
                    }
                    auto up = backend_->upload_f16(wgu.data(), static_cast<size_t>(2 * SW) * H);
                    if (up) {
                        dev = up.get();
                        weight_cache_.emplace(key, std::move(up));
                    }
                }
                if (dev) {
                    std::vector<float> xt(static_cast<size_t>(H) * T);
                    for (int t = 0; t < T; ++t) {
                        const float* xr = x + static_cast<size_t>(t) * H;
                        for (int i = 0; i < H; ++i)
                            xt[static_cast<size_t>(i) * T + static_cast<size_t>(t)] = xr[i];
                    }
                    std::vector<float> cb(static_cast<size_t>(2 * SW) * T);
                    if (backend_->matmul_f16_a(*dev, xt.data(), cb.data(), 2 * SW, H, T)) {
                        for (int t = 0; t < T; ++t) {
                            for (int o = 0; o < SW; ++o) {
                                const float g = cb[static_cast<size_t>(o) * T + t];
                                const float u = cb[static_cast<size_t>(SW + o) * T + t];
                                sh[static_cast<size_t>(t) * SW + o] = silu_f(g) * u;
                            }
                        }
                        gu_done = true;
                    }
                }
            }
            if (!gu_done) {
                std::vector<float> sgb(static_cast<size_t>(T) * SW);
                std::vector<float> sub(static_cast<size_t>(T) * SW);
                std::vector<float> scratch;
                matmul_w(*sg, 0, static_cast<size_t>(SW), x, sgb.data(), T, scratch);
                matmul_w(*su, 0, static_cast<size_t>(SW), x, sub.data(), T, scratch);
                for (size_t i = 0; i < static_cast<size_t>(T) * SW; ++i) {
                    sh[i] = silu_f(sgb[i]) * sub[i];
                }
            }
            {
                std::vector<float> scratch;
                matmul_w(*sd, 0, static_cast<size_t>(H), sh.data(), sdo.data(), T, scratch);
            }
            for (int t = 0; t < T; ++t) {
                const float score = sigmoid_f(dot_f(sgin_row, x + static_cast<size_t>(t) * H,
                                                    static_cast<size_t>(H)));
                float* dst = y.data() + static_cast<size_t>(t) * H;
                const float* src = sdo.data() + static_cast<size_t>(t) * H;
                for (int o = 0; o < H; ++o) dst[o] += score * src[o];
            }
        }
    } else {
        // Previous per-token path (T=1 matmul_w calls), kept for rollback.
        std::vector<float> sgb(static_cast<size_t>(SW));
        std::vector<float> sub(static_cast<size_t>(SW));
        for (int t = 0; t < T; ++t) {
            const float* xt = x + static_cast<size_t>(t) * H;
            float* dst = y.data() + static_cast<size_t>(t) * H;
            const float score = sigmoid_f(dot_f(sgin_row, xt, static_cast<size_t>(H)));
            {
                std::vector<float> scratch;
                matmul_w(*sg, 0, static_cast<size_t>(SW), xt, sgb.data(), 1, scratch);
                matmul_w(*su, 0, static_cast<size_t>(SW), xt, sub.data(), 1, scratch);
                for (int i = 0; i < SW; ++i) sh[static_cast<size_t>(i)] = silu_f(sgb[i]) * sub[i];
            }
            {
                std::vector<float> scratch;
                matmul_w(*sd, 0, static_cast<size_t>(H), sh.data(), sdo.data(), 1, scratch);
                for (int o = 0; o < H; ++o) dst[o] += score * sdo[o];
            }
        }
    }
}

}  // namespace proto::models
